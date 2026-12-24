"""L'optimiseur déporté : il vit dans la mémoire du PC (la RAM), pas dans la carte graphique.

D'habitude, la carte garde quatre copies de la taille du modèle : les poids, leurs corrections et les
deux mémoires de l'optimiseur. Ici, elle ne garde que les poids en demi-précision et leurs corrections.
Les poids exacts et l'optimiseur restent dans la RAM : à chaque mise à jour, les corrections descendent
de la carte, l'optimiseur corrige les poids exacts, et une copie arrondie remonte sur la carte.

C'est l'idée de « ZeRO-Offload » (DeepSpeed), écrite ici pour Jaris. Elle échange de la mémoire de
carte graphique contre de la RAM et du temps.
"""
import math
import threading

import torch

RAM_PER_PARAMETER = 13          # octets de RAM par paramètre : poids exacts, deux mémoires de l'optimiseur, et un peu de marge


class Deported:
    """Le même calcul qu'AdamW, mais fait dans la RAM, un tableau de nombres à la fois.

    Avec `overlap`, la carte graphique n'attend plus la fin de ce calcul : dès que les corrections sont descendues
    dans la RAM, elle reprend ses lectures, et les nouveaux poids lui sont envoyés quand ils sont prêts. Les
    premières lectures de chaque groupe se font donc avec des poids en retard d'une correction.
    """

    def __init__(self, model, lr, betas=(.9, .95), weight_decay=.1, eps=1e-8, clip=1., memory=None, pinned=False, overlap=False):
        """`memory` = (lent, large, pas) pour reprendre un entraînement ; sinon l'optimiseur part de zéro.

        Les poids exacts ne sont pas recopiés : si le modèle est encore dans la RAM en précision normale, ce sont
        les siens. Une copie de plus, pour 1 milliard de paramètres, coûterait 4 Go.
        """
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.exact = [p.detach().to("cpu", torch.float32) for p in self.params]
        self.slow, self.wide, self.steps = memory or ([torch.zeros_like(e) for e in self.exact], [torch.zeros_like(e) for e in self.exact], 0)
        self.lr, self.betas, self.decay, self.eps, self.clip = lr, betas, weight_decay, eps, clip
        self.pinned, self.stage = pinned, None      # épinglé : les allers-retours avec la carte passent par une zone de RAM réservée, plus rapide
        self.overlap, self.hold = overlap, 0        # hold (pour les essais) : lectures à laisser passer avant d'envoyer les nouveaux poids,
        self.job, self.fault, self.inbox, self.outbox, self.polls = None, None, None, None, 0      # comme si la RAM mettait ce temps-là

    def staged(self, p):
        """La zone épinglée, vue comme un tableau de la forme de `p` (ou None si on ne s'en sert pas)."""
        if not (self.pinned and p.is_cuda):
            return None
        if self.stage is None:
            self.stage = torch.empty(max(q.numel() for q in self.params), dtype=p.dtype).pin_memory()
        return self.stage[:p.numel()].view(p.shape)

    def correct(self, g, exact, slow, wide, scale, lr, steps):
        """La correction d'un tableau de poids exacts, dans la RAM. `g` (les corrections reçues) sert aussi de brouillon."""
        # Le même calcul qu'AdamW, en parcourant la mémoire le moins de fois possible : pour 1 milliard de paramètres,
        # chaque passage relit plusieurs Go. La réduction des corrections trop grandes (scale) et les divisions par
        # des constantes sont donc rangées dans les coefficients, au lieu d'un passage chacune.
        b1, b2 = self.betas
        g = g.float()
        slow.mul_(b1).add_(g, alpha=(1 - b1) * scale)
        wide.mul_(b2).addcmul_(g, g, value=(1 - b2) * scale * scale)
        if self.decay and exact.ndim > 1:
            exact.mul_(1 - lr * self.decay)
        root = math.sqrt(1 - b2 ** steps)
        torch.sqrt(wide, out=g).add_(self.eps * root)       # g sert de brouillon : racine(large) + eps × racine(1 - b2^n)
        exact.addcdiv_(slow, g, value=-lr * root / (1 - b1 ** steps))

    def size(self):
        """La taille des corrections, et de combien les réduire si elles sont trop grandes."""
        size = math.sqrt(sum(torch.linalg.vector_norm(p.grad.float()).item() ** 2 for p in self.params))
        return size, min(1., self.clip / (size + 1e-6)) if self.clip else 1.

    @torch.no_grad()
    def step(self):
        if self.overlap:
            return self.start()
        self.land()
        self.steps += 1
        size, scale = self.size()
        for p, exact, slow, wide in zip(self.params, self.exact, self.slow, self.wide):
            stage = self.staged(p)
            g = stage.copy_(p.grad) if stage is not None else p.grad.cpu()
            p.grad = None
            self.correct(g, exact, slow, wide, scale, self.lr, self.steps)
            p.copy_(stage.copy_(exact) if stage is not None else exact.to(p.dtype))     # la copie arrondie remonte sur la carte
        return size

    # -- avec chevauchement : la carte reprend ses lectures pendant que la RAM corrige
    def pool(self, like):
        """Une zone de RAM pour tous les tableaux à la fois (épinglée quand le modèle est sur la carte)."""
        flat = torch.empty(sum(p.numel() for p in self.params), dtype=like.dtype)
        flat = flat.pin_memory() if like.is_cuda else flat
        views, at = [], 0
        for p in self.params:
            views.append(flat[at:at + p.numel()].view(p.shape))
            at += p.numel()
        return views

    def start(self):
        """Descend les corrections dans la RAM, puis laisse un fil d'exécution corriger les poids pendant que la carte repart."""
        self.land()                                         # la correction précédente doit être arrivée sur la carte
        if self.inbox is None:
            self.inbox, self.outbox = self.pool(self.params[0]), self.pool(self.params[0])
            # les poids exacts ne doivent plus être ceux que le modèle est en train de lire
            self.exact = [e.clone() if e.data_ptr() == p.data_ptr() else e for e, p in zip(self.exact, self.params)]
        self.steps += 1
        size, scale = self.size()
        for box, p in zip(self.inbox, self.params):
            box.copy_(p.grad)
            p.grad = None
        self.job, self.polls = threading.Thread(target=self.behind, args=(scale, self.lr, self.steps), daemon=True), 0
        self.job.start()
        return size

    def behind(self, scale, lr, steps):
        try:
            with torch.no_grad():
                for box, out, exact, slow, wide in zip(self.inbox, self.outbox, self.exact, self.slow, self.wide):
                    self.correct(box, exact, slow, wide, scale, lr, steps)
                    out.copy_(exact)                        # déjà arrondie, prête à monter sur la carte
        except BaseException as e:                          # une erreur dans ce fil doit remonter à l'entraînement
            self.fault = e

    def poll(self):
        """Entre deux lectures : si la correction est finie, les nouveaux poids montent sur la carte."""
        if self.job is None:
            return
        self.polls += 1
        if self.hold:                                       # essais : un retard choisi, toujours le même
            if self.polls > self.hold:
                self.land()
        elif not self.job.is_alive():
            self.land()

    @torch.no_grad()
    def land(self):
        """Attend la fin de la correction en cours, s'il y en a une, et monte les nouveaux poids sur la carte."""
        if self.job is None:
            return
        self.job.join()
        self.job = None
        if self.fault:
            fault, self.fault = self.fault, None
            raise fault
        for out, p in zip(self.outbox, self.params):
            p.copy_(out)


def half(model, device):
    """Met le modèle sur la carte en demi-précision (bfloat16) : deux fois moins de place que d'habitude."""
    turn = model.turn.float()
    model.to(device, torch.bfloat16)
    model.turn = turn.to(device)            # la table des positions reste en précision normale
    for m in model.modules():
        if isinstance(m, torch.nn.RMSNorm):
            m.eps = 1e-6                    # sans ça, la demi-précision prendrait une marge bien trop grande ici
    return model
