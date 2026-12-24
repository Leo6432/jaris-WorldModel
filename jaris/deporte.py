"""L'optimiseur déporté : il vit dans la mémoire du PC (la RAM), pas dans la carte graphique.

D'habitude, la carte garde quatre copies de la taille du modèle : les poids, leurs corrections et les
deux mémoires de l'optimiseur. Ici, elle ne garde que les poids en demi-précision et leurs corrections.
Les poids exacts et l'optimiseur restent dans la RAM : à chaque mise à jour, les corrections descendent
de la carte, l'optimiseur corrige les poids exacts, et une copie arrondie remonte sur la carte.

C'est l'idée de « ZeRO-Offload » (DeepSpeed), écrite ici pour Jaris. Elle échange de la mémoire de
carte graphique contre de la RAM et du temps.
"""
import math

import torch

RAM_PER_PARAMETER = 13          # octets de RAM par paramètre : poids exacts, deux mémoires de l'optimiseur, et un peu de marge


class Deported:
    """Le même calcul qu'AdamW, mais fait dans la RAM, un tableau de nombres à la fois."""

    def __init__(self, model, lr, betas=(.9, .95), weight_decay=.1, eps=1e-8, clip=1., memory=None, pinned=False):
        """`memory` = (lent, large, pas) pour reprendre un entraînement ; sinon l'optimiseur part de zéro.

        Les poids exacts ne sont pas recopiés : si le modèle est encore dans la RAM en précision normale, ce sont
        les siens. Une copie de plus, pour 1 milliard de paramètres, coûterait 4 Go.
        """
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.exact = [p.detach().to("cpu", torch.float32) for p in self.params]
        self.slow, self.wide, self.steps = memory or ([torch.zeros_like(e) for e in self.exact], [torch.zeros_like(e) for e in self.exact], 0)
        self.lr, self.betas, self.decay, self.eps, self.clip = lr, betas, weight_decay, eps, clip
        self.pinned, self.stage = pinned, None      # épinglé : les allers-retours avec la carte passent par une zone de RAM réservée, plus rapide

    def staged(self, p):
        """La zone épinglée, vue comme un tableau de la forme de `p` (ou None si on ne s'en sert pas)."""
        if not (self.pinned and p.is_cuda):
            return None
        if self.stage is None:
            self.stage = torch.empty(max(q.numel() for q in self.params), dtype=p.dtype).pin_memory()
        return self.stage[:p.numel()].view(p.shape)

    @torch.no_grad()
    def step(self):
        b1, b2 = self.betas
        self.steps += 1
        size = math.sqrt(sum(torch.linalg.vector_norm(p.grad.float()).item() ** 2 for p in self.params))
        scale = min(1., self.clip / (size + 1e-6)) if self.clip else 1.
        for p, exact, slow, wide in zip(self.params, self.exact, self.slow, self.wide):
            stage = self.staged(p)
            g = (stage.copy_(p.grad) if stage is not None else p.grad.cpu()).float().mul_(scale)
            p.grad = None
            slow.mul_(b1).add_(g, alpha=1 - b1)
            wide.mul_(b2).addcmul_(g, g, value=1 - b2)
            if self.decay and exact.ndim > 1:
                exact.mul_(1 - self.lr * self.decay)
            g.copy_(wide).div_(1 - b2 ** self.steps).sqrt_().add_(self.eps)      # on réutilise la place de la correction
            exact.addcdiv_(slow, g, value=-self.lr / (1 - b1 ** self.steps))
            p.copy_(stage.copy_(exact) if stage is not None else exact.to(p.dtype))     # la copie arrondie remonte sur la carte
        return size


def half(model, device):
    """Met le modèle sur la carte en demi-précision (bfloat16) : deux fois moins de place que d'habitude."""
    turn = model.turn.float()
    model.to(device, torch.bfloat16)
    model.turn = turn.to(device)            # la table des positions reste en précision normale
    for m in model.modules():
        if isinstance(m, torch.nn.RMSNorm):
            m.eps = 1e-6                    # sans ça, la demi-précision prendrait une marge bien trop grande ici
    return model
