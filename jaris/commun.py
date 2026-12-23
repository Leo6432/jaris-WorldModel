"""L'entraînement à plusieurs : beaucoup de PC entraînent le même Jaris, chacun un peu.

Un tour se passe ainsi :

1. Le centre garde le modèle commun. Il prête à chaque PC une « tranche » du modèle (la tête ou
   quelques couches voisines).
2. Le PC entraîne seulement sa tranche. Le reste du modèle ne bouge pas : pas de corrections ni
   de mémoire d'optimiseur à garder pour lui, donc beaucoup moins de mémoire dans la carte.
3. Il renvoie ce qui a changé dans sa tranche : une petite partie du modèle, pas le modèle entier.
4. Le centre essaie ce changement sur des textes jamais vus. S'il améliore le modèle, il le garde ;
   sinon il en essaie la moitié, puis le quart, puis il le refuse. Le modèle commun ne recule donc pas.

Rien de ce qui voyage n'est du code : seulement des nombres, dans un format simple relu avec méfiance.
"""
import json
import math
import struct

import numpy as np
import torch
import torch.nn.functional as F

from .model import Jaris

MARK = b"JARIS1"
MORE, LESS = (1.5, 2.), (.5, .25)   # autour de la moyenne des travaux : aller plus loin si elle aide, moins loin sinon
LOOSE = .05                         # un travail qui, seul, fait nettement pire que les autres (de plus que ça) est écarté
BIGGEST = .25                       # changement moyen maximal d'un tableau de nombres en un tour (un vrai tour reste bien en dessous)


def tranches(config, parts):
    """Les tranches du modèle : d'abord la tête (mots, sortie, world model), puis des groupes de couches voisines."""
    layers = config["layers"]
    parts = max(1, min(parts, layers))
    edges = [round(i * layers / parts) for i in range(parts + 1)]
    return [["embed.", "norm.", "world."]] + [[f"blocks.{i}." for i in range(a, b)] for a, b in zip(edges, edges[1:])]


def members(model, prefixes):
    """Les paramètres d'une tranche (tous si `prefixes` est vide)."""
    return {n: p for n, p in model.named_parameters() if not prefixes or n.startswith(tuple(prefixes))}


def pack(tensors, kind="float16"):
    """Des tableaux de nombres -> des octets : une marque, une petite fiche (noms, formes), puis les nombres."""
    head = json.dumps({"type": kind, "pieces": [[n, list(t.shape)] for n, t in tensors.items()]}).encode()
    return MARK + struct.pack("<I", len(head)) + head + b"".join(
        t.detach().cpu().numpy().astype(kind).tobytes() for t in tensors.values())


def unpack(blob):
    """L'inverse de `pack`. Refuse tout ce qui n'a pas exactement la forme annoncée."""
    if blob[:len(MARK)] != MARK:
        raise ValueError("ce fichier n'est pas un envoi de Jaris")
    at = len(MARK) + 4
    size = struct.unpack("<I", blob[len(MARK):at])[0]
    head = json.loads(blob[at:at + size])
    kind = np.dtype(head["type"])
    if kind not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("type de nombres inconnu")
    out, at = {}, at + size
    for name, shape in head["pieces"]:
        count = int(np.prod(shape, dtype=np.int64))
        if count < 0 or at + count * kind.itemsize > len(blob):
            raise ValueError("envoi abîmé : il manque des nombres")
        out[str(name)] = torch.from_numpy(np.frombuffer(blob, kind, count, at).reshape(shape).astype(np.float32))
        at += count * kind.itemsize
    if at != len(blob):
        raise ValueError("envoi abîmé : des octets en trop")
    return out


def rate(top, tokens, planned, warm=.02):
    """La vitesse d'apprentissage, décidée par le centre selon l'avancement commun : montée, puis descente douce."""
    done = min(1., tokens / planned)
    return top * min(1., (done + 1e-3) / warm) * (.05 + .95 * .5 * (1 + math.cos(math.pi * done)))


@torch.no_grad()
def error(model, batches):
    """L'erreur moyenne du modèle sur des textes (plus bas = mieux)."""
    was = model.training
    model.eval()
    total = sum(F.cross_entropy(model(x)[0].flatten(0, 1).float(), y.flatten()).item() for x, y in batches)
    model.train(was)
    return total / len(batches)


class Centre:
    """Garde le modèle commun, prête les tranches, et ne garde un travail que s'il ne fait pas reculer."""

    def __init__(self, model, checks, parts, top, planned, tolerance=.002):
        self.model, self.checks = model.float().cpu().eval(), checks
        self.slices = tranches(model.config, parts) if parts else [[]]
        self.top, self.planned, self.tolerance = top, planned, tolerance
        self.version, self.tokens, self.turn, self.refused = 0, 0, 0, 0
        self.error = self.best = error(self.model, checks)
        self.journal = [dict(version=0, jetons=0, erreur=round(self.error, 4))]
        self.waiting = []

    def lend(self):
        """Le prochain prêt : la tranche suivante, la version du modèle et la vitesse d'apprentissage."""
        self.turn += 1
        return dict(version=self.version, tranche=(self.turn - 1) % len(self.slices),
                    vitesse=rate(self.top, self.tokens, self.planned))

    def weights(self, names=None):
        state = self.model.state_dict()
        return {n: t.clone() for n, t in state.items() if names is None or n in names}

    def receive(self, change, version, slice_index, tokens, who=""):
        """Un PC renvoie son travail : on vérifie sa forme et on le met en attente. Renvoie pourquoi s'il est refusé."""
        if not 0 <= slice_index < len(self.slices) or not 0 <= version <= self.version:
            return "prêt inconnu"
        mine = members(self.model, self.slices[slice_index])
        if set(change) != set(mine) or any(change[n].shape != p.shape for n, p in mine.items()):
            return "ce n'est pas la tranche prêtée"
        if not all(torch.isfinite(t).all() for t in change.values()):
            return "nombres invalides"
        if any(t.float().pow(2).mean().sqrt() > BIGGEST for t in change.values()):
            return "changement beaucoup trop grand"
        self.waiting.append(dict(change=change, version=version, tranche=slice_index, jetons=tokens, qui=who, part=0.))
        return ""

    @torch.no_grad()
    def merge(self):
        """Fusionne les travaux en attente dans le modèle commun, sans jamais le faire reculer.

        1. On fait la moyenne des travaux (tranche par tranche) et on l'essaie sur des textes jamais vus.
           Un travail seul est souvent un peu « bruité » ; c'est la moyenne de plusieurs PC qui est bonne.
        2. Si la moyenne améliore le modèle, on essaie d'aller plus loin dans la même direction (1,5 fois, 2 fois).
        3. Si la moyenne ne passe pas, un des travaux est peut-être mauvais (PC défaillant, tricheur) : on les
           essaie un par un, on écarte ceux qui font nettement pire que les autres, et on recommence sans eux.
           En dernier recours, on n'en garde que la moitié, le quart, ou seulement le meilleur travail.
        """
        waiting, self.waiting = self.waiting, []
        if not waiting:
            return []
        params = dict(self.model.named_parameters())
        names = {n for w in waiting for n in w["change"]}
        saved = {n: params[n].clone() for n in names}
        limit = min(self.error + self.tolerance, self.best + 5 * self.tolerance)

        def attempt(works, gain):
            for n in names:
                params[n].copy_(saved[n])
            count = {}
            for w in works:
                count[w["tranche"]] = count.get(w["tranche"], 0) + 1
            for w in works:
                for n, t in w["change"].items():
                    params[n].add_(t, alpha=gain / count[w["tranche"]])
            return error(self.model, self.checks)

        def search(works, known=None):
            e = attempt(works, 1.) if known is None else known
            if e <= limit:
                best = (works, 1., e)
                for gain in MORE:
                    e = attempt(works, gain)
                    if e >= best[2]:
                        break
                    best = (works, gain, e)
                return best
            for gain in LESS if known is not None or len(works) == 1 else ():
                e = attempt(works, gain)
                if e <= limit:
                    return works, gain, e

        found = search(waiting)
        if not found and len(waiting) > 1:                  # la moyenne ne passe pas : on regarde chaque travail de près
            for w in waiting:
                w["seul"] = attempt([w], 1.)
            floor = min(w["seul"] for w in waiting)
            good = [w for w in waiting if w["seul"] <= min(floor + LOOSE, self.error + 2 * LOOSE)]
            found = search(good, attempt(good, 1.))
            if not found:
                first = min(good, key=lambda w: w["seul"])
                if first["seul"] <= limit:
                    found = [first], 1., first["seul"]
        kept, gain, after = found or ([], 0., self.error)
        attempt(kept, gain)                                 # l'état final du modèle commun
        for w in waiting:
            w["part"] = gain if any(w is k for k in kept) else 0.
            self.refused += not w["part"]
        if kept:
            self.version, self.error, self.best = self.version + 1, after, min(self.best, after)
            self.tokens += sum(w["jetons"] for w in kept)   # seul le travail gardé fait avancer le compteur commun
        self.journal.append(dict(version=self.version, jetons=self.tokens, erreur=round(self.error, 4),
                                 travaux=[dict(qui=w["qui"], tranche=w["tranche"], part=w["part"],
                                               retard=self.version - w["version"] - bool(kept)) for w in waiting]))
        return [w["part"] for w in waiting]


class Poste:
    """Un PC qui aide : il reçoit le modèle commun, entraîne une tranche, et renvoie ce qui a changé."""

    def __init__(self, config, device="cpu"):
        self.model, self.device = Jaris(**config).to(device), device
        self.habits = {}                # l'élan de l'optimiseur, gardé d'un tour à l'autre pour chaque tranche

    def turn(self, weights, prefixes, speed, batches, steps, world=.2, warm=10):
        model = self.model
        model.load_state_dict(weights, strict=False)
        model.train()
        chosen = members(model, prefixes)
        for n, p in model.named_parameters():
            p.requires_grad_(n in chosen)
        before = {n: p.detach().clone() for n, p in chosen.items()}
        opt = torch.optim.AdamW([dict(params=[p for p in chosen.values() if p.ndim > 1], weight_decay=.1),
                                 dict(params=[p for p in chosen.values() if p.ndim <= 1], weight_decay=0)],
                                lr=speed, betas=(.9, .95))
        key = tuple(prefixes or ())
        if key in self.habits:          # reprendre ses habitudes évite la secousse d'un optimiseur tout neuf
            opt.load_state_dict(self.habits[key])
            warm = 1
        seen, errors = 0, []
        for i in range(steps):
            for g in opt.param_groups:
                g["lr"] = speed * min(1., (i + 1) / warm)
            x, y = batches()
            scores, _, state = model(x, state=True)
            words = F.cross_entropy(scores.flatten(0, 1).float(), y.flatten())
            loss = words + world * model.foresight(state) if model.config["horizon"] else words
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(chosen.values()), 1.)
            opt.step()
            seen, errors = seen + x.numel(), errors + [words.item()]
        self.habits[key] = opt.state_dict()
        change = {n: (p.detach() - before[n]).cpu() for n, p in chosen.items()}
        return change, dict(jetons=seen, erreur=sum(errors) / max(1, len(errors)))
