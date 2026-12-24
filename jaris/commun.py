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
import collections.abc
import json
import math
import os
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


class Lazy(collections.abc.Mapping):
    """Des tableaux de nombres fabriqués seulement quand on les demande, un à la fois.

    Pour un gros modèle, tous les tableaux ensemble ne tiendraient pas dans la mémoire : on les lit sur le
    disque, ou on les calcule, l'un après l'autre.
    """

    def __init__(self, shapes, make):
        self.shapes, self.make = {n: tuple(s) for n, s in shapes.items()}, make

    def __getitem__(self, name):
        return self.make(name)

    def __iter__(self):
        return iter(self.shapes)

    def __len__(self):
        return len(self.shapes)


def shapes(tensors):
    """Les formes des tableaux, sans les fabriquer quand c'est possible."""
    return tensors.shapes if isinstance(tensors, Lazy) else {n: tuple(t.shape) for n, t in tensors.items()}


def pack_to(path, tensors, kind="float16"):
    """Comme `pack`, mais dans un fichier et un tableau à la fois. Renvoie la taille du fichier."""
    head = json.dumps({"type": kind, "pieces": [[n, list(s)] for n, s in shapes(tensors).items()]}).encode()
    with open(path, "wb") as f:
        f.write(MARK + struct.pack("<I", len(head)) + head)
        for name in tensors:
            f.write(tensors[name].detach().cpu().float().numpy().astype(kind).tobytes())
    return os.path.getsize(path)


def packed_size(sizes, kind="float16"):
    """La taille qu'aura un fichier de `pack_to` pour ces tableaux (pour refuser d'avance un envoi trop gros)."""
    head = json.dumps({"type": kind, "pieces": [[n, list(s)] for n, s in sizes.items()]}).encode()
    return len(MARK) + 4 + len(head) + sum(int(np.prod(s, dtype=np.int64)) for s in sizes.values()) * np.dtype(kind).itemsize


def opened(path):
    """Un fichier de `pack_to`, relu avec méfiance. Les nombres restent sur le disque jusqu'à ce qu'on les demande."""
    total = os.path.getsize(path)
    with open(path, "rb") as f:
        start = f.read(len(MARK) + 4)
        if start[:len(MARK)] != MARK or len(start) < len(MARK) + 4:
            raise ValueError("ce fichier n'est pas un envoi de Jaris")
        size = struct.unpack("<I", start[len(MARK):])[0]
        if size > 4_000_000 or size > total:
            raise ValueError("envoi abîmé : fiche trop grande")
        head = json.loads(f.read(size))
    kind = np.dtype(head["type"])
    if kind not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("type de nombres inconnu")
    where, at = {}, len(MARK) + 4 + size
    for name, shape in head["pieces"]:
        if any(not isinstance(d, int) or d < 0 for d in shape):
            raise ValueError("envoi abîmé : forme impossible")
        where[str(name)] = (at, tuple(shape))
        at += int(np.prod(shape, dtype=np.int64)) * kind.itemsize
    if at != total:
        raise ValueError("envoi abîmé : la taille ne correspond pas")

    def read(name):
        at, shape = where[name]
        return torch.from_numpy(np.fromfile(path, kind, int(np.prod(shape, dtype=np.int64)), offset=at).reshape(shape).astype(np.float32))

    return Lazy({n: s for n, (_, s) in where.items()}, read)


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

    def check(self, change, version, slice_index):
        """Relit un travail avec méfiance. Renvoie pourquoi il est refusé, ou "" s'il a la bonne forme."""
        if not 0 <= slice_index < len(self.slices) or not 0 <= version <= self.version:
            return "prêt inconnu"
        mine = members(self.model, self.slices[slice_index])
        if set(change) != set(mine) or any(shapes(change)[n] != tuple(p.shape) for n, p in mine.items()):
            return "ce n'est pas la tranche prêtée"
        for name in mine:                                   # un tableau à la fois : il peut venir d'un fichier
            t = change[name]
            if not torch.isfinite(t).all():
                return "nombres invalides"
            if t.float().pow(2).mean().sqrt() > BIGGEST:
                return "changement beaucoup trop grand"
        return ""

    def receive(self, change, version, slice_index, tokens, who="", **more):
        """Un PC renvoie son travail : on vérifie sa forme et on le met en attente. Renvoie pourquoi s'il est refusé."""
        why = self.check(change, version, slice_index)
        if not why:
            self.waiting.append(dict(change=change, version=version, tranche=slice_index, jetons=tokens, qui=who, part=0., **more))
        return why

    @torch.no_grad()
    def merge(self, waiting=None):
        """Fusionne les travaux en attente dans le modèle commun, sans jamais le faire reculer.

        1. On fait la moyenne des travaux (tranche par tranche) et on l'essaie sur des textes jamais vus.
           Un travail seul est souvent un peu « bruité » ; c'est la moyenne de plusieurs PC qui est bonne.
        2. Si la moyenne améliore le modèle, on essaie d'aller plus loin dans la même direction (1,5 fois, 2 fois).
        3. Si la moyenne ne passe pas, un des travaux est peut-être mauvais (PC défaillant, tricheur) : on les
           essaie un par un, on écarte ceux qui font nettement pire que les autres, et on recommence sans eux.
           En dernier recours, on n'en garde que la moitié, le quart, ou seulement le meilleur travail.
        """
        if waiting is None:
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
                for n in w["change"]:
                    params[n].add_(w["change"][n], alpha=gain / count[w["tranche"]])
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
