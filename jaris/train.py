"""Entraîne Jaris à partir de zéro.

    python -m jaris.train --minutes 50                  sur un processeur
    python -m jaris.train --taille petit --minutes 180  avec une carte graphique

Chaque entraînement crée une nouvelle version : models/v1.pt, puis v2.pt, …

Le modèle démarre avec des poids tirés au hasard. Il apprend en devinant la suite de
millions d'exemples fabriqués par jaris/data.py.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data, tokenizer as tok
from .model import SIZES, Jaris, load
from .versions import following


def collate(group, device):
    """Met des exemples de longueurs proches dans un tableau. Seule la réponse de Jaris est notée."""
    n = max(len(ids) for ids, _ in group) - 1
    x = torch.full((len(group), n), tok.PAD)
    y = torch.full((len(group), n), -100)
    for i, (ids, start) in enumerate(group):
        x[i, :len(ids) - 1] = torch.tensor(ids[:-1])
        y[i, start - 1:len(ids) - 1] = torch.tensor(ids[start:])
    return x.to(device), y.to(device)


def groups(examples, budget):
    """Range les exemples par longueur, puis coupe en lots d'environ `budget` jetons."""
    examples = sorted(examples, key=lambda e: len(e[0]))
    out, cur = [], []
    for e in examples:
        if cur and (len(cur) + 1) * len(e[0]) > budget:
            out.append(cur)
            cur = []
        cur.append(e)
    return out + [cur]


def stream(r, budget, context, hidden):
    """Des lots sans fin. Les exemples mis de côté pour la note ne passent jamais ici."""
    while True:
        pool = []
        while len(pool) < 256:
            s = data.sample(r)
            e = data.to_ids(s)
            if (s["question"], s["code"]) not in hidden and len(e[0]) <= context:
                pool.append(e)
        batches = groups(pool, budget)
        r.shuffle(batches)
        yield from batches


@torch.no_grad()
def score(model, samples, device="cpu", budget=12000):
    """Note par sorte d'exemple : part des réponses exactes au jeton près, et part des jetons justes.

    Une réponse est « exacte » si chaque jeton attendu est celui que le modèle juge le plus probable :
    c'est alors exactement ce qu'il écrit quand on le laisse faire tout seul.
    """
    model.eval()
    out = {}
    todo = [(data.to_ids(s), s["kind"]) for s in samples]
    todo = [(e, k) for e, k in todo if len(e[0]) <= model.config["context"]]
    order = sorted(range(len(todo)), key=lambda i: len(todo[i][0][0]))
    for batch in groups([(*todo[i][0], todo[i][1]) for i in order], budget):
        x, y = collate([(ids, start) for ids, start, _ in batch], device)
        good = (model(x)[0].argmax(-1) == y) | (y < 0)
        for (ids, start, kind), g, t in zip(batch, good, y):
            o = out.setdefault(kind, [0, 0, 0, 0])
            o[0] += 1
            o[1] += bool(g.all())
            o[2] += int((g & (t >= 0)).sum())
            o[3] += int((t >= 0).sum())
    model.train()
    return {k: dict(exemples=n, exact=round(e / n, 4), jetons=round(a / b, 4)) for k, (n, e, a, b) in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taille", choices=SIZES, default="mini")
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--lot", type=int, default=5000, help="jetons par étape")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="fichier du modèle (par défaut : la version suivante, models/v2.pt par exemple)")
    ap.add_argument("--reprendre", help="continuer l'entraînement d'un modèle déjà sauvegardé")
    a = ap.parse_args()
    a.out = a.out or str(following())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    if a.reprendre:
        model, ck = load(a.reprendre, device)
        model.train()
        before = ck["exemples"], ck["minutes"]
    else:
        dim, layers, heads, context = SIZES[a.taille]
        model, before = Jaris(tok.VOCAB, dim, layers, heads, context).to(device), (0, 0)
    context = model.config["context"]
    print(f"{sum(p.numel() for p in model.parameters()):,} paramètres, sur {device}, vers {a.out}", flush=True)

    test = data.held_out()
    hidden = {(s["question"], s["code"]) for s in test}
    batches = stream(random.Random(a.seed), a.lot, context, hidden)
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=.05),
                             dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0)],
                            lr=a.lr, betas=(.9, .95))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    start = last = time.time()
    step = seen = 0
    log = []

    def save(note):
        torch.save(dict(model=model.state_dict(), config=model.config, note=note, exemples=before[0] + seen,
                        minutes=round(before[1] + (time.time() - start) / 60, 1)), a.out)

    while (done := (time.time() - start) / 60 / a.minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1, (step + 1) / 150) * (.03 + .97 * .5 * (1 + math.cos(math.pi * done)))
        batch = next(batches)
        x, y = collate(batch, device)
        loss = F.cross_entropy(model(x)[0].flatten(0, 1), y.flatten(), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        step, seen = step + 1, seen + len(batch)
        log.append((loss.item(), x.numel()))
        if step % 100 == 0:
            now = time.time()
            print(f"{(now - start) / 60:5.1f} min  étape {step:5d}  perte {sum(l for l, _ in log) / len(log):.3f}  "
                  f"{sum(n for _, n in log) / (now - last):.0f} jetons/s", flush=True)
            log, last = [], now
        if step % 500 == 0:
            note = score(model, test, device)
            print("      note :", "  ".join(f"{k} {v['exact']:.0%}" for k, v in note.items()), flush=True)
            save(note)
    note = score(model, test, device)
    save(note)
    print("fini :", step, "étapes,", seen, "exemples")
    print("note finale :", note, flush=True)


if __name__ == "__main__":
    main()
