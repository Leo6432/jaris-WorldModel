"""Entraîne Jaris à partir de zéro : ses poids sont tirés au hasard au départ.

Depuis la version 2 : sur un vrai corpus (conversations, textes, mini-Python), de préférence avec une carte graphique.

    python -m jaris.corpus --taille moyen
    python -m jaris.train --donnees data/corpus --heures 12
    python -m jaris.train --reprendre models/v2.pt            continuer après une coupure

Version 1 : sur le mini-Python seul, sur un processeur.

    python -m jaris.train --minutes 50

Chaque entraînement crée une nouvelle version : models/v1.pt, puis v2.pt, …
"""
import argparse
import contextlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, tokenizer as tok
from .model import SIZES, Jaris, load
from .pc import advise
from .versions import following

RATES = {"mini": 2e-3, "petit": 1e-3, "moyen": 8e-4, "grand": 6e-4, "tres_grand": 4e-4}      # vitesse d'apprentissage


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


MIX = {"conversations": .35, "textes": .55, "monde": .10}       # part de chaque source dans ce que le modèle lit


class Corpus:
    """Le corpus en jetons, lu directement sur le disque (il n'a pas besoin de tenir en mémoire)."""

    def __init__(self, folder, context, device, info=None):
        self.parts = {k: np.memmap(Path(folder) / f"{k}.bin", np.uint16, "r") for k in ("train", "val")}
        self.context, self.device, self.zones = context, device, None
        sizes = [(name, s.get("entrainement")) for name, s in (info or {}).get("sources", {}).items()]
        if sizes and all(n and n > context + 1 for _, n in sizes) and sum(n for _, n in sizes) == len(self.parts["train"]):
            ends = np.cumsum([n for _, n in sizes])                 # train.bin = une source après l'autre
            weights = np.array([MIX.get(name, .1) for name, _ in sizes])
            self.zones = ends - [n for _, n in sizes], ends, weights / weights.sum()

    def batch(self, n, rng, part="train"):
        d = self.parts[part]
        if part == "train" and self.zones:                          # les conversations sont lues plus souvent que leur poids
            first, last, weights = self.zones
            z = rng.choice(len(weights), n, p=weights)
            starts = rng.integers(first[z], last[z] - self.context - 1)
        else:
            starts = rng.integers(0, len(d) - self.context - 1, n)
        x = torch.from_numpy(np.stack([d[i:i + self.context + 1] for i in starts]).astype(np.int64))
        return x[:, :-1].to(self.device, non_blocking=True), x[:, 1:].to(self.device, non_blocking=True)


def duration(minutes):
    return f"{minutes / 60:.1f} h" if minutes > 90 else f"{minutes:.0f} min"


def speak(model, text, limit=60):
    """Un petit essai de conversation, pour voir où en est le modèle."""
    ids = model.write(tok.dialog(text), stop=tok.END, temperature=.7)
    return tok.decode([i for _, i in zip(range(limit), ids)]).replace("\n", " ")


def train_corpus(a):
    """Depuis la version 2 : apprendre à deviner la suite d'un vrai corpus, plus l'état futur (world model)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.reprendre:
        model, ck = load(a.reprendre, device)
        rest = torch.load(Path(a.reprendre).with_suffix(".suite.pt"), map_location=device, weights_only=True)
        a.out, a.donnees, size, done0 = a.reprendre, a.donnees or rest["donnees"], ck["taille"], rest
        total = (a.heures * 60 if a.heures else a.minutes) or rest["prevu"]
    else:
        tok.use((Path(a.donnees) / "tokenizer.json").read_text(encoding="utf-8"))
        size = a.taille or advise()[0]
        dim, layers, heads, context = SIZES[size]
        model, done0 = Jaris(tok.VOCAB, dim, layers, heads, context, horizon=a.horizon).to(device), None
        total = a.heures * 60 if a.heures else a.minutes or 45
    model.train()
    context = model.config["context"]
    info = json.loads((Path(a.donnees) / "info.json").read_text(encoding="utf-8"))
    corpus = Corpus(a.donnees, context, device, info)
    seqs = a.sequences or (done0 or {}).get("sequences") or advise(size)[1]
    params = sum(p.numel() for p in model.parameters())
    print(f"Jaris « {size} » : {params / 1e6:.1f} millions de paramètres, sur {device}. Corpus : {info['jetons'] / 1e6:.0f} "
          f"millions de jetons. Durée prévue : {duration(total)}. Fichier : {a.out}", flush=True)

    fast = device == "cuda"
    half = torch.bfloat16 if fast and torch.cuda.is_bf16_supported() else torch.float16
    cast = (lambda: torch.autocast("cuda", dtype=half)) if fast else contextlib.nullcontext
    scaler = torch.amp.GradScaler(enabled=fast and half == torch.float16)
    if fast:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=.1),
                             dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0)],
                            lr=RATES[size], betas=(.9, .95), fused=fast)
    before = dict(minutes=0, jetons=0, etapes=0)
    if done0:
        opt.load_state_dict(done0["opt"])
        before = {k: done0[k] for k in before}
    rng, test = np.random.default_rng(a.seed + before["etapes"]), data.held_out()
    start = last = saved = time.time()
    step, seen, log = before["etapes"], before["jetons"], []
    board, stop = Path(a.out).with_suffix(".suivi.json"), Path(a.out).with_suffix(".stop")
    stop.unlink(missing_ok=True)
    old = json.loads(board.read_text(encoding="utf-8")) if done0 and board.exists() else {}
    seen_by = dict(etat="en cours", sortie=str(a.out), taille=size, parametres=params, prevu=total, sequences=seqs,
                   appareil=torch.cuda.get_device_name(0) if device == "cuda" else "processeur",
                   historique=old.get("historique", []), controles=old.get("controles", []))

    def report(etat="en cours", **more):
        """Écrit où en est l'entraînement, pour la page de pilotage (studio.py)."""
        seen_by.update(etat=etat, minutes=round(before["minutes"] + (time.time() - start) / 60, 2), etape=step, jetons=seen,
                       maj=time.time(), **more)
        board.with_suffix(".tmp").write_text(json.dumps(seen_by, ensure_ascii=False), encoding="utf-8")
        os.replace(board.with_suffix(".tmp"), board)

    report()

    @torch.no_grad()
    def check():
        """Erreur sur des textes jamais vus, contrôle maison, et un essai de conversation."""
        model.eval()
        fixed = np.random.default_rng(0)
        with cast():
            loss = sum(F.cross_entropy(model(x)[0].flatten(0, 1).float(), y.flatten()).item()
                       for x, y in (corpus.batch(min(seqs, 8), fixed, "val") for _ in range(12))) / 12
            note = score(model, test, device)
        said = speak(model, "Bonjour ! Comment vas-tu ?")
        model.train()
        return dict(erreur_textes_jamais_vus=round(loss, 4), **note), said

    def save():
        minutes = round(before["minutes"] + (time.time() - start) / 60, 1)
        note, said = check()
        print(f"      contrôle : erreur {note['erreur_textes_jamais_vus']:.3f} | " + "  ".join(
            f"{k} {v['exact']:.0%}" for k, v in note.items() if isinstance(v, dict)) + f"\n      « Bonjour ! Comment vas-tu ? » -> {said}", flush=True)
        torch.save(dict(model=model.state_dict(), config=model.config, tokenizer=tok.NOW.spec, taille=size, note=note,
                        minutes=minutes, jetons=seen, exemples=None, corpus=info), a.out)
        torch.save(dict(opt=opt.state_dict(), minutes=minutes, jetons=seen, etapes=step, sequences=seqs, prevu=total,
                        donnees=str(a.donnees)), Path(a.out).with_suffix(".suite.pt"))
        seen_by["controles"].append(dict(minutes=minutes, erreur=note["erreur_textes_jamais_vus"], essai=said,
                                         **{k: v["exact"] for k, v in note.items() if isinstance(v, dict)}))

    try:
        while (done := (before["minutes"] + (time.time() - start) / 60) / total) < 1:
            for g in opt.param_groups:
                g["lr"] = RATES[size] * min(1, (step + 1) / 400) * (.05 + .95 * .5 * (1 + math.cos(math.pi * done)))
            try:
                x, y = corpus.batch(seqs, rng)
                with cast():
                    scores, _, state = model(x, state=True)
                    words = F.cross_entropy(scores.flatten(0, 1).float(), y.flatten())
                    world = model.foresight(state) if model.config["horizon"] else words.new_zeros(())
                    loss = words + a.monde * world
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(opt)
                scaler.update()
            except torch.cuda.OutOfMemoryError:              # la carte graphique est pleine : on réduit et on continue
                if seqs == 1:
                    raise
                seqs = max(1, seqs // 2)
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print(f"      mémoire de la carte graphique pleine : je passe à {seqs} séquences par étape", flush=True)
                seen_by["sequences"] = seqs
                continue
            step, seen = step + 1, seen + x.numel()
            log.append((words.item(), world.item(), x.numel()))
            if stop.exists():                             # bouton « Arrêter » de la page de pilotage
                stop.unlink(missing_ok=True)
                raise KeyboardInterrupt
            if step % a.journal == 0:
                now = time.time()
                left = total * (1 - done)
                seen_by["historique"].append([round(before["minutes"] + (now - start) / 60, 2), round(sum(l[0] for l in log) / len(log), 4)])
                report(erreur=round(sum(l[0] for l in log) / len(log), 4), monde=round(sum(l[1] for l in log) / len(log), 4),
                       vitesse=round(sum(l[2] for l in log) / (now - last)))
                print(f"{before['minutes'] + (now - start) / 60:7.1f} min  étape {step:6d}  erreur {sum(l[0] for l in log) / len(log):.3f}  "
                      f"monde {sum(l[1] for l in log) / len(log):.3f}  {sum(l[2] for l in log) / (now - last):,.0f} jetons/s  "
                      f"reste {duration(left)}", flush=True)
                log, last = [], now
            if time.time() - saved > a.sauver * 60:
                save()
                saved = time.time()
        end = "fini"
    except KeyboardInterrupt:
        end = "arrêté"
        print("Arrêt demandé : je sauvegarde. Pour continuer plus tard : python -m jaris.train --reprendre", a.out, flush=True)
    report("sauvegarde")
    save()
    report(end)
    print(f"Sauvegardé dans {a.out} : {step} étapes, {seen / 1e6:.1f} millions de jetons lus.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--donnees", help="dossier du corpus (python -m jaris.corpus). Sans lui : version 1, mini-Python seul")
    ap.add_argument("--taille", choices=SIZES, help="par défaut : choisie d'après ta carte graphique")
    ap.add_argument("--heures", type=float)
    ap.add_argument("--minutes", type=float)
    ap.add_argument("--sequences", type=int, help="textes lus à chaque étape (par défaut : d'après ta carte graphique)")
    ap.add_argument("--horizon", type=int, default=8, help="world model : à combien de jetons d'avance il doit deviner son état")
    ap.add_argument("--monde", type=float, default=.2, help="importance de la tête world model dans l'apprentissage")
    ap.add_argument("--sauver", type=float, default=15, help="sauvegarde toutes les … minutes")
    ap.add_argument("--journal", type=int, default=50, help="une ligne de journal toutes les … étapes")
    ap.add_argument("--lot", type=int, default=5000, help="version 1 : jetons par étape")
    ap.add_argument("--lr", type=float, default=2e-3, help="version 1 : vitesse d'apprentissage")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", help="fichier du modèle (par défaut : la version suivante, models/v2.pt par exemple)")
    ap.add_argument("--reprendre", help="continuer l'entraînement d'un modèle déjà sauvegardé")
    a = ap.parse_args()
    a.out = a.out or str(following())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.donnees or (a.reprendre and Path(a.reprendre).with_suffix(".suite.pt").exists()):
        return train_corpus(a)
    a.taille, a.minutes = a.taille or "mini", a.minutes or (a.heures or .75) * 60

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
