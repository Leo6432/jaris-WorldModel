"""Un essai, à part du grand modèle : un Jaris « en boucle » vaut-il mieux qu'un Jaris ordinaire, à calcul égal ?

    python -m jaris.boucle                  l'essai complet, sur la carte graphique du PC
    python -m jaris.boucle --jetons 3e6     un essai éclair, pour voir que tout marche

L'idée vient de Dory 2.0 (NVIDIA, décembre 2026) : les couches du milieu repassent plusieurs fois sur chaque jeton, avec les
mêmes poids. Le modèle réfléchit plus longtemps sans avoir plus de paramètres ; mais chaque tour coûte du calcul. Or ce qui
limite l'entraînement de Jaris, c'est le calcul. La question est donc : à calcul égal, qui apprend le mieux ?

Quatre petits modèles de même largeur lisent les mêmes textes, dans le même ordre :
  normal           toutes ses couches, une fois chacune
  normal, témoin   le même, parti d'autres poids tirés au hasard : l'écart entre les deux dit ce qui n'est que du hasard
  boucle           un quart des couches, puis la moitié lue 2 fois, puis un quart : autant de paramètres, moitié plus de passages
  boucle légère    moins de couches, dont un bloc lu 2 fois : autant de passages que le modèle normal, un quart de couches en moins

Celui qui calcule plus par jeton lit moins de jetons : chacun reçoit le même calcul (voir cost). On compare ensuite leur erreur
sur des textes jamais lus, et leur note à l'examen du jour (jaris/examen.py).

La boucle est une version simple de celle de Dory 2.0, d'après ce qu'en dit sa page : à chaque tour, le bloc reçoit un signal
qui dit quel tour c'est, l'état sorti des premières couches lui est redonné, et l'état avance vers ce que le tour propose d'un
pas qui s'apprend. Leur conditionnement fin et l'auto-distillation entre nombres de tours n'y sont pas. Un petit modèle ne dit
pas tout d'un modèle d'un milliard de paramètres : c'est un premier tri, pas une preuve.
Jaris ne dépend pas de ce fichier pour tourner.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import flux, tokenizer as tok
from .grand import WORDS, rate, top_rate
from .model import SIZES, Jaris
from .versions import GRAND

HOME = GRAND / "essai_boucle"                      # hors du dossier du programme, comme le grand modèle
CHECK = 300                                        # textes jamais lus sur lesquels on mesure l'erreur
NOISE = "en dessous de l'écart entre les deux modèles normaux, une différence ne veut rien dire"


class Looped(Jaris):
    """Un Jaris dont les couches du milieu sont lues plusieurs fois : `first` couches, puis `shared` couches lues `loops` fois, puis le reste."""

    def __init__(self, vocab, dim, layers, heads, context, horizon=0, first=0, shared=0, loops=1):
        super().__init__(vocab, dim, layers, heads, context, horizon)
        if not (0 <= first and 0 < shared and first + shared <= layers and loops >= 1):
            raise ValueError("un modèle en boucle a des couches d'entrée, des couches lues plusieurs fois, et des couches de sortie")
        self.config.update(first=first, shared=shared, loops=loops)
        self.first, self.shared, self.loops = first, shared, loops
        # Tout part de « rien ne change » : au premier calcul, le modèle est exactement des couches lues plusieurs fois.
        self.entry = nn.Parameter(torch.zeros(loops, dim))        # le signal du tour : ajouté à l'entrée du bloc
        self.back = nn.Parameter(torch.zeros(loops))              # dès le deuxième tour : la part de l'état des premières couches qu'on lui redonne
        self.step = nn.Parameter(torch.ones(loops))               # de combien l'état avance vers ce que le tour propose (1 : il le prend tel quel)

    @property
    def passes(self):
        return self.config["layers"] + self.shared * (self.loops - 1)

    def read(self, ids):
        turn = self.turn[:, :ids.shape[1]]
        x = self.embed(ids)
        for block in self.blocks[:self.first]:
            x = block(x, turn)[0]
        start = x
        for i in range(self.loops):
            proposal = x + self.entry[i].to(x.dtype) + (self.back[i].to(x.dtype) * start if i else 0)
            for block in self.blocks[self.first:self.first + self.shared]:
                proposal = block(proposal, turn)[0]
            x = x + self.step[i].to(x.dtype) * (proposal - x)
        for block in self.blocks[self.first + self.shared:]:
            x = block(x, turn)[0]
        return self.norm(x)

    def forward(self, ids, past=None, state=False):
        if past is not None:
            raise NotImplementedError("l'essai ne garde pas de mémoire d'écriture : il mesure, il n'écrit pas")
        x = self.read(ids)
        scores = x @ self.embed.weight.T
        return (scores, [], x) if state else (scores, [])


def cost(dim, vocab, passes):
    """Le calcul par jeton, à peu près : chaque passage dans une couche (12 × largeur²), plus le choix du mot parmi tout le vocabulaire."""
    return passes * 12 * dim * dim + dim * vocab


def plans(layers):
    """Les quatre modèles de l'essai pour un Jaris de `layers` couches : nom -> (couches, premières, lues en boucle, tours, graine)."""
    quarter = max(1, layers // 4)
    return {"normal": (layers, 0, 0, 1, 1), "normal, témoin": (layers, 0, 0, 1, 2),
            "boucle": (layers, quarter, layers - 2 * quarter, 2, 1),                       # les mêmes couches, celles du milieu lues deux fois
            "boucle légère": (layers - quarter, (layers - 2 * quarter) // 2, quarter, 2, 1)}    # un bloc en moins, un autre lu deux fois : autant de passages


def build(vocab, dim, heads, context, plan):
    layers, first, shared, loops, seed = plan
    torch.manual_seed(seed)
    return Looped(vocab, dim, layers, heads, context, first=first, shared=shared, loops=loops) if loops > 1 else Jaris(vocab, dim, layers, heads, context)


def windows(ids, context):
    """Un long tableau de jetons -> des textes de `context` + 1 jetons, sans qu'un jeton serve deux fois."""
    n = len(ids) // (context + 1)
    return ids[:n * (context + 1)].reshape(n, context + 1)


def corpus(folder, tokens, context, net=None, say=print):
    """Les textes de l'essai, les mêmes pour tous les modèles : `tokens` jetons dans les proportions du grand modèle, et des textes jamais lus.

    Renvoie (textes à lire, textes du contrôle), découpés en morceaux de `context` + 1 jetons et mêlés une fois pour toutes. Gardés sur le disque.
    """
    folder, net = Path(folder), net or flux.Net()
    folder.mkdir(parents=True, exist_ok=True)
    kept, held = folder / f"textes.{context}.npy", folder / f"controle.{context}.npy"
    if kept.exists() and held.exists() and np.load(kept, mmap_mode="r").size >= .97 * tokens:
        return np.load(kept), np.load(held)
    parts, unseen = [], []
    for source, share in flux.PARTS.items():
        want, got, k, empty = int(1.03 * tokens * share) + 2 * (context + 1), [], 0, 0      # un peu plus qu'il n'en faut : le découpage en perd
        while sum(map(len, got)) < want and empty < 20:
            ids = flux.tokens(flux.piece(source, k, net))
            got.append(ids)
            k, empty = k + 1, 0 if len(ids) else empty + 1
            say(f"   textes : {source}, {sum(map(len, got)) / 1e6:.1f} M de jetons sur {want / 1e6:.1f}")
        parts.append(windows(np.concatenate(got)[:want], context))
        unseen.append(windows(flux.tokens(flux.piece(source, -1, net)), context)[:max(1, round(CHECK * share))])
    read = np.concatenate(parts)
    read = read[np.random.default_rng(2026).permutation(len(read))]
    np.save(kept, read)
    np.save(held, np.concatenate(unseen))
    return read, np.concatenate(unseen)


@torch.no_grad()
def error(model, held, device, cast, seqs):
    """L'erreur du modèle sur les textes jamais lus."""
    model.eval()
    total = 0.
    for i in range(0, len(held), seqs):
        x = torch.from_numpy(held[i:i + seqs].astype(np.int64)).to(device)
        with cast():
            total += float(model.words(model.read(x[:, :-1]), x[:, 1:])) * len(x)
    model.train()
    return total / len(held)


def learn(model, read, held, budget, device, seqs=32, say=print, name="", clock=time.time):
    """Entraîne un modèle sur les `budget` premiers jetons des textes. Renvoie son erreur sur les textes jamais lus, sa courbe et son temps."""
    context = read.shape[1] - 1
    params = sum(p.numel() for p in model.parameters())
    top, fast = top_rate(params), device == "cuda"
    opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=.1),
                             dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0)], lr=top, betas=(.9, .95))
    cast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if fast else (lambda: torch.autocast("cpu", enabled=False))
    steps = min(len(read) // seqs, max(1, int(budget) // (seqs * context)))
    began, told, curve = clock(), clock(), []
    model.to(device).train()
    for step in range(steps):
        x = torch.from_numpy(read[step * seqs:(step + 1) * seqs].astype(np.int64)).to(device)
        for group in opt.param_groups:
            group["lr"] = rate(top, step * seqs * context, steps * seqs * context)
        with cast():
            loss = model.words(model.read(x[:, :-1]), x[:, 1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if (step + 1) % max(1, steps // 8) == 0 or step + 1 == steps:
            curve.append([(step + 1) * seqs * context, round(error(model, held, device, cast, seqs), 4)])
        if clock() - told >= 30:
            told = clock()
            left = (clock() - began) / (step + 1) * (steps - step - 1)
            say(f"   {name} : {100 * (step + 1) / steps:.0f} %, erreur {float(loss):.3f}, reste environ {left / 60:.0f} min")
    return dict(erreur=curve[-1][1], courbe=curve, jetons=steps * seqs * context, secondes=round(clock() - began, 1), parametres=params)


def verdict(found):
    """Ce que disent les résultats, en une phrase : la boucle fait-elle mieux que le hasard qui sépare deux modèles normaux ?"""
    if not all(name in found for name in ("normal", "normal, témoin", "boucle")):
        return "L'essai n'est pas fini."
    a, b, loop = found["normal"]["erreur"], found["normal, témoin"]["erreur"], found["boucle"]["erreur"]
    noise, best = abs(a - b), min(a, b)
    if loop < best - noise:
        return f"La boucle fait mieux : erreur {loop:.3f} contre {best:.3f} pour le meilleur modèle normal, plus que l'écart entre les deux normaux ({noise:.3f})."
    if loop > max(a, b) + noise:
        return f"La boucle fait moins bien : erreur {loop:.3f} contre {max(a, b):.3f} pour le moins bon modèle normal, plus que l'écart entre les deux normaux ({noise:.3f})."
    return f"Pas de différence nette : erreur {loop:.3f} pour la boucle, {a:.3f} et {b:.3f} pour les deux modèles normaux ; {NOISE}."


def main(argv=None, net=None, say=print):
    ap = argparse.ArgumentParser(description="Essai : un Jaris en boucle contre un Jaris ordinaire, à calcul égal")
    ap.add_argument("--taille", choices=[s for s in SIZES if s != "milliard"], default="grand", help="la largeur et le nombre de couches des modèles de l'essai")
    ap.add_argument("--jetons", type=float, default=60e6, help="jetons lus par le modèle normal ; les autres en lisent ce que permet le même calcul")
    ap.add_argument("--contexte", type=int, default=512, help="longueur des textes lus")
    ap.add_argument("--sequences", type=int, default=32, help="textes lus à chaque calcul ; à baisser si la carte manque de mémoire")
    ap.add_argument("--dossier", default=str(HOME), help="où garder les textes et les résultats de l'essai")
    ap.add_argument("--sans-examen", action="store_true", help="ne pas faire passer l'examen du jour aux modèles")
    a = ap.parse_args(argv)
    home, device = Path(a.dossier), "cuda" if torch.cuda.is_available() else "cpu"
    dim, layers, heads, _ = SIZES[a.taille]
    before = tok.NOW.spec
    tok.use(Path(WORDS).read_text(encoding="utf-8"))
    try:
        models = plans(layers)
        price = {name: cost(dim, tok.VOCAB, plan[0] + plan[2] * (plan[3] - 1)) for name, plan in models.items()}
        budget = {name: int(a.jetons * price["normal"] / price[name]) for name in models}
        say(f"Essai « boucle » sur {'la carte graphique' if device == 'cuda' else 'le processeur (très lent : un essai éclair seulement)'} : "
            f"modèles de taille « {a.taille} », {a.jetons / 1e6:.0f} millions de jetons pour le modèle normal.")
        say("Je vais chercher les textes de l'essai…")
        read, held = corpus(home, int(a.jetons), a.contexte, net, say)
        out = home / f"resultat.{a.taille}.{a.contexte}.{int(a.jetons)}.json"
        try:
            found = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            found = {}
        for name, plan in models.items():
            if name in found:
                continue                                    # déjà fait lors d'un lancement précédent
            model = build(tok.VOCAB, dim, heads, a.contexte, plan)
            passes = plan[0] + plan[2] * (plan[3] - 1)
            say(f"\n— {name} : {plan[0]} couches, {passes} passages par jeton, {budget[name] / 1e6:.1f} millions de jetons à lire —")
            result = dict(learn(model, read, held, budget[name], device, a.sequences, say, name), couches=plan[0], passages=passes)
            if not a.sans_examen:
                try:
                    from . import examen
                    result["note"] = examen.take(model, device)["note"]
                except Exception as e:                      # sans Internet pour les questions : l'erreur sur les textes jamais lus suffit à comparer
                    say(f"   examen du jour impossible ({type(e).__name__}) : je compare sur l'erreur seulement")
            found[name] = result
            out.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
        say("\nModèle             paramètres  passages  jetons lus   temps    erreur (textes jamais lus)  note à l'examen")
        for name, r in found.items():
            say(f"{name:18s} {r['parametres'] / 1e6:7.0f} M  {r['passages']:8d}  {r['jetons'] / 1e6:7.1f} M  {r['secondes'] / 60:5.1f} min  {r['erreur']:26.3f}  "
                + (f"{r['note']:.1f}" if "note" in r else "—"))
        say("\n" + verdict(found))
        say(f"Résultats gardés dans {out}. Un petit modèle ne dit pas tout d'un modèle d'un milliard de paramètres : c'est un premier tri.")
        return 0
    finally:
        tok.use(before)


if __name__ == "__main__":
    sys.exit(main())
