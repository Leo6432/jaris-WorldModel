"""Mesure, sur ta carte graphique, le plus gros Jaris qu'elle peut entraîner.

    python -m jaris.mesure

Il essaie des modèles de plus en plus gros pendant quelques étapes, avec trois façons d'entraîner,
et note la mémoire utilisée et la vitesse. C'est seulement un test de 2 à 5 minutes : rien n'est
gardé, et il ne touche ni au corpus ni aux versions déjà entraînées.
"""
import contextlib
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import Jaris

SHAPES = [(768, 12, 12), (896, 14, 14), (1024, 16, 16), (1152, 18, 18), (1280, 20, 20), (1408, 22, 22),
          (1536, 24, 24), (1664, 28, 26)]                    # largeur, couches, têtes : de 110 millions à 1 milliard
METHODS = {
    "classique": "comme la version 2",
    "econome": "refait les calculs intermédiaires au lieu de les garder en mémoire",
    "leger": "économe, avec en plus un optimiseur qui prend moins de place (Adafactor)",
}
VOCAB, CONTEXT, SEQS, LENGTH = 32768, 1024, 4, 512


def attempt(dim, layers, heads, method, device, seqs=SEQS, length=LENGTH, steps=4, vocab=VOCAB):
    """Quelques étapes d'entraînement d'un modèle de cette taille. Dit si ça tient, la mémoire prise et la vitesse."""
    fast = device == "cuda"
    try:
        model = Jaris(vocab, dim, layers, heads, CONTEXT, horizon=8).to(device)
        model.thrifty = method != "classique"
        params = sum(p.numel() for p in model.parameters())
        if method == "leger":
            opt = torch.optim.Adafactor(model.parameters(), lr=1e-2, foreach=False)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .95), fused=fast)
        half = torch.bfloat16 if fast and torch.cuda.is_bf16_supported() else torch.float16
        cast = (lambda: torch.autocast("cuda", dtype=half)) if fast else contextlib.nullcontext
        scaler = torch.amp.GradScaler(enabled=fast and half == torch.float16)
        if fast:
            torch.cuda.reset_peak_memory_stats()
        for i in range(steps):
            if i == 1:                                       # la première étape sert d'échauffement
                if fast:
                    torch.cuda.synchronize()
                start = time.time()
            x = torch.randint(8, vocab, (seqs, length + 1), device=device)
            with cast():
                scores, _, state = model(x[:, :-1], state=True)
                loss = F.cross_entropy(scores.flatten(0, 1).float(), x[:, 1:].flatten()) + .2 * model.foresight(state)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
        if fast:
            torch.cuda.synchronize()
        return dict(tient=True, parametres=params, vitesse=round((steps - 1) * seqs * length / max(1e-6, time.time() - start)),
                    memoire=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if fast else 0)
    except torch.cuda.OutOfMemoryError:
        return dict(tient=False, pourquoi="mémoire de la carte pleine")
    except Exception as e:                                   # tout autre souci : on le note et on continue
        return dict(tient=False, pourquoi=f"{type(e).__name__} : {str(e)[:300]}")


def count(dim, layers, vocab=VOCAB):
    return 12 * dim * dim * layers + vocab * dim + 2 * dim * dim


def tidy():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure(device, shapes=SHAPES, say=print, **how):
    """Pour chaque façon d'entraîner : essaie les tailles l'une après l'autre et s'arrête à la première qui ne tient pas."""
    found = {}
    for method, what in METHODS.items():
        say(f"\n{method} ({what})")
        found[method] = []
        for dim, layers, heads in shapes:
            r = attempt(dim, layers, heads, method, device, **how)
            tidy()
            r.update(largeur=dim, couches=layers, millions=round(count(dim, layers, how.get("vocab", VOCAB)) / 1e6))
            found[method].append(r)
            say(f"   {r['millions']:5d} millions : " + (f"oui    {r['memoire']:4.1f} Go   {r['vitesse']:7,d} jetons par seconde".replace(",", " ")
                                                       if r["tient"] else f"non    ({r['pourquoi']})"))
            if not r["tient"]:
                break
    return found


def best(found):
    """Le plus gros modèle qui tient, pour chaque façon d'entraîner (0 si aucun)."""
    return {m: max([r["millions"] for r in rs if r["tient"]], default=0) for m, rs in found.items()}


def main():
    if "--essai" in sys.argv:                                # vérifie le test lui-même, sans carte graphique
        found = measure("cpu", [(32, 2, 2), (48, 2, 2)], seqs=2, length=16, vocab=64)
        print(best(found))
        return
    if not torch.cuda.is_available():
        print("Pas de carte graphique utilisable par PyTorch : ce test ne peut pas tourner ici.\nLance d'abord : python -m jaris.pc")
        return
    free, total = torch.cuda.mem_get_info()
    # On s'interdit de dépasser la mémoire libre : sinon Windows déborde sur la mémoire du PC et tout devient très lent.
    torch.cuda.set_per_process_memory_fraction(max(.1, min(.98, (free - 300 * 2 ** 20) / total)))
    card = torch.cuda.get_device_name(0)
    print(f"Carte graphique : {card}, {total / 2 ** 30:.1f} Go dont {free / 2 ** 30:.1f} Go libres")
    print(f"Chaque essai : {SEQS} séquences de {LENGTH} jetons par étape. Ferme les jeux et les autres IA pendant le test.")
    found = measure("cuda")
    top = best(found)
    print("\nRésultat : le plus gros modèle que ta carte peut entraîner")
    for method, millions in top.items():
        print(f"   {method:10s} : {millions} millions de paramètres" if millions else f"   {method:10s} : aucun")
    out = Path("models/mesure.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(carte=card, total=round(total / 2 ** 30, 2), libre=round(free / 2 ** 30, 2), pytorch=torch.__version__,
                                   sequences=SEQS, longueur=LENGTH, essais=found, maximum=top), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nC'est aussi écrit dans {out}. Envoie une capture de ce résultat.")


if __name__ == "__main__":
    main()
