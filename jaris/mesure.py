"""Mesure, sur ta carte graphique, le plus gros Jaris qu'elle peut entraîner.

    python -m jaris.mesure

Il essaie des modèles de plus en plus gros pendant quelques étapes, avec quatre façons d'entraîner,
et note la mémoire utilisée et la vitesse. C'est seulement un test de quelques minutes : rien n'est
gardé, et il ne touche ni au corpus ni aux versions déjà entraînées.
"""
import contextlib
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .deporte import RAM_PER_PARAMETER, Deported, half
from .model import Jaris

SHAPES = [(768, 12, 12), (896, 14, 14), (1024, 16, 16), (1152, 18, 18), (1280, 20, 20), (1408, 22, 22),
          (1536, 24, 24), (1664, 28, 26)]                    # largeur, couches, têtes : de 110 millions à 1 milliard
METHODS = {
    "classique": "comme la version 2",
    "econome": "refait les calculs intermédiaires au lieu de les garder en mémoire",
    "leger": "économe, avec en plus un optimiseur qui prend moins de place (Adafactor)",
    "deporte": "économe, avec l'optimiseur dans la mémoire du PC (RAM) et le modèle en demi-précision sur la carte",
}
VOCAB, CONTEXT, SEQS, LENGTH = 32768, 1024, 4, 512
GROUP = 4                       # méthode déportée : nombre d'étapes de calcul avant chaque mise à jour des poids
GB = 2 ** 30


def ram():
    """La mémoire du PC (RAM) : totale et encore libre, en octets. None si on ne sait pas la lire."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in ("total", "free", "page", "free_page", "virtual", "free_virtual", "extended")]

            status = Status()
            status.length = ctypes.sizeof(Status)
            ask = ctypes.windll.kernel32.GlobalMemoryStatusEx
            ask.argtypes, ask.restype = [ctypes.POINTER(Status)], ctypes.c_int
            return (status.total, status.free) if ask(ctypes.byref(status)) else None
        page = os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_PHYS_PAGES") * page, os.sysconf("SC_AVPHYS_PAGES") * page
    except Exception:
        return None


def count(dim, layers, vocab=VOCAB):
    return 12 * dim * dim * layers + vocab * dim + 2 * dim * dim


def attempt(dim, layers, heads, method, device, seqs=SEQS, length=LENGTH, steps=4, vocab=VOCAB, room=None):
    """Quelques étapes d'entraînement d'un modèle de cette taille. Dit si ça tient, la mémoire prise et la vitesse.

    `room` : la RAM libre du PC, en octets (seulement pour la méthode déportée, qui en a besoin).
    """
    fast = device == "cuda"
    try:
        deported = method == "deporte"
        if deported:
            if fast and not torch.cuda.is_bf16_supported():
                return dict(tient=False, pourquoi="cette carte ne sait pas calculer en demi-précision bfloat16")
            need = count(dim, layers, vocab) * RAM_PER_PARAMETER + 2 * GB
            if room is not None and need > room:
                return dict(tient=False, pourquoi=f"il faudrait {need / GB:.0f} Go de RAM libre, il y en a {room / GB:.0f}")
        model = Jaris(vocab, dim, layers, heads, CONTEXT, horizon=8)
        model = half(model, device) if deported and fast else model.to(device)
        model.thrifty = method != "classique"
        params = sum(p.numel() for p in model.parameters())
        if deported:
            opt = Deported(model, 1e-4)
        elif method == "leger":
            opt = torch.optim.Adafactor(model.parameters(), lr=1e-2, foreach=False)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .95), fused=fast)
        kind = torch.bfloat16 if fast and torch.cuda.is_bf16_supported() else torch.float16
        cast = (lambda: torch.autocast("cuda", dtype=kind)) if fast and not deported else contextlib.nullcontext
        scaler = torch.amp.GradScaler(enabled=fast and not deported and kind == torch.float16)
        group = GROUP if deported else 1
        if fast:
            torch.cuda.reset_peak_memory_stats()
        for i in range(steps):
            if i == 1:                                       # la première étape sert d'échauffement
                if fast:
                    torch.cuda.synchronize()
                start = time.time()
            for _ in range(group):
                x = torch.randint(8, vocab, (seqs, length + 1), device=device)
                with cast():
                    if model.thrifty:
                        state = model.read(x[:, :-1])
                        words = model.words(state, x[:, 1:])
                    else:
                        scores, _, state = model(x[:, :-1], state=True)
                        words = F.cross_entropy(scores.flatten(0, 1).float(), x[:, 1:].flatten())
                    loss = (words + .2 * model.foresight(state)) / group
                if deported:
                    loss.backward()                          # les corrections s'additionnent jusqu'à la mise à jour
                else:
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
            if deported:
                opt.step()
            else:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scaler.step(opt)
                scaler.update()
        if fast:
            torch.cuda.synchronize()
        speed = (steps - 1) * group * seqs * length / max(1e-6, time.time() - start)
        if not math_ok(loss):
            return dict(tient=False, pourquoi="le calcul a donné des nombres invalides")
        return dict(tient=True, parametres=params, vitesse=round(speed),
                    memoire=round(torch.cuda.max_memory_allocated() / GB, 2) if fast else 0)
    except torch.cuda.OutOfMemoryError:
        return dict(tient=False, pourquoi="mémoire de la carte pleine")
    except MemoryError:
        return dict(tient=False, pourquoi="mémoire du PC (RAM) pleine")
    except Exception as e:                                   # tout autre souci : on le note et on continue
        return dict(tient=False, pourquoi=f"{type(e).__name__} : {str(e)[:300]}")


def math_ok(loss):
    return bool(torch.isfinite(loss.detach().float()).all())


def tidy():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def measure(device, shapes=SHAPES, say=print, methods=METHODS, **how):
    """Pour chaque façon d'entraîner : essaie les tailles l'une après l'autre et s'arrête à la première qui ne tient pas."""
    found = {}
    for method in methods:
        say(f"\n{method} ({METHODS[method]})")
        found[method] = []
        for dim, layers, heads in shapes:
            tidy()
            memory = ram()
            r = attempt(dim, layers, heads, method, device, room=memory[1] if memory else 8 * GB, **how)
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
        print(best(found), ram())
        return
    if not torch.cuda.is_available():
        print("Pas de carte graphique utilisable par PyTorch : ce test ne peut pas tourner ici.\nLance d'abord : python -m jaris.pc")
        return
    free, total = torch.cuda.mem_get_info()
    # On s'interdit de dépasser la mémoire libre : sinon Windows déborde sur la mémoire du PC et tout devient très lent.
    torch.cuda.set_per_process_memory_fraction(max(.1, min(.98, (free - 300 * 2 ** 20) / total)))
    card, memory = torch.cuda.get_device_name(0), ram()
    print(f"Carte graphique : {card}, {total / GB:.1f} Go dont {free / GB:.1f} Go libres")
    print(f"Mémoire du PC (RAM) : {memory[0] / GB:.0f} Go dont {memory[1] / GB:.0f} Go libres" if memory else "Mémoire du PC (RAM) : inconnue")
    print(f"Chaque essai : {SEQS} séquences de {LENGTH} jetons par étape. Ferme les jeux et les autres IA pendant le test.")
    found = measure("cuda")
    top = best(found)
    print("\nRésultat : le plus gros modèle que ta carte peut entraîner")
    for method, millions in top.items():
        print(f"   {method:10s} : {millions} millions de paramètres" if millions else f"   {method:10s} : aucun")
    out = Path("models/mesure.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(carte=card, total=round(total / GB, 2), libre=round(free / GB, 2), pytorch=torch.__version__,
                                   ram=[round(m / GB, 1) for m in memory] if memory else None,
                                   sequences=SEQS, longueur=LENGTH, essais=found, maximum=top), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nC'est aussi écrit dans {out}. Envoie une capture de ce résultat.")


if __name__ == "__main__":
    main()
