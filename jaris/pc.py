"""Regarde ce que ton ordinateur peut entraîner.

    python -m jaris.pc
"""
import platform
import shutil
import sys

import torch

from .model import SIZES

PLAN = [(5, "petit", 24), (9, "moyen", 24), (14, "grand", 16), (1e9, "tres_grand", 16)]     # Go de carte graphique -> taille, séquences


def memory():
    """Mémoire de la carte graphique, en Go (0 s'il n'y en a pas d'utilisable)."""
    return torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if torch.cuda.is_available() else 0


def advise(size=None):
    """La taille de modèle conseillée et le nombre de séquences par étape, d'après la carte graphique."""
    gb = memory()
    if not gb:
        return size or "mini", 8
    best, seqs = next((s, n) for limit, s, n in PLAN if gb < limit)
    if size and size != best:                       # taille imposée : plus elle est grosse, moins de séquences à la fois
        order = list(SIZES)
        seqs = max(2, int(seqs * 2. ** (order.index(best) - order.index(size))))
    return size or best, seqs


def main():
    print(f"Python {sys.version.split()[0]} sur {platform.system()} {platform.release()}, PyTorch {torch.__version__}")
    print(f"Place libre sur le disque : {shutil.disk_usage('.').free / 2 ** 30:.0f} Go")
    if torch.cuda.is_available():
        size, seqs = advise()
        dim, layers, heads, context = SIZES[size]
        print(f"Carte graphique : {torch.cuda.get_device_name(0)}, {memory():.0f} Go")
        print(f"Taille conseillée : « {size} » ({dim} de large, {layers} couches), {seqs} séquences par étape")
    elif shutil.which("nvidia-smi"):
        print("Tu as une carte graphique NVIDIA, mais ce PyTorch ne sait pas s'en servir.")
        print("Installe la version pour carte graphique : https://pytorch.org/get-started/locally/")
    else:
        print("Pas de carte graphique utilisable : l'entraînement se fera sur le processeur, très lentement.")
        print("Seule la taille « mini » est raisonnable.")


if __name__ == "__main__":
    main()
