"""Entraîner le grand modèle sur une carte prêtée (Google Colab), par tours, en gardant tout dans un dossier sûr (Google Drive).

    python -m jaris.colab

À chaque tour, l'entraînement tourne quelques heures sur le disque rapide de la machine prêtée, se sauvegarde, puis
la sauvegarde est recopiée dans le dossier sûr. Si la machine est coupée, on ne perd que le tour en cours : relancer
la même commande reprend depuis le dossier sûr.

Pour continuer ensuite sur son PC : recopier le contenu du dossier sûr dans le dossier JarisModele du PC, et relancer
l'entraînement comme d'habitude. Il reprend là où la carte prêtée s'est arrêtée, avec la façon d'entraîner du PC
(la mémoire de l'optimiseur est la même, rangée autrement : voir jaris/grand.py).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .versions import GRAND

SAVE = ("commun.pt", "commun.suite.pt")                     # les deux fichiers sans lesquels on ne peut pas reprendre
CARRIED = SAVE + ("commun.suivi.json", "vitesse.json", "flux/flux.npz", "flux/controle.npy")
# Le réglage mesuré sur la carte prêtée porte un autre nom dans le dossier sûr : recopié tel quel sur le PC, il
# n'écrase pas le réglage que le PC a mesuré pour sa propre carte.
ELSEWHERE = {"vitesse.json": "vitesse.colab.json"}
DRIVE = "/content/drive/MyDrive/JarisModele"


def carry(source, target, back=False):
    """Recopie la sauvegarde vers le dossier sûr (ou, avec `back`, du dossier sûr vers la machine), et renvoie le nombre d'octets copiés.

    Chaque fichier arrive sous un autre nom puis prend sa place d'un coup : une coupure pendant la copie ne laisse
    jamais un fichier à moitié écrit à la place du bon.
    """
    moved = 0
    for name in CARRIED:
        away = ELSEWHERE.get(name, name)
        src, dst = Path(source) / (away if back else name), Path(target) / (name if back else away)
        if not src.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".partiel")
        shutil.copyfile(src, part)
        os.replace(part, dst)
        moved += src.stat().st_size
    return moved


def saved(folder):
    return all((Path(folder) / name).is_file() for name in SAVE)


def board(folder):
    try:
        return json.loads((Path(folder) / "commun.suivi.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def card():
    """Le nom de la carte graphique de cette machine, ou None s'il n'y en a pas d'utilisable."""
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def main(argv=None, launch=subprocess.Popen, card=card, clock=time.time, say=print):
    ap = argparse.ArgumentParser(description="Entraîner Jaris sur une carte prêtée, par tours, avec la sauvegarde dans un dossier sûr")
    ap.add_argument("--drive", default=DRIVE, help="le dossier sûr où garder la sauvegarde (par défaut : JarisModele dans Google Drive)")
    ap.add_argument("--local", default=str(GRAND), help="le dossier de travail, sur le disque rapide de la machine")
    ap.add_argument("--tour", type=float, default=2, help="heures d'entraînement entre deux copies dans le dossier sûr")
    ap.add_argument("--heures", type=float, help="durée totale (sans : jusqu'à ce qu'on arrête la case, ou la fin de l'entraînement)")
    ap.add_argument("--sans-mesure", action="store_true", help="ne pas chercher le réglage le plus rapide de cette carte avant de commencer")
    ap.add_argument("--essai", action="store_true", help="vérifie l'outil lui-même sur une machine sans carte graphique")
    a, extra = ap.parse_known_args(argv)                    # le reste va tel quel à l'entraînement (jaris/grand.py)
    safe, local = Path(a.drive), Path(a.local)
    if not safe.parent.is_dir():
        say(f"Le dossier {safe.parent} n'existe pas. Dans Colab, lance d'abord, dans une case à part :\n"
            "    from google.colab import drive\n    drive.mount('/content/drive')")
        return 2
    name = card() or ("processeur" if a.essai else None)
    if not name:
        say("Pas de carte graphique sur cette machine : dans Colab, choisis un GPU dans « Modifier le type d'exécution », puis relance.")
        return 2
    local.mkdir(parents=True, exist_ok=True)
    safe.mkdir(parents=True, exist_ok=True)
    if saved(safe) and (not saved(local) or board(safe).get("jetons", 0) > board(local).get("jetons", 0)):
        say(f"Je reprends la sauvegarde gardée dans {safe} ({100 * board(safe).get('avancement', 0):.3f} % de l'entraînement fait)…")
        carry(safe, local, back=True)
    elif not saved(local):
        say("Pas encore de sauvegarde : je commence un nouveau modèle.")
    try:
        measured = json.loads((local / "vitesse.json").read_text(encoding="utf-8")).get("carte") == name
    except (OSError, ValueError, AttributeError):
        measured = False
    if not measured and not a.sans_mesure:                  # une fois par sorte de carte : quelques minutes pour des semaines plus rapides
        say(f"Je cherche d'abord le réglage le plus rapide de cette carte ({name})…")
        launch([sys.executable, "-m", "jaris.vitesse", "--methode", "auto", "--out", str(local / "vitesse.json")]).wait()

    start, stopped, tour = clock(), False, 0
    while not stopped:
        left = a.heures - (clock() - start) / 3600 if a.heures else None
        if left is not None and left < 1 / 60 and tour:     # moins d'une minute : pas de tour de plus
            say("La durée demandée est écoulée.")
            break
        tour += 1
        hours = max(1 / 60, min(a.tour, left)) if left is not None else a.tour
        say(f"\n— Tour {tour} : {hours:g} h d'entraînement, puis copie dans {safe} —")
        if (local / "commun.stop").exists():                # arrêt demandé entre deux tours (bouton de la page de pilotage)
            (local / "commun.stop").unlink()
            say("Arrêt demandé : je m'arrête là.")
            break
        job = launch([sys.executable, "-m", "jaris.grand", "--methode", "auto", "--heures", f"{hours:g}", "--out", str(local / "commun.pt"), *extra])
        try:
            code = job.wait()
        except KeyboardInterrupt:                           # la case a été arrêtée : on laisse l'entraînement se sauvegarder
            stopped = True
            say("\nArrêt demandé : j'attends que l'entraînement se sauvegarde (ne ferme rien)…")
            (local / "commun.stop").touch()                 # il le voit au calcul suivant, sauvegarde et s'arrête
            code = job.wait()
        if not saved(local):
            say("L'entraînement s'est arrêté avant sa première sauvegarde : rien à copier.")
            return code or 1
        began = clock()
        size = carry(local, safe)
        now = board(local)
        say(f"Sauvegarde copiée dans {safe} : {size / 2 ** 30:.1f} Go en {clock() - began:.0f} s. "
            f"Entraînement fait : {100 * now.get('avancement', 0):.3f} %.")
        if now.get("etat") == "fini":
            say("L'entraînement est terminé.")
            break
        if now.get("etat") == "arrêté":                     # arrêté proprement par son bouton : pas de tour suivant
            say("Arrêt demandé : je m'arrête là.")
            break
        if code not in (0, None) and not stopped:
            say(f"L'entraînement s'est arrêté sur un problème (code {code}) : lis les lignes au-dessus. La dernière sauvegarde est dans {safe}.")
            return code
    if saved(safe):
        say(f"\nTout est dans {safe}. Pour continuer sur ton PC : recopie ce dossier dans le dossier JarisModele du PC, puis relance l'entraînement.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
