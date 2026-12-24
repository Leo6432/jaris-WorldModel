"""Le serveur commun de Jaris, sur une machine gratuite de Hugging Face (un « Space »).

Il lance le centre (jaris/centre.py) sur le port 7860, reprend le modèle commun gardé à l'abri s'il y en a un, et l'y
remet régulièrement. Réglages (variables du Space) :
    JARIS_DEPOT     le dépôt de modèle où garder le modèle commun (par exemple « moi/jaris-commun »)
    HF_TOKEN        le jeton qui a le droit d'y écrire (un « secret » du Space, jamais écrit ici)
    JARIS_TAILLE    la taille du modèle à commencer s'il n'en existe aucun (milliard)
    JARIS_MINUTES   la durée d'un tour sur chaque PC, en minutes (45)
    JARIS_ABRI      minutes entre deux mises à l'abri (120)
"""
import os
import signal
import threading
import time

from jaris import centre
from jaris.depot import Depot

FOLDER = os.environ.get("JARIS_DOSSIER", "/tmp/jaris-centre")


def main():
    repo, token = os.environ.get("JARIS_DEPOT", "").strip(), os.environ.get("HF_TOKEN", "").strip() or None
    say = lambda line: print(line, flush=True)
    depot = Depot(repo, FOLDER, token, say=say) if repo else None
    if depot:
        depot.restore()
    else:
        say(f"Pas de copie de secours ailleurs (JARIS_DEPOT) : le modèle commun n'est gardé que dans {FOLDER}.")
    hub = centre.Hub(None, FOLDER, minutes=float(os.environ.get("JARIS_MINUTES", 45)), window=float(os.environ.get("JARIS_ATTENTE", 120)),
                     seqs=int(os.environ.get("JARIS_SEQUENCES", 2)), batches=int(os.environ.get("JARIS_LOTS", 2)),
                     size=os.environ.get("JARIS_TAILLE", "milliard"), say=say)
    server = centre.serve(hub, int(os.environ.get("PORT", 7860)))
    s = hub.status()
    say(f"Centre prêt : version {s['version']}, {s['parametres'] / 1e6:.0f} millions de paramètres, erreur {s['erreur']}, {s['avancement']:.2%} du plan.")
    over = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: over.set())
    every, last = float(os.environ.get("JARIS_ABRI", 120)) * 60, time.time()
    while not over.wait(30):
        if depot and time.time() - last > every:
            last = time.time()
            with hub.busy:                                  # jamais pendant une fusion : le fichier serait à moitié écrit
                try:
                    depot.backup(hub.centre.version)
                except Exception as e:
                    say(f"lieu sûr : mise à l'abri impossible ({type(e).__name__} : {str(e)[:200]})")
    server.over = True
    server.shutdown()
    with hub.busy:
        hub.save()
        if depot:
            depot.backup(hub.centre.version)


if __name__ == "__main__":
    main()
