"""Dit où en est le futur modèle de Jaris : un petit fichier public, que l'application Jaris relit toute seule.

    python -m jaris.annonce        à lancer une fois sur le PC qui entraîne : enregistre le jeton Hugging Face
                                   (il n'est jamais affiché) et envoie l'état actuel, pour vérifier que ça marche

Ensuite, pendant l'entraînement (jaris/grand.py), le fichier est renvoyé tout seul, au plus toutes les 10 minutes.
Il ne contient que des nombres (l'avancement sur 100, la taille du modèle, sa vitesse, son erreur, ses notes à l'examen
à 4 niveaux), son état et la sorte de machine qui l'entraîne (« PC » ou « Colab »). Ce dernier point sert au relais
(jaris/relais.py) : une autre machine sait ainsi qu'il ne faut pas entraîner en même temps.
Un envoi qui échoue (pas d'Internet, pas de jeton) ne gêne jamais l'entraînement.
"""
import io
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

from .versions import GRAND

REPO = "Jaris53/jaris-suivi"                    # un dépôt public de données sur Hugging Face : rien que ce fichier
FILE = "suivi.json"
EVERY = 600                                     # secondes entre deux envois, au plus
SHOWN = 200                                     # examens gardés pour la courbe, bien répartis
LEVELS = ("Français", "Compréhension", "Savoir et raisonner", "Code")


def machine():
    """La sorte de machine qui entraîne : « Colab » sur une carte prêtée par Google, « PC » sinon (ou ce que dit JARIS_MACHINE)."""
    return os.environ.get("JARIS_MACHINE") or ("Colab" if "COLAB_RELEASE_TAG" in os.environ or os.path.isdir("/content") else "PC")


def spread(items, limit):
    """Garde `limit` éléments bien répartis, toujours le premier et le dernier."""
    if len(items) <= limit:
        return list(items)
    step = (len(items) - 1) / (limit - 1)
    return [items[round(i * step)] for i in range(limit)]


def summary(board, now=None):
    """Ce qui est rendu public, tiré du fichier de suivi de l'entraînement : des nombres, rien d'autre."""
    planned = max(1, int(board.get("prevu_jetons") or 1))
    tokens = max(0, int(board.get("jetons") or 0))
    exams = []
    for e in board.get("examens") or []:
        try:
            levels = [round(float((e.get("niveaux") or {}).get(name, 0)), 1) for name in LEVELS]
            exams.append(dict(avancement=round(min(1., max(0, int(e.get("jetons") or 0)) / planned), 6), note=round(float(e["note"]), 1), niveaux=levels))
        except (KeyError, TypeError, ValueError):
            continue
    def number(key):
        value = board.get(key)
        return round(float(value), 4) if isinstance(value, (int, float)) and math.isfinite(value) else None
    return dict(modele="Jaris", parametres=int(board.get("parametres") or 0), avancement=round(min(1., tokens / planned), 6),
                jetons=tokens, prevu_jetons=planned, maj=round(now or time.time()), examens=spread(exams, SHOWN),
                etat=str(board.get("etat") or "")[:20], machine=str(board.get("machine") or "")[:20],
                vitesse=number("vitesse"), erreur=number("erreur"), reste=number("reste"))


class Announcer:
    def __init__(self, repo=REPO, api=None, every=EVERY, say=print):
        self.repo, self.api, self.every, self.say = repo, api, every, say
        self.last, self.failed, self.busy, self.sent = 0., False, threading.Lock(), 0.     # sent : heure du dernier envoi réussi

    def send(self, board):
        """Envoie maintenant. Renvoie True si le fichier public est à jour ; ne lève jamais."""
        try:
            if self.api is None:
                from huggingface_hub import HfApi
                self.api = HfApi()
            data = json.dumps(summary(board), ensure_ascii=False).encode("utf-8")
            with self.busy:
                self.api.upload_file(path_or_fileobj=io.BytesIO(data), path_in_repo=FILE, repo_id=self.repo, repo_type="dataset",
                                     commit_message=f"avancement {summary(board)['avancement']:.4%}")
            self.failed, self.sent = False, time.time()
            return True
        except Exception as e:
            if not self.failed:                             # dit une seule fois, pas à chaque essai
                self.say(f"      annonce publique impossible pour l'instant ({type(e).__name__}) : l'entraînement continue")
            self.failed = True
            return False

    def tell(self, board, force=False, wait=0.):
        """À appeler aussi souvent qu'on veut : n'envoie qu'au plus toutes les `every` secondes, sans faire attendre l'entraînement."""
        if not force and time.time() - self.last < self.every:
            return None
        self.last = time.time()
        thread = threading.Thread(target=self.send, args=(json.loads(json.dumps(board)),), daemon=True)      # une copie : le suivi continue de changer
        thread.start()
        if wait:
            try:
                thread.join(wait)
            except KeyboardInterrupt:                       # on n'attend plus, c'est tout : l'envoi finit ou non, sans rien casser
                pass
        return thread


def secret(prompt="Jeton : ", keys=None, out=None):
    """Lit un jeton sans jamais l'afficher : une étoile par caractère, pour voir que le collage a bien marché."""
    out = out or sys.stdout
    if keys is None:
        try:
            import msvcrt
        except ImportError:                                 # ailleurs que sous Windows : la saisie cachée habituelle
            import getpass
            return getpass.getpass(prompt).strip()
        keys = msvcrt.getwch
    out.write(prompt)
    out.flush()
    typed = []
    while True:
        key = keys()
        if key in ("\r", "\n"):
            break
        if key == "\x03":
            raise KeyboardInterrupt
        if key in ("\x00", "\xe0"):                         # flèches, touches de fonction : deux codes, ignorés
            keys()
        elif key in ("\b", "\x7f"):
            if typed:
                typed.pop()
                out.write("\b \b")
        elif key >= " ":                                    # le reste (Ctrl+V d'une ancienne fenêtre…) n'écrit rien
            typed.append(key)
            out.write("*")
        out.flush()
    out.write("\n")
    out.flush()
    return "".join(typed).strip()


def main():
    from huggingface_hub import HfApi, login
    api = HfApi()
    try:
        who = api.whoami()["name"]
    except Exception:
        print("Colle ton jeton Hugging Face (type Write) : clic droit dans cette fenêtre, puis Entrée.")
        print("Une étoile s'affiche pour chaque caractère : le jeton lui-même reste caché.")
        token = secret()
        if not token.startswith("hf_"):
            print(f"Ce n'est pas un jeton Hugging Face ({len(token)} caractère(s) reçu(s)) : il commence par hf_. Relance la commande.")
            return
        try:
            login(token=token, add_to_git_credential=False)
            api = HfApi()
            who = api.whoami()["name"]
        except Exception as e:                              # jamais le texte de l'erreur : seulement sa sorte
            print(f"Hugging Face refuse ce jeton ({type(e).__name__}). Vérifie qu'il est entier et de type Write, puis relance la commande.")
            return
    board = GRAND / "commun.suivi.json"
    state = json.loads(board.read_text(encoding="utf-8")) if board.exists() else {}
    ok = Announcer(api=api).send(state)
    shown = summary(state)
    print(f"Compte : {who}. Avancement {shown['avancement']:.2%}, {len(shown['examens'])} examen(s).")
    print(f"Fichier public : https://huggingface.co/datasets/{REPO}/blob/main/{FILE}" if ok else "L'envoi n'a pas marché : vérifie le jeton (type Write) et Internet.")


if __name__ == "__main__":
    main()
