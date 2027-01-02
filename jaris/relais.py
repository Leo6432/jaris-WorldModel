"""Le relais : la sauvegarde du grand modèle gardée en ligne, pour que l'entraînement passe tout seul d'un PC à une
carte prêtée (Google Colab) et retour, sans rien recopier à la main.

La sauvegarde vit dans un dépôt PRIVÉ sur Hugging Face. Chaque envoi est un seul paquet : soit toute la nouvelle
sauvegarde est en ligne, soit l'ancienne y est encore, jamais un mélange. Une seule machine entraîne à la fois : avant
de commencer, chacune lit le petit fichier public de l'annonce (jaris/annonce.py) pour savoir si l'autre entraîne.

Il faut être connecté à Hugging Face sur chaque machine (python -m jaris.annonce sur le PC ; le secret HF_TOKEN sur Colab).

    python -m jaris.relais              envoie maintenant en ligne la sauvegarde de cette machine (entraînement arrêté)
    python -m jaris.relais --recevoir   récupère ici la sauvegarde en ligne
"""
import argparse
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

from .annonce import FILE as NEWS, REPO as PUBLIC, machine
from .versions import ASIDE, BOOK, GRAND, NOTE

REPO = "Jaris53/jaris-commun-modele"                        # le dépôt privé où vit la sauvegarde
BATON = "relais.json"                                       # le témoin : ce que contient la sauvegarde en ligne, et qui l'a envoyée
SAVE = ("commun.pt", "commun.suite.pt")                     # les deux fichiers sans lesquels on ne peut pas reprendre
FILES = SAVE + ("commun.suivi.json", "flux/flux.npz", "flux/controle.npy")
EXAMS = "examens"                                           # en ligne, le dossier des résultats de l'examen officiel (jaris/official.py)
LESSONS = "lecons"                                          # en ligne, le dossier des leçons (jaris/lecons.py), que chaque machine recopie avant d'entraîner
TRIALS = "essais"                                           # en ligne, le dossier des essais de réglage (jaris/reglage.py) : la demande, le résultat
RECIPE = "reglage.json"                                     # en ligne, le réglage que l'entraînement doit suivre (voir recipe, plus bas)
LIVE = ("textes", "en cours", "sauvegarde", "refroidit", "recul")      # ce que dit une machine qui entraîne
ALIVE = 30 * 60                                             # secondes sans nouvelles : la machine a sans doute été coupée


def board(folder):
    try:
        return json.loads((Path(folder) / "commun.suivi.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def kept(folder):
    """Les jetons lus à la dernière SAUVEGARDE de ce dossier (le suivi, lui, peut être en avance après un plantage). 0 sans sauvegarde."""
    if not all((Path(folder) / name).is_file() for name in SAVE):
        return 0
    seen = board(folder)
    return int(seen.get("sauve") or seen.get("jetons") or 0)


def news(url=f"https://huggingface.co/datasets/{PUBLIC}/resolve/main/{NEWS}", wait=10):
    """Le fichier public de l'annonce : où en est le modèle, et quelle machine l'entraîne. None si on ne peut pas le lire."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "application/json"}), timeout=wait) as reply:
            seen = json.loads(reply.read(200_000).decode("utf-8"))
        return seen if isinstance(seen, dict) else None
    except (OSError, ValueError):
        return None


def busy(me, seen, now=None):
    """Le nom de l'AUTRE machine si elle entraîne en ce moment (d'après l'annonce publique), sinon None."""
    if not seen or seen.get("etat") not in LIVE or not seen.get("machine") or seen["machine"] == me:
        return None
    try:
        fresh = (now or time.time()) - float(seen["maj"]) < ALIVE
    except (KeyError, TypeError, ValueError):
        return None
    return seen["machine"] if fresh else None


def recipe(found):
    """Le réglage gardé en ligne -> les options à donner à l'entraînement (jaris/grand.py), et une phrase pour le dire.

    Deux réglages seulement, bornés : `grossir` (des corrections N fois plus grosses, 1 à 64) et `lr` (la vitesse d'apprentissage la plus haute).
    Un fichier absent, illisible ou hors bornes ne change rien : l'entraînement continue comme dans sa sauvegarde.
    """
    options, told = [], []
    if not isinstance(found, dict):
        return options, ""
    big, top = found.get("grossir"), found.get("lr")
    if isinstance(big, int) and not isinstance(big, bool) and 1 <= big <= 64:
        options += ["--grossir", str(big)]
        told.append(f"des corrections {big} fois plus grosses" if big > 1 else "des corrections de la taille de départ")
    if isinstance(top, (int, float)) and not isinstance(top, bool) and 1e-6 <= top <= 1e-2:
        options += ["--lr", repr(float(top))]
        told.append(f"une vitesse d'apprentissage de {float(top):g}")
    return options, " et ".join(told)


class Relay:
    """La sauvegarde en ligne. Même usage qu'un dossier sûr : state(), fetch(dossier), send(dossier, machine)."""

    def __init__(self, repo=REPO, api=None, say=print):
        self.repo, self.api, self.say, self.name = repo, api, say, f"le dépôt en ligne {repo}"

    def hub(self):
        if self.api is None:
            from huggingface_hub import HfApi
            self.api = HfApi()
        return self.api

    def missing(self):
        """Pourquoi le relais ne peut pas servir sur cette machine (une phrase), ou None si tout va bien."""
        try:
            self.hub().whoami()
        except Exception as e:
            return (f"Cette machine n'est pas connectée à Hugging Face ({type(e).__name__}). Sur le PC : python -m jaris.annonce. "
                    "Sur Colab : ajoute ton jeton dans les secrets, sous le nom HF_TOKEN.")
        return None

    def state(self):
        """Le témoin de la sauvegarde en ligne ({} s'il n'y en a pas encore)."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
        try:
            path = hf_hub_download(self.repo, BATON, repo_type="model", token=getattr(self.hub(), "token", None))
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (EntryNotFoundError, RepositoryNotFoundError):
            return {}

    def send(self, local, who):
        """Envoie la sauvegarde de ce dossier, en un seul paquet, puis fait le ménage des anciennes. Renvoie les octets envoyés."""
        from huggingface_hub import CommitOperationAdd
        api, local, seen = self.hub(), Path(local), board(local)
        files = {name: (local / name).stat().st_size for name in FILES if (local / name).is_file()}
        tokens, planned = kept(local), max(1, int(seen.get("prevu_jetons") or 1))
        baton = dict(jetons=tokens, avancement=round(min(1., tokens / planned), 6), prevu_jetons=planned, machine=who, envoi=round(time.time()),
                     methode=seen.get("methode"), fichiers=files)
        api.create_repo(self.repo, repo_type="model", private=True, exist_ok=True)
        api.create_commit(self.repo, repo_type="model", commit_message=f"sauvegarde à {baton['avancement']:.4%} ({who})",
                          operations=[CommitOperationAdd(name, str(local / name)) for name in files]
                          + [CommitOperationAdd(BATON, json.dumps(baton, ensure_ascii=False).encode("utf-8"))])
        self.tidy()
        return sum(files.values())

    def tidy(self):
        """Ne garde en ligne que la dernière sauvegarde : sans ce ménage, 12 Go de plus resteraient à chaque envoi."""
        api = self.hub()
        try:
            api.super_squash_history(self.repo, repo_type="model")
            wanted = {f.lfs.sha256 for f in api.list_repo_tree(self.repo, repo_type="model", recursive=True) if getattr(f, "lfs", None)}
            old = [f for f in api.list_lfs_files(self.repo, repo_type="model") if f.file_oid not in wanted]
            if old:
                api.permanently_delete_lfs_files(self.repo, old, rewrite_history=False, repo_type="model")
        except Exception as e:                              # le ménage peut attendre : la sauvegarde, elle, est bien envoyée
            self.say(f"      ménage en ligne remis à plus tard ({type(e).__name__})")

    def note(self, name):
        """Un petit fichier JSON gardé en ligne, à part de la sauvegarde (None s'il n'y est pas, ou s'il est illisible)."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
        try:
            path = hf_hub_download(self.repo, name, repo_type="model", token=getattr(self.hub(), "token", None))
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (EntryNotFoundError, RepositoryNotFoundError, ValueError):
            return None

    def post(self, name, data):
        """Garde en ligne un petit fichier JSON (une demande d'essai, son résultat, le réglage à suivre)."""
        from huggingface_hub import CommitOperationAdd
        api = self.hub()
        api.create_repo(self.repo, repo_type="model", private=True, exist_ok=True)
        api.create_commit(self.repo, repo_type="model", commit_message=name,
                          operations=[CommitOperationAdd(name, json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8"))])

    def keep(self, path, name):
        """Garde en ligne un résultat de l'examen officiel : un petit fichier, rangé à part de la sauvegarde (dossier « examens »)."""
        from huggingface_hub import CommitOperationAdd
        api = self.hub()
        api.create_repo(self.repo, repo_type="model", private=True, exist_ok=True)
        api.create_commit(self.repo, repo_type="model", commit_message=f"examen officiel : {name}",
                          operations=[CommitOperationAdd(f"{EXAMS}/{name}", Path(path).read_bytes())])

    def exams(self, folder):
        """Recopie dans ce dossier les résultats d'examen gardés en ligne, et renvoie leurs noms (« references/… » pour les autres modèles)."""
        from huggingface_hub import hf_hub_download
        api, folder = self.hub(), Path(folder)
        names = sorted(f[len(EXAMS) + 1:] for f in api.list_repo_files(self.repo, repo_type="model") if f.startswith(EXAMS + "/") and f.endswith(".json"))
        for name in names:
            got = hf_hub_download(self.repo, f"{EXAMS}/{name}", repo_type="model", token=getattr(api, "token", None))
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(got, folder / (name + ".part"))
            os.replace(folder / (name + ".part"), folder / name)
        return names

    def teach(self, local, names=(BOOK, ASIDE, NOTE)):
        """Garde en ligne les leçons de ce dossier, rangées à part de la sauvegarde (dossier « lecons »). Renvoie les noms envoyés."""
        from huggingface_hub import CommitOperationAdd
        api, found = self.hub(), [name for name in names if (Path(local) / name).is_file()]
        if found:
            api.create_repo(self.repo, repo_type="model", private=True, exist_ok=True)
            api.create_commit(self.repo, repo_type="model", commit_message="leçons",
                              operations=[CommitOperationAdd(f"{LESSONS}/{name}", (Path(local) / name).read_bytes()) for name in found])
        return found

    def lessons(self, local, names=(BOOK, ASIDE, NOTE)):
        """Recopie dans ce dossier les leçons gardées en ligne, et renvoie leurs noms. Sans leçons en ligne, le dossier n'est pas touché."""
        from huggingface_hub import hf_hub_download
        api, local = self.hub(), Path(local)
        online = set(api.list_repo_files(self.repo, repo_type="model"))
        found = [name for name in names if f"{LESSONS}/{name}" in online]
        for name in found:
            got = hf_hub_download(self.repo, f"{LESSONS}/{name}", repo_type="model", token=getattr(api, "token", None))
            local.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(got, local / (name + ".part"))
            os.replace(local / (name + ".part"), local / name)
        return found

    def fetch(self, local):
        """Télécharge la sauvegarde en ligne dans ce dossier. Chaque fichier prend sa place d'un coup, une fois tout arrivé."""
        from huggingface_hub import hf_hub_download
        api, local = self.hub(), Path(local)
        version = api.repo_info(self.repo, repo_type="model").sha          # tous les fichiers du même envoi
        baton = self.state()
        coming = local / ".relais"
        shutil.rmtree(coming, ignore_errors=True)
        try:
            for name in baton.get("fichiers") or FILES:
                hf_hub_download(self.repo, name, repo_type="model", revision=version, local_dir=coming, token=getattr(api, "token", None))
            for name in baton.get("fichiers") or FILES:
                (local / name).parent.mkdir(parents=True, exist_ok=True)
                os.replace(coming / name, local / name)
        finally:
            shutil.rmtree(coming, ignore_errors=True)
        return baton


def check(relay, say=print):
    """Dit si le jeton de cette machine est accepté, et ce qu'il voit de la sauvegarde en ligne. Vrai si l'entraînement peut s'en servir.

    Le 2 janvier 2027, la première machine louée chez Amazon a raté cinq fois son démarrage, puis s'est éteinte : la raison était dans
    un journal que personne ne pouvait ouvrir. Cette vérification tient en trois lignes, et se lit sur la console de la machine."""
    try:
        who = relay.hub().whoami()
    except Exception as e:
        say(f"Hugging Face refuse le jeton de cette machine ({type(e).__name__}). Vérifie qu'il est entier, sans espace ni guillemet en trop, "
            "et de type « Write ».")
        return False
    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role") or "inconnu"
    say(f"Jeton accepté : compte {who.get('name')}, type « {role} ».")
    if role == "read":
        say("Ce jeton ne sait que lire : l'entraînement ne pourrait pas envoyer sa sauvegarde en ligne. Il en faut un de type « Write ».")
        return False
    try:
        online = relay.state()
    except Exception as e:
        say(f"La sauvegarde en ligne ne se lit pas ({type(e).__name__}).")
        return False
    say(f"Sauvegarde en ligne : {100 * float(online.get('avancement') or 0):.2f} % de l'entraînement fait, envoyée par {online.get('machine')}." if online
        else f"Ce jeton ne voit aucune sauvegarde dans {relay.repo} : l'entraînement commencerait un nouveau modèle.")
    return True


def main(argv=None, say=print, relay=None, ask=None):
    ap = argparse.ArgumentParser(description="Mettre en ligne la sauvegarde du grand modèle, ou la récupérer")
    ap.add_argument("--depot", default=REPO, help="le dépôt privé où vit la sauvegarde")
    ap.add_argument("--local", default=str(GRAND), help="le dossier du modèle sur cette machine")
    ap.add_argument("--recevoir", action="store_true", help="récupérer la sauvegarde en ligne, au lieu d'envoyer celle de cette machine")
    ap.add_argument("--forcer", action="store_true", help="remplacer même une sauvegarde plus avancée")
    ap.add_argument("--verifier", action="store_true", help="dire seulement si le jeton est accepté et ce qu'il voit de la sauvegarde en ligne")
    ap.add_argument("--jeton", action="store_true", help="avec --verifier : essayer un jeton tapé ici (il ne s'affiche pas), avant de le "
                    "confier à une machine louée")
    a = ap.parse_args(argv)
    if a.verifier and a.jeton:
        import getpass
        typed = (ask or getpass.getpass)("Colle le jeton (il ne s'affiche pas), puis Entrée : ").strip()
        if not typed:                                       # sans cela, c'est le jeton déjà rangé sur cette machine qui serait essayé à sa place
            say("Rien n'a été collé : recommence, en collant le jeton avec un clic droit avant d'appuyer sur Entrée.")
            return 2
        if relay is None:
            from huggingface_hub import HfApi
            relay = Relay(a.depot, HfApi(token=typed), say=say)
    relay = relay or Relay(a.depot, say=say)
    if a.verifier:
        return 0 if check(relay, say) else 2
    problem = relay.missing()
    if problem:
        say(problem)
        return 2
    online, here = relay.state(), kept(a.local)
    far, percent = int(online.get("jetons") or 0), lambda tokens: f"{100 * tokens / max(1, int(board(a.local).get('prevu_jetons') or online.get('prevu_jetons') or 1)):.3f} %"
    say(f"En ligne : {percent(far) + ' (envoyée par ' + str(online.get('machine')) + ')' if online else 'rien pour l’instant'}. "
        f"Sur cette machine : {percent(here) if here else 'pas de sauvegarde'}.")
    if a.recevoir:
        if not online:
            say("Il n'y a rien à récupérer.")
            return 1
        if here > far and not a.forcer:
            say("La sauvegarde de cette machine est plus avancée que celle en ligne : je ne la remplace pas.")
            return 3
        say("Je télécharge la sauvegarde en ligne (laisse cette fenêtre ouverte)…")
        relay.fetch(a.local)
        say("C'est fait : l'entraînement reprendra de là.")
        return 0
    if not here:
        say("Il n'y a pas de sauvegarde à envoyer sur cette machine.")
        return 1
    if far > here and not a.forcer:
        say("La sauvegarde en ligne est plus avancée que celle de cette machine : je ne la remplace pas.")
        return 3
    size = sum((Path(a.local) / name).stat().st_size for name in FILES if (Path(a.local) / name).is_file())
    say(f"J'envoie la sauvegarde en ligne : {size / 2 ** 30:.1f} Go. Laisse cette fenêtre ouverte jusqu'à la fin…")
    began = time.time()
    relay.send(a.local, machine())
    say(f"C'est en ligne (en {(time.time() - began) / 60:.0f} min), dans le dépôt privé {a.depot}. Une autre machine peut reprendre de là.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
