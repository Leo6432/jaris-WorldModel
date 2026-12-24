"""Met le serveur commun de Jaris en ligne sur Hugging Face. À relancer après chaque changement du programme.

    python espace/publier.py                      (le jeton du compte est lu dans HF_TOKEN, ou fourni par la session)
    python espace/publier.py --nom jaris-commun

Crée ou met à jour :
- le Space « <compte>/<nom> » : la machine gratuite qui fait tourner le centre (jaris/centre.py, espace/demarre.py) ;
- le dépôt de modèle privé « <compte>/<nom>-modele » : le lieu sûr où le centre garde le modèle commun.

Une seule chose reste à faire à la main, une fois, sur la page du Space (Settings → Variables and secrets) : ajouter le
secret HF_TOKEN, un jeton du compte qui a le droit d'écrire. Sans lui, le centre marche mais ne peut pas mettre le
modèle à l'abri. Ce programme ne lit, n'écrit et n'affiche jamais la valeur d'un jeton.
"""
import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ["__init__.py", "annonce.py", "centre.py", "commun.py", "data.py", "deporte.py", "depot.py", "examen.py", "flux.py", "grand.py", "mesure.py", "model.py",
           "parle.py", "pc.py", "tokenizer.py", "train.py", "versions.py", "world.py", "controle.json", "vocabulaire.json"]
SPACE = ["Dockerfile", "README.md", "requirements.txt", "demarre.py"]


def address(owner, name):
    """L'adresse publique d'un Space : https://<compte>-<nom>.hf.space, en minuscules, sans autre signe que le tiret."""
    return "https://" + re.sub(r"[^a-z0-9]+", "-", f"{owner}-{name}".lower()).strip("-") + ".hf.space"


def gather(folder):
    """Rassemble dans `folder` exactement ce que la machine du Space doit avoir."""
    (folder / "jaris").mkdir(parents=True)
    for name in SPACE:
        shutil.copy(ROOT / "espace" / name, folder / name)
    for name in PROGRAM:
        shutil.copy(ROOT / "jaris" / name, folder / "jaris" / name)
    return folder


def publish(api, name, say=print):
    owner = api.whoami()["name"]
    space, depot = f"{owner}/{name}", f"{owner}/{name}-modele"
    api.create_repo(depot, repo_type="model", private=True, exist_ok=True)
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space, "JARIS_DEPOT", depot)
    with tempfile.TemporaryDirectory() as tmp:
        api.upload_folder(folder_path=str(gather(Path(tmp) / "espace")), repo_id=space, repo_type="space",
                          commit_message="Serveur commun de Jaris")
    say(f"Space : https://huggingface.co/spaces/{space}")
    say(f"Lieu sûr du modèle : https://huggingface.co/{depot} (privé)")
    say(f"Adresse du serveur commun, à donner à l'application : {address(owner, name)}")
    return address(owner, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nom", default="jaris-commun")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{1,60}", a.nom):
        raise SystemExit("Le nom ne doit contenir que des lettres, des chiffres, des tirets et des points.")
    from huggingface_hub import HfApi
    publish(HfApi(), a.nom)


if __name__ == "__main__":
    sys.exit(main())
