"""Le lieu sûr du modèle commun : un dépôt de modèle sur Hugging Face.

Le serveur gratuit qui fait tourner le centre (jaris/centre.py) oublie son disque à chaque redémarrage. Le centre y
remet donc son modèle à l'abri de temps en temps (`backup`), et le reprend en démarrant (`restore`).

Seuls deux fichiers voyagent : `commun.pt` (le modèle et son numéro de version) et `etat.json` (les morceaux de textes
déjà distribués, les notes des examens). L'historique du dépôt est écrasé à chaque fois : sans ça, chaque sauvegarde
de 4 Go y resterait pour toujours.
"""
from pathlib import Path

FILES = ("commun.pt", "etat.json")


class Depot:
    def __init__(self, repo, folder, token=None, api=None, say=print):
        self.repo, self.folder, self.token, self.say, self.kept = repo, Path(folder), token, say, None
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.api = api

    def restore(self):
        """Reprend le modèle gardé à l'abri, s'il y en a un et que ce disque n'en a pas déjà un. Renvoie True s'il l'a repris."""
        if (self.folder / FILES[0]).exists():
            return False
        self.folder.mkdir(parents=True, exist_ok=True)
        try:
            names = set(self.api.list_repo_files(self.repo, repo_type="model"))
        except Exception as e:                              # dépôt pas encore créé, ou vide : on commencera un modèle neuf
            self.say(f"lieu sûr : rien à reprendre ({type(e).__name__})")
            return False
        if FILES[0] not in names:
            return False
        for name in FILES:
            if name in names:
                self.api.hf_hub_download(self.repo, name, repo_type="model", local_dir=str(self.folder))
        self.say(f"lieu sûr : modèle commun repris depuis {self.repo}")
        return True

    def backup(self, version):
        """Met le modèle commun à l'abri, s'il a changé depuis la dernière fois. Renvoie True s'il a été envoyé."""
        if version == self.kept or not (self.folder / FILES[0]).exists():
            return False
        self.api.create_repo(self.repo, repo_type="model", private=True, exist_ok=True)
        for name in FILES:
            if (self.folder / name).exists():
                self.api.upload_file(path_or_fileobj=str(self.folder / name), path_in_repo=name, repo_id=self.repo, repo_type="model",
                                     commit_message=f"modèle commun, version {version}")
        try:
            self.api.super_squash_history(self.repo, repo_type="model")
        except Exception as e:                              # la sauvegarde est faite ; seul le ménage a échoué
            self.say(f"lieu sûr : historique non écrasé ({type(e).__name__})")
        self.kept = version
        self.say(f"lieu sûr : version {version} à l'abri dans {self.repo}")
        return True
