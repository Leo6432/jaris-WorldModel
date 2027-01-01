"""Le lancement sur Kaggle (kaggle.py) : il donne le jeton au script des cartes louées, puis attend la fin de l'entraînement."""
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parent.parent


def load():
    spec = importlib.util.spec_from_file_location("jaris_kaggle", ROOT / "kaggle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_without_the_secret_nothing_is_launched(monkeypatch):
    kaggle, said, ran = load(), [], []
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def missing():
        raise KeyError("HF_TOKEN")
    assert kaggle.main(run=lambda *a, **k: ran.append(a), secret=missing, say=said.append) == 2
    assert kaggle.main(run=lambda *a, **k: ran.append(a), secret=lambda: "", say=said.append) == 2       # un secret vide ne vaut pas mieux
    assert ran == [] and len(said) == 2 and "ajoute un secret nommé HF_TOKEN" in said[0]


def test_it_hands_the_token_to_the_rented_card_script_and_waits_until_training_ends(tmp_path, monkeypatch):
    """Un notebook Kaggle s'arrête dès que sa dernière cellule rend la main : il faut attendre la fin de l'entraînement, et montrer son journal."""
    kaggle, said, ran, waits = load(), [], [], []
    for name in ("HF_TOKEN", "JARIS_MACHINE", "JARIS_TRAVAIL", "JARIS_HEURES", "JARIS_TOUR"):
        monkeypatch.delenv(name, raising=False)
    log = tmp_path / "journal.log"
    busy = iter([0, 0, 1])                                                        # l'entraînement tourne encore deux minutes, puis c'est fini

    def run(command, **more):
        ran.append(command)
        if command == kaggle.LINE:                                                # le script des cartes louées : il écrit le début du journal et rend la main
            seen.update({k: os.environ.get(k) for k in ("HF_TOKEN", "JARIS_MACHINE", "JARIS_TRAVAIL", "JARIS_HEURES", "JARIS_TOUR")})
            log.write_text("[jaris] Entraînement lancé.\n", encoding="utf-8")
            return SimpleNamespace(returncode=0)
        return SimpleNamespace(returncode=next(busy))

    def sleep(seconds):
        waits.append(seconds)
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"tour {len(waits)}\n")
    seen = {}
    assert kaggle.main(run=run, sleep=sleep, secret=lambda: "hf_essai", say=said.append, work=str(tmp_path)) == 0
    assert seen == dict(HF_TOKEN="hf_essai", JARIS_MACHINE="Kaggle", JARIS_TRAVAIL=str(tmp_path), JARIS_HEURES="10.5", JARIS_TOUR="2")
    assert ran == [kaggle.LINE, kaggle.BUSY, kaggle.BUSY, kaggle.BUSY] and waits == [60, 60]
    assert said == ["tour 1", "tour 2"]                                            # chaque ligne nouvelle une seule fois, sans répéter le début déjà affiché
    assert kaggle.BUSY[0] == "pgrep" and "vast" in kaggle.BUSY[2] and kaggle.LINE.endswith("vast.sh | bash")

    ran.clear()
    failed = lambda command, **more: ran.append(command) or SimpleNamespace(returncode=3)       # pas de carte graphique : le script l'a dit, on n'attend rien
    assert kaggle.main(run=failed, sleep=sleep, secret=lambda: "hf_essai", say=said.append, work=str(tmp_path)) == 3 and ran == [kaggle.LINE]
    monkeypatch.setenv("JARIS_HEURES", "3")                                       # une durée choisie à la main est respectée
    kaggle.main(run=failed, sleep=sleep, secret=lambda: "hf_essai", say=said.append, work=str(tmp_path))
    assert os.environ["JARIS_HEURES"] == "3"
