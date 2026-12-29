"""Le lancement sur une carte louée (vast.sh) : il reprend, attend son tour, et ne lance jamais deux entraînements."""
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
STUB = r'''#!/bin/bash
# Un faux Python : il note ce qu'on lui demande, et répond comme le vrai le ferait.
calls="$STUB_DIR/calls"
case "$1 $2" in
  "-c import torch") exit "${STUB_NO_TORCH:-0}" ;;
  "-c import torch, sys"*) exit "${STUB_NO_CARD:-0}" ;;
  "-c import torch; print"*) echo "NVIDIA A100-SXM4-40GB" ;;
  "-m pip") echo "pip $*" >> "$calls" ;;
  "-m jaris.reglage")
    echo "reglage $* | modele=$JARIS_MODELE jeton=${HF_TOKEN:+oui}" >> "$calls"
    exit "${STUB_TRIAL:-0}" ;;
  "-m jaris.colab")
    echo "colab $* | machine=$JARIS_MACHINE modele=$JARIS_MODELE jeton=${HF_TOKEN:+oui}" >> "$calls"
    n=$(grep -c "^colab" "$calls")
    code=$(echo "$STUB_CODES" | cut -d' ' -f"$n")
    [ "$code" = "lent" ] && { sleep 3; code=0; }
    exit "${code:-0}" ;;
esac
'''


@pytest.fixture
def rented(tmp_path):
    """Une machine louée de pacotille : un dépôt du programme à télécharger, un faux Python, un dossier de travail."""
    if not shutil.which("git") or not shutil.which("pgrep"):
        pytest.skip("git ou pgrep absent")
    source, stub = tmp_path / "depot", tmp_path / "python"
    source.mkdir()
    shutil.copy(ROOT / "vast.sh", source / "vast.sh")
    (source / "requirements.txt").write_text("numpy\n", encoding="utf-8")
    git = lambda *args: subprocess.run(["git", "-C", str(source), "-c", "user.name=essai", "-c", "user.email=essai@exemple.fr", *args], check=True, capture_output=True)
    git("init", "-q", "-b", "main")
    git("add", "-A")
    git("commit", "-q", "-m", "le programme")
    stub.write_text(STUB, encoding="utf-8")
    stub.chmod(0o755)
    work = tmp_path / "workspace"

    def run(codes="0", **more):
        env = {**os.environ, "JARIS_TRAVAIL": str(work), "JARIS_DEPOT": str(source), "JARIS_BRANCHE": "main", "JARIS_PYTHON": str(stub), "JARIS_PAUSE": "0",
               "STUB_DIR": str(tmp_path), "STUB_CODES": codes, "HF_TOKEN": "jeton-d-essai", "JARIS_PYTHONS": "", **more}
        env.pop("JARIS_MODELE", None), env.pop("JARIS_MACHINE", None)
        return subprocess.run(["bash", str(ROOT / "vast.sh")], env={k: v for k, v in env.items() if v is not None}, capture_output=True, text=True, timeout=60)

    def calls():
        return (tmp_path / "calls").read_text(encoding="utf-8").splitlines() if (tmp_path / "calls").exists() else []

    def wait(text, limit=20):
        log, until = work / "journal.log", time.time() + limit
        while time.time() < until:
            if log.exists() and text in log.read_text(encoding="utf-8"):
                return True
            time.sleep(.1)
        return False
    yield run, calls, wait, work
    subprocess.run(["pkill", "-f", str(work)], capture_output=True)              # rien ne reste en route après l'essai


def test_it_says_what_is_missing_before_anything_costs_money(rented):
    run, calls, _, _ = rented
    r = run(HF_TOKEN=None)
    assert r.returncode == 2 and "Il manque le jeton Hugging Face" in r.stdout and calls() == []
    r = run(STUB_NO_CARD="1")
    assert r.returncode == 3 and "ne voit pas de carte graphique ici" in r.stdout and calls() == []
    r = run(STUB_NO_TORCH="1")                                                    # aucun Python de la machine ne connaît PyTorch
    assert r.returncode == 3 and "Je ne trouve pas de Python avec PyTorch" in r.stdout and calls() == []


def test_it_finds_the_python_that_knows_pytorch(rented, tmp_path):
    """Sur les images de Vast.ai, PyTorch vit dans /venv/main : le « python3 » que voit un script de démarrage ne le connaît pas."""
    run, calls, wait, work = rented
    system = tmp_path / "python-du-systeme"
    system.write_text("#!/bin/bash\nexit 1\n", encoding="utf-8")                # un Python sans PyTorch : tout lui échoue
    system.chmod(0o755)
    r = run("0", JARIS_PYTHON=None, JARIS_PYTHONS=f"{tmp_path}/absent {system} {tmp_path}/python")
    assert r.returncode == 0 and f"Python : {tmp_path}/python" in r.stdout and wait("arrêté proprement")
    assert [c.split()[0] for c in calls()] == ["pip", "reglage", "colab"]         # … et c'est bien lui qui installe, essaie et entraîne


def test_the_rented_machine_waits_for_its_turn_trains_and_resumes(rented):
    run, calls, wait, work = rented
    r = run("3 1 0")                                                              # une autre machine entraîne, puis une panne, puis un tour qui finit bien
    assert r.returncode == 0 and "Entraînement lancé" in r.stdout and "Carte : NVIDIA A100-SXM4-40GB" in r.stdout and "Version du programme : le programme" in r.stdout
    assert wait("arrêté proprement"), (work / "journal.log").read_text(encoding="utf-8")
    log, seen = (work / "journal.log").read_text(encoding="utf-8"), calls()
    assert "Une autre machine entraîne en ce moment : je réessaie" in log and "un problème (code 1) : je réessaie" in log
    assert log.index("Une autre machine") < log.index("un problème (code 1)") < log.index("arrêté proprement")
    assert [c.split()[0] for c in seen] == ["pip", "reglage", "colab", "colab", "colab"]       # l'essai de réglage d'abord, une seule fois
    assert seen[1] == f"reglage -m jaris.reglage --depot --local {work}/JarisModele | modele={work}/JarisModele jeton=oui"
    assert seen[2] == f"colab -m jaris.colab --depot --local {work}/JarisModele --tour 2 | machine=Vast.ai modele={work}/JarisModele jeton=oui"
    assert "essai de réglage" not in log
    assert (work / "jaris-WorldModel" / "vast.sh").exists()

    r = run("0 0 0 lent")                                                         # relancée après une coupure : le programme est déjà là, il est mis à jour
    assert r.returncode == 0 and wait("Entraînement lancé")
    time.sleep(.5)
    again = run("0 0 0 0 0")                                                      # … et lancée une seconde fois pendant qu'elle entraîne : rien de plus
    assert again.returncode == 0 and "tourne déjà sur cette machine" in again.stdout
    time.sleep(4)
    assert [c.split()[0] for c in calls()] == ["pip", "reglage", "colab", "colab", "colab", "pip", "reglage", "colab"]


def test_it_gives_up_after_five_failures_in_a_row(rented):
    run, calls, wait, work = rented
    assert run("1 1 1 1 1 0").returncode == 0 and wait("a échoué 5 fois de suite (code 1) : j'arrête d'essayer")
    assert len([c for c in calls() if c.startswith("colab")]) == 5


def test_a_failed_trial_never_keeps_the_training_from_starting(rented):
    """L'essai de réglage (jaris/reglage.py) passe avant l'entraînement : s'il plante, la carte louée ne doit pas rester à ne rien faire."""
    run, calls, wait, work = rented
    assert run("0", STUB_TRIAL="1").returncode == 0 and wait("arrêté proprement")
    log = (work / "journal.log").read_text(encoding="utf-8")
    assert "L'essai de réglage s'est arrêté sur un problème (code 1) : l'entraînement reprend sans lui." in log
    assert [c.split()[0] for c in calls()] == ["pip", "reglage", "colab"]

