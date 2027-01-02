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
  "-m jaris.relais")
    echo "verifier $* | jeton=${HF_TOKEN:+oui}" >> "$calls"
    [ -n "${STUB_BAD_TOKEN:-}" ] && { echo "Hugging Face refuse le jeton de cette machine (HfHubHTTPError)."; exit 2; }
    echo "Jeton accepté : compte essai, type « write »."
    echo "Sauvegarde en ligne : 15.04 % de l'entraînement fait, envoyée par PC." ;;
  "-m jaris.reglage")
    echo "reglage $* | modele=$JARIS_MODELE jeton=${HF_TOKEN:+oui}" >> "$calls"
    exit "${STUB_TRIAL:-0}" ;;
  "-m jaris.colab")
    echo "colab $* | machine=$JARIS_MACHINE modele=$JARIS_MODELE jeton=${HF_TOKEN:+oui}" >> "$calls"
    [ -n "${STUB_SAYS:-}" ] && echo "$STUB_SAYS"
    n=$(grep -c "^colab" "$calls")
    if [ -n "${STUB_FIX:-}" ] && [ "$n" = 1 ]; then                # pendant le premier essai, quelqu'un corrige le programme
      (cd "$STUB_FIX" && echo "corrigé" > correction.txt && git add -A && git -c user.name=essai -c user.email=essai@exemple.fr commit -q -m "une correction")
    fi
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
               "STUB_DIR": str(tmp_path), "STUB_CODES": codes, "HF_TOKEN": "jeton-d-essai", "JARIS_PYTHONS": "", "JARIS_ECRAN": "", **more}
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
    assert [c.split()[0] for c in calls()] == ["pip", "verifier", "reglage", "colab"]         # … et c'est bien lui qui installe, vérifie le jeton, essaie et entraîne


def test_the_rented_machine_waits_for_its_turn_trains_and_resumes(rented):
    run, calls, wait, work = rented
    r = run("3 1 0")                                                              # une autre machine entraîne, puis une panne, puis un tour qui finit bien
    assert r.returncode == 0 and "Entraînement lancé" in r.stdout and "Carte : NVIDIA A100-SXM4-40GB" in r.stdout and "Version du programme : le programme" in r.stdout
    assert wait("arrêté proprement"), (work / "journal.log").read_text(encoding="utf-8")
    log, seen = (work / "journal.log").read_text(encoding="utf-8"), calls()
    assert "Une autre machine entraîne en ce moment : je réessaie" in log and "un problème (code 1) : je réessaie" in log
    assert log.index("Une autre machine") < log.index("un problème (code 1)") < log.index("arrêté proprement")
    assert [c.split()[0] for c in seen] == ["pip", "verifier", "reglage", "colab", "colab", "colab"]       # le jeton, puis l'essai de réglage, une seule fois
    assert seen[2] == f"reglage -m jaris.reglage --depot --local {work}/JarisModele | modele={work}/JarisModele jeton=oui"
    assert seen[3] == f"colab -m jaris.colab --depot --local {work}/JarisModele --tour 2 | machine=Vast.ai modele={work}/JarisModele jeton=oui"
    assert "essai de réglage" not in log
    assert (work / "jaris-WorldModel" / "vast.sh").exists()

    r = run("0 0 0 lent")                                                         # relancée après une coupure : le programme est déjà là, il est mis à jour
    assert r.returncode == 0 and wait("Entraînement lancé")
    time.sleep(.5)
    again = run("0 0 0 0 0")                                                      # … et lancée une seconde fois pendant qu'elle entraîne : rien de plus
    assert again.returncode == 0 and "tourne déjà sur cette machine" in again.stdout
    time.sleep(4)
    assert [c.split()[0] for c in calls()] == ["pip", "verifier", "reglage", "colab", "colab", "colab", "pip", "verifier", "reglage", "colab"]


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
    assert [c.split()[0] for c in calls()] == ["pip", "verifier", "reglage", "colab"]


def test_a_machine_paid_by_the_hour_turns_itself_off_when_it_has_nothing_to_do(rented, tmp_path):
    """Chez Amazon ou Google, personne ne met la machine en pause : avec JARIS_ETEINDRE, elle s'éteint seule plutôt que de vider les crédits."""
    run, calls, wait, work = rented
    off, seen = tmp_path / "eteindre", tmp_path / "eteinte"
    off.write_text(f'#!/bin/bash\necho "extinction" >> "{seen}"\n', encoding="utf-8")
    off.chmod(0o755)
    shut = lambda: seen.read_text(encoding="utf-8").count("extinction") if seen.exists() else 0

    def reached(count, limit=20):                                                 # la boucle d'entraînement tourne en arrière-plan : on lui laisse le temps
        until = time.time() + limit
        while shut() < count and time.time() < until:
            time.sleep(.1)
        return shut() == count
    paid = dict(JARIS_ETEINDRE="1", JARIS_EXTINCTION=str(off))
    assert run(HF_TOKEN=None, **paid).returncode == 2 and shut() == 1                     # rien ne peut démarrer : elle s'éteint tout de suite
    assert run(STUB_NO_CARD="1", **paid).returncode == 3 and shut() == 2
    assert run(STUB_NO_TORCH="1", **paid).returncode == 3 and shut() == 3
    assert run("0", **paid).returncode == 0 and reached(4)                                  # l'entraînement s'est arrêté proprement
    log = (work / "journal.log").read_text(encoding="utf-8")
    assert log.index("arrêté proprement") < log.rindex("J'éteins la machine")
    assert run("0 3 3 3 3 3 3 0", **paid).returncode == 0 and reached(5)                    # une autre machine entraîne toujours, six essais plus tard
    assert "ne sert à rien pour l'instant" in (work / "journal.log").read_text(encoding="utf-8")
    assert len([c for c in calls() if c.startswith("colab")]) == 1 + 6
    assert run("0 0 0 0 0 0 0 1 1 1 1 1 0", **paid).returncode == 0 and reached(6)          # cinq pannes de suite
    assert "a échoué 5 fois de suite" in (work / "journal.log").read_text(encoding="utf-8")


def test_a_machine_nobody_can_open_repeats_its_failures_where_they_can_be_read(rented, tmp_path):
    """Vu le 2 janvier 2027 sur la première machine Amazon : lancée sans clé ni terminal, elle ne démarrait pas l'entraînement, et rien
    ne disait pourquoi. La boucle n'écrivait que dans son journal, sur un disque que personne ne pouvait ouvrir."""
    run, calls, wait, work = rented
    screen = tmp_path / "console"
    r = run(codes="2 2 2 2 2", STUB_SAYS="Cette machine n'est pas connectée à Hugging Face (HfHubHTTPError).", JARIS_ECRAN=str(screen),
            JARIS_ETEINDRE="1", JARIS_EXTINCTION=f"touch {tmp_path / 'eteinte'}")
    assert r.returncode == 0 and wait("j'arrête d'essayer")
    until = time.time() + 20
    while not (tmp_path / "eteinte").exists() and time.time() < until:          # la boucle tourne en arrière-plan : on lui laisse le temps de finir
        time.sleep(.1)
    assert (tmp_path / "eteinte").exists()
    seen = screen.read_text(encoding="utf-8")
    assert "[jaris] journal : Cette machine n'est pas connectée à Hugging Face (HfHubHTTPError)." in seen      # la raison, dite par l'entraînement
    own = [line for line in seen.splitlines() if not line.startswith("[jaris] journal : ")]                   # ses propres messages, hors rappels du journal
    assert sum(line.startswith("[jaris] L'entraînement s'est arrêté sur un problème (code 2)") for line in own) == 4
    assert sum("a échoué 5 fois de suite (code 2)" in line for line in own) == 1
    assert "J'éteins la machine" in seen and "jeton-d-essai" not in seen                                        # … et jamais le jeton
    journal = (work / "journal.log").read_text(encoding="utf-8")
    assert journal.count("a échoué 5 fois de suite") == 1                       # chaque message une seule fois dans le journal
    # Sans réglage (une machine Vast.ai, qu'on lit depuis son site), rien n'est écrit ailleurs, et le journal reste complet.
    shutil.rmtree(work), screen.unlink()
    r = run(codes="2 0", STUB_SAYS="Un souci passager.")
    assert r.returncode == 0 and wait("L'entraînement s'est arrêté proprement") and not screen.exists()
    assert "Un souci passager." in (work / "journal.log").read_text(encoding="utf-8")


def test_a_fix_pushed_while_it_fails_is_picked_up_without_renting_again(rented, tmp_path):
    """Une machine Amazon mise des heures à obtenir : si l'entraînement échoue sur une erreur du programme, la correction arrive sans la relancer."""
    run, calls, wait, work = rented
    r = run(codes="1 0", STUB_FIX=str(tmp_path / "depot"))
    assert r.returncode == 0 and wait("arrêté proprement")
    log = (work / "journal.log").read_text(encoding="utf-8")
    assert log.index("un problème (code 1)") < log.index("Le programme a été corrigé entre-temps") < log.index("arrêté proprement")
    assert (work / "jaris-WorldModel" / "correction.txt").read_text(encoding="utf-8") == "corrigé\n"
    shutil.rmtree(work)
    r = run(codes="1 0")                                                          # rien de nouveau : il ne le prétend pas
    assert r.returncode == 0 and wait("arrêté proprement") and "corrigé entre-temps" not in (work / "journal.log").read_text(encoding="utf-8")


def test_a_refused_token_is_said_at_once_and_nothing_is_trained(rented, tmp_path):
    """Un jeton mal collé : la machine le dit dès le démarrage, là où on peut le lire, et s'éteint sans attendre cinq essais."""
    run, calls, _, work = rented
    r = run(STUB_BAD_TOKEN="1", JARIS_ETEINDRE="1", JARIS_EXTINCTION=f"touch {tmp_path / 'eteinte'}")
    assert r.returncode == 2 and "[jaris] Hugging Face refuse le jeton de cette machine (HfHubHTTPError)." in r.stdout
    assert (tmp_path / "eteinte").exists() and not any(c.startswith(("colab", "reglage")) for c in calls())
    assert sum(c == "verifier -m jaris.relais --verifier | jeton=oui" for c in calls()) == 3          # trois essais : une coupure du réseau ne l'éteint pas
    r = run()                                                                     # le bon jeton : ce qu'il voit est dit avant de commencer
    assert r.returncode == 0 and "[jaris] Jeton accepté : compte essai, type « write »." in r.stdout
    assert "[jaris] Sauvegarde en ligne : 15.04 % de l'entraînement fait, envoyée par PC." in r.stdout and "jeton-d-essai" not in r.stdout


def test_without_the_setting_the_machine_is_never_turned_off(rented, tmp_path):
    """Sur Vast.ai, c'est la mise en pause qui arrête les frais, et une machine éteinte perdrait sa place : rien ne change pour elle."""
    run, calls, wait, work = rented
    off, seen = tmp_path / "eteindre", tmp_path / "eteinte"
    off.write_text(f'#!/bin/bash\necho "extinction" >> "{seen}"\n', encoding="utf-8")
    off.chmod(0o755)
    assert run(HF_TOKEN=None, JARIS_EXTINCTION=str(off)).returncode == 2
    assert run("3 0", JARIS_EXTINCTION=str(off)).returncode == 0 and wait("arrêté proprement")
    assert not seen.exists() and "J'éteins" not in (work / "journal.log").read_text(encoding="utf-8")
    assert [c for c in calls() if c.startswith("colab")][0].split(" | ")[0].endswith("--tour 2")       # et aucune durée n'est imposée


def test_a_session_can_be_limited_in_hours(rented):
    """JARIS_HEURES : l'entraînement s'arrête proprement au bout de la durée, sa sauvegarde en ligne, pour ne pas dépasser un crédit."""
    run, calls, wait, work = rented
    assert run("1 0", JARIS_HEURES="100").returncode == 0 and wait("arrêté proprement")
    first, second = [c.split(" | ")[0] for c in calls() if c.startswith("colab")]
    assert first.endswith("--tour 2 --heures 99.98") or first.endswith("--tour 2 --heures 100.00")
    assert second.split("--heures ")[1] <= first.split("--heures ")[1]             # après une panne, la durée continue de s'écouler : elle n'est pas rallongée
    assert run("0", JARIS_HEURES="0").returncode == 0 and wait("La durée demandée (0 h) est écoulée")
    assert len([c for c in calls() if c.startswith("colab")]) == 2                 # durée déjà écoulée : aucun entraînement de plus


def test_it_knows_where_pytorch_lives_on_the_usual_rented_images():
    """Vast.ai range PyTorch dans /venv/main, les images « Deep Learning » d'Amazon dans /opt/pytorch, celles de Google dans /opt/conda."""
    script = (ROOT / "vast.sh").read_text(encoding="utf-8")
    where = script.split("${JARIS_PYTHONS:-")[1].split("}; do")[0].replace("\\\n", " ").split()
    assert where[0] == "/venv/main/bin/python" and {"/opt/pytorch/bin/python", "/opt/conda/bin/python", "/opt/conda/envs/pytorch/bin/python", "python3"} <= set(where)

