"""Entraîner Jaris sur Kaggle : une carte graphique prêtée gratuitement, une trentaine d'heures par semaine, par séances de 12 heures au plus.

Dans un notebook Kaggle (réglages : « Accelerator » sur une carte graphique, « Internet » allumé, et le secret HF_TOKEN dans
« Add-ons », « Secrets »), une seule cellule :

    import urllib.request
    exec(urllib.request.urlopen("https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/kaggle.py").read())

Puis « Save Version », « Save & Run All » : la séance tourne toute seule, navigateur fermé. Elle reprend la sauvegarde gardée
en ligne, entraîne, renvoie la sauvegarde toutes les deux heures, et s'arrête proprement avant la limite des 12 heures.
C'est le script des cartes louées (vast.sh) qui fait le travail : ici on lui donne le jeton, un dossier, et on attend qu'il ait fini,
parce qu'un notebook Kaggle s'arrête dès que sa dernière cellule rend la main.
"""
import os
import subprocess
import time

LINE = "curl -fsSL https://raw.githubusercontent.com/Leo6432/jaris-WorldModel/claude/quirky-noether-c8h8af/vast.sh | bash"
WORK = "/kaggle/temp/jaris"                       # le disque de travail de Kaggle : assez grand pour la sauvegarde, effacé à la fin de la séance
HOURS = "10.5"                                    # d'entraînement : avec le démarrage et les envois, la séance reste sous les 12 heures de Kaggle
BUSY = ["pgrep", "-f", r"vast\.sh --tours|jaris\.colab"]


def token():
    """Le jeton Hugging Face, rangé dans les secrets du notebook."""
    from kaggle_secrets import UserSecretsClient
    return UserSecretsClient().get_secret("HF_TOKEN")


def tell(log, shown, say=print):
    """Montre ce qui s'est ajouté au journal depuis la dernière fois, et renvoie où on en est."""
    try:
        with open(log, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return shown
    if len(text) > shown:
        say(text[shown:].rstrip("\n"))
    return len(text)


def main(run=subprocess.run, sleep=time.sleep, secret=token, say=print, work=WORK):
    try:
        os.environ["HF_TOKEN"] = secret() or ""
    except Exception:
        os.environ["HF_TOKEN"] = ""
    if not os.environ["HF_TOKEN"]:
        say("Il manque le jeton Hugging Face : dans le menu « Add-ons », « Secrets », ajoute un secret nommé HF_TOKEN, coche sa case, puis relance.")
        return 2
    os.environ.update(JARIS_MACHINE="Kaggle", JARIS_TRAVAIL=work)
    os.environ.setdefault("JARIS_HEURES", HOURS)
    os.environ.setdefault("JARIS_TOUR", "2")
    code = run(LINE, shell=True).returncode        # le script dit lui-même ce qui manque (carte graphique, Internet éteint…)
    if code:
        return code
    log = os.path.join(work, "journal.log")
    shown = tell(log, 10 ** 12, lambda *_: None)   # le début du journal vient d'être affiché par le script : on ne le répète pas
    while run(BUSY, capture_output=True).returncode == 0:
        sleep(60)
        shown = tell(log, shown, say)
    tell(log, shown, say)
    return 0


if __name__ == "__main__":
    main()
