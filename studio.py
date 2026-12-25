"""Le poste de pilotage de l'entraînement, dans ton navigateur.

    python studio.py

    python studio.py --grand       le grand modèle (jaris/grand.py), entraîné par séances

La page prépare le corpus, démarre et arrête l'entraînement, et montre le temps restant.
Pour le grand modèle, c'est un tableau de bord (web/pilotage.html) : avancement, vitesse, température et
mémoire de la machine, erreur, note à l'examen, et une question à poser au modèle pendant qu'il s'entraîne.
Tout se passe sur ton ordinateur : la page ne parle qu'à ce programme.

    python studio.py --colab       sur une carte prêtée par Google Colab : le même tableau de bord, et l'entraînement
                                   tourne par tours, sa sauvegarde recopiée dans Google Drive (jaris/colab.py)
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jaris.colab import DRIVE
from jaris.machine import Watch
from jaris.prevision import forecast
from jaris.versions import GRAND, following, latest

ROOT = Path(__file__).parent
WEB, MODELS, CORPUS = ROOT / "web", ROOT / "models", ROOT / "data" / "corpus"
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
SIZES = {"petit": "1,5 Go", "moyen": "3 Go", "grand": "5 Go"}          # corpus : ce qu'il faut télécharger
LIVE = ("en cours", "sauvegarde", "textes", "refroidit", "recul")      # ce que dit un entraînement qui tourne
PATIENCE = 180                                                         # secondes d'attente, au plus, pour une réponse du modèle


def tail(path, lines=1):
    """Les dernières lignes d'un journal (une barre de progression réécrit sa ligne avec des retours chariot)."""
    try:
        text = Path(path).read_bytes()[-6000:].decode("utf-8", "replace")
    except OSError:
        return ""
    rows = [r.strip() for r in text.replace("\r", "\n").split("\n") if r.strip()]
    if lines == 1:                                          # l'avancement : pas les avis sans importance
        rows = [r for r in rows if not r.startswith(("Warning:", "warnings.warn"))] or rows
    return "\n".join(rows[-lines:])


class Studio:
    def __init__(self, grand=False, colab=None):
        self.jobs, self.lock, self._pc, self.grand = {}, threading.Lock(), None, grand or bool(colab)
        self.colab = colab                                    # sur une carte prêtée : le dossier sûr (Google Drive) où recopier la sauvegarde
        self.watch, self.asking = Watch(pace=self.pace), threading.Lock()

    def home(self):
        """Le dossier des modèles : celui du programme pour les versions 1 et 2, un dossier fixe du PC pour le grand modèle."""
        return GRAND if self.grand else MODELS

    def alive(self, name):
        job = self.jobs.get(name)
        return job is not None and job.poll() is None

    def launch(self, name, args, log):
        """Lance un programme de Jaris à côté, et garde son journal."""
        with self.lock:
            if self.alive(name):
                return
            log.parent.mkdir(parents=True, exist_ok=True)
            self.jobs[name] = subprocess.Popen([sys.executable, *args], cwd=ROOT, stdout=open(log, "wb"), stderr=subprocess.STDOUT)

    def pc(self):
        """Ce que cet ordinateur peut entraîner (calculé une seule fois)."""
        if self._pc is None:
            import torch
            from jaris.pc import advise, memory
            ok = torch.cuda.is_available()
            self._pc = dict(carte=torch.cuda.get_device_name(0) if ok else None, memoire=round(memory()), taille=advise()[0],
                            nvidia_sans_pytorch=not ok and bool(shutil.which("nvidia-smi")))
        return dict(self._pc, disque=round(shutil.disk_usage(self.home() if self.home().exists() else ROOT).free / 2 ** 30))

    def corpus(self):
        if self.grand:                                        # ses textes arrivent d'Internet pendant l'entraînement
            return dict(en_cours=False, pret=True, flux=True, tailles=SIZES)
        info = CORPUS / "info.json"
        state = dict(en_cours=self.alive("corpus"), pret=info.exists() and not self.alive("corpus"), tailles=SIZES)
        if state["pret"]:
            state["info"] = json.loads(info.read_text(encoding="utf-8"))
        elif "corpus" in self.jobs:
            state["journal"] = tail(ROOT / "data" / "corpus.log", 1 if state["en_cours"] else 12)
            state["erreur"] = not state["en_cours"] and self.jobs["corpus"].returncode != 0
        return state

    def run(self):
        """L'entraînement à montrer : le dernier commencé (en cours, arrêté ou fini)."""
        alive = self.alive("train")
        crashed = not alive and "train" in self.jobs and self.jobs["train"].returncode != 0
        boards = sorted((p for p in MODELS.glob("v*.suivi.json") if p.name.split(".")[0][1:].isdigit()),
                        key=lambda p: int(p.name.split(".")[0][1:]))
        if self.grand:                                        # sur une machine prêtée toute neuve : la sauvegarde qui attend dans le dossier sûr
            boards = [p for p in [GRAND / "commun.suivi.json", *([Path(self.colab) / "commun.suivi.json"] if self.colab else [])] if p.exists()][:1]
        try:
            run = json.loads(boards[-1].read_text(encoding="utf-8"))
        except (IndexError, ValueError):                      # pas encore de suivi : rien de lancé, ou démarrage
            return dict(etat="erreur" if crashed else "aucun", demarre=alive, journal=tail(self.home() / "journal.log", 14) if crashed else "")
        run["version"] = boards[-1].name.split(".")[0]
        run["reprenable"] = (self.home() / f"{run['version']}.suite.pt").exists()
        history = run["historique"]
        run["historique"] = history[-600:] if not self.grand else history[::max(1, len(history) // 600)]      # grand modèle : toute la courbe
        if crashed:
            run["etat"], run["journal"] = "erreur", tail(self.home() / "journal.log", 14)
        elif self.colab and alive and run["etat"] in ("pause", "arrêté", "fini"):     # entre deux tours : la sauvegarde part dans le dossier sûr
            run["etat"] = "copie"
        elif not alive and run["etat"] in LIVE:               # le programme a été coupé sans prévenir
            run["etat"] = "arrêté" if run["reprenable"] else "aucun"
        elif run["etat"] == "textes":                         # grand modèle : il va chercher ses premiers textes
            run["demarre"] = True
        elif run["etat"] == "pause":                          # grand modèle : la séance est finie, pas le plan
            run["etat"] = "arrêté"
        return run

    def pace(self):
        """La vitesse de l'entraînement (jetons par seconde) à noter avec chaque relevé de la machine ; None s'il ne tourne pas."""
        if not self.alive("train"):
            return None
        try:
            board = json.loads((GRAND / "commun.suivi.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return board.get("vitesse") if board.get("etat") == "en cours" else None

    def state(self):
        seen = dict(pc=self.pc(), corpus=self.corpus(), entrainement=self.run(), discussion=self.alive("chat"), maintenant=time.time(),
                    grand=self.grand, dossier=str(GRAND) if self.grand else "")
        if self.grand:                                        # le tableau de bord : la machine maintenant, et sa dernière heure
            run = seen["entrainement"]
            seen.update(machine=self.watch.now, mesures=list(self.watch.past), journal=tail(GRAND / "journal.log", 14),
                        tourne=self.alive("train"), prevision=forecast(run.get("examens"), run.get("prevu_jetons")), pret=bool(self.colab))
        return seen

    def ask(self, text, patience=PATIENCE, sleep=time.sleep):
        """Pose une question au modèle PENDANT qu'il s'entraîne : il répond entre deux corrections (jaris/parle.py)."""
        text = str(text).strip()[:2000]
        if not self.grand or not text:
            return dict(erreur="question vide")
        if not self.alive("train"):
            return dict(erreur="L'entraînement ne tourne pas : utilise « Discuter avec Jaris ».")
        if not self.asking.acquire(blocking=False):
            return dict(erreur="Il répond déjà à une question.")
        try:
            ask, said, mark = GRAND / "commun.question.json", GRAND / "commun.reponse.json", f"{time.time():.3f}"
            said.unlink(missing_ok=True)
            ask.write_text(json.dumps(dict(id=mark, texte=text), ensure_ascii=False), encoding="utf-8")
            until = time.time() + patience
            while time.time() < until and self.alive("train"):
                try:
                    answer = json.loads(said.read_text(encoding="utf-8"))
                    if answer.get("id") == mark:
                        return answer
                except (OSError, ValueError):
                    pass
                sleep(.5)
            ask.unlink(missing_ok=True)                       # pas de réponse : la question ne doit pas ressortir plus tard
            return dict(erreur="Pas de réponse pour l'instant (sauvegarde ou examen en cours ?). Réessaie dans une minute.")
        finally:
            self.asking.release()

    def make_corpus(self, size):
        if size in SIZES:
            self.launch("corpus", ["-m", "jaris.corpus", "--taille", size, "--out", str(CORPUS)], ROOT / "data" / "corpus.log")

    def start(self, hours, power=1.):
        """Démarre un entraînement, ou reprend celui qui a été arrêté."""
        run = self.run()
        if self.colab:                                        # carte prêtée : par tours, la sauvegarde recopiée dans le dossier sûr
            limit = ["--heures", str(hours)] if hours is not None else []
            return self.launch("train", ["-m", "jaris.colab", "--drive", str(self.colab), "--local", str(GRAND), *limit, "--puissance", str(power)],
                               GRAND / "journal.log")
        if self.grand:                                        # il reprend tout seul là où il s'était arrêté
            limit = ["--heures", str(hours)] if hours is not None else []       # séance libre : sans durée, jusqu'à ce qu'on l'arrête
            return self.launch("train", ["-m", "jaris.grand", *limit, "--puissance", str(power), "--out", str(GRAND / "commun.pt")],
                               GRAND / "journal.log")
        if run.get("reprenable") and run["etat"] in ("arrêté", "erreur", "fini"):
            minutes = max(hours * 60, run["minutes"] + 1) if run["etat"] != "fini" else run["minutes"] + hours * 60
            args = ["-m", "jaris.train", "--reprendre", str(MODELS / f"{run['version']}.pt"), "--minutes", str(round(minutes, 1))]
        elif (CORPUS / "info.json").exists():
            args = ["-m", "jaris.train", "--donnees", str(CORPUS), "--heures", str(hours), "--out", str(following())]
        else:
            return
        self.launch("train", args, MODELS / "journal.log")

    def stop(self):
        name = self.run().get("version") or ("commun" if self.grand else None)     # le grand modèle : même avant son premier suivi
        if self.alive("train") and name:
            (self.home() / f"{name}.stop").touch()                   # l'entraînement le voit, sauvegarde et s'arrête

    def talk(self, port):
        model = GRAND / "commun.pt" if self.grand else latest()
        if model and model.exists() and not self.alive("chat") and not self.alive("train"):
            self.launch("chat", ["chat.py", "--sans-navigateur", "--port", str(port), "--modele", str(model)], ROOT / "data" / "discussion.log")

    def close(self):
        self.stop()
        for name in ("corpus", "chat"):
            if self.alive(name):
                self.jobs[name].terminate()
        if self.alive("train"):
            print("J'attends que l'entraînement sauvegarde…")
            try:
                self.jobs["train"].wait(180)
            except subprocess.TimeoutExpired:
                self.jobs["train"].terminate()


def make_handler(studio, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            """Seule cette page peut piloter l'entraînement, pas un autre site ouvert dans le navigateur."""
            if studio.colab:                                  # sur Colab, la page passe par le relais de Google, réservé au compte
                return True                                   # qui a ouvert la machine : son adresse n'est pas « localhost »
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (not origin or origin.removeprefix("http://") in hosts):
                return True
            self.send(403, dict(erreur="accès refusé"))
            return False

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/api/etat":
                return self.send(200, studio.state())
            f = (WEB / (self.path.split("?")[0].lstrip("/") or ("pilotage.html" if studio.grand else "studio.html"))).resolve()
            if f.is_relative_to(WEB.resolve()) and f.is_file() and f.suffix in TYPES:
                return self.send(200, f.read_bytes(), TYPES[f.suffix])
            self.send(404, dict(erreur="introuvable"))

        def do_POST(self):
            if not self.allowed():
                return
            try:
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/corpus":
                    studio.make_corpus(str(q["taille"]))
                elif self.path == "/api/demarrer":
                    free = studio.grand and q.get("heures") is None       # grand modèle : pas de durée = séance libre
                    studio.start(None if free else min(max(float(q["heures"]), .02), 240), min(max(float(q.get("puissance", 1)), .25), 1))
                elif self.path == "/api/arreter":
                    studio.stop()
                elif self.path == "/api/discuter":
                    studio.talk(port + 1)
                elif self.path == "/api/question":
                    return self.send(200, studio.ask(q["texte"]))
                else:
                    return self.send(404, dict(erreur="introuvable"))
            except (ValueError, KeyError, TypeError):
                return self.send(400, dict(erreur="demande incomprise"))
            self.send(200, dict(studio.state(), discussion_adresse=f"http://localhost:{port + 1}"))

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Le poste de pilotage de l'entraînement de Jaris")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--sans-navigateur", action="store_true")
    ap.add_argument("--grand", action="store_true", help="piloter le grand modèle (jaris/grand.py) au lieu de la version 2")
    ap.add_argument("--colab", nargs="?", const=DRIVE, metavar="DOSSIER", help="sur une carte prêtée (Google Colab) : le grand modèle, par tours, "
                    "sa sauvegarde recopiée dans ce dossier (par défaut : JarisModele dans Google Drive)")
    a = ap.parse_args()
    a.grand, a.sans_navigateur = a.grand or bool(a.colab), a.sans_navigateur or bool(a.colab)
    studio = Studio(a.grand, a.colab)
    if a.grand:
        studio.watch.start()                                  # relève la machine toutes les 5 secondes, pour les courbes
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(studio, a.port))
    print(f"Poste de pilotage : http://localhost:{a.port}   (Ctrl+C pour tout arrêter proprement)")
    if not a.sans_navigateur:
        threading.Timer(1, webbrowser.open, [f"http://localhost:{a.port}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.close()


if __name__ == "__main__":
    main()
