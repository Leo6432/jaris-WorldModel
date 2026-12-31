"""Le poste de pilotage de l'entraînement, dans ton navigateur.

    python studio.py

    python studio.py --grand       le grand modèle (jaris/grand.py), entraîné par séances

La page prépare le corpus, démarre et arrête l'entraînement, et montre le temps restant.
Pour le grand modèle, c'est un tableau de bord (web/pilotage.html) : avancement, vitesse, température et
mémoire de la machine, erreur, note à l'examen, et une question à poser au modèle pendant qu'il s'entraîne.
Tout se passe sur ton ordinateur : la page ne parle qu'à ce programme.

    python studio.py --grand --relais     la sauvegarde est aussi gardée en ligne (dépôt privé Hugging Face) : elle
                                   ne peut plus se perdre, et une carte prêtée peut reprendre là où le PC s'arrête

    python studio.py --colab --relais     sur une carte prêtée par Google Colab : le même tableau de bord, l'entraînement
                                   par tours (jaris/colab.py), sa sauvegarde envoyée en ligne (ou, sans --relais,
                                   recopiée dans Google Drive)
"""
import argparse
import importlib.util
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jaris import relais
from jaris.annonce import machine
from jaris.bareme import EXAM, GUESS, OTHERS, QUICK, REFERENCES, gather, merged, past, planned
from jaris.colab import DRIVE
from jaris.machine import Watch
from jaris.prevision import forecast, soon
from jaris.versions import GRAND, NOTE, following, latest

ROOT = Path(__file__).parent
WEB, MODELS, CORPUS = ROOT / "web", ROOT / "models", ROOT / "data" / "corpus"
KNOWN = MODELS                                                         # les examens officiels du grand modèle déjà gardés dans le projet (grand.rapide.json…)
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
SIZES = {"petit": "1,5 Go", "moyen": "3 Go", "grand": "5 Go"}          # corpus : ce qu'il faut télécharger
LIVE = ("en cours", "sauvegarde", "textes", "refroidit", "recul")      # ce que dit un entraînement qui tourne
TALKERS = ("LFM2-700M",)                                               # les modèles de comparaison à qui on peut poser la même question qu'à Jaris
PATIENCE = 180                                                         # secondes d'attente, au plus, pour une réponse du modèle
LEVELS = ("Français", "Compréhension", "Savoir et raisonner", "Code")    # les quatre niveaux de l'examen, dans l'ordre de l'annonce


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


class Voice:
    """Un modèle gardé chargé pour répondre : la dernière sauvegarde de Jaris quand rien ne s'entraîne ici, ou un modèle de comparaison.

    C'est jaris/parle.py, lancé à la première question : il lit une question par ligne et écrit sa réponse. Il est relancé quand
    ce qu'il doit charger a changé (une sauvegarde plus récente), et arrêté dès que la carte graphique doit servir à autre chose.
    """

    def __init__(self, spawn=None):
        self.spawn, self.job, self.stamp, self.lines, self.card = spawn or self.start, None, None, None, {}

    @staticmethod
    def start(args, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        return subprocess.Popen([sys.executable, "-m", "jaris.parle", *args], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=open(log, "wb"), text=True, encoding="utf-8", errors="replace", bufsize=1)

    def alive(self):
        return self.job is not None and self.job.poll() is None

    def stop(self):
        if self.alive():
            self.job.terminate()
        self.job = None

    @staticmethod
    def listen(job, lines):
        """Range dans `lines` chaque ligne écrite par le programme, puis None quand il s'arrête."""
        try:
            for line in job.stdout:
                try:
                    lines.put(json.loads(line))
                except ValueError:
                    pass
        except (OSError, ValueError):
            pass
        lines.put(None)

    def ask(self, args, stamp, log, text, mark, patience):
        """Pose une question au modèle que charge `jaris.parle args`. Renvoie {reponse} ou {erreur}, avec ce qu'on sait de celui qui répond."""
        if self.alive() and stamp != self.stamp:              # une sauvegarde plus récente est arrivée : c'est elle qui doit répondre
            self.stop()
        if not self.alive():
            self.job, self.stamp, self.lines, self.card = self.spawn(args, log), stamp, queue.Queue(), {}
            threading.Thread(target=self.listen, args=(self.job, self.lines), daemon=True).start()
        job, lines, until = self.job, self.lines, time.time() + patience
        try:
            job.stdin.write(json.dumps(dict(id=mark, texte=text), ensure_ascii=False) + "\n")
            job.stdin.flush()
        except (OSError, ValueError):
            self.stop()
            return dict(erreur="Le modèle n'a pas pu être chargé. Repose ta question.")
        while True:
            try:
                got = lines.get(timeout=max(.01, until - time.time()))
            except queue.Empty:                               # il charge encore, ou il écrit une longue réponse : on le laisse finir
                return dict(erreur="Pas encore de réponse : le modèle se charge. Repose ta question dans une minute.")
            if got is None:
                self.job = None
                return dict(erreur=f"Le modèle n'a pas pu répondre : son programme s'est arrêté (voir {log.name}, à côté du modèle).")
            if got.get("pret"):
                self.card = {k: got[k] for k in ("jetons", "minutes", "appareil") if k in got}
            elif got.get("erreur") and got.get("id") in (mark, None):
                return dict(id=mark, erreur=got["erreur"], **self.card)
            elif got.get("id") == mark and got.get("fin"):
                return dict(id=mark, reponse=got.get("reponse", ""), **self.card)


class Studio:
    def __init__(self, grand=False, colab=None, relay=None, away=False):
        self.jobs, self.lock, self._pc, self.grand = {}, threading.Lock(), None, grand or bool(colab or relay or away)
        self.colab = colab                                    # un dossier sûr (Google Drive) où recopier la sauvegarde
        self.relay = relay                                    # ou le dépôt en ligne du relais (jaris/relais.py)
        self.away = away or bool(colab)                       # sur une carte prêtée : tours de 2 heures, page vue à travers le relais de Colab
        self.far = dict(news=None, baton={}, board=None)      # ce qu'on sait de l'autre machine, de la sauvegarde en ligne et de son suivi
        self.watch, self.asking = Watch(pace=self.pace), threading.Lock()
        self.voice = Voice()                                  # le modèle sauvegardé, pour répondre quand rien ne s'entraîne ici
        self.others = {name: (Voice(), threading.Lock()) for name in TALKERS}      # les modèles de comparaison à qui poser la même question
        self.stopped = False                                  # l'examen officiel a été arrêté par un clic, pas par une panne
        self.gathered = 0                                     # la dernière fois qu'on a relu les résultats d'examen gardés en ligne
        self.examining = None                                 # l'examen lancé d'ici : sa sorte (rapide, complet) et pour qui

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
        crashed = not alive and "train" in self.jobs and self.jobs["train"].returncode not in (0, 3)     # 3 : refusé, une autre machine entraîne
        other = relais.busy(machine(), self.far["news"]) if self.relay and not alive else None
        if other:                                             # l'autre machine entraîne : on montre ses chiffres, en direct
            return self.elsewhere(self.far["news"])
        boards = sorted((p for p in MODELS.glob("v*.suivi.json") if p.name.split(".")[0][1:].isdigit()),
                        key=lambda p: int(p.name.split(".")[0][1:]))
        if self.grand:                                        # sur une machine prêtée toute neuve : la sauvegarde qui attend dans le dossier sûr
            boards = [p for p in [GRAND / "commun.suivi.json", *([Path(self.colab) / "commun.suivi.json"] if self.colab else [])] if p.exists()][:1]
        try:
            run = json.loads(boards[-1].read_text(encoding="utf-8"))
        except (IndexError, ValueError):                      # pas encore de suivi : rien de lancé, ou démarrage
            online = self.far["baton"] if self.relay and not crashed else {}
            if online.get("jetons"):                          # machine neuve : la sauvegarde qui attend en ligne (vu chez Léo : la page disait « 0 »
                return dict(etat="copie" if alive else "arrêté", jetons=online["jetons"], prevu_jetons=online.get("prevu_jetons"),      # pendant le téléchargement)
                            avancement=online.get("avancement"), minutes=0, examens=self.seen_exams(), version="commun", reprenable=False, **self.curve())
            return dict(etat="erreur" if crashed else "aucun", demarre=alive, journal=tail(self.home() / "journal.log", 14) if crashed else "")
        run["version"] = boards[-1].name.split(".")[0]
        run["reprenable"] = (self.home() / f"{run['version']}.suite.pt").exists()
        history = run["historique"]
        run["historique"] = history[-600:] if not self.grand else history[::max(1, len(history) // 600)]      # grand modèle : toute la courbe
        if crashed:
            run["etat"], run["journal"] = "erreur", tail(self.home() / "journal.log", 14)
        elif (self.colab or self.relay) and alive and run["etat"] in ("pause", "arrêté", "fini"):     # la sauvegarde voyage (dossier sûr ou dépôt en ligne)
            run["etat"] = "copie"
        elif not alive and run["etat"] in LIVE:               # le programme a été coupé sans prévenir
            run["etat"] = "arrêté" if run["reprenable"] else "aucun"
        elif run["etat"] == "textes":                         # grand modèle : il va chercher ses premiers textes
            run["demarre"] = True
        elif run["etat"] == "pause":                          # grand modèle : la séance est finie, pas le plan
            run["etat"] = "arrêté"
        return self.newer(run) or run

    def newer(self, run):
        """La sauvegarde en ligne, quand elle est plus avancée que celle de cette machine : c'est elle que la page montre.

        Vu chez Léo : après 4,6 % faits sur Colab, son PC affichait toujours les 0,021 % de sa vieille copie, et il a cru
        avoir tout perdu. Au prochain démarrage, cette sauvegarde en ligne est téléchargée ici (jaris/colab.py).
        """
        online = self.far["baton"] if self.relay and not self.alive("train") and run.get("etat") in ("arrêté", "aucun") else {}
        tokens, here = int(online.get("jetons") or 0), int(run.get("jetons") or 0)
        if tokens <= here:
            return None
        news = self.far["news"] or {}
        if abs(int(news.get("jetons") or 0) - tokens) <= tokens // 100:       # l'annonce publique décrit cette sauvegarde : sa note, son erreur
            seen = self.elsewhere(news)
        else:
            seen = dict(prevu_jetons=online.get("prevu_jetons") or run.get("prevu_jetons"), parametres=run.get("parametres"), examens=self.seen_exams(),
                        version="commun", **self.curve())
        seen.update(etat="arrêté", jetons=tokens, avancement=online.get("avancement"), minutes=0, vitesse=None, reste=None, reprenable=True,
                    en_ligne=dict(machine=online.get("machine"), ici=here, prevu_jetons=run.get("prevu_jetons")))
        return seen

    def curve(self):
        """La courbe de l'erreur de l'autre machine, telle qu'elle était à sa dernière sauvegarde en ligne (rien si on ne l'a pas).

        Vu chez Léo : pendant que la carte louée entraînait, son PC disait « la courbe de l'erreur se voit sur la machine qui entraîne ».
        Renvoie aussi `par_heure`, la part du plan lue par heure d'entraînement : la page s'en sert pour zoomer sur les dernières heures.
        """
        board = self.far["board"]
        if not isinstance(board, dict) or not isinstance(board.get("historique"), list):
            return dict(historique=[], controles=[])
        history, checks = board["historique"], [c for c in board.get("controles") or [] if isinstance(c, dict)]
        seen = dict(historique=history[::max(1, len(history) // 600)], controles=checks,
                    courbe=dict(avancement=board.get("avancement"), jetons=board.get("sauve") or board.get("jetons")))
        timed = [c for c in checks if c.get("minutes") and c.get("jetons")]
        planned = max(1, int(board.get("prevu_jetons") or 1))
        if len(timed) >= 2 and timed[-1]["minutes"] > timed[0]["minutes"]:
            far = next((c for c in reversed(timed) if timed[-1]["minutes"] - c["minutes"] >= 60), timed[0])     # sur sa dernière heure au moins
            seen["par_heure"] = 60 * (timed[-1]["jetons"] - far["jetons"]) / planned / (timed[-1]["minutes"] - far["minutes"])
        return seen

    def seen_exams(self):
        """Les notes à l'examen du jour notées dans le suivi gardé en ligne (rien si on ne l'a pas) : pour une machine qui n'a pas ce suivi chez elle."""
        board = self.far["board"]
        found = board.get("examens") if isinstance(board, dict) else None
        return [e for e in found if isinstance(e, dict) and "note" in e and "jetons" in e][-600:] if isinstance(found, list) else []

    def elsewhere(self, news):
        """Ce que l'autre machine dit d'elle dans l'annonce publique, mis sous la forme d'un suivi, pour le montrer tel quel."""
        planned = max(1, int(news.get("prevu_jetons") or 1))
        exams = [dict(jetons=round(float(e["avancement"]) * planned), note=e["note"], niveaux=dict(zip(LEVELS, e["niveaux"])))
                 for e in news.get("examens") or [] if isinstance(e, dict) and "note" in e and len(e.get("niveaux") or []) == len(LEVELS)]
        return dict(etat="ailleurs", machine=news.get("machine"), jetons=news.get("jetons"), prevu_jetons=planned, avancement=news.get("avancement"),
                    parametres=news.get("parametres"), vitesse=news.get("vitesse"), erreur=news.get("erreur"), reste=news.get("reste"), maj=news.get("maj"),
                    examens=exams, version="commun", reprenable=False, **self.curve())

    def hear(self, relay=None):
        """Un coup d'oreille : l'annonce publique (qui entraîne ?) et le témoin de la sauvegarde en ligne. Ne lève jamais."""
        relay = relay or relais.Relay(self.relay, say=lambda line: None)
        try:
            self.far["news"] = relais.news() or self.far["news"]
            self.far["baton"] = relay.state() or self.far["baton"]
        except Exception:                                     # pas d'Internet : on garde ce qu'on savait
            pass
        try:                                                  # le suivi envoyé avec la dernière sauvegarde : la courbe de l'erreur de l'autre machine
            seen = self.far["board"] or {}
            if int(self.far["baton"].get("jetons") or 0) != int(seen.get("sauve") or seen.get("jetons") or -1):
                self.far["board"] = relay.note("commun.suivi.json") or self.far["board"]
        except Exception:
            pass
        try:                                                  # les examens officiels passés sur une autre machine : toutes les 5 minutes, jamais pendant un examen ici
            if not self.alive("examen") and time.time() - self.gathered >= 300:
                self.gathered = time.time()
                gather(relay, self.home(), OTHERS)
                relay.lessons(GRAND)                          # … et les leçons envoyées d'une autre machine (jaris/lecons.py)
        except Exception:
            pass

    def listen(self, every=60):
        def loop():
            while True:
                self.hear()
                time.sleep(every)
        threading.Thread(target=loop, daemon=True).start()

    def lessons(self):
        """Le résumé du cahier de leçons rangé à côté du grand modèle (jaris/lecons.py) : leçons, jetons, en attente. None sans cahier."""
        try:
            seen = json.loads((GRAND / NOTE).read_text(encoding="utf-8"))
            return dict(lecons=int(seen["lecons"]), jetons=int(seen["jetons"]), attente=int(seen.get("attente") or 0)) if seen.get("lecons") else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def references(self):
        """Les modèles connus qui ont passé le même examen que Jaris (jaris/reference.py), du meilleur au moins bon."""
        try:
            seen = json.loads((ROOT / "models" / "references.json").read_text(encoding="utf-8"))
            found = [dict(nom=name.split("/")[-1], parametres=r["parametres"], note=r["note"], niveaux=r["niveaux"]) for name, r in seen.items()]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return []
        return sorted(found, key=lambda r: -r["note"])

    def marks(self, path, name, mode):
        """Ce qu'un fichier de résultat de l'examen officiel dit d'un modèle (None s'il n'existe pas ou n'est pas lisible)."""
        try:
            r = json.loads(Path(path).read_text(encoding="utf-8"))
            tests, model, whole = r["tests"], r.get("modele") or {}, r.get("modele_seul") or {}
            due = [t for c in EXAM for t in c["tests"]]
            done = [t for t in due if tests.get(t, {}).get("principale")]
            left = [t for t in planned(mode == "rapide") if not tests.get(t, {}).get("principale")]      # avec les tests hors note : ce qu'il reste à passer
            return dict(nom=name, jetons=model.get("jetons"), parametres=model.get("parametres"), machine=r.get("machine"),
                        points=whole.get("points"), sur=whole.get("sur"), hasard=whole.get("hasard"), passes=len(done), prevus=len(due), a_faire=len(left),
                        capacites=[dict(nom=c["nom"], poids=c["poids"], points=c.get("points"), hasard=c.get("hasard")) for c in r.get("capacites", []) if "plus_tard" not in c],
                        tests={t: dict(note=x["notes"].get(x["principale"]), hasard=x.get("hasard"), questions=x.get("questions"))
                               for t, x in tests.items() if x.get("principale")})
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def noted(self, entry):
        """Un examen terminé de Jaris, tel que le garde la liste des examens passés : sa note et celle de chaque capacité, sans le détail des tests."""
        caps, chances, graded = entry.get("capacites") or {}, entry.get("hasards") or {}, [c for c in EXAM if c["tests"]]
        count = sum(len(c["tests"]) for c in graded)
        return dict(nom="Jaris", jetons=entry.get("jetons"), parametres=None, machine=entry.get("machine"), points=entry.get("points"), sur=entry.get("sur"),
                    hasard=entry.get("hasard"), passes=count, prevus=count, a_faire=0, tests={},
                    capacites=[dict(nom=c["nom"], poids=c["poids"], points=caps.get(c["nom"]), hasard=chances.get(c["nom"])) for c in graded])

    def official(self):
        """L'examen officiel (jaris/official.py) : ce qui tourne, le temps qu'il reste, et les résultats de Jaris et des modèles de comparaison."""
        home, name = self.home(), "commun" if self.grand else (latest().stem if latest() else "")
        running = self.alive("examen")
        try:
            follow = json.loads((home / "examen.suivi.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            follow = None
        failed = not running and "examen" in self.jobs and not self.stopped and self.jobs["examen"].returncode != 0
        seen = dict(en_cours=running, suivi=follow if running else None, lance=self.examining if running else None, erreur=tail(home / "examen.log", 8) if failed else "",
                    manque=[m for m in ("lm_eval",) if importlib.util.find_spec(m) is None],
                    manque_modeles=[m for m in ("transformers", "accelerate") if importlib.util.find_spec(m) is None],
                    questions=QUICK, total=sum(c["poids"] for c in EXAM if c["tests"]), modeles=list(REFERENCES),
                    minutes={mode: GUESS[("carte" if self.pc()["carte"] else "processeur", mode)] for mode in ("rapide", "complet")}, resultats={})
        whole = seen["total"]
        # Les examens terminés de Jaris : ceux de cette machine, et ceux déjà gardés dans le projet (models/grand.examens.json).
        history = merged(past(home / f"{name}.examens.json"), past(KNOWN / "grand.examens.json") if self.grand else [])
        for mode, kind in (("rapide", "rapide"), ("complet", "officiel")):
            done = [e for e in history if e.get("mode") == mode and e.get("sur") == whole and isinstance(e.get("jetons"), int) and isinstance(e.get("points"), (int, float))]
            mine = self.marks(home / f"{name}.{kind}.json", "Jaris", mode) or (self.noted(max(done, key=lambda e: e["jetons"])) if done else None)
            others = [self.marks(OTHERS / f"{ref}.{kind}.json", ref, mode) for ref in REFERENCES]
            # La courbe : la note de Jaris à chaque examen terminé, au fil de son entraînement (une ligne par sauvegarde).
            curve = {e["jetons"]: e["points"] for e in done}
            if mine and mine["sur"] == whole and isinstance(mine["jetons"], int):
                curve[mine["jetons"]] = mine["points"]        # l'examen affiché en fait partie, même si la liste ne l'a pas (encore)
            seen["resultats"][mode] = dict(jaris=mine, references=[o for o in others if o], courbe=[[tokens, curve[tokens]] for tokens in sorted(curve)])
        return seen

    def exam(self, mode, who):
        """Lance l'examen officiel de Jaris (who = "jaris") ou des modèles de comparaison (who = "modeles"), s'il ne tourne rien d'autre."""
        if mode not in ("rapide", "complet") or who not in ("jaris", "modeles") or self.alive("train") or self.alive("examen"):
            return
        self.hush()                                           # la carte graphique est pour l'examen
        home = self.home()
        target = ["--reference", "toutes"] if who == "modeles" else ["--grand"] if self.grand else []
        if self.relay:                                        # avec le relais : l'examen va d'abord chercher la dernière sauvegarde de Jaris et les
            target += ["--depot", self.relay]                 # résultats déjà gardés en ligne, puis y garde le sien
        self.stopped, self.examining = False, dict(mode=mode, qui=who)
        (home / "examen.suivi.json").unlink(missing_ok=True)
        self.launch("examen", ["-m", "jaris.official", *target, *(["--rapide"] if mode == "rapide" else []), "--suivi", str(home / "examen.suivi.json")],
                    home / "examen.log")

    def stop_exam(self):
        """Arrête l'examen : les tests déjà passés sont gardés, il reprendra au suivant."""
        if self.alive("examen"):
            self.stopped = True
            self.jobs["examen"].terminate()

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
                        tourne=self.alive("train"), parle=(GRAND / "commun.pt").exists() and not self.alive("train") and not self.alive("examen"),
                        autres=list(self.others),
                        prevision=forecast(run.get("examens"), run.get("prevu_jetons")), pret=self.away,
                        relais=dict(en_ligne=self.far["baton"]) if self.relay else None, references=self.references(), bientot=soon(run),
                        officiel=self.official(), lecons=self.lessons(),
                        arret=(GRAND / "commun.stop").exists())      # l'arrêt est demandé, pas encore fait : la page le dit tout de suite
        return seen

    def ask_other(self, who, text, patience=PATIENCE):
        """La même question, posée à un modèle de comparaison (jaris/parle.py --reference) : il se charge à la première question."""
        voice, busy = self.others[who]
        if self.alive("examen"):
            return dict(erreur="L'examen se sert de la carte graphique : repose ta question quand il sera fini.")
        if not busy.acquire(blocking=False):
            return dict(erreur="Il répond déjà à une question.")
        try:
            return voice.ask(["--reference", who], who, GRAND / f"discussion.{who}.log", text, f"{time.time():.3f}", patience)
        finally:
            busy.release()

    def hush(self):
        """Arrête les modèles gardés chargés pour répondre : la carte graphique doit servir à autre chose."""
        for voice in [self.voice] + [v for v, _ in self.others.values()]:
            voice.stop()

    def ask(self, text, who="jaris", patience=PATIENCE, sleep=time.sleep):
        """Pose une question au modèle. Pendant qu'il s'entraîne ici, c'est l'entraînement qui répond, entre deux corrections ;
        sinon, c'est sa dernière sauvegarde sur ce PC, gardée chargée pour ça (Voice). Dans les deux cas : jaris/parle.py."""
        text = str(text).strip()[:2000]
        if not self.grand or not text:
            return dict(erreur="question vide")
        if who in self.others:
            return self.ask_other(who, text, patience)
        if who != "jaris":
            return dict(erreur="Je ne connais pas ce modèle.")
        if not self.asking.acquire(blocking=False):
            return dict(erreur="Il répond déjà à une question.")
        try:
            if not self.alive("train"):
                model = GRAND / "commun.pt"
                if self.alive("examen"):
                    return dict(erreur="L'examen se sert de la carte graphique : repose ta question quand il sera fini.")
                if not model.exists():
                    return dict(erreur="Il n'y a pas encore de modèle sauvegardé sur ce PC.")
                return self.voice.ask(["--modele", str(model)], (str(model), model.stat().st_mtime_ns), GRAND / "discussion.log", text,
                                      f"{time.time():.3f}", patience)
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
        if self.alive("examen"):                              # la carte ne peut pas faire les deux
            return
        self.hush()                                           # la carte graphique est pour l'entraînement
        run = self.run()
        if self.colab or self.relay:                          # la sauvegarde part en lieu sûr : après chaque tour (carte prêtée) ou à l'arrêt (PC)
            where = ["--depot", self.relay] if self.relay else ["--drive", str(self.colab)]
            rounds = [] if self.away else ["--tour", "100000"]
            limit = ["--heures", str(hours)] if hours is not None else []
            return self.launch("train", ["-m", "jaris.colab", *where, "--local", str(GRAND), *rounds, *limit, "--puissance", str(power)],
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
        self.hush()
        for name in ("corpus", "chat", "examen"):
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
            if studio.away:                                   # sur Colab, la page passe par le relais de Google, réservé au compte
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
                elif self.path == "/api/examen":
                    studio.exam(str(q["mode"]), str(q.get("qui", "jaris")))
                elif self.path == "/api/examen/arreter":
                    studio.stop_exam()
                elif self.path == "/api/discuter":
                    studio.talk(port + 1)
                elif self.path == "/api/question":
                    return self.send(200, studio.ask(q["texte"], str(q.get("qui") or "jaris")))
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
    ap.add_argument("--relais", nargs="?", const=relais.REPO, metavar="DÉPÔT", help="garder aussi la sauvegarde en ligne (dépôt privé Hugging Face) : "
                    "elle ne peut plus se perdre, et l'entraînement passe tout seul du PC à une carte prêtée et retour")
    a = ap.parse_args()
    a.grand, a.sans_navigateur = a.grand or bool(a.colab or a.relais), a.sans_navigateur or bool(a.colab)
    studio = Studio(a.grand, None if a.relais else a.colab, a.relais, away=bool(a.colab))
    if a.grand:
        studio.watch.start()                                  # relève la machine toutes les 5 secondes, pour les courbes
    if a.relais:
        studio.listen()                                       # écoute l'autre machine et la sauvegarde en ligne, une fois par minute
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
