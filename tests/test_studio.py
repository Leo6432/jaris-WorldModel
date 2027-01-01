"""Le poste de pilotage (studio.py) : ce qu'il affiche selon l'état de l'entraînement, et qui a le droit de le piloter."""
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import studio                                                                  # noqa: E402


class Job:
    """Un faux programme lancé : en cours (None), fini (0) ou planté (1)."""

    def __init__(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode


def exam_file(path, total, mode="rapide", tests=None, **model):
    """Un résultat d'examen officiel comme l'écrit jaris/official.py : `total` points sur 65, partagés selon le poids des capacités."""
    from jaris.bareme import EXAM
    names = [t for c in EXAM for t in c["tests"]] if tests is None else tests
    caps = []
    for c in EXAM:
        if not c["tests"]:
            caps.append(dict(nom=c["nom"], poids=c["poids"], plus_tard=c["plus_tard"]))
        elif all(t in names for t in c["tests"]):
            caps.append(dict(nom=c["nom"], poids=c["poids"], points=round(total * c["poids"] / 65, 2), hasard=round(c["poids"] / 10, 2)))
        else:
            caps.append(dict(nom=c["nom"], poids=c["poids"], manque=[t for t in c["tests"] if t not in names]))
    done = [c for c in caps if "points" in c]
    data = dict(tests={t: dict(questions=100, notes={"acc,none": round(total / 65, 4)}, principale="acc,none", hasard=.25, secondes=30) for t in names},
                mode=mode, modele=model, machine="sur la carte graphique (NVIDIA GeForce RTX 3070)", capacites=caps,
                modele_seul=dict(points=round(sum(c["points"] for c in done), 2), sur=sum(c["poids"] for c in done), hasard=round(sum(c["hasard"] for c in done), 2)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


class Running(Job):
    """Un faux examen en cours, qu'on peut arrêter."""

    def __init__(self):
        super().__init__(None)
        self.stopped = False

    def terminate(self):
        self.stopped, self.returncode = True, -15


@pytest.fixture
def desk(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "MODELS", tmp_path / "models")
    monkeypatch.setattr(studio, "CORPUS", tmp_path / "data" / "corpus")
    monkeypatch.setattr(studio, "ROOT", tmp_path)
    studio.MODELS.mkdir()
    s = studio.Studio()
    s._pc = dict(carte=None, memoire=0, taille="mini", nvidia_sans_pytorch=False)
    return s


def board(etat, version="v2", **more):
    data = dict(etat=etat, minutes=30, prevu=120, historique=[[1, 5.0], [2, 4.5]], controles=[], **more)
    (studio.MODELS / f"{version}.suivi.json").write_text(json.dumps(data), encoding="utf-8")


def test_what_the_page_shows(desk):
    assert desk.run()["etat"] == "aucun" and not desk.corpus()["pret"]
    desk.jobs["train"] = Job(None)
    assert desk.run() == dict(etat="aucun", demarre=True, journal="")              # lancé, pas encore de suivi
    board("en cours")
    assert desk.run()["etat"] == "en cours" and desk.run()["version"] == "v2"
    desk.jobs["train"] = Job(0)                                                   # le programme a disparu sans dire « fini »
    assert desk.run()["etat"] == "aucun"                                          # rien de sauvegardé : on repart de zéro
    (studio.MODELS / "v2.suite.pt").touch()
    assert desk.run()["etat"] == "arrêté" and desk.run()["reprenable"]
    board("fini")
    assert desk.run()["etat"] == "fini"
    (studio.MODELS / "journal.log").write_text("ligne 1\nRuntimeError: CUDA out of memory\n", encoding="utf-8")
    desk.jobs["train"] = Job(1)
    assert desk.run()["etat"] == "erreur" and "CUDA out of memory" in desk.run()["journal"]
    board("en cours", version="v10")                                              # v10 vient après v2, pas avant
    assert desk.run()["version"] == "v10"


def test_stop_asks_politely_and_progress_lines_are_read(desk, tmp_path):
    board("en cours")
    desk.stop()
    assert not (studio.MODELS / "v2.stop").exists()                               # rien ne tourne : rien à arrêter
    desk.jobs["train"] = Job(None)
    desk.stop()
    assert (studio.MODELS / "v2.stop").exists()
    log = tmp_path / "j.log"
    log.write_bytes("début\n 10%|#   |\r 55%|#####   |\r 80%|########  |".encode())
    assert studio.tail(log) == "80%|########  |" and studio.tail(tmp_path / "absent.log") == ""
    log.write_text("   Wikipédia : fichier 3 sur 17 (205 Mo)…\nWarning: You are sending unauthenticated requests\n", encoding="utf-8")
    assert studio.tail(log) == "Wikipédia : fichier 3 sur 17 (205 Mo)…" and "Warning" in studio.tail(log, 5)
    studio.CORPUS.mkdir(parents=True)
    (studio.CORPUS / "info.json").write_text(json.dumps(dict(jetons=5, sources={})), encoding="utf-8")
    assert desk.corpus()["pret"] and desk.corpus()["info"]["jetons"] == 5


def test_only_the_page_can_drive(desk):
    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.make_handler(desk, 0))
    server.RequestHandlerClass = studio.make_handler(desk, server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None, headers)
        r = c.getresponse()
        return r.status, r.read().decode()
    try:
        assert "Entraînement de Jaris" in call("GET", "/")[1]
        state = json.loads(call("GET", "/api/etat")[1])
        assert set(state) == {"pc", "corpus", "entrainement", "discussion", "maintenant", "grand", "dossier"} and not state["grand"]
        assert call("POST", "/api/arreter", {}, Origin="https://site-louche.example")[0] == 403
        assert call("GET", "/api/etat", Host="site-louche.example")[0] == 403
        assert call("GET", "/../studio.py")[0] == 404 and call("POST", "/api/autre", {})[0] == 404
        assert call("POST", "/api/demarrer", dict(heures="beaucoup"))[0] == 400
        assert call("POST", "/api/corpus", dict(taille="énorme"))[0] == 200 and "corpus" not in desk.jobs    # taille inconnue : rien n'est lancé
        assert call("POST", "/api/demarrer", dict(heures=2))[0] == 200 and "train" not in desk.jobs          # pas de corpus : rien n'est lancé
    finally:
        server.shutdown()


def test_the_large_model_is_driven_by_sessions(desk, monkeypatch):
    desk.grand, started = True, []
    monkeypatch.setattr(studio, "GRAND", studio.MODELS)                           # son dossier fixe, ici dans le dossier d'essai
    assert desk.home() == studio.GRAND and desk.state()["dossier"] == str(studio.GRAND)
    monkeypatch.setattr(desk, "launch", lambda name, args, log: started.append((name, args)))
    assert desk.corpus()["pret"] and desk.state()["grand"] and desk.run()["etat"] == "aucun"       # pas de corpus à préparer
    desk.start(12)
    assert started[-1][0] == "train" and started[-1][1][:6] == ["-m", "jaris.grand", "--heures", "12", "--puissance", "1.0"]
    desk.start(None)                                                              # séance libre : aucune durée, il tourne jusqu'à l'arrêt
    assert started[-1][1] == ["-m", "jaris.grand", "--puissance", "1.0", "--out", str(studio.GRAND / "commun.pt")]
    desk.start(12, .5)                                                            # ménager la carte graphique
    assert started[-1][1][4:6] == ["--puissance", "0.5"]
    board("en cours", version="v7")                                               # une ancienne version ne compte pas ici
    assert desk.run()["etat"] == "aucun"
    desk.jobs["train"] = Job(None)
    board("textes", version="commun", prevu_jetons=1000, jetons=0)
    assert desk.run()["demarre"] and desk.run()["version"] == "commun"            # il va chercher ses premiers textes
    board("en cours", version="commun", prevu_jetons=1000, jetons=10)
    desk.stop()
    assert (studio.MODELS / "commun.stop").exists()
    (studio.MODELS / "commun.suite.pt").touch()
    board("pause", version="commun", prevu_jetons=1000, jetons=400)               # la séance est finie, pas le plan
    desk.jobs["train"] = Job(0)
    assert desk.run()["etat"] == "arrêté" and desk.run()["reprenable"]
    desk.start(6)                                                                 # reprendre = la même commande
    assert started[-1][1][:4] == ["-m", "jaris.grand", "--heures", "6"] and str(studio.MODELS / "commun.pt") in started[-1][1]
    long = dict(etat="pause", minutes=9, prevu=None, historique=[[i, 5.] for i in range(2000)], controles=[], prevu_jetons=1000, jetons=5)
    (studio.MODELS / "commun.suivi.json").write_text(json.dumps(long), encoding="utf-8")
    shown = desk.run()["historique"]
    assert len(shown) <= 700 and shown[0][0] == 0 and shown[-1][0] > 1900          # toute la courbe, en moins fin
    (studio.MODELS / "commun.pt").touch()
    desk.talk(9000)
    assert started[-1][0] == "chat" and started[-1][1][-2:] == ["--modele", str(studio.MODELS / "commun.pt")]


def test_the_large_model_has_its_dashboard(desk, monkeypatch):
    """Le tableau de bord du grand modèle : sa page, la machine maintenant, sa dernière heure, le journal."""
    desk.grand = True
    monkeypatch.setattr(studio, "GRAND", studio.MODELS)
    desk.watch.read_cards = lambda: [dict(temperature=71.0, utilisation=97.0, memoire_prise=4.6, memoire=8.0, watts=212.0, ventilateur=68.0, nom="carte")]
    desk.watch.read_ram = lambda: dict(prise=12.4, total=63.9)
    (studio.GRAND / "journal.log").write_text("ligne 1\nligne 2\n", encoding="utf-8")
    assert desk.pace() is None                                                    # rien ne tourne : pas de vitesse à noter
    (studio.GRAND / "lecons.json").unlink(missing_ok=True)
    assert desk.state()["lecons"] is None                                         # pas de cahier de leçons : rien à en dire
    (studio.GRAND / "lecons.json").write_text(json.dumps(dict(lecons=4262, jetons=188_568, attente=565)), encoding="utf-8")
    assert desk.state()["lecons"] == dict(lecons=4262, jetons=188_568, attente=565)
    (studio.GRAND / "lecons.json").write_text("abîmé", encoding="utf-8")
    assert desk.state()["lecons"] is None
    (studio.GRAND / "lecons.json").unlink()
    board("en cours", "commun", vitesse=2974, jetons=5, prevu_jetons=10)
    desk.jobs["train"] = Job(None)
    assert desk.pace() == 2974
    desk.watch.look()
    state = desk.state()
    assert state["tourne"] and state["machine"]["cartes"][0]["temperature"] == 71 and state["machine"]["ram"]["total"] == 63.9
    assert state["mesures"][-1][1:5] == [71.0, 97.0, 4.6, 12.4] and state["mesures"][-1][6] == 2974 and state["journal"] == "ligne 1\nligne 2"
    board("refroidit", "commun", vitesse=2974)
    assert desk.pace() is None and desk.run()["etat"] == "refroidit"              # la carte refroidit : pas de vitesse, mais il tourne
    desk.jobs["train"] = Job(0)                                                   # coupé pendant la pause : montré arrêté, pas « en pause chaleur » pour toujours
    assert desk.run()["etat"] == "aucun" and not desk.state()["tourne"]
    (studio.GRAND / "commun.suite.pt").touch()
    assert desk.run()["etat"] == "arrêté"

    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.make_handler(desk, 0))
    server.RequestHandlerClass = studio.make_handler(desk, server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request("GET", "/")
        page = c.getresponse().read().decode()
        assert "tableau de bord" in page and "Température de la carte" in page
        assert "https://" not in page and "http://" not in page.replace("http://localhost", "")       # rien ne vient d'Internet : la page marche hors ligne
    finally:
        server.shutdown()


def test_a_question_can_be_asked_while_it_trains(desk, monkeypatch):
    desk.grand = True
    monkeypatch.setattr(studio, "GRAND", studio.MODELS)
    ask, said = studio.GRAND / "commun.question.json", studio.GRAND / "commun.reponse.json"
    assert desk.ask("  ")["erreur"] == "question vide"
    assert "pas encore de modèle sauvegardé" in desk.ask("Bonjour ?")["erreur"] and not ask.exists()   # à l'arrêt, sans sauvegarde : rien n'est déposé
    desk.jobs["train"] = Job(None)

    def trainer():                                                                # ce que fait jaris/parle.py entre deux corrections
        for _ in range(200):
            if ask.exists():
                q = json.loads(ask.read_text(encoding="utf-8"))
                ask.unlink()
                said.write_text(json.dumps(dict(id=q["id"], reponse=q["texte"].upper(), minutes=3)), encoding="utf-8")
                return
            time.sleep(.02)
    said.write_text(json.dumps(dict(id="ancienne", reponse="vieille réponse")), encoding="utf-8")      # reste d'une autre question
    worker = threading.Thread(target=trainer)
    worker.start()
    got = desk.ask("Bonjour ?", patience=5)
    worker.join()
    assert got["reponse"] == "BONJOUR ?" and got["minutes"] == 3
    naps = []
    late = desk.ask("x" * 5000, "jaris", patience=.2, sleep=lambda s: (naps.append(s), time.sleep(.05)))       # personne ne répond
    assert "Pas de réponse" in late["erreur"] and naps and not ask.exists()       # la question ne ressortira pas plus tard
    desk.asking.acquire()
    assert "déjà" in desk.ask("Encore ?")["erreur"]                               # une question à la fois
    desk.asking.release()


def test_on_a_lent_card_the_same_dashboard_drives_rounds_saved_in_a_safe_folder(desk, monkeypatch, tmp_path):
    """Léo, sur une carte prêtée par Google Colab : « je pourrais avoir l'écran que j'avais sur mon PC ? »"""
    safe = tmp_path / "drive" / "JarisModele"
    safe.mkdir(parents=True)
    desk.grand, desk.colab, desk.away, started = True, str(safe), True, []
    monkeypatch.setattr(studio, "GRAND", studio.MODELS)
    monkeypatch.setattr(desk, "launch", lambda name, args, log: started.append((name, args, log)))
    assert desk.run()["etat"] == "aucun" and desk.state()["pret"]
    (safe / "commun.suivi.json").write_text(json.dumps(dict(etat="pause", minutes=600, historique=[], jetons=5, prevu_jetons=10)), encoding="utf-8")
    assert desk.run()["etat"] == "arrêté" and desk.run()["jetons"] == 5                       # machine neuve : la sauvegarde qui attend dans le dossier sûr
    desk.start(None, .5)
    assert started[-1] == ("train", ["-m", "jaris.colab", "--drive", str(safe), "--local", str(studio.GRAND), "--puissance", "0.5"], studio.GRAND / "journal.log")
    desk.start(6)
    assert started[-1][1][6:] == ["--heures", "6", "--puissance", "1.0"]
    desk.jobs["train"] = Job(None)
    assert desk.run()["etat"] == "copie"                                                      # il tourne, sans entraînement en cours : la sauvegarde voyage
    desk.stop()
    assert (studio.GRAND / "commun.stop").exists()                                            # l'arrêt se demande même entre deux tours
    board("en cours", "commun", jetons=7, prevu_jetons=10)
    assert desk.run()["etat"] == "en cours" and desk.run()["jetons"] == 7                     # le suivi de la machine passe avant celui du dossier sûr
    board("pause", "commun", jetons=8, prevu_jetons=10)
    assert desk.run()["etat"] == "copie"
    desk.jobs["train"] = Job(0)
    assert desk.run()["etat"] == "arrêté"

    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.make_handler(desk, 0))
    server.RequestHandlerClass = studio.make_handler(desk, server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        def call(away):
            desk.away = away
            c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            c.request("GET", "/api/etat", headers=dict(Host="abc-8090-colab.googleusercontent.com", Origin="https://abc-8090-colab.googleusercontent.com"))
            return c.getresponse().status
        assert call(True) == 200 and call(False) == 403                                       # le relais de Colab n'est accepté que dans ce mode
    finally:
        server.shutdown()


def test_with_the_relay_the_pc_sends_its_save_online_and_watches_the_other_machine(desk, monkeypatch):
    """Léo : « je peux soit entraîner moi quand je peux, ou regarder avancer Google Colab », et « que le modèle soit sur Hugging Face pour ne pas le perdre »."""
    desk.grand, desk.relay, started = True, "moi/modele", []
    monkeypatch.setattr(studio, "GRAND", studio.MODELS)
    monkeypatch.setattr(studio, "machine", lambda: "PC")
    monkeypatch.setattr(desk, "launch", lambda name, args, log: started.append(args))
    desk.far["baton"] = dict(jetons=4_227_072, prevu_jetons=19_810_219_520, avancement=.000213, machine="PC", envoi=1)
    waiting = desk.run()                                                          # machine neuve : on voit la sauvegarde qui attend en ligne, pas « 0 »
    assert (waiting["etat"], waiting["jetons"], waiting["avancement"]) == ("arrêté", 4_227_072, .000213)
    desk.jobs["train"] = Job(None)
    assert desk.run()["etat"] == "copie"                                          # … et pendant son téléchargement, que la sauvegarde est en route
    del desk.jobs["train"]
    desk.far["baton"] = {}
    desk.start(None, 1.)                                                          # sur le PC : une seule séance, envoyée en ligne à l'arrêt
    assert started[-1] == ["-m", "jaris.colab", "--depot", "moi/modele", "--local", str(studio.GRAND), "--tour", "100000", "--puissance", "1.0"]
    desk.away = True
    desk.start(4)                                                                 # sur la carte prêtée : des tours de 2 heures
    assert started[-1] == ["-m", "jaris.colab", "--depot", "moi/modele", "--local", str(studio.GRAND), "--heures", "4", "--puissance", "1.0"]
    desk.away = False
    board("arrêté", "commun", jetons=5, prevu_jetons=10)
    desk.jobs["train"] = Job(None)
    assert desk.run()["etat"] == "copie"                                          # il tourne sans entraîner : la sauvegarde part en ligne
    desk.jobs["train"] = Job(3)                                                   # refusé parce que l'autre machine entraîne : ce n'est pas une erreur
    assert desk.run()["etat"] == "arrêté"

    news = dict(modele="Jaris", etat="en cours", machine="Colab", maj=time.time() - 120, jetons=1_690_000_000, prevu_jetons=19_800_000_000, avancement=.0854,
                parametres=990, vitesse=4156, erreur=5.1, reste=72_000, examens=[dict(avancement=.05, note=7.5, niveaux=[10, 8, 7, 5]), dict(note="abîmé")])
    monkeypatch.setattr(studio.relais, "news", lambda: news)
    desk.hear(relay=type("R", (), dict(state=lambda self: dict(jetons=1_600_000_000, avancement=.08, machine="Colab", envoi=1)))())
    far = desk.run()
    assert (far["etat"], far["machine"], far["vitesse"], far["avancement"]) == ("ailleurs", "Colab", 4156, .0854)       # ses chiffres, en direct
    assert far["examens"] == [dict(jetons=990_000_000, note=7.5, niveaux={"Français": 10, "Compréhension": 8, "Savoir et raisonner": 7, "Code": 5})]
    state = desk.state()
    assert state["relais"]["en_ligne"]["machine"] == "Colab" and not state["tourne"] and not state["pret"]
    news["etat"] = "pause"                                                        # elle s'est arrêtée : sa sauvegarde en ligne est plus avancée que celle du PC,
    back = desk.run()                                                             # c'est donc elle que la page montre (Léo a cru avoir perdu ses 4,6 %)
    assert back["etat"] == "arrêté" and back["jetons"] == 1_600_000_000 and back["avancement"] == .08 and back["reprenable"]
    assert back["en_ligne"] == dict(machine="Colab", ici=5, prevu_jetons=10) and back["examens"] == [] and back["prevu_jetons"] == 10
    news["jetons"] = 1_600_000_000                                                # l'annonce publique décrit cette sauvegarde : on montre aussi sa note
    back = desk.run()
    assert back["examens"][0]["note"] == 7.5 and back["erreur"] == 5.1 and back["vitesse"] is None and back["etat"] == "arrêté" and back["prevu_jetons"] == 19_800_000_000
    desk.jobs["train"] = Job(None)                                                # dès que le PC s'y met (il télécharge, puis entraîne), il montre son propre suivi
    assert "en_ligne" not in desk.run()
    del desk.jobs["train"]
    desk.far["baton"] = dict(jetons=5, avancement=.5, machine="PC", envoi=1)       # la sauvegarde du PC est à jour : rien à signaler
    assert desk.run()["jetons"] == 5 and "en_ligne" not in desk.run()
    monkeypatch.setattr(studio.relais, "news", lambda: (_ for _ in ()).throw(OSError("pas d'Internet")))
    desk.hear()                                                                   # sans Internet : on garde ce qu'on savait, sans planter
    assert desk.far["news"] is news

    gathered = []                                                                 # les examens officiels passés sur l'autre machine sont relus de temps en temps
    monkeypatch.setattr(studio.relais, "news", lambda: news)
    monkeypatch.setattr(studio, "gather", lambda relay, home, others: gathered.append((home, others)))
    quiet = type("R", (), dict(state=lambda self: {}))()
    desk.gathered = 0
    desk.hear(relay=quiet)
    desk.hear(relay=quiet)                                                        # pas à chaque coup d'oreille : toutes les 5 minutes
    assert gathered == [(studio.GRAND, studio.OTHERS)]
    desk.gathered = 0
    desk.jobs["examen"] = Job(None)                                               # jamais pendant un examen ici : il écrit ces fichiers
    desk.hear(relay=quiet)
    assert len(gathered) == 1
    desk.jobs["examen"] = Job(0)
    monkeypatch.setattr(studio, "gather", lambda *a: (_ for _ in ()).throw(OSError("pas d'Internet")))
    desk.hear(relay=quiet)                                                        # et une panne ne casse rien


def test_the_official_exam_is_launched_followed_and_compared(desk, monkeypatch, tmp_path):
    """L'examen officiel dans le tableau de bord : rapide ou complet, pour Jaris ou pour les modèles de comparaison (une seule fois chacun)."""
    desk.grand = True
    monkeypatch.setattr(studio, "GRAND", studio.MODELS)
    monkeypatch.setattr(studio, "OTHERS", tmp_path / "autres")
    monkeypatch.setattr(studio, "KNOWN", tmp_path / "connus")
    desk.launched = []
    monkeypatch.setattr(desk, "launch", lambda name, args, log: desk.launched.append((name, args, log)))
    seen = desk.official()
    assert not seen["en_cours"] and seen["suivi"] is None and seen["lance"] is None and seen["erreur"] == ""
    assert seen["resultats"] == dict(rapide=dict(jaris=None, references=[], courbe=[]), complet=dict(jaris=None, references=[], courbe=[]))
    assert seen["total"] == 65 and seen["questions"] == 100 and seen["modeles"] == ["LFM2-700M", "Qwen3.5-0.8B", "Mistral-7B"]
    assert seen["minutes"] == dict(rapide=120, complet=720)                         # sans carte graphique : un ordre de grandeur
    desk._pc["carte"] = "NVIDIA GeForce RTX 3070"
    assert desk.official()["minutes"] == dict(rapide=10, complet=60) and "officiel" in desk.state()

    exam_file(studio.GRAND / "commun.rapide.json", 26, jetons=911_114_240, taille="milliard")
    exam_file(studio.OTHERS / "LFM2-700M.rapide.json", 39, nom="LFM2-700M", parametres=742_489_344)
    exam_file(studio.OTHERS / "Qwen3.5-0.8B.officiel.json", 32.5, mode="complet", nom="Qwen3.5-0.8B", parametres=752_393_024)
    exam_file(studio.OTHERS / "Qwen3-0.6B.rapide.json", 30, nom="Qwen3-0.6B", parametres=596_049_920)      # un modèle retiré de la liste : son fichier ne compte plus
    (studio.OTHERS / "Qwen3.5-0.8B.rapide.json").write_text("{pas du json", encoding="utf-8")       # un fichier abîmé ne casse pas la page
    seen = desk.official()["resultats"]
    mine = seen["rapide"]["jaris"]
    assert mine["nom"] == "Jaris" and mine["points"] == 26 and mine["sur"] == 65 and mine["jetons"] == 911_114_240 and mine["passes"] == mine["prevus"] == 18
    assert mine["a_faire"] == 1                                                    # les 18 tests notés sont passés ; il reste le test de maths, hors note
    assert [(c["nom"], c["poids"], c["points"]) for c in mine["capacites"]] == [("Parler français", 15, 6), ("Comprendre les consignes", 15, 6), ("Coder", 20, 8), ("Raisonner", 15, 6)]
    assert mine["tests"]["ifeval"] == dict(note=.4, hasard=.25, questions=100)
    assert [(r["nom"], r["points"], r["parametres"]) for r in seen["rapide"]["references"]] == [("LFM2-700M", 39, 742_489_344)]
    assert [r["nom"] for r in seen["complet"]["references"]] == ["Qwen3.5-0.8B"] and seen["complet"]["jaris"] is None
    exam_file(studio.GRAND / "commun.officiel.json", 26, mode="complet", tests=["french_bench_grammar", "french_bench_arc_challenge", "global_mmlu_fr"], jetons=5)
    part = desk.official()["resultats"]["complet"]["jaris"]                          # un examen pas fini : seulement les capacités complètes
    assert part["passes"] == 3 and part["sur"] == 15 and [c["points"] for c in part["capacites"]] == [None, None, None, 6]
    assert desk.official()["resultats"]["rapide"]["courbe"] == [[911_114_240, 26]] and desk.official()["resultats"]["complet"]["courbe"] == []     # un examen fini : un point
    (studio.GRAND / "commun.examens.json").write_text(json.dumps([dict(mode="rapide", jetons=400_000_000, points=14.5, sur=65), dict(mode="rapide", jetons=911_114_240, points=25, sur=65),
                                                                  dict(mode="complet", jetons=400_000_000, points=13.9, sur=65), dict(mode="rapide", jetons=5, points=3, sur=15), "abîmé"]), encoding="utf-8")
    seen = desk.official()["resultats"]                                            # la courbe : chaque examen terminé, dans l'ordre de l'entraînement ; l'examen affiché fait foi
    assert seen["rapide"]["courbe"] == [[400_000_000, 14.5], [911_114_240, 26]] and seen["complet"]["courbe"] == [[400_000_000, 13.9]]
    (studio.GRAND / "commun.officiel.json").unlink()                                # plus de fichier de résultat ici : la note vient de la liste des examens terminés
    noted = desk.official()["resultats"]["complet"]["jaris"]
    assert noted["points"] == 13.9 and noted["jetons"] == 400_000_000 and noted["tests"] == {} and noted["a_faire"] == 0 and noted["passes"] == noted["prevus"] == 18
    (studio.KNOWN / "grand.examens.json").parent.mkdir(parents=True, exist_ok=True)   # … y compris ceux déjà gardés dans le projet (les notes relevées par Léo)
    (studio.KNOWN / "grand.examens.json").write_text(json.dumps([dict(mode="complet", jetons=911_114_240, points=8.4, sur=65, hasard=6.84, capacites={"Coder": 0.0, "Raisonner": 3.2},
                                                                     hasards={"Raisonner": 3.76})]), encoding="utf-8")
    seen = desk.official()["resultats"]["complet"]
    assert seen["jaris"]["points"] == 8.4 and seen["jaris"]["jetons"] == 911_114_240 and seen["courbe"] == [[400_000_000, 13.9], [911_114_240, 8.4]]
    assert [(c["nom"], c["points"], c["hasard"]) for c in seen["jaris"]["capacites"]][2:] == [("Coder", 0.0, None), ("Raisonner", 3.2, 3.76)]
    assert desk.official()["resultats"]["rapide"]["jaris"]["points"] == 26          # l'examen rapide, lui, a son fichier : il fait foi

    desk.exam("rapide", "jaris")
    name, args, log = desk.launched[-1]
    follow = str(studio.GRAND / "examen.suivi.json")
    assert name == "examen" and args == ["-m", "jaris.official", "--grand", "--rapide", "--suivi", follow] and log == studio.GRAND / "examen.log"
    desk.exam("complet", "modeles")                                                # les modèles de comparaison passent les deux examens, une fois chacun
    assert desk.launched[-1][1] == ["-m", "jaris.official", "--reference", "toutes", "--suivi", follow] and desk.examining == dict(mode="complet", qui="modeles")
    desk.relay = "moi/modele"                                                      # avec le relais : l'examen va d'abord chercher la dernière sauvegarde en ligne
    desk.exam("rapide", "jaris")
    assert desk.launched[-1][1] == ["-m", "jaris.official", "--grand", "--depot", "moi/modele", "--rapide", "--suivi", follow]
    desk.exam("rapide", "modeles")                                                 # … et les modèles déjà mesurés sur une autre machine ne le sont pas deux fois
    assert desk.launched[-1][1] == ["-m", "jaris.official", "--reference", "toutes", "--depot", "moi/modele", "--rapide", "--suivi", follow]
    desk.relay = None
    count = len(desk.launched)
    desk.exam("moyen", "jaris")
    desk.exam("rapide", "tout le monde")
    desk.jobs["train"] = Job(None)                                                 # pendant l'entraînement : la carte ne peut pas faire les deux
    desk.exam("rapide", "jaris")
    assert len(desk.launched) == count
    desk.jobs["train"] = Job(0)

    job = desk.jobs["examen"] = Running()
    (studio.GRAND / "examen.suivi.json").write_text(json.dumps(dict(etat="en cours", qui="Jaris", mode="rapide", test="ifeval", numero=14, sur=20, part=.62, reste=240, maj=1)), encoding="utf-8")
    seen = desk.official()
    assert seen["en_cours"] and seen["suivi"]["reste"] == 240 and seen["suivi"]["test"] == "ifeval" and seen["erreur"] == "" and seen["lance"] == desk.examining
    desk.exam("rapide", "jaris")                                                   # un seul examen à la fois…
    desk.start(2)                                                                  # … et pas d'entraînement pendant l'examen
    assert len(desk.launched) == count
    desk.stop_exam()
    assert job.stopped and not desk.official()["en_cours"] and desk.official()["erreur"] == "" and desk.official()["suivi"] is None      # arrêté par un clic : pas une panne
    desk.exam("rapide", "jaris")
    assert len(desk.launched) == count + 1 and not desk.stopped
    desk.jobs["examen"] = Job(1)                                                   # planté : la page montre la fin de son journal
    (studio.GRAND / "examen.log").write_text("Traceback\nModuleNotFoundError: No module named 'lm_eval'\n", encoding="utf-8")
    assert "No module named 'lm_eval'" in desk.official()["erreur"]
    real = studio.importlib.util.find_spec
    monkeypatch.setattr(studio.importlib.util, "find_spec", lambda name, *more: None if name in ("lm_eval", "transformers", "accelerate") else real(name, *more))
    assert desk.official()["manque"] == ["lm_eval"] and desk.official()["manque_modeles"] == ["transformers", "accelerate"]

    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.make_handler(desk, 0))
    server.RequestHandlerClass = studio.make_handler(desk, server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        desk.jobs.pop("examen")
        for body, wanted in ((dict(mode="complet"), ["-m", "jaris.official", "--grand", "--suivi", follow]), (dict(mode="rapide", qui="modeles"), ["-m", "jaris.official", "--reference", "toutes", "--rapide", "--suivi", follow])):
            c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
            c.request("POST", "/api/examen", json.dumps(body))
            got = json.loads(c.getresponse().read())
            assert "officiel" in got and desk.launched[-1][1] == wanted
        job = desk.jobs["examen"] = Running()
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request("POST", "/api/examen/arreter", "{}")
        assert c.getresponse().status == 200 and job.stopped
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        c.request("POST", "/api/examen", json.dumps(dict(qui="jaris")))               # sans dire lequel : demande incomprise
        assert c.getresponse().status == 400
    finally:
        server.shutdown()


ECHO = """
import json, sys
print(json.dumps(dict(pret=True, appareil="essai", jetons=123, minutes=4)), flush=True)
for line in sys.stdin:
    q = json.loads(line)
    if q["texte"] == "plante":
        sys.exit(3)
    if q["texte"] == "tarde":
        import time; time.sleep(1.5)
    print(json.dumps(dict(id=q["id"], morceau="x")), flush=True)
    print(json.dumps(dict(id=q["id"], fin=True, reponse=NAME + " : " + q["texte"].upper())), flush=True)
"""


def voices(desk, tmp_path):
    """Remplace les programmes qui répondent (jaris/parle.py) par un petit programme qui répète la question en majuscules."""
    started = []

    def spawn(args, log):
        started.append(list(args))
        name = args[1] if args[0] == "--reference" else "Jaris"
        return subprocess.Popen([sys.executable, "-c", f"NAME = {name!r}" + ECHO], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)

    desk.voice = studio.Voice(spawn)
    desk.others = {name: (studio.Voice(spawn), threading.Lock()) for name in studio.TALKERS}
    return started


def test_jaris_answers_from_its_last_save_when_nothing_trains_here(desk, tmp_path, monkeypatch):
    """Léo : « tu ne peux pas faire en sorte que dans le truc d'entraînement on puisse parler à Jaris sans entraîner ? »"""
    desk.grand = True
    monkeypatch.setattr(studio, "GRAND", tmp_path)
    started = voices(desk, tmp_path)
    assert "pas encore de modèle sauvegardé" in desk.ask("Bonjour ?")["erreur"] and started == []
    model = tmp_path / "commun.pt"
    model.write_text("la sauvegarde", encoding="utf-8")
    assert desk.state()["parle"] is True and desk.state()["autres"] == ["LFM2-700M"]
    got = desk.ask("Bonjour ?", patience=20)
    assert got["reponse"] == "Jaris : BONJOUR ?" and got["jetons"] == 123 and got["minutes"] == 4       # avec ce qu'on sait de la sauvegarde qui répond
    assert started == [["--modele", str(model)]]
    assert desk.ask("Et là ?", patience=20)["reponse"] == "Jaris : ET LÀ ?" and len(started) == 1       # il reste chargé : la suite est immédiate
    first = desk.voice.job
    later = model.stat().st_mtime_ns + 5_000_000_000
    os.utime(model, ns=(later, later))                                                         # une sauvegarde plus récente est arrivée
    assert desk.ask("Encore ?", patience=20)["reponse"] == "Jaris : ENCORE ?" and len(started) == 2      # … c'est elle qui répond
    first.wait(10)
    assert first.poll() is not None and desk.voice.alive()
    late = desk.ask("tarde", patience=.3)                                                          # trop long : on le dit, sans tuer le programme
    assert "Pas encore de réponse" in late["erreur"] and desk.voice.alive()
    assert desk.ask("Après ?", patience=20)["reponse"] == "Jaris : APRÈS ?" and len(started) == 2     # la réponse en retard n'est pas prise pour celle-ci
    assert "s'est arrêté" in desk.ask("plante", patience=20)["erreur"] and not desk.voice.alive()
    assert desk.ask("Reviens ?", patience=20)["reponse"] == "Jaris : REVIENS ?" and len(started) == 3    # relancé à la question suivante

    desk.jobs["examen"] = Job(None)                                                               # un examen tourne : la carte est prise
    assert "L'examen se sert de la carte graphique" in desk.ask("Bonjour ?")["erreur"] and desk.state()["parle"] is False
    del desk.jobs["examen"]
    desk.launched = []
    monkeypatch.setattr(desk, "launch", lambda name, args, log: desk.launched.append(name))
    desk.start(1)                                                                                  # un entraînement démarre : la carte est pour lui
    assert desk.launched == ["train"] and not desk.voice.alive()


def test_the_same_question_goes_to_a_comparison_model(desk, tmp_path, monkeypatch):
    """Léo : « fais une case en bas, parler aux IA, pour pouvoir parler avec Jaris et LFM2-700M »."""
    desk.grand = True
    monkeypatch.setattr(studio, "GRAND", tmp_path)
    started = voices(desk, tmp_path)
    assert desk.ask("Bonjour ?", "LFM2-700M", patience=20)["reponse"] == "LFM2-700M : BONJOUR ?"   # même sans sauvegarde de Jaris sur ce PC
    assert started == [["--reference", "LFM2-700M"]]
    (tmp_path / "commun.pt").write_text("la sauvegarde", encoding="utf-8")
    answers = {}
    both = [threading.Thread(target=lambda who=who: answers.update({who: desk.ask("tarde", who, patience=20)})) for who in ("jaris", "LFM2-700M")]
    for t in both:
        t.start()
    for t in both:
        t.join()
    assert answers["jaris"]["reponse"] == "Jaris : TARDE" and answers["LFM2-700M"]["reponse"] == "LFM2-700M : TARDE"      # les deux en même temps
    assert len(started) == 2 and "ne connais pas" in desk.ask("Bonjour ?", "un inconnu")["erreur"]  # un nom inconnu : personne ne répond à sa place
    voice, busy = desk.others["LFM2-700M"]
    busy.acquire()
    assert "déjà" in desk.ask("Encore ?", "LFM2-700M")["erreur"]
    busy.release()
    desk.jobs["examen"] = Job(None)
    assert "L'examen se sert de la carte graphique" in desk.ask("Bonjour ?", "LFM2-700M")["erreur"]
    del desk.jobs["examen"]
    desk.close()                                                                                   # en quittant : plus rien ne reste chargé
    assert not voice.alive() and not desk.voice.alive()


def test_the_board_sent_with_the_online_save_is_fetched_once_per_save(desk):
    """La courbe de l'erreur de l'autre machine : son suivi voyage avec la sauvegarde en ligne, on le relit quand la sauvegarde a changé."""
    desk.grand, desk.relay, asked = True, "moi/modele", []

    class Online:
        tokens = 1000

        def state(self):
            return dict(jetons=self.tokens, avancement=.1, machine="Vast.ai", envoi=1)

        def note(self, name):
            asked.append(name)
            return dict(sauve=self.tokens, jetons=self.tokens + 7, avancement=.1, prevu_jetons=10_000, historique=[[1, 5.], [2, 4.5]],
                        controles=[dict(minutes=1, jetons=400, erreur=5.2), dict(minutes=121, jetons=1000, erreur=4.8)])

    far = Online()
    desk.hear(relay=far)
    assert asked == ["commun.suivi.json"] and desk.far["board"]["sauve"] == 1000
    desk.hear(relay=far)
    assert len(asked) == 1                                                        # la même sauvegarde : pas de nouveau téléchargement
    far.tokens = 2000
    desk.hear(relay=far)
    assert len(asked) == 2 and desk.far["board"]["sauve"] == 2000                  # une nouvelle sauvegarde : son suivi est relu
    seen = desk.curve()
    assert seen["historique"] == [[1, 5.], [2, 4.5]] and len(seen["controles"]) == 2 and seen["courbe"] == dict(avancement=.1, jetons=2000)
    assert seen["par_heure"] == pytest.approx(60 * 600 / 10_000 / 120)             # ce qu'elle lit du plan en une heure, d'après ses contrôles
    desk.hear(relay=type("R", (), dict(state=lambda self: dict(jetons=3000)))())   # un relais sans petits fichiers : on garde ce qu'on savait
    assert desk.far["board"]["sauve"] == 2000
    assert desk.seen_exams() == []                                                      # ce faux suivi n'a pas d'examens
    desk.far["board"]["examens"] = [dict(minutes=5, jetons=900, note=41.5, niveaux={}), "abîmé", dict(note=3)]
    assert desk.seen_exams() == [dict(minutes=5, jetons=900, note=41.5, niveaux={})]    # ses notes à l'examen du jour, pour un PC qui n'a pas ce suivi
    desk.far["board"] = dict(historique="abîmé")
    assert desk.curve() == dict(historique=[], controles=[]) and desk.seen_exams() == []

