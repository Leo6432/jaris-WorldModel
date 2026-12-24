"""Le poste de pilotage (studio.py) : ce qu'il affiche selon l'état de l'entraînement, et qui a le droit de le piloter."""
import http.client
import json
import sys
import threading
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
