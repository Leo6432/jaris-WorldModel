"""Le centre (jaris/centre.py) et les postes (jaris/poste.py) : l'entraînement à plusieurs, par Internet."""
import argparse
import http.client
import json
import threading
from pathlib import Path

import pytest
import torch

from jaris import centre, commun, examen, flux, grand, poste, tokenizer as tok
from jaris.model import Jaris
from test_flux import ROOM, FakeNet

CONFIG = dict(vocab=32768, dim=32, layers=2, heads=2, context=32, horizon=4)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """Un centre sur cette machine, avec un petit modèle, de faux textes et des tours de moins d'une seconde."""
    monkeypatch.setattr(flux, "ROOM", ROOM)
    monkeypatch.setattr(flux, "WORLD_ROWS", 40)
    monkeypatch.setattr(examen, "take", lambda model, device, per: dict(note=12.5, niveaux={"Français": 50., "Code": 0.}, secondes=.01))
    spec = Path(grand.WORDS).read_text(encoding="utf-8")
    tok.use(spec)
    torch.manual_seed(0)
    model = Jaris(**CONFIG)
    grand.save_file(dict(model=model.state_dict(), config=CONFIG, tokenizer=spec, taille="essai", jetons=0), tmp_path / "base.pt")
    h = centre.Hub(tmp_path / "base.pt", tmp_path / "centre", minutes=.008, window=.3, seqs=4, batches=2, planned=10_000_000, net=FakeNet(),
                   say=lambda line: None)
    server = centre.serve(h, 0, "127.0.0.1")
    h.address = f"http://127.0.0.1:{server.server_port}"
    yield h
    server.over = True
    server.shutdown()
    tok.use(None)


def options(hub, folder, **more):
    a = dict(centre=hub.address, dossier=str(folder), methode="classique", heures=None, tours=2, sequences=2, groupe=2, monde=.2, examen=9999,
             questions=5, journal=.2, patience=60, pause=.1, vocabulaire=str(grand.WORDS), puissance=1., chaleur=0)
    return argparse.Namespace(**{**a, **more})


def call(hub, method, path, body=None, headers=None):
    host, port = hub.address.removeprefix("http://").split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=20)
    c.request(method, path, body, headers or {})
    r = c.getresponse()
    data = r.read()
    return r.status, json.loads(data) if r.getheader("Content-Type", "").startswith("application/json") else data


def test_one_computer_trains_the_shared_model(hub, tmp_path):
    before = hub.status()
    assert before["version"] == 0 and before["protocole"] == centre.PROTOCOL and before["vocabulaire"] == centre.mark(tok.NOW.spec)
    session = poste.work(options(hub, tmp_path / "pc1"), net=FakeNet())
    after = hub.status()
    assert session["tours"] == 2 and session["gardes"] >= 1 and session["jetons"] > 0
    assert after["version"] == session["gardes"] and after["jetons"] > 0 and after["erreur"] < before["erreur"] and after["postes"] == 1
    assert after["examens"][0]["note"] == 12.5 and after["examens"][0]["version"] == 0             # il a fait passer l'examen au modèle commun
    board = json.loads((tmp_path / "pc1" / "poste.suivi.json").read_text(encoding="utf-8"))
    assert board["etat"] == "arrêté" and board["tours"] == 2 and board["commun"]["version"] == after["version"]
    me = json.loads((tmp_path / "pc1" / "poste.json").read_text(encoding="utf-8"))
    assert me["tours"] == 2 and me["jetons"] > 0 and len(me["qui"]) == 16
    assert not (tmp_path / "pc1" / "travail.bin").exists() and not list((hub.folder / "travaux").iterdir())
    assert all(n > 0 for n in hub.leases.values())                                              # les textes ont été distribués par le centre


def test_several_computers_work_at_the_same_time(hub, tmp_path):
    before, sessions, errors = hub.status()["erreur"], [], []

    def run(k):
        try:
            sessions.append(poste.work(options(hub, tmp_path / f"pc{k}", tours=3), net=FakeNet()))
        except BaseException as e:                              # un fil qui plante ne doit pas passer inaperçu
            errors.append(e)

    threads = [threading.Thread(target=run, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not errors and len(sessions) == 3 and all(s["tours"] == 3 for s in sessions)
    after = hub.status()
    assert after["version"] >= 1 and after["erreur"] <= before + .002 and after["postes"] == 3
    assert sum(s["gardes"] for s in sessions) >= after["version"]                               # plusieurs travaux fusionnés ensemble font une seule version


def test_the_centre_refuses_what_is_not_honest_work(hub, tmp_path):
    poste.work(options(hub, tmp_path / "honnete", tours=3), net=FakeNet())                      # un modèle qui a déjà un peu appris
    version, weights, tokens = hub.centre.version, hub.centre.weights(), hub.centre.tokens
    assert version >= 1
    assert call(hub, "POST", "/travail?version=0&jetons=100&qui=x", b"n'importe quoi")[1]["recu"] is False
    assert call(hub, "POST", "/travail?version=0&jetons=100&qui=x", b"x", {"Content-Length": str(hub.limit + 1)})[0] == 413
    names = {n: tuple(p.shape) for n, p in hub.centre.model.named_parameters()}
    loud = commun.pack({n: torch.ones(s) for n, s in names.items()})
    status, answer = call(hub, "POST", "/travail?version=0&jetons=100&qui=x", loud)
    assert status == 422 and answer["pourquoi"] == "changement beaucoup trop grand"
    assert call(hub, "POST", "/travail?version=99&jetons=100&qui=x", loud)[1]["pourquoi"] == "prêt inconnu"
    assert call(hub, "POST", "/travail?version=0&jetons=-5&qui=x", loud)[1]["recu"] is False
    quiet = commun.pack({n: torch.randn(s) * .05 for n, s in names.items()})                    # la bonne forme, mais du bruit
    status, answer = call(hub, "POST", f"/travail?version={version}&jetons=100&qui=x", quiet)
    assert status == 200 and answer["recu"]
    for _ in range(200):
        result = call(hub, "GET", f"/travail?ticket={answer['ticket']}")[1]
        if result["etat"] != "attente":
            break
        threading.Event().wait(.1)
    assert result["etat"] == "ecarte" and hub.centre.version == version and hub.centre.tokens == tokens
    assert all(torch.equal(t, hub.centre.weights()[n]) for n, t in weights.items())             # le modèle commun n'a pas bougé d'un nombre
    assert call(hub, "GET", "/travail?ticket=inconnu")[1]["etat"] == "inconnu"
    assert call(hub, "POST", "/examen", json.dumps(dict(version=0, note=250, niveaux={})))[0] == 400
    assert call(hub, "POST", "/morceau", json.dumps(dict(source="ailleurs")))[0] == 400
    assert call(hub, "POST", "/pret", b"x" * 70_000)[0] == 400 and call(hub, "GET", "/autre")[0] == 404
    assert not list((hub.folder / "travaux").iterdir())


def test_the_centre_restarts_where_it_was(hub, tmp_path):
    poste.work(options(hub, tmp_path / "pc1", tours=3), net=FakeNet())
    with hub.busy:                                                                # aucune fusion en cours
        state = hub.status()
    assert state["version"] >= 1
    (tmp_path / "centre" / "etat.json").write_text(json.dumps(dict(version=0, morceaux=hub.leases, examens=state["examens"])), encoding="utf-8")
    # ↑ comme après une coupure entre les deux fichiers : la version écrite avec les poids fait foi
    again = centre.Hub(tmp_path / "base.pt", tmp_path / "centre", minutes=.008, window=.3, seqs=4, batches=2, planned=10_000_000, net=FakeNet(),
                       say=lambda line: None)
    now = again.status()
    assert (now["version"], now["jetons"], now["erreur"]) == (state["version"], state["jetons"], state["erreur"])
    assert again.leases == hub.leases and now["examens"] == state["examens"]
    assert all(torch.equal(t, again.centre.weights()[n]) for n, t in hub.centre.weights().items())


def test_an_outdated_program_is_told_to_update(hub, tmp_path, monkeypatch):
    monkeypatch.setattr(poste, "PROTOCOL", centre.PROTOCOL + 1)
    with pytest.raises(SystemExit, match="mettre Jaris à jour"):
        poste.work(options(hub, tmp_path / "pc1"), net=FakeNet())
