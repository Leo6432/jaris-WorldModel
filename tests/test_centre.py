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


def test_the_model_answers_while_a_computer_helps_and_can_be_tried_afterwards(hub, tmp_path, monkeypatch):
    from jaris import parle
    folder = tmp_path / "pc1"
    real, calls, downloads = grand.Engine.step, [], []

    def step(self, *args, **kw):
        calls.append(1)
        if len(calls) == 1:                                   # l'application pose une question pendant un tour
            (folder / "poste.question.json").write_text(json.dumps(dict(id=3, texte="Bonjour ?")), encoding="utf-8")
        return real(self, *args, **kw)

    fetch = poste.Web.download
    monkeypatch.setattr(grand.Engine, "step", step)
    monkeypatch.setattr(poste.Web, "download", lambda self, *a, **k: downloads.append(1) or fetch(self, *a, **k))
    poste.work(options(hub, folder, tours=1, reponse=10), net=FakeNet())
    told = json.loads((folder / "poste.reponse.json").read_text(encoding="utf-8"))
    assert told["id"] == 3 and isinstance(told["reponse"], str) and "erreur" not in told and not (folder / "poste.question.json").exists()
    # Le modèle reçu du centre reste sur le PC avec sa fiche : on peut l'essayer hors entraînement…
    card = json.loads((folder / "modele.json").read_text(encoding="utf-8"))
    assert card["config"] == CONFIG and card["version"] == 0 and len(downloads) == 1
    model, again = parle.packed(folder / "modele.bin")
    assert again == card and isinstance(parle.reply(model, "Bonjour", limit=6), str)
    # … et il n'est pas retéléchargé tant que le centre n'en a pas publié un autre.
    version = hub.status()["version"]
    poste.work(options(hub, folder, tours=1), net=FakeNet())
    assert len(downloads) == (1 if version == 0 else 2)
    tok.use(Path(grand.WORDS).read_text(encoding="utf-8"))


def test_a_round_with_invalid_numbers_is_never_sent(hub, tmp_path, monkeypatch):
    real, calls = grand.Engine.step, []

    def step(self, *args, **kw):
        calls.append(1)
        made = real(self, *args, **kw)
        return [(float("nan"),) + tuple(m[1:]) for m in made] if len(calls) == 1 else made      # le tout premier calcul part en vrille

    monkeypatch.setattr(grand.Engine, "step", step)
    session = poste.work(options(hub, tmp_path / "pc1", tours=3), net=FakeNet())
    assert session["tours"] == 3 and session["gardes"] >= 1                                     # le tour abîmé compte, mais rien n'en est parti
    assert hub.status()["version"] == session["gardes"] <= 2 and hub.centre.refused == 0
    board = json.loads((tmp_path / "pc1" / "poste.suivi.json").read_text(encoding="utf-8"))
    assert board["etat"] == "arrêté"


def test_big_transfers_say_how_far_they_are(hub, tmp_path, monkeypatch):
    seen, write = [], Path.write_text

    def spy(self, text, *a, **k):
        if self.name == "poste.suivi.tmp":
            d = json.loads(text)
            seen.append((d["etat"], d.get("part")))
        return write(self, text, *a, **k)

    monkeypatch.setattr(Path, "write_text", spy)
    poste.work(options(hub, tmp_path / "pc1", tours=1), net=FakeNet())
    states = [s for s, _ in seen]
    assert states[0] == "connexion" and states[-1] == "arrêté" and {"téléchargement", "en cours", "envoi", "attente"} <= set(states)
    assert ("téléchargement", 1.0) in seen and ("envoi", 1.0) in seen                           # le dernier morceau est toujours annoncé
    assert all(0 <= p <= 1 for s, p in seen if s in ("téléchargement", "envoi"))


def test_the_centre_can_start_a_brand_new_model_and_tells_the_common_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(flux, "ROOM", ROOM)
    with pytest.raises(SystemExit, match="Aucun modèle commun"):
        centre.Hub(tmp_path / "absent.pt", tmp_path / "vide", net=FakeNet(), say=lambda line: None)
    monkeypatch.setitem(centre.SIZES, "essai", (32, 2, 2, 32))
    h = centre.Hub(tmp_path / "absent.pt", tmp_path / "neuf", seqs=2, batches=1, net=FakeNet(), say=lambda line: None, size="essai")
    s = h.status()
    assert s["version"] == 0 and s["jetons"] == 0 and s["taille"] == "essai" and s["config"]["vocab"] == 32768 and s["debit"] is None
    assert s["vocabulaire"] == centre.mark(Path(grand.WORDS).read_text(encoding="utf-8"))
    h.save()                                                  # relancé, il reprend ce modèle-là, pas un autre tirage
    again = centre.Hub(tmp_path / "absent.pt", tmp_path / "neuf", seqs=2, batches=1, net=FakeNet(), say=lambda line: None, size="essai")
    assert all(torch.equal(a, b) for a, b in zip(h.centre.model.parameters(), again.centre.model.parameters()))
    # Le débit commun : jetons lus par seconde sur les deux dernières heures, tous les PC ensemble.
    h.marks.clear()
    h.marks.extend([(1000., 0), (1000. + 3 * 3600, 5_000_000), (1000. + 4 * 3600, 41_000_000), (1000. + 5 * 3600, 77_000_000)])
    assert h.flow(now=1000. + 5 * 3600) == 10_000.0           # 72 millions de jetons en 2 heures ; la première heure est trop ancienne
    assert h.flow(now=1000. + 9 * 3600) is None               # plus personne depuis longtemps : on ne sait plus
    tok.use(None)


def test_the_shared_model_is_kept_safe_and_taken_back_after_a_restart(hub, tmp_path):
    from jaris.depot import Depot

    class FakeHub:                                            # le dépôt de modèle de Hugging Face, sans Internet
        def __init__(self):
            self.files, self.calls = {}, []

        def create_repo(self, repo, **k):
            self.calls.append(("create", repo, k["private"]))

        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, **k):
            self.files[path_in_repo] = Path(path_or_fileobj).read_bytes()
            self.calls.append(("upload", path_in_repo))

        def super_squash_history(self, repo, **k):
            self.calls.append(("squash", repo))

        def list_repo_files(self, repo, **k):
            if not self.files:
                raise FileNotFoundError(repo)
            return list(self.files)

        def hf_hub_download(self, repo, name, local_dir, **k):
            (Path(local_dir) / name).write_bytes(self.files[name])

    said, far = [], FakeHub()
    assert Depot("moi/jaris-commun", tmp_path / "ailleurs", api=far, say=said.append).restore() is False       # rien encore à reprendre
    poste.work(options(hub, tmp_path / "pc1", tours=2), net=FakeNet())
    with hub.busy:
        version = hub.centre.version
    safe = Depot("moi/jaris-commun", hub.folder, api=far, say=said.append)
    assert version >= 1 and safe.backup(version) is True and safe.backup(version) is False                   # une seule fois par version
    assert far.calls == [("create", "moi/jaris-commun", True), ("upload", "commun.pt"), ("upload", "etat.json"), ("squash", "moi/jaris-commun")]
    # Le serveur redémarre sur un disque vide : il reprend le modèle, sa version, ses jetons et les morceaux déjà distribués.
    fresh = tmp_path / "disque-neuf"
    assert Depot("moi/jaris-commun", fresh, api=far, say=said.append).restore() is True
    again = centre.Hub(None, fresh, minutes=.008, window=.3, seqs=4, batches=2, planned=10_000_000, net=FakeNet(), say=lambda line: None, size="mini")
    before = hub.status()
    assert (again.centre.version, again.centre.tokens, again.leases) == (version, before["jetons"], hub.leases)
    assert all(torch.equal(a, b) for a, b in zip(hub.centre.model.parameters(), again.centre.model.parameters()))
    assert Depot("moi/jaris-commun", fresh, api=far, say=said.append).restore() is False                      # déjà là : jamais écrasé


def test_the_centre_says_it_is_alive_and_refuses_work_when_its_disk_is_full(hub, monkeypatch):
    status, page = call(hub, "GET", "/")
    assert status == 200 and page["version"] == 0 and page["postes"] == 0 and "serveur commun" in page["jaris"]
    monkeypatch.setattr(centre.shutil, "disk_usage", lambda path: argparse.Namespace(free=1000))
    status, answer = call(hub, "POST", "/travail?version=0&jetons=10&qui=x", b"abc", {"Content-Length": "3"})
    assert status == 503 and answer["recu"] is False and "réessaie plus tard" in answer["pourquoi"]
    assert not list((hub.folder / "travaux").iterdir())


def test_putting_the_server_online_sends_exactly_what_it_needs(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("publier", Path(__file__).parent.parent / "espace" / "publier.py")
    publier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publier)
    calls, sent = [], {}

    class FakeHub:
        def whoami(self):
            return dict(name="Leo_Dupont")

        def create_repo(self, repo, **k):
            calls.append(("create", repo, k["repo_type"], k.get("private", False), k.get("space_sdk")))

        def add_space_variable(self, repo, key, value):
            calls.append(("variable", repo, key, value))

        def upload_folder(self, folder_path, repo_id, **k):
            sent.update({str(p.relative_to(folder_path)).replace("\\", "/"): p.read_bytes() for p in Path(folder_path).rglob("*") if p.is_file()})

    said = []
    url = publier.publish(FakeHub(), "jaris-commun", said.append)
    assert url == "https://leo-dupont-jaris-commun.hf.space" and any(url in line for line in said)
    assert calls == [("create", "Leo_Dupont/jaris-commun-modele", "model", True, None), ("create", "Leo_Dupont/jaris-commun", "space", False, "docker"),
                     ("variable", "Leo_Dupont/jaris-commun", "JARIS_DEPOT", "Leo_Dupont/jaris-commun-modele")]
    assert {"Dockerfile", "README.md", "requirements.txt", "demarre.py", "jaris/centre.py", "jaris/depot.py", "jaris/vocabulaire.json"} <= set(sent)
    # Tout ce que le programme du serveur importe est bien envoyé, et rien n'y parle d'un jeton en clair.
    import re
    modules = {name[len("jaris/"):-3] for name in sent if name.startswith("jaris/") and name.endswith(".py")}
    for name, content in sent.items():
        if name.endswith(".py"):
            text = content.decode("utf-8")
            for wanted in re.findall(r"^\s*from \.(\w+) import", text, re.M) + re.findall(r"^\s*from jaris\.(\w+) import", text, re.M):
                assert wanted in modules, f"{name} importe {wanted}, absent de l'envoi"
            assert not re.search(r"hf_[A-Za-z0-9]{20,}", text)
    assert b"sdk: docker" in sent["README.md"] and b"app_port: 7860" in sent["README.md"] and b"demarre.py" in sent["Dockerfile"]
