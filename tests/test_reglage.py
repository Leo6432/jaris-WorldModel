"""L'essai de réglage (jaris/reglage.py) : plusieurs façons d'apprendre, essayées sur la vraie sauvegarde avant de continuer."""
import hashlib
import json

import numpy as np
import pytest
import torch

from jaris import flux, grand, reglage, relais, tokenizer as tok
from test_flux import ROOM, FakeNet, options


class Online:
    """Un faux relais : les petits fichiers gardés en ligne, et rien d'autre."""

    def __init__(self, **notes):
        self.notes, self.posts, self.down = {name: json.dumps(data) for name, data in notes.items()}, [], False

    def note(self, name):
        return json.loads(self.notes[name]) if name in self.notes else None

    def post(self, name, data):
        if self.down:
            raise ConnectionError("pas d'Internet")
        self.notes[name] = json.dumps(data)
        self.posts.append(name)

    def state(self):
        return {}


@pytest.fixture
def save(tmp_path, monkeypatch):
    """Une petite sauvegarde, comme en laisse l'entraînement : 2 textes par calcul, 2 calculs par correction."""
    monkeypatch.setattr(flux, "ROOM", ROOM)
    monkeypatch.setattr(flux, "ROUNDS", 3)                   # les faux fichiers de pages web se relisent sans attendre le passage suivant
    real, steps = grand.Engine.step, []

    def step(self, *args, **kw):                             # arrêté après 6 corrections : 768 jetons lus sur les 3 072 du plan
        steps.append(1)
        if len(steps) == 6:
            (tmp_path / "commun.stop").write_text("", encoding="utf-8")
        return real(self, *args, **kw)

    monkeypatch.setattr(grand.Engine, "step", step)
    grand.train(options(tmp_path, jetons=3072, lr=1e-3), net=FakeNet())
    monkeypatch.setattr(grand.Engine, "step", real)
    yield tmp_path
    tok.use(None)


def prints(folder):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ("commun.pt", "commun.suite.pt", "flux/flux.npz", "flux/controle.npy")}


def watched(monkeypatch):
    """Note le réglage de chaque correction faite pendant l'essai."""
    real, calls = reglage.Engine.step, []

    def step(self, batch, group, speed, world=.2, calm=None):
        calls.append((group, speed))
        return real(self, batch, group, speed, world, calm)

    monkeypatch.setattr(reglage.Engine, "step", step)
    return calls


def test_without_a_request_nothing_is_tried(tmp_path):
    said = []
    assert reglage.main(["--local", str(tmp_path)], relay=Online(), say=said.append) == 0 and said == []
    done = Online(**{reglage.ASK: dict(id="a"), reglage.ANSWER: dict(id="a", fini=True, essais=[])})
    assert reglage.main(["--local", str(tmp_path)], relay=done, say=said.append) == 0 and said == [] and done.posts == []
    assert reglage.main(["--local", str(tmp_path)], relay=Online(**{reglage.ASK: dict(id="a")}), say=said.append) == 0      # demandé, mais pas de sauvegarde ici
    assert "Pas de sauvegarde" in said[-1] and not (tmp_path / "essai").exists()


def test_each_setting_starts_from_the_same_save_and_reads_the_same_texts(save, monkeypatch):
    """Ce que Léo a accepté le 29 décembre 2026 : quatre réglages, chacun depuis la sauvegarde, sur les mêmes textes jamais lus."""
    before, calls, said = prints(save), watched(monkeypatch), []
    online = Online(**{reglage.ASK: dict(id="a", jetons=4096, frais=20)})
    assert reglage.main(["--local", str(save)], relay=online, net=FakeNet(), say=said.append) == 0
    assert prints(save) == before                                                                  # rien n'est gardé des essais : la sauvegarde n'a pas bougé
    result = online.note(reglage.ANSWER)
    arms = result["essais"]
    assert result["id"] == "a" and result["fini"] and [a["nom"] for a in arms] == [a["nom"] for a in reglage.ARMS] and all(a["fini"] for a in arms)
    assert online.posts == [reglage.ANSWER] * 5                                                    # envoyé après chaque réglage, puis à la fin
    assert result["sauvegarde"] == dict(jetons=768, avancement=.25) and result["reglage"]["methode"] == "deporte" and result["reglage"]["correction"] == 4
    # les corrections de départ lisent 4 textes : 4, puis 4 fois et 8 fois plus, puis 4 avec une vitesse divisée par 3
    assert [a["textes_par_correction"] for a in arms] == [4, 16, 32, 4] and [a["etapes"] for a in arms] == [32, 8, 4, 32]
    assert all(a["jetons"] == 4096 == result["textes"]["jetons"] for a in arms) and result["textes"]["fenetres"] == 128
    groups = [g for g, _ in calls]
    assert groups == [2] * 32 + [8] * 8 + [16] * 4 + [2] * 32
    speeds = [s for _, s in calls]
    assert speeds[:32] == pytest.approx([3 * s for s in speeds[-32:]]) and speeds[0] == pytest.approx(grand.rate(1e-3, 768, 3072))      # la suite du plan, là où il en était
    assert arms[3]["vitesse"] == pytest.approx(1e-3 / 3) and arms[0]["vitesse"] == 1e-3
    # chaque réglage part du même modèle : sa première mesure est la même ; ensuite ils divergent
    first = [a["mesures"][0] for a in arms]
    assert all(m == first[0] for m in first) and first[0]["jetons"] == 0 and len({a["mesures"][-1]["frais"] for a in arms}) == 4
    assert all([m["jetons"] for m in a["mesures"]] == [0, 1024, 2048, 3072, 4096] for a in arms)
    names = {"jetons", "controle", "controle_128", "frais"} | {f"frais.{s}" for s in flux.PARTS}
    assert all(set(m) == names and all(v > 0 for v in m.values() if v) for a in arms for m in a["mesures"])
    assert result["textes"]["mesure"]["controle_128"] == 128 and sum(v for k, v in result["textes"]["mesure"].items() if k.startswith("frais.")) in range(18, 24)
    assert "corrections 8 fois plus grosses" in said[-1] and "textes frais" in said[-1]
    assert json.loads((save / "essai" / "reglage.json").read_text(encoding="utf-8")) == result

    again = Online(**{reglage.ASK: dict(id="b", jetons=4096, frais=20)})                           # refait : les mêmes textes, les mêmes nombres
    assert reglage.main(["--local", str(save)], relay=again, net=FakeNet(), say=said.append) == 0
    for a, b in zip(arms, again.note(reglage.ANSWER)["essais"]):
        assert [m["frais"] for m in a["mesures"]] == pytest.approx([m["frais"] for m in b["mesures"]], abs=2e-3) and a["etapes"] == b["etapes"]


def test_an_interrupted_trial_goes_on_with_the_settings_left(save, monkeypatch):
    """Une carte louée aux enchères peut être coupée à tout moment : on ne refait pas les réglages déjà mesurés."""
    calls, said = watched(monkeypatch), []
    ask = dict(id="a", jetons=2048, frais=20, essais=[dict(nom="actuel", grossir=1, lr=1.), dict(nom="gros", grossir=2, lr=1.), dict(nom="lent", grossir=1, lr=.5)])
    online = Online(**{reglage.ASK: ask})
    real, count = reglage.trial, []

    def cut(arm, *args, **kw):                                                                     # coupée pendant le deuxième réglage
        count.append(arm["nom"])
        if len(count) == 2:
            raise KeyboardInterrupt
        return real(arm, *args, **kw)

    monkeypatch.setattr(reglage, "trial", cut)
    with pytest.raises(KeyboardInterrupt):
        reglage.main(["--local", str(save)], relay=online, net=FakeNet(), say=said.append)
    partial = online.note(reglage.ANSWER)
    assert [a["nom"] for a in partial["essais"]] == ["actuel"] and not partial["fini"]
    monkeypatch.setattr(reglage, "trial", real)
    calls.clear()
    fetched = []
    monkeypatch.setattr(reglage, "corpus", lambda *a, **kw: fetched.append(1))                     # les textes de l'essai sont restés sur le disque
    assert reglage.main(["--local", str(save)], relay=online, net=FakeNet(), say=said.append) == 0
    result = online.note(reglage.ANSWER)
    assert [a["nom"] for a in result["essais"]] == ["actuel", "gros", "lent"] and result["fini"] and result["essais"][0] == partial["essais"][0]
    assert [g for g, _ in calls] == [4] * 8 + [2] * 16 and fetched == [] and any("déjà fait" in line for line in said)

    online.notes[reglage.ASK] = json.dumps(dict(ask, id="c"))                                      # une autre demande : tout est refait
    calls.clear()
    online.down = True                                                                             # … même sans Internet pour envoyer le résultat
    monkeypatch.undo()
    monkeypatch.setattr(flux, "ROUNDS", 3)
    assert reglage.main(["--local", str(save)], relay=online, net=FakeNet(), say=said.append) == 0
    kept_here = json.loads((save / "essai" / "reglage.json").read_text(encoding="utf-8"))
    assert kept_here["id"] == "c" and len(kept_here["essais"]) == 3 and kept_here["fini"] and any("n'a pas pu partir en ligne" in line for line in said)
    assert online.note(reglage.ANSWER)["id"] == "a"


def test_the_trial_texts_are_far_ahead_of_the_reading_and_never_overlap(save):
    cursor = reglage.cursors(save)
    assert set(cursor) == set(flux.PARTS) and all(c > 0 for c in cursor.values())
    assert reglage.cursors(save / "ailleurs") == {s: 0 for s in flux.PARTS}
    net = FakeNet()
    assert reglage.ahead("web", 5, net) == (5 // 2 + 12) * 2 and reglage.ahead("code", 5, net) == (5 // 2 + 6) * 2      # deux faux fichiers par source
    assert reglage.ahead("monde", 7, net) == 1_000_007 and reglage.ahead("conversations", 7, net) == 7 + len(flux.tour()) // 2
    reading, fresh, taken = reglage.corpus(32, 64_000, 100, cursor, net, say=lambda line: None)
    assert reading.shape == (2000, 33) and reading.dtype == np.uint16
    assert {s: len(rows) for s, rows in fresh.items()} == {"web": 63, "wiki": 15, "code": 10, "conversations": 10, "monde": 2}
    assert all(taken[s][0] == reglage.ahead(s, cursor[s], net) > cursor[s] and taken[s][1] >= taken[s][0] for s in flux.PARTS)
    same, _, _ = reglage.corpus(32, 64_000, 100, cursor, FakeNet(), say=lambda line: None)
    assert np.array_equal(same, reading)                                                           # toujours les mêmes, dans le même ordre
    other, _, _ = reglage.corpus(32, 64_000, 100, cursor, FakeNet(), say=lambda line: None, seed=1)
    rows = lambda x: sorted(row.tobytes() for row in x)
    assert rows(other) == rows(reading) and not np.array_equal(other, reading)                     # … et bien mêlées : les sources ne se suivent pas en blocs
    sets = reglage.checks(save, 32, fresh)
    d = np.load(save / "flux" / "controle.npy")
    assert sets["controle"].shape == (len(d) // 33, 33) and sets["controle"].reshape(-1).tolist() == d[:len(d) // 33 * 33].tolist()
    assert sets["controle_128"].shape == (128, 33) and torch.equal(torch.from_numpy(sets["controle_128"][:, :-1].astype(np.int64)),
                                                                   torch.cat([x for x, _ in flux.Flux(save / "flux", 32, room=ROOM, net=FakeNet()).controls(8)]))
    kept_there = reglage.texts(save, "une clé", lambda: (reading, fresh, taken))
    again = reglage.texts(save, "une clé", lambda: pytest.fail("les textes devaient être relus sur le disque"))
    assert np.array_equal(again[0], reading) and all(np.array_equal(again[1][s], fresh[s]) for s in fresh) and again[2] == taken == kept_there[2]
    assert reglage.texts(save, "une autre clé", lambda: (reading[:5], fresh, taken))[0].shape == (5, 33)


def test_the_recipe_kept_online_becomes_options_for_the_training():
    assert relais.recipe(None) == ([], "") and relais.recipe(dict()) == ([], "") and relais.recipe("n'importe quoi") == ([], "")
    assert relais.recipe(dict(grossir=8)) == (["--grossir", "8"], "des corrections 8 fois plus grosses")
    options_, told = relais.recipe(dict(grossir=4, lr=1e-4))
    assert options_ == ["--grossir", "4", "--lr", "0.0001"] and "4 fois plus grosses" in told and "0.0001" in told
    assert relais.recipe(dict(grossir=1))[0] == ["--grossir", "1"]                                 # revenir aux corrections de départ
    for wrong in (dict(grossir=0), dict(grossir=65), dict(grossir="8"), dict(grossir=True), dict(grossir=2.5), dict(lr=1.), dict(lr=0), dict(lr="vite"), dict(lr=True)):
        assert relais.recipe(wrong) == ([], "")                                                    # hors bornes : on ne touche à rien
