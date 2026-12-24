"""L'entraînement à plusieurs (jaris/commun.py) et l'examen à 4 niveaux (jaris/examen.py)."""
import numpy as np
import pytest
import torch

from jaris import commun, examen, tokenizer as tok
from jaris.model import Jaris

CONFIG = dict(vocab=40, dim=32, layers=4, heads=2, context=24, horizon=4)


def text(rng, n=8, context=24):
    """Un faux texte facile à apprendre : chaque jeton est le précédent plus un."""
    start = torch.from_numpy(rng.integers(0, 40, (n, 1)))
    x = (start + torch.arange(context + 1)) % 40
    return x[:, :-1], x[:, 1:]


def centre(parts=2):
    torch.manual_seed(0)
    checks = [text(np.random.default_rng(1), 16)]
    return commun.Centre(Jaris(**CONFIG), checks, parts, 3e-3, 1)


def work(c, k=0, steps=15):
    loan = c.lend()
    rng = np.random.default_rng(10 + k)
    change, stats = commun.Poste(CONFIG).turn(c.weights(), c.slices[loan["tranche"]], 3e-3, lambda: text(rng), steps)
    return loan, change, stats


def test_slices_cover_every_parameter_once():
    model = Jaris(**CONFIG)
    for parts in (1, 2, 3, 4, 9):
        names = [n for s in commun.tranches(CONFIG, parts) for n in commun.members(model, s)]
        assert sorted(names) == sorted(n for n, _ in model.named_parameters())


def test_pack_round_trip_and_refuses_damaged_files():
    t = {"a.b": torch.randn(3, 5) * .01, "c": torch.randn(7) * .01}
    blob = commun.pack(t)
    back = commun.unpack(blob)
    assert list(back) == list(t) and all(torch.allclose(back[n], t[n], atol=1e-5, rtol=1e-3) for n in t)
    for bad in (b"pas un envoi", blob[:-3], blob + b"x", blob[:6] + b"\xff\xff\xff\x7f" + blob[10:]):
        with pytest.raises((ValueError, KeyError)):
            commun.unpack(bad)


def test_files_carry_the_same_numbers_and_damaged_ones_are_refused(tmp_path):
    t = {"a.b": torch.randn(3, 5) * .01, "c": torch.randn(7) * .01}
    path = tmp_path / "envoi.bin"
    assert commun.pack_to(path, t) == commun.packed_size(commun.shapes(t)) == path.stat().st_size
    back = commun.opened(path)
    assert list(back) == list(t) and back.shapes == {"a.b": (3, 5), "c": (7,)}
    assert all(torch.allclose(back[n], t[n], atol=1e-5, rtol=1e-3) for n in t)
    made = []
    lazy = commun.Lazy({"c": (7,)}, lambda name: made.append(name) or t[name])
    commun.pack_to(tmp_path / "un.bin", lazy)
    assert made == ["c"] and torch.allclose(commun.opened(tmp_path / "un.bin")["c"], t["c"], atol=1e-5, rtol=1e-3)
    blob = path.read_bytes()
    for bad in (b"pas un envoi", blob[:-3], blob + b"x", blob[:6] + b"\xff\xff\xff\x7f" + blob[10:], blob.replace(b"[3, 5]", b"[3,-5]")):
        (tmp_path / "abime.bin").write_bytes(bad)
        with pytest.raises((ValueError, KeyError)):
            commun.opened(tmp_path / "abime.bin")


def test_work_read_from_a_file_is_merged_like_any_other(tmp_path):
    c = trained()
    error = c.error
    loan, change, stats = work(c)
    commun.pack_to(tmp_path / "travail.bin", change)
    assert c.receive(commun.opened(tmp_path / "travail.bin"), loan["version"], loan["tranche"], stats["jetons"]) == ""
    assert c.merge()[0] > 0 and c.error < error


def test_a_slice_turn_only_changes_its_slice():
    c = centre()
    loan, change, stats = work(c)
    assert set(change) == set(commun.members(c.model, c.slices[loan["tranche"]]))
    assert stats["jetons"] == 15 * 8 * 24 and any(t.abs().max() > 0 for t in change.values())


def test_good_work_is_kept_and_the_model_improves():
    c = centre()
    before = c.error
    for wave in range(4):
        for k in range(3):
            loan, change, stats = work(c, k)
            assert c.receive(commun.unpack(commun.pack(change)), loan["version"], loan["tranche"], stats["jetons"]) == ""
        c.merge()
        assert c.error <= before + c.tolerance
        before = c.error
    assert c.error < c.journal[0]["erreur"] - .3 and c.version >= 3 and c.tokens > 0


def trained(waves=3):
    """Un centre dont le modèle a déjà un peu appris (comme une base commune déjà entraînée)."""
    c = centre()
    for _ in range(waves):
        for k in range(3):
            loan, change, stats = work(c, k)
            c.receive(change, loan["version"], loan["tranche"], stats["jetons"])
        c.merge()
    return c


def test_harmful_work_is_refused_and_leaves_the_model_untouched():
    c = trained()
    loan, change, stats = work(c)
    weights, error, version, tokens = c.weights(), c.error, c.version, c.tokens
    noise = {n: torch.randn_like(t) * .1 for n, t in change.items()}
    assert c.receive(noise, loan["version"], loan["tranche"], 1000) == ""
    assert c.merge() == [0.]
    assert c.error == error and c.version == version and c.tokens == tokens and c.refused == 1
    assert all(torch.equal(t, c.weights()[n]) for n, t in weights.items())


def test_a_cheater_does_not_stop_honest_work():
    c = trained()
    error = c.error
    other = c.lend()
    bad = {n: torch.randn_like(p) * .1 for n, p in commun.members(c.model, c.slices[other["tranche"]]).items()}
    loan, change, stats = work(c)
    c.receive(bad, other["version"], other["tranche"], 1000, "tricheur")
    c.receive(change, loan["version"], loan["tranche"], stats["jetons"], "honnête")
    parts = c.merge()
    assert parts[0] == 0 and parts[1] > 0 and c.error < error


def test_several_computers_on_the_same_slice_are_averaged():
    c = trained()
    error, loans = c.error, []
    for k in range(4):
        loan = dict(c.lend(), tranche=1)
        rng = np.random.default_rng(50 + k)
        change, stats = commun.Poste(CONFIG).turn(c.weights(), c.slices[1], 3e-3, lambda: text(rng), 15)
        assert c.receive(change, loan["version"], 1, stats["jetons"]) == ""
    parts = c.merge()
    assert len(set(parts)) == 1 and parts[0] > 0 and c.error < error


def test_malformed_work_is_refused_at_the_door():
    c = centre()
    loan, change, stats = work(c)
    name = next(iter(change))
    assert c.receive({**change, name: change[name][:1]}, loan["version"], loan["tranche"], 1)
    assert c.receive({**change, name: change[name] * float("nan")}, loan["version"], loan["tranche"], 1)
    assert c.receive({**change, name: torch.randn_like(change[name])}, loan["version"], loan["tranche"], 1) == "changement beaucoup trop grand"
    assert c.receive(change, loan["version"], 99, 1) and c.receive(change, 5, loan["tranche"], 1)
    assert c.receive({"embed.weight": torch.zeros(40, 32)}, loan["version"], 1, 1)       # une autre tranche que celle prêtée
    assert not c.waiting


def fake_rows(test):
    if test == "execution":
        return [dict(code=f"def f(x):\n    return x + {i}", input="1", output=str(i + 1)) for i in range(12)]
    if test == "suite":
        return [dict(activity_label="Cuisine", ctx_a="Il prend [title] un œuf", ctx_b="puis", endings=str([f"fin {i} {j}" for j in range(4)]),
                     label=str(i % 4)) for i in range(12)]
    if test == "sciences":
        return [dict(question=f"Question {i} ?", choices=[f"réponse {i} {j}" for j in range(4)], answerKey="ABCD"[i % 4]) for i in range(12)]
    if test == "culture":
        return [dict(question=f"Question {i} ?", answer="ABCD"[i % 4], **{f"option_{c}": f"choix {i} {c}" for c in "abcd"}) for i in range(12)]
    return [dict(question=f"Il <...> {i} ans.", context="Un texte.", answer="ABCD"[i % 4], answerA="a", answerB="as", answerC="ont", answerD="avons")
            for i in range(12)]


def test_exam_gives_a_mark_out_of_100(monkeypatch):
    monkeypatch.setattr(examen, "rows", fake_rows)
    examen.questions.cache_clear()
    tok.use(None)
    torch.manual_seed(0)
    model = Jaris(tok.VOCAB, 32, 2, 2, 96)
    note = examen.take(model, per=8)
    examen.questions.cache_clear()
    assert set(note["niveaux"]) == {"Français", "Compréhension", "Savoir et raisonner", "Code"}
    assert 0 <= note["note"] <= 100 and all(0 <= v <= 100 for v in note["niveaux"].values())
    assert all(d["questions"] == 8 and .2 <= d["hasard"] <= .3 for d in note["details"].values())
    assert model.training


def test_exam_reads_less_at_a_time_for_a_big_model(monkeypatch):
    seen = []
    monkeypatch.setattr(examen, "rows", fake_rows)
    monkeypatch.setattr(examen, "likely", lambda model, pairs, device, budget: seen.append(budget) or [0.] * len(pairs))
    examen.questions.cache_clear()
    tok.use(None)
    small = Jaris(tok.VOCAB, 32, 2, 2, 96)
    examen.take(small, per=4)
    monkeypatch.setattr(Jaris, "parameters", lambda self: [torch.empty(1).expand(990_000_000)])      # un modèle de 990 millions, sans le fabriquer
    examen.take(small, per=4)
    examen.questions.cache_clear()
    assert seen[0] == 12_000 and 2_000 <= seen[-1] < 1_000 * 3 + 1 and len(set(seen)) == 2
