"""L'essai « boucle » (jaris/boucle.py) : un Jaris dont les couches du milieu sont lues plusieurs fois, comparé à calcul égal."""
import json
import random
from pathlib import Path

import pytest
import torch

from jaris import boucle, flux, grand, tokenizer as tok
from jaris.model import Jaris


@pytest.fixture
def words():
    yield tok.use(Path(grand.WORDS).read_text(encoding="utf-8"))
    tok.use(None)


def filled(model, seed=0):
    """Des poids qui ne valent pas « rien ne change », comme après un peu d'entraînement."""
    torch.manual_seed(seed)
    for p in model.parameters():
        if p.ndim > 1:
            torch.nn.init.normal_(p, std=.05)
    return model


def test_a_looped_model_reads_its_middle_layers_several_times(words):
    plain = filled(Jaris(tok.VOCAB, 48, 6, 4, 32))
    ids = torch.randint(0, tok.VOCAB, (2, 20))
    once = boucle.Looped(tok.VOCAB, 48, 6, 4, 32, first=2, shared=2, loops=1)
    once.load_state_dict(plain.state_dict(), strict=False)
    assert torch.allclose(once.read(ids), plain.read(ids), atol=1e-5) and once.passes == 6                  # un seul tour : exactement le modèle ordinaire

    twice = boucle.Looped(tok.VOCAB, 48, 6, 4, 32, first=2, shared=2, loops=2)
    twice.load_state_dict(plain.state_dict(), strict=False)
    turn, x = plain.turn[:, :20], plain.embed(ids)
    for i in (0, 1, 2, 3, 2, 3, 4, 5):                                                                       # à la main : les couches 2 et 3 deux fois
        x = plain.blocks[i](x, turn)[0]
    assert torch.allclose(twice.read(ids), plain.norm(x), atol=1e-5) and twice.passes == 8
    assert twice.config["loops"] == 2 and sum(p.numel() for p in twice.parameters()) == sum(p.numel() for p in plain.parameters()) + 2 * 48 + 2 + 2      # pas une couche de plus

    scores, memory, state = twice(ids, state=True)
    assert scores.shape == (2, 20, tok.VOCAB) and memory == [] and torch.equal(state, twice.read(ids))
    with pytest.raises(NotImplementedError):
        twice(ids, past=[None])
    twice.words(twice.read(ids[:, :-1]), ids[:, 1:]).backward()                                              # le signal du tour, l'état redonné et le pas s'apprennent
    assert twice.entry.grad.abs().sum() > 0 and twice.back.grad[1] != 0 and twice.back.grad[0] == 0 and twice.step.grad.abs().sum() > 0
    with torch.no_grad():                                                                                    # … et changent bien le calcul
        twice.back[1] = .5
    assert not torch.allclose(twice.read(ids), plain.norm(x), atol=1e-4)
    with pytest.raises(ValueError):
        boucle.Looped(tok.VOCAB, 48, 6, 4, 32, first=5, shared=2, loops=2)


def test_each_model_of_the_trial_gets_the_same_amount_of_computing():
    assert boucle.plans(12) == {"normal": (12, 0, 0, 1, 1), "normal, témoin": (12, 0, 0, 1, 2), "boucle": (12, 3, 6, 2, 1), "boucle légère": (9, 3, 3, 2, 1)}
    assert boucle.plans(6)["boucle"] == (6, 1, 4, 2, 1) and boucle.plans(6)["boucle légère"] == (5, 2, 1, 2, 1)
    for layers in (6, 8, 12, 16, 28):
        plans = boucle.plans(layers)
        passes = {name: p[0] + p[2] * (p[3] - 1) for name, p in plans.items()}
        assert passes["normal"] == passes["boucle légère"] == layers and passes["boucle"] > layers and plans["boucle"][0] == layers > plans["boucle légère"][0]
        assert all(p[1] + p[2] <= p[0] for p in plans.values())
    # le calcul par jeton : les passages dans les couches, plus le choix du mot. Pour le grand Jaris, deux tours coûtent presque moitié plus.
    assert boucle.cost(768, 32768, 12) == 12 * 12 * 768 ** 2 + 768 * 32768
    assert boucle.cost(1664, 32768, 42) / boucle.cost(1664, 32768, 28) == pytest.approx(1.47, abs=.01)
    assert boucle.cost(768, 32768, 18) / boucle.cost(768, 32768, 12) == pytest.approx(1.39, abs=.01)


def test_the_verdict_only_counts_a_gap_larger_than_chance():
    result = lambda normal, twin, loop: boucle.verdict({"normal": dict(erreur=normal), "normal, témoin": dict(erreur=twin), "boucle": dict(erreur=loop)})
    assert result(5.00, 5.02, 4.90).startswith("La boucle fait mieux : erreur 4.900 contre 5.000")
    assert result(5.00, 5.02, 5.10).startswith("La boucle fait moins bien")
    assert result(5.00, 5.02, 4.99).startswith("Pas de différence nette") and result(5.00, 5.06, 4.96).startswith("Pas de différence nette")
    assert boucle.verdict({"normal": dict(erreur=5.)}) == "L'essai n'est pas fini."


def test_the_whole_trial_runs_on_the_same_texts_and_resumes(words, tmp_path, monkeypatch):
    def piece(source, k, net, human=False, book=None):
        r = random.Random(f"{source} {k}")
        some = "le la maison chat mange dort grand petit et puis car bleu rouge dans sur avec sans bien mal ici".split()
        return [" ".join(r.choice(some) for _ in range(80)) + "<fin>" for _ in range(12 if k < 0 else 40)]
    monkeypatch.setattr(flux, "piece", piece)
    said, command = [], ["--taille", "mini", "--jetons", "12000", "--contexte", "32", "--sequences", "8", "--dossier", str(tmp_path), "--sans-examen"]
    tok.use(None)                                                                # l'essai choisit lui-même le vocabulaire du grand modèle, puis remet celui d'avant
    assert boucle.main(command, net=object(), say=said.append) == 0 and tok.NOW.spec is None
    found = json.loads((tmp_path / "resultat.mini.32.12000.json").read_text(encoding="utf-8"))
    assert list(found) == ["normal", "normal, témoin", "boucle", "boucle légère"]
    normal, twin, loop, light = found.values()
    assert normal["jetons"] == twin["jetons"] == light["jetons"] and 11_700 < normal["jetons"] <= 12_000        # autant de passages : autant de jetons
    assert loop["jetons"] < .9 * normal["jetons"] and loop["jetons"] == pytest.approx(normal["jetons"] * boucle.cost(192, 32768, 6) / boucle.cost(192, 32768, 10), rel=.02)
    assert (normal["passages"], loop["passages"], light["passages"]) == (6, 10, 6) and light["parametres"] < loop["parametres"] and loop["couches"] == 6 and light["couches"] == 5
    assert abs(loop["parametres"] - normal["parametres"]) < 500 and normal["erreur"] != twin["erreur"]         # le témoin part d'autres poids
    for r in found.values():
        assert 0 < r["erreur"] < 10.5 and r["courbe"][-1][1] == r["erreur"] and r["courbe"][0][1] > r["erreur"] and r["secondes"] > 0      # ils apprennent
    text = "\n".join(said)
    assert "— boucle : 6 couches, 10 passages par jeton" in text and "Modèle             paramètres" in text and "Un petit modèle ne dit pas tout" in text
    assert any(line.strip().startswith(("La boucle fait", "Pas de différence nette")) for line in said)
    read, held = boucle.np.load(tmp_path / "textes.32.npy"), boucle.np.load(tmp_path / "controle.32.npy")
    assert read.shape[1] == held.shape[1] == 33 and read.size >= 12_000 and 5 <= len(held) <= boucle.CHECK

    monkeypatch.setattr(flux, "piece", lambda *a, **k: pytest.fail("les textes sont déjà sur le disque"))
    again = []
    assert boucle.main(command, net=object(), say=again.append) == 0                 # relancé : ni textes ni entraînement à refaire
    assert not any(line.startswith("\n— ") for line in again) and json.loads((tmp_path / "resultat.mini.32.12000.json").read_text(encoding="utf-8")) == found
