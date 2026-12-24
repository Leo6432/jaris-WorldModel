"""Le découpage en mots du tokenizer : la règle 2 (grand modèle) et la règle 1 (gardée pour les modèles qui ont appris avec)."""
import json
from pathlib import Path

import pytest

from jaris import grand, tokenizer as tok

TEXT = "Aujourd'hui, l'homme qu'il a vu en 2019 est-il là ? ma_variable = 12"
TRICKY = ["L'été, c'est-à-dire « l'heure » d'aujourd'hui… n'est-ce pas ?", "x = d['clé'] - 3 if a_b else f'{y}' + u'été'\n    return __init__(-x, --y)",
          "python -m outil --aide -v\n- un\n- deux", "Prix : 1 234,50 € le 01/02/2019 à 8h30 (-5 %)", "don't 'quote' '' ' a' _ __ a_ _a '_'", "🙂 日本語 naïve\tTAB\n\n\n  fin"]


@pytest.fixture(autouse=True)
def back_to_version_1():
    yield
    tok.use(None)


def cut(rule, text):
    return tok.CUTS[rule][0].findall(text)


def test_the_second_cut_wastes_fewer_tokens():
    assert cut(1, TEXT) == ["Aujourd", "'", "hui", ",", " l", "'", "homme", " qu", "'", "il", " a", " vu", " en", " ", "2", "0", "1", "9",
                            " est", "-", "il", " là", " ?", " ma", "_", "variable", " =", " ", "1", "2"]
    assert cut(2, TEXT) == ["Aujourd'", "hui", ",", " l'", "homme", " qu'", "il", " a", " vu", " en", " 2", "0", "1", "9",
                            " est", "-il", " là", " ?", " ma_variable", " =", " 1", "2"]
    assert cut(2, "x-1 --aide l' 'a' a'1") == ["x", "-", "1", " --", "aide", " l", "'", " '", "a", "'", " a", "'", "1"]      # rien n'est collé à tort


@pytest.mark.parametrize("rule", [1, 2])
def test_no_cut_ever_loses_a_character(rule):
    for text in TRICKY + [TEXT]:
        assert "".join(cut(rule, text)) == text
    pieces = tok.Pieces(tok.learn(TRICKY * 20 + [TEXT] * 20, 400, split=rule))
    for text in TRICKY:
        assert pieces.decode(pieces.encode(text)) == tok.clean(text)
        marked = pieces.encode("<toi>" + tok.plain(text) + "<jaris>ok<fin>", True)
        assert marked[0] == tok.YOU and marked[-1] == tok.END and pieces.decode(marked) == tok.clean(tok.plain(text)) + "ok"


def test_a_model_keeps_the_cut_it_learned_with():
    texts = [TEXT] * 30
    new, old = tok.learn(texts, 400), tok.learn(texts, 400, split=1)
    assert json.loads(new)["split"] == 2 and "split" not in json.loads(old)             # un ancien fichier, sans numéro, garde la règle 1
    assert tok.Pieces(old).split is tok.CUTS[1][0] and tok.Pieces(new).split is tok.CUTS[2][0]
    assert len(tok.Pieces(new).encode(TEXT)) < len(tok.Pieces(old).encode(TEXT))
    was = tok.Pieces(old).encode(TEXT)
    tok.use(new)                                                                        # un autre tokenizer en service ne change rien à l'ancien
    assert tok.Pieces(old).encode(TEXT) == was


def test_the_big_model_vocabulary():
    spec = Path(grand.WORDS).read_text(encoding="utf-8")
    pieces = tok.Pieces(spec)
    assert pieces.vocab == 32768 and json.loads(spec)["split"] == 2
    said = [pieces.decode([i]) for i in pieces.encode(TEXT)]
    assert " l'" in said and " qu'" in said and "-il" in said and " 2" in said and len(said) <= 24
    for text in TRICKY:
        assert pieces.decode(pieces.encode(text)) == tok.clean(text)
    # L'examen découpe le début et la suite séparément : aux endroits où il coupe, cela doit donner les mêmes jetons que le texte entier.
    for start, end in [("Question: Combien font deux et trois ?\nRéponse:", " 5"), ("Question: Qui ?\nRéponse:", " l'homme"), ("Réponse:", " -3"),
                       ("La phrase suivante est correcte grammaticalement:\n", "L'enfant mange."), ("Context: Il pleut.\n\n", "Quel temps fait-il ?"),
                       ("Faire du vélo: Il monte.", " puis il part.")]:
        assert pieces.encode(start + end) == pieces.encode(start) + pieces.encode(end)
