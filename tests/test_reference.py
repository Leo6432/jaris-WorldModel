"""L'examen donné à un autre modèle (jaris/reference.py) : mêmes questions, même façon de noter que pour Jaris."""
import types

import torch

from jaris import reference


class Letters:
    """Un découpage en jetons tout simple : une lettre, un jeton."""
    bos_token_id = None

    def __call__(self, text, add_special_tokens=False):
        return dict(input_ids=[ord(c) % 64 for c in text])


class Alphabet:
    """Un faux modèle qui ne s'attend qu'à la lettre suivante de l'alphabet."""

    def __call__(self, ids):
        logits = torch.full((1, ids.shape[1], 64), -5.)
        for i, token in enumerate(ids[0].tolist()):
            logits[0, i, (token + 1) % 64] = 5.
        return types.SimpleNamespace(logits=logits)


def test_the_most_expected_ending_wins():
    marks = reference.likely(Alphabet(), Letters(), "ab", ["cde", "cdx", "zzz"])
    assert marks[0] > marks[1] > marks[2]                                         # la suite de l'alphabet, puis celle qui s'en écarte le moins
    assert reference.likely(Alphabet(), Letters(), "", ["bcd"])[0] < 0            # sans début : le premier jeton n'est deviné par personne, rien ne plante
    long = reference.likely(Alphabet(), Letters(), "a" * 50, ["bcd"], limit=8)     # un début trop long est coupé par la gauche
    assert long[0] == reference.likely(Alphabet(), Letters(), "aaaaa", ["bcd"])[0]


def test_the_score_is_computed_like_the_exam_of_jaris(monkeypatch):
    easy = [dict(start="ab", choices=["cd", "xx", "yy", "zz"], right=0), dict(start="mn", choices=["aa", "op", "bb", "cc"], right=1)]
    hard = [dict(start="ab", choices=["xx", "cd"], right=0), dict(start="ab", choices=["cd", "xx"], right=0)]      # une juste sur deux : le hasard
    code = [dict(question="q", code="c", choices=["zz", "yy", "xx", "ww"], right=3)]
    tests = {t: easy for t in ("grammaire", "vocabulaire")} | {t: hard for t in ("lecture", "suite", "sciences", "culture")} | {t: code for t in ("programmes", "execution")}
    monkeypatch.setattr(reference, "questions", lambda *a: tests)
    said = []
    found = reference.take(Alphabet(), Letters(), say=said.append)
    assert found["niveaux"] == {"Français": 100.0, "Compréhension": 0.0, "Savoir et raisonner": 0.0, "Code": 0.0} and found["note"] == 25.0
    assert found["details"]["lecture"] == dict(juste=.5, hasard=.5, questions=2) and len(said) == 8                # au niveau du hasard : 0, pas 50
    assert reference.text(code[0]) == ("q\n```python\nc\n```\n", ["zz", "yy", "xx", "ww"])
