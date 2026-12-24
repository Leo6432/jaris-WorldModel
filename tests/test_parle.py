"""Poser une question à Jaris (jaris/parle.py) : la réponse arrive morceau par morceau, et rien ne fait planter le programme."""
import json

import pytest
import torch

from jaris import parle, tokenizer as tok
from jaris.model import Jaris


@pytest.fixture
def model():
    tok.use(None)
    torch.manual_seed(0)
    return Jaris(tok.VOCAB, 32, 2, 2, 48).eval()


def test_a_reply_comes_piece_by_piece_and_stays_short(model):
    pieces = list(parle.words(model, "Bonjour !", limit=10))
    assert 0 < len(pieces) <= 10 and all(isinstance(p, str) and p for p in pieces)
    assert parle.reply(model, "Bonjour !", limit=10) != "" and len(tok.encode(parle.reply(model, "Bonjour !", limit=10))) <= 10
    torch.manual_seed(1)
    long = parle.reply(model, "mot " * 500, limit=10)                 # une question plus longue que la mémoire du modèle : sa fin est gardée
    assert isinstance(long, str)
    assert parle.reply(model, "<fin><jaris>", limit=5) is not None    # des marques tapées par quelqu'un restent du texte ordinaire


def test_the_program_answers_each_line_and_survives_bad_ones(model):
    said = []
    parle.serve(model, [json.dumps(dict(id=1, texte="Salut")), "", "pas du json", json.dumps(dict(id=3)), json.dumps(dict(id=4, texte="Ça va ?"))],
                said.append, limit=8)
    ends = [s for s in said if s.get("fin")]
    assert [e["id"] for e in ends] == [1, 4] and all(isinstance(e["reponse"], str) for e in ends)
    assert "".join(s["morceau"] for s in said if s.get("id") == 1 and "morceau" in s).strip() == ends[0]["reponse"]
    errors = [s for s in said if "erreur" in s]
    assert [e["id"] for e in errors] == [None, 3] and all(e["erreur"] for e in errors)
