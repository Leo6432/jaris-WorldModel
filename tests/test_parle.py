"""Poser une question à Jaris (jaris/parle.py) : la réponse arrive morceau par morceau, et rien ne fait planter le programme."""
import json
import types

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


def test_a_comparison_model_answers_the_same_lines_as_jaris():
    """La case « Parler aux IA » du tableau de bord pose la même question à Jaris et à LFM2-700M : même façon de demander, même façon de répondre."""
    import torch

    class Tokenizer:
        eos_token_id, pad_token_id = 2, None

        def apply_chat_template(self, messages, add_generation_prompt, tokenize):
            assert add_generation_prompt and not tokenize and [m["role"] for m in messages] == ["user"]
            return "<utilisateur>" + messages[0]["content"] + "<assistant>"

        def __call__(self, prompt, return_tensors, add_special_tokens):
            self.prompt = prompt
            assert return_tensors == "pt" and add_special_tokens is False       # la mise en forme a déjà mis ses marques
            return types.SimpleNamespace(to=lambda device: {"input_ids": torch.tensor([[5, 6, 7]])})

        def decode(self, ids, skip_special_tokens):
            return f"  réponse en {len(ids)} jetons à {self.prompt}  "

    class Model:
        device = "cpu"

        def generate(self, input_ids, max_new_tokens, **more):
            self.asked = dict(max_new_tokens=max_new_tokens, **more)
            if max_new_tokens == 13:
                raise RuntimeError("plus de mémoire")
            return torch.tensor([[5, 6, 7, 40, 41]])                             # la question, puis deux jetons de réponse

    model, tokenizer, said = Model(), Tokenizer(), []
    lines = [json.dumps(dict(id=1, texte="Bonjour ?")), "", "pas du json", json.dumps(dict(id=3, texte="x" * 9000))]
    parle.serve_other(model, tokenizer, lines, said.append, limit=50)
    assert said[0] == dict(id=1, morceau="réponse en 2 jetons à <utilisateur>Bonjour ?<assistant>")
    assert said[1] == dict(id=1, fin=True, reponse="réponse en 2 jetons à <utilisateur>Bonjour ?<assistant>")
    assert said[2]["id"] is None and "erreur" in said[2]                         # une ligne illisible n'arrête rien
    assert said[4]["fin"] and len(tokenizer.prompt) == len("<utilisateur><assistant>") + parle.LONGEST      # une question trop longue est coupée
    assert model.asked["max_new_tokens"] == 50 and model.asked["do_sample"] and model.asked["pad_token_id"] == 2
    said.clear()
    parle.serve_other(model, tokenizer, [json.dumps(dict(id=9, texte="Encore ?"))], said.append, limit=13)
    assert said == [dict(id=9, erreur="RuntimeError : plus de mémoire")]         # une réponse qui plante est dite, avec le numéro de la question

