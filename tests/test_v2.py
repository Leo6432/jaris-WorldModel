"""La chaîne de la version 2, en tout petit et sans internet : tokenizer, corpus, entraînement, reprise, conversation."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import chat                                                                    # noqa: E402
from jaris import corpus, data, model, tokenizer as tok, train                 # noqa: E402

FRENCH = ["Bonjour, comment ça va aujourd'hui ? Très bien, merci beaucoup !", "L'été à Noël coûte 3 €, n'est-ce pas ?",
          "Le chat dort sur le canapé pendant que la pluie tombe sur la ville.", "Peux-tu m'expliquer comment marche une boucle ?"]


@pytest.fixture
def pieces():
    yield tok.use(tok.learn(FRENCH * 30 + ["for i in range(3):\n    print(i * 21)\n"] * 30, 500))
    tok.use(None)                                    # les autres tests utilisent le tokenizer de la version 1


def test_our_bpe_tokenizer(pieces):
    assert 300 < pieces.vocab <= 500 and tok.VOCAB == pieces.vocab
    for text in FRENCH + ["for i in range(3):\n    if i % 2 == 0:\n        print('é', i)\n", "Prix : 1 234,50 € 😀 a<b <fin>", "", "   \n\t x", "日本語"]:
        assert tok.decode(tok.encode(text)) == tok.clean(text)
    assert len(tok.encode("Bonjour, comment ça va")) < 12                       # les mots courants tiennent en peu de jetons
    assert [tok.decode([i]) for i in tok.encode("x = 2026")][-4:] == [" 2", "0", "2", "6"]     # un chiffre = un jeton (l'espace va avec le premier)
    assert not {tok.YOU, tok.ME, tok.END} & set(tok.encode("<toi>Salut<jaris>Oui<fin>"))        # on ne peut pas imiter les marques
    marked = pieces.marked(["<toi>Salut<jaris>Oui<fin>"])[0]
    assert (marked[0], marked[-1]) == (tok.YOU, tok.END) and tok.ME in marked and tok.decode(marked) == "SalutOui"
    assert json.loads(pieces.spec)["type"] == "bpe" and tok.use(pieces.spec) is pieces


def test_writing_piece_by_piece_and_conversations(pieces):
    text, writer = "Écoute : l'été à Noël, ça coûte 3 € 😀.", tok.Writer()
    assert "".join(writer.feed(i) for i in tok.encode(text)) == text
    turns = [("toi", "Salut"), ("jaris", "Bonjour !"), ("toi", "Ça va ?")]
    ids = tok.talk(turns, 500)
    assert ids[0] == tok.YOU and ids[-1] == tok.ME and ids.count(tok.END) == 1 and tok.decode(ids) == "SalutBonjour !Ça va ?"
    long = [("toi", "a " * 300), ("jaris", "b " * 300), ("toi", "Et maintenant ?")]
    short = tok.talk(long, 200)
    assert len(short) <= 200 and tok.decode(short) == "Et maintenant ?"            # les vieux messages sautent
    sample = data.held_out()[0]
    assert tok.decode(data.to_ids(sample)[0]).startswith(sample["question"] + "\n```python\n1 ")
    assert pieces.marked([data.to_text(sample)])[0] == data.to_ids(sample)[0]       # corpus et contrôle : mêmes jetons


def test_world_docs_never_contain_the_control():
    hidden = {data.to_text(s) for s in data.held_out()}
    docs = list(corpus.world(400, seed=987_654))                                   # la graine du contrôle : sans filtre, tout y serait
    assert len(docs) == 400 and not hidden & set(docs)


def test_whole_chain_train_resume_and_talk(tmp_path, monkeypatch):
    r = random.Random(0)
    monkeypatch.setattr(corpus, "conversations", lambda limit, human=False: (f"<toi>{r.choice(FRENCH)}<jaris>{r.choice(FRENCH)}<fin>" for _ in range(300)))
    monkeypatch.setattr(corpus, "articles", lambda limit: (f"Titre {k}\n\n{' '.join(FRENCH)}<fin>" for k in range(200)))
    monkeypatch.setitem(corpus.SIZES, "essai", (300, 200, 300))
    monkeypatch.setitem(model.SIZES, "mini", (32, 2, 2, 128))
    monkeypatch.setattr(chat, "MEMORY", tmp_path / "data" / "experiences.jsonl")
    folder, out = tmp_path / "corpus", tmp_path / "v9.pt"
    try:
        monkeypatch.setattr(sys, "argv", ["corpus", "--taille", "essai", "--vocab", "600", "--out", str(folder)])
        corpus.main()
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        tokens = np.fromfile(folder / "train.bin", np.uint16)
        assert set(info["sources"]) == {"conversations", "textes", "monde"} and len(tokens) > 20_000 and tokens.max() < info["vocab"]
        assert (tokens == tok.END).sum() > 700 and len(np.fromfile(folder / "val.bin", np.uint16)) > 129
        mixed = train.Corpus(folder, 64, "cpu", info)                              # les conversations sont lues plus que leur poids
        assert mixed.zones is not None and abs(mixed.zones[2].sum() - 1) < 1e-9 and mixed.zones[1][-1] == len(tokens)
        assert mixed.batch(16, np.random.default_rng(0))[0].shape == (16, 64)

        common = ["--sequences", "4", "--journal", "5", "--sauver", "0.02"]
        monkeypatch.setattr(sys, "argv", ["train", "--donnees", str(folder), "--taille", "mini", "--minutes", "0.08", "--out", str(out)] + common)
        train.main()
        ck, rest = torch.load(out, weights_only=True), torch.load(out.with_suffix(".suite.pt"), weights_only=True)
        assert ck["config"]["horizon"] == 8 and ck["tokenizer"] and ck["taille"] == "mini" and "world.0.weight" in ck["model"]
        assert rest["etapes"] >= 2 and 0 < ck["note"]["erreur_textes_jamais_vus"] < 8 and ck["note"]["monde"]["exemples"] > 100

        monkeypatch.setattr(sys, "argv", ["train", "--reprendre", str(out), "--minutes", str(rest["minutes"] + .1)] + common)
        train.main()                                                               # reprise : on continue, on ne recommence pas
        again = torch.load(out.with_suffix(".suite.pt"), weights_only=True)
        assert again["etapes"] > rest["etapes"] and again["jetons"] > rest["jetons"] and again["minutes"] >= rest["minutes"]

        brain = chat.Brain(out)
        assert brain.memory and tok.NOW.words
        events = list(brain.reply([("toi", "Salut"), ("jaris", "Bonjour !"), ("toi", "Ça va ?")]))
        assert {e[0] for e in events} <= {"texte", "note"}
        events = list(brain.reply([("toi", "Ça affiche quoi ?\nx = 2\nprint(x * 3)")]))
        assert events[0] == ("monde", "x = 2\nprint(x * 3)") and events[-1][0] == "verdict" and events[-1][1]["reel"] == "6"
    finally:
        tok.use(None)
