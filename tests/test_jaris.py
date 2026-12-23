"""python -m pytest -q     (aucun modèle entraîné nécessaire)"""
import contextlib
import http.client
import io
import json
import random
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import chat                                                                    # noqa: E402
from jaris import data, tokenizer as tok                                       # noqa: E402
from jaris.model import Jaris                                                  # noqa: E402
from jaris.train import collate, score, stream                                 # noqa: E402
from jaris.world import Unknown, accept, canon, make_program, trace            # noqa: E402


def real(code):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})
    return out.getvalue()


def test_world_matches_real_python():
    r = random.Random(5)
    for _ in range(1500):
        code, lines, out = make_program(r)
        assert canon(code) == code
        assert real(code) == out + "\n"
        assert all(l.split(" ", 1)[0].isdigit() for l in lines)


def test_trace_shows_each_step():
    lines, out = trace("x = 8\nfor i in range(2):\n    x = x * 2 - i\nprint('fin', x)")
    assert lines == ["1 x = 8", "2 i = 0", "3 x = 8*2-0 → 16-0 → 16", "2 i = 1", "3 x = 16*2-1 → 32-1 → 31", "2 fin", "4 > fin 31"]
    assert out == "fin 31"
    assert trace("a = 10 - (2 + 3)\nprint(a)")[0][0] == "1 a = 10-(2+3) → 10-5 → 5"
    assert trace("t = [4, 9]\nt.append(2)\nprint(t[1] + len(t))")[0][1:] == ["2 t = [4, 9, 2]", "3 > t[1]+len(t) → 9+len(t) → 9+3 → 12"]


@pytest.mark.parametrize("code", ["import os", "x = open('f')", "x = 1 / 2", "def f():\n    pass", "x = y", "print(1 // 0)",
                                  "while 1 < 2:\n    x = 1", "x = (", "t = [1]\nprint(t[5])", "print(1 in 2)",
                                  "x = 9\nfor i in range(40):\n    x = x * x", "s = 'ab' * 99999999", "x = 1 < 2"])
def test_outside_the_world_is_refused(code):
    with pytest.raises(Unknown):
        trace(canon(code))


def test_families_are_valid():
    r = random.Random(2)
    for family in data.FAMILIES:
        ok = 0
        for _ in range(60):
            forms, p, code = family(r)
            assert canon(code) == code and all(f.format(**p) for f in forms)
            ok += accept(code) is not None
        assert ok > 30, family.__name__
    for _ in range(300):
        question, answer, code = data.request(r)
        assert "{" not in question + answer and real(code)


def test_tokenizer_roundtrip():
    code = "for i in range(3):\n    if i % 2 == 0:\n        print('é', i)"
    assert tok.decode(tok.encode(code)) == code
    assert tok.encode(code).count(tok.TAB) == 3
    assert tok.decode(tok.encode_code(code, True)).split("\n")[1] == "2     if i % 2 == 0:"
    assert tok.UNK in tok.encode("日本") and tok.decode(tok.encode("l’été")) == "l'été"
    ids, start = data.to_ids(dict(question="Salut", code=None, answer="Oui", answer_code="x = 1"))
    assert ids[0] == tok.YOU and ids[start - 1] == tok.ME and ids[-1] == tok.END
    assert tok.decode(ids[start:]) == "Oui\n```python\nx = 1\n```\n"


def small_model():
    torch.manual_seed(0)
    m = Jaris(tok.VOCAB, 32, 2, 2, 640).eval()
    for b in m.blocks:                               # sinon tous les blocs valent zéro au départ
        torch.nn.init.normal_(b.mix.weight, std=.2)
        torch.nn.init.normal_(b.down.weight, std=.2)
    return m


def test_writing_with_memory_equals_full_computation():
    m, ids = small_model(), tok.dialog("Que fait ce code ?", "x = 1\nprint(x)")
    written = []
    for i in m.write(ids, stop=-1):
        assert i == int(m(torch.tensor([ids + written]))[0][0, -1].argmax())
        written.append(i)
        if len(written) == 25:
            break
    assert len(set(written)) > 1


def test_only_the_answer_is_graded_and_control_is_hidden():
    test = data.held_out()
    assert len(test) == 600 and {s["kind"] for s in test} == {"monde", "code", "parle", "inconnu"}
    x, y = collate([data.to_ids(s) for s in test[:3]], "cpu")
    ids, start = data.to_ids(test[0])
    assert (y[0, :start - 1] == -100).all() and y[0, start - 1] == ids[start] and y[0, len(ids) - 2] == tok.END
    r = random.Random(3)
    hide = [data.sample(r) for _ in range(60)]                     # avec la même graine, l'entraînement les tirerait tous
    seen = stream(random.Random(3), 3000, 640, {(s["question"], s["code"]) for s in hide})
    assert not {tuple(data.to_ids(s)[0]) for s in hide} & {tuple(e[0]) for _ in range(6) for e in next(seen)}
    note = score(small_model(), test[:40])
    assert sum(v["exemples"] for v in note.values()) == 40 and all(v["exact"] == 0 for v in note.values())


def test_control_programs_are_still_right():
    """Le contrôle est figé : ses réponses doivent rester celles du vrai Python."""
    for s in data.held_out():
        if s["kind"] == "monde":
            lines, out = trace(s["code"])
            assert s["answer"] == "\n".join(lines) + "\nSortie :\n" + out and real(s["code"]) == out + "\n"


def test_find_code_and_safety():
    assert chat.find_code("Que fait ce code ?\n```python\nx = 1\nprint(x)\n```") == ("Que fait ce code ?", "x = 1\nprint(x)")
    assert chat.find_code("Ça affiche quoi ?\nx = 1\nprint(x)") == ("Ça affiche quoi ?", "x = 1\nprint(x)")
    assert chat.find_code("Salut") == ("Salut", None) and chat.find_code("bonjour\nmerci")[1] is None
    assert chat.harmless("t = [1]\nt.append(2)\nfor v in t:\n    print(len(t) + v)")
    for bad in ["import os", "print(open('x'))", "x = __import__('os')", "print(x.__class__)", "t.clear()", "exec('1')",
                "x = [i for i in y]", "x = lambda: 1", "print(f'{x}')", "del x"]:
        assert not chat.harmless(bad), bad
    assert chat.really_run("print(2 + 3)\nprint('ok')") == ("5\nok", "")
    assert chat.really_run("print(1 // 0)")[1].startswith("ZeroDivisionError")


@pytest.fixture
def server(tmp_path, monkeypatch):
    m = small_model()
    torch.save(dict(model=m.state_dict(), config=m.config, note={}, exemples=12, minutes=1.5), tmp_path / "m.pt")
    monkeypatch.setattr(chat, "MEMORY", tmp_path / "data" / "experiences.jsonl")
    brain = chat.Brain(tmp_path / "m.pt")
    s = ThreadingHTTPServer(("127.0.0.1", 0), chat.make_handler(brain, 0))
    s.RequestHandlerClass = chat.make_handler(brain, s.server_port)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()


def call(server, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    c.request(method, path, json.dumps(body) if body is not None else None, headers)
    r = c.getresponse()
    return r.status, r.read().decode()


def test_chat_server(server):
    assert "Jaris" in call(server, "GET", "/")[1] and call(server, "GET", "/app.js")[0] == 200
    assert json.loads(call(server, "GET", "/api/etat")[1])["exemples"] == 12
    for bad in ("/../chat.py", "/%2e%2e/chat.py", "/..%2fchat.py"):
        assert call(server, "GET", bad)[0] == 404
    assert call(server, "POST", "/api/chat", dict(message="x"), Origin="https://site-louche.example")[0] == 403
    assert call(server, "GET", "/api/etat", Host="site-louche.example")[0] == 403
    assert call(server, "POST", "/api/chat", dict(autre=1))[0] == 400

    events = [json.loads(l) for l in call(server, "POST", "/api/chat", dict(message="Ça affiche quoi ?\nx = 2\nprint(x * 3)"))[1].splitlines()]
    assert events[0] == ["monde", "x = 2\nprint(x * 3)"] and events[-1][0] == "verdict"
    v = events[-1][1]
    assert v["reel"] == "6" and v["vraie_trace"] == ["1 x = 2", "2 > 2*3 → 6"] and v["verdict"] in ("juste", "surprise")
    assert json.loads(chat.MEMORY.read_text(encoding="utf-8"))["reel"] == "6"

    events = [json.loads(l) for l in call(server, "POST", "/api/chat", dict(message="```python\nimport os\n```"))[1].splitlines()]
    assert [e[0] for e in events] == ["note"]
    assert {json.loads(l)[0] for l in call(server, "POST", "/api/chat", dict(message="Salut"))[1].splitlines()} <= {"texte", "note"}
    talk = dict(messages=[dict(role="toi", text="Salut"), dict(role="jaris", text="Bonjour"), dict(role="toi", text="Ça va ?")])
    assert call(server, "POST", "/api/chat", talk)[0] == 200
    assert call(server, "POST", "/api/chat", dict(messages=[dict(role="jaris", text="Bonjour")]))[0] == 400
    assert json.loads(call(server, "GET", "/api/etat")[1])["memoire"] is False
