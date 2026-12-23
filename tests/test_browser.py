"""Jaris dans le navigateur (versions/jaris.js) doit se comporter exactement comme le code Python."""
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import chat                                                                    # noqa: E402
from jaris import data, tokenizer as tok                                       # noqa: E402
from jaris.model import load                                                   # noqa: E402
from jaris.versions import export, latest                                      # noqa: E402
from jaris.world import Unknown, canon, make_program, trace                    # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node absent")

SAME = [    # écrits n'importe comment : même forme unique, même trace, même sortie (ou refusés des deux côtés)
    'x=3\nprint( x+4 )', 'mot = "robot"\nfor c in mot:\n  print(c)', "s = \"l'été\"\nprint(s)\nt = [s, 'a\"b']\nprint(t)",
    'if 3>2: print("oui")\nelse: print("non")', 'x = 5\nif x > 9:\n    print(1)\nelse:\n    if x > 1:\n        print(2)\n    else:\n        print(3)',
    'x = (2 + 3) * 4 - (1 - (2 - 3))\nprint(x)\nprint((x))', 'x = -3\ny = 2 - -3\nprint(x * -2)\nprint(y)\nprint(x - (y - 1) * 2)',
    'a = 7 // -2\nb = -7 % 3\nc = -7 // 2\nd = 7 % -3\nprint(a)\nprint(b)\nprint(c)\nprint(d)', '# commentaire\n\nx = 1  # un\n\n\nprint(x)\n   ',
    't = [3, 1]\nt.append(5)\nprint(t[-1])\nprint(len(t))\nprint(4 in t)\nprint(t)', 's = "ab"\nprint(s * 3)\nprint(s[1])\nprint("b" in s)\nprint(s == "ab")\nprint(s * 0)',
    'for i in range(10, 0, -3):\n    print(i)', 't = [1]\nfor v in t:\n    if len(t) < 4:\n        x = v + 1\n        t.append(x)\nprint(t)', 'print()\nprint(1,)\nx = [1, 2,]\nprint(x)',
    'x = 1\nx += 2 * 3\nx -= 1 + 1\nx *= 2\nx //= 3\nx %= 3\nprint(x)', 'é = 2\nprint(é * 3)', "print('a\\nb')\nprint('c\\\\d')", 'u = t = 1' , 'a = [5]\nb = a\nb.append(6)\nprint(a)',
    'x = 1\nwhile x < 40:\n    x = x * 3\n    if x % 2 == 1:\n        print("impair", x)\n    elif x > 5:\n        print(x)\n    else:\n        print(0)',
    'while 1 < 2:\n    x = 1', 'print(1 in 2)', 'x = 1 < 2', 'import os', 'def f():\n    pass', 'x = 1.5', 'print(f"a")', 'x = y', 'print(1 // 0)', 'x = [1, 2][5]',
    'print((1 < 2) == 3)', 'x = 10 ** 2', '  x = 1', 'if 1 < 2:\nprint(1)', 'x = 00', 'x = 007', 'x = 999999999999999\nx = x * 10', 'x = "a" + 1', 'print(1 < 2 < 3)', 'x = [1, [2]]',
    'print(len(5))', 'for i in 5:\n    print(i)', 'for i in range(1, 9, 0):\n    print(i)', 'x = 1\nx.append(2)', 'print(1, 2 + 3)', 'print(x for x in t)', 'bonjour', 'x = ', 'print("a" * 99999)',
    'if 1 < 2:\n    print(1)\nelif 2 < 3:\n    print(2)\nelse:\n    print(3)\nprint(4)', 'for c in "abc":\n    for d in [1, 2]:\n        print(c, d)', 'print("x", -1)\nprint([-1, 2])',
]
STRICTER = ['print("a" "b")', 'x = 1; print(x)', 'x = (1 +\n 2)']       # du Python valide que la page a le droit de refuser


def node(**job):
    r = subprocess.run(["node", "tests/browser_check.js"], input=json.dumps(job), cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


def python(code):
    try:
        c = canon(code)
        lines, out = trace(c)
        return dict(canon=c, lines=lines, out=out)
    except Unknown:
        return None


def test_same_world_as_python():
    r = random.Random(11)
    programs = [make_program(r)[0] for _ in range(800)] + [s["code"] for s in data.held_out() if s["kind"] == "monde"]
    programs += [data.request(r)[2] for _ in range(200)]
    for code, js in zip(programs, node(programs=programs)["programs"]):
        assert js == python(code), code
    for code, js in zip(SAME, node(programs=SAME)["programs"]):
        assert (None if "unknown" in js else js) == python(code), code
    assert sum(python(c) is not None for c in SAME) > 20 and sum(python(c) is None for c in SAME) > 20
    for code, js in zip(STRICTER, node(programs=STRICTER)["programs"]):
        assert "unknown" in js and python(code) is not None, code


def test_same_reading_of_messages():
    messages = ["Que fait ce code ?\n```python\nx = 1\nprint(x)\n```", "Ça affiche quoi ?\nx = 1\nprint(x)", "Salut", "bonjour\nmerci",
                "```\nx = 2\nprint(x)\n```", "Regarde :\n```python\nimport os\n```", "print(3)", "Calcule ça stp\n\nx = 3\nprint(x * 2)\n"]
    got = node(find=messages, encode=[["Que fait ce code ?", "for i in range(3):\n    if i % 2 == 0:\n        print('é', i)"], ["l’été “ici”\tlà", None]])
    for m, js in zip(messages, got["find"]):
        question, code = chat.find_code(m)
        assert js[0] == question and (js[1] is None) == (code is None), m
        if code is not None and "import" not in code:
            assert js[1] == code
    assert got["encode"][0] == tok.dialog("Que fait ce code ?", "for i in range(3):\n    if i % 2 == 0:\n        print('é', i)")
    assert got["encode"][1] == tok.dialog("l’été “ici”\tlà")


@pytest.mark.skipif(latest() is None, reason="pas de modèle entraîné")
def test_same_network_as_pytorch(tmp_path, monkeypatch):
    """Le réseau en JavaScript écrit les mêmes jetons que PyTorch, puis toute la discussion donne le même verdict."""
    import jaris.versions as v
    monkeypatch.setattr(v, "PAGE", tmp_path)
    model, ck = load(latest())
    weights = tmp_path / export(latest())
    samples = [s for s in data.held_out() if s["kind"] in ("monde", "code", "parle")][:5]
    prompts = [data.to_ids(s)[0][:data.to_ids(s)[1]] for s in samples]
    messages = ["Salut", "Écris un programme qui affiche la table de 7", "Que va afficher ce programme ?\nx = 3\nfor i in range(4):\n    x = x * 2 - i\nprint(x)"]
    got = node(weights=str(weights), config=ck["config"], prompts=prompts, messages=messages)
    for ids, js in zip(prompts, got["written"]):
        assert js == list(model.write(ids, stop=tok.END))
    brain = chat.Brain(latest())
    monkeypatch.setattr(chat, "MEMORY", tmp_path / "data" / "experiences.jsonl")
    for m, js in zip(messages, got["replies"]):
        py = [list(e) for e in brain.reply([("toi", m)])]
        assert [e for e in js if e[0] != "verdict"] == [e for e in py if e[0] != "verdict"], m
        if py[-1][0] == "verdict":
            for key in ("verdict", "imagine", "reel", "vraie_trace"):
                assert js[-1][1][key] == py[-1][1][key]
