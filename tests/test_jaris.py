"""python -m pytest -q     (aucun modèle nécessaire : un faux moteur répond)"""
import argparse
import http.client
import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import jaris                                                                   # noqa: E402
from programs import make                                                      # noqa: E402


class FakeEngine(BaseHTTPRequestHandler):
    """Répond comme llama.cpp (/v1/...) ou comme Ollama (/api/chat)."""
    got = []

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        self.got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200)
        self.end_headers()
        if self.path == "/api/chat":
            lines = [{"message": {"thinking": "hum"}}, {"message": {"content": "Salut é"}}, {"message": {"content": ""}, "done": True, "done_reason": "length"}]
            self.wfile.write(b"".join(json.dumps(x).encode() + b"\n" for x in lines))
        else:
            deltas = [{"reasoning_content": "hum"}, {"content": "Salut "}, {"content": "é"}]
            for d in deltas:
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": d}]}).encode() + b"\n\n")
            self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setattr(jaris, "MEMORY", tmp_path / "data" / "experiences.jsonl")
    fake = ThreadingHTTPServer(("127.0.0.1", 0), FakeEngine)
    engine = jaris.Engine(argparse.Namespace(moteur=f"http://127.0.0.1:{fake.server_port}", modele="m", taille="moyen", contexte=4096))
    app = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    app.RequestHandlerClass = jaris.make_handler(engine, app.server_port)
    for s in (fake, app):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    app.engine = engine
    yield app
    app.shutdown()
    fake.shutdown()


def call(server, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    c.request(method, path, json.dumps(body) if body is not None else None, headers)
    r = c.getresponse()
    return r.status, r.read().decode()


def test_chat_llama_and_ollama(server):
    q = dict(messages=[dict(role="user", content="yo")], temperature=0, reflechir=False, limite=50)
    lines = [json.loads(x) for x in call(server, "POST", "/api/chat", q)[1].splitlines()]
    assert lines == [["pensée", "hum"], ["texte", "Salut "], ["texte", "é"]]
    assert FakeEngine.got[-1]["chat_template_kwargs"] == {"enable_thinking": False}
    server.engine.ollama = True
    lines = [json.loads(x) for x in call(server, "POST", "/api/chat", q)[1].splitlines()]
    assert lines == [["pensée", "hum"], ["texte", "Salut é"], ["coupé", ""]]
    assert FakeEngine.got[-1]["options"]["num_ctx"] == 4096 and FakeEngine.got[-1]["think"] is False


def test_engine_down_gives_a_message(server):
    server.engine.url = "http://127.0.0.1:9"
    assert json.loads(call(server, "POST", "/api/chat", dict(messages=[]))[1])[0] == "erreur"


def test_pages_and_protection(server):
    assert "Jaris" in call(server, "GET", "/")[1]
    assert call(server, "GET", "/app.js")[0] == 200
    for bad in ("/../jaris.py", "/%2e%2e/jaris.py", "/..%2fjaris.py"):
        assert call(server, "GET", bad)[0] == 404
    assert call(server, "POST", "/api/chat", {}, Origin="https://site-louche.example")[0] == 403
    assert call(server, "GET", "/api/etat", Host="site-louche.example")[0] == 403


def test_experience_is_saved(server):
    assert call(server, "POST", "/api/experience", dict(code="print(1)", imagine="1", reel="1", verdict="juste"))[0] == 200
    row = json.loads(jaris.MEMORY.read_text(encoding="utf-8"))
    assert row["code"] == "print(1)" and row["verdict"] == "juste"


def test_programs_all_run():
    codes = make(40)
    assert len(set(codes)) == 40
    for c in codes:
        r = subprocess.run([sys.executable, "-I", "-c", c], capture_output=True, text=True, timeout=10)
        assert r.returncode == 0 and r.stdout.strip()


@pytest.mark.skipif(not shutil.which("node"), reason="node absent")
def test_text_rendering():
    js = r"""
      const T = require('./web/text.js'), a = require('assert');
      const md = 'Voici <b>:\n\n```python\nprint("<x>")  # ok\n```\n- un\n- **deux**\n\n```text\n3 \n4\n```';
      const p = T.parts(md); a.equal(p.length, 4); a.equal(p[1].lang, 'python'); a.equal(p[1].code, 'print("<x>")  # ok'); a.equal(p[1].open, false);
      a.equal(T.answer(md), '3\n4');
      a.ok(T.html(p[0].text).includes('&lt;b&gt;')); a.ok(T.html(p[2].text).includes('<li><strong>deux</strong></li>'));
      a.ok(!T.color(p[1].code, 'python').includes('<x>'));
      a.equal(T.parts('```python\nprint(1)').at(-1).open, true); a.equal(T.parts('salut').length, 1);
      a.ok(!T.html('[x](javascript:alert(1))').includes('<a')); a.ok(!T.html('<img src=x onerror=alert(1)>').includes('<img'));
    """
    r = subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
