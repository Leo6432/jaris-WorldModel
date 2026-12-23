"""Jaris : un chatbot local qui discute, code, imagine le résultat de son code, puis vérifie.

    python jaris.py                    modèle moyen (4B)
    python jaris.py --taille petit     PC modeste
    python jaris.py --taille grand     bonne carte graphique (8 Go et plus)

Aucune bibliothèque Python à installer. Il faut seulement un moteur : llama.cpp ou Ollama.
"""
import argparse
import atexit
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent
WEB = ROOT / "web"
MEMORY = ROOT / "data" / "experiences.jsonl"        # ce que Jaris a imaginé / ce qui s'est vraiment passé

SIZES = {                                           # dépôt Hugging Face (tous sous licence Apache 2.0)
    "petit": "unsloth/Qwen3.5-2B-GGUF:Q4_K_M",      # 1,3 Go
    "moyen": "unsloth/Qwen3.5-4B-GGUF:Q4_K_M",      # 2,7 Go
    "grand": "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",      # environ 6 Go
}
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}


def ready(url):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


class Engine:
    """Le programme qui fait tourner le modèle : llama.cpp ou Ollama."""

    def __init__(self, a):
        self.model, self.context = a.modele or SIZES[a.taille], a.contexte
        self.process, self.ollama = None, False
        if a.moteur:                                # un serveur déjà lancé
            self.url = a.moteur.rstrip("/")
        elif shutil.which("llama-server"):
            self.url = f"http://127.0.0.1:{a.port + 1}"
            source = ["-m", self.model] if Path(self.model).is_file() else ["-hf", self.model]
            cmd = ["llama-server", *source, "--no-mmproj", "--jinja", "-c", str(a.contexte),
                   "-np", "1", "--host", "127.0.0.1", "--port", str(a.port + 1)]
            log = open(self._log(), "w")
            self.process = subprocess.Popen(cmd, stdout=log, stderr=log)
        elif shutil.which("ollama"):
            self.url, self.ollama = "http://127.0.0.1:11434", True
            if not ready(self.url):
                self.process = subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                while not ready(self.url):
                    time.sleep(.3)
            self.model = "huggingface.co/" + self.model
            subprocess.run(["ollama", "pull", self.model], check=True)
        else:
            sys.exit("Il manque le moteur. Installe llama.cpp puis relance :\n"
                     "  Windows : winget install llama.cpp\n  Mac     : brew install llama.cpp\n"
                     "  Linux   : https://github.com/ggml-org/llama.cpp/releases\n"
                     "(Ollama marche aussi : https://ollama.com)")

    @staticmethod
    def _log():
        MEMORY.parent.mkdir(exist_ok=True)
        return MEMORY.parent / "moteur.log"

    def stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()

    def state(self):
        if self.process and self.process.poll() is not None:
            return "arrêté"
        return "prêt" if ready(self.url + ("" if self.ollama else "/health")) else "charge"

    def stream(self, messages, temperature, think, limit):
        """Envoie la conversation, renvoie les morceaux de réponse : ("texte" ou "pensée", morceau)."""
        if self.ollama:
            path, body = "/api/chat", dict(think=think, options=dict(
                num_ctx=self.context, num_predict=limit, temperature=temperature, top_p=.95))
        else:
            path, body = "/v1/chat/completions", dict(
                max_tokens=limit, temperature=temperature, top_p=.95, chat_template_kwargs=dict(enable_thinking=think))
        body.update(model=self.model, messages=messages, stream=True)
        req = urllib.request.Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                line = line.strip().removeprefix(b"data: ")
                if not line.startswith(b"{"):
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise OSError(d["error"])
                if self.ollama:
                    part, end = d.get("message", {}), d.get("done_reason")
                else:
                    c = (d.get("choices") or [{}])[0]
                    part, end = c.get("delta") or {}, c.get("finish_reason")
                if t := part.get("reasoning_content") or part.get("thinking"):
                    yield "pensée", t
                if t := part.get("content"):
                    yield "texte", t
                if end == "length":
                    yield "coupé", ""


def make_handler(engine, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            """Seule la page de Jaris peut lui parler, pas un autre site ouvert dans le navigateur."""
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (not origin or origin.removeprefix("http://") in hosts):
                return True
            self.reply(403, dict(erreur="accès refusé"))
            return False

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/api/etat":
                return self.reply(200, dict(etat=engine.state(), modele=engine.model.split("/")[-1]))
            f = (WEB / (self.path.split("?")[0].lstrip("/") or "index.html")).resolve()
            if f.is_relative_to(WEB.resolve()) and f.is_file() and f.suffix in TYPES:
                return self.reply(200, f.read_bytes(), TYPES[f.suffix])
            self.reply(404, dict(erreur="introuvable"))

        def do_POST(self):
            if not self.allowed():
                return
            try:
                q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            except ValueError:
                return self.reply(400, dict(erreur="JSON invalide"))
            if self.path == "/api/chat":
                return self.chat(q)
            if self.path == "/api/experience":
                keep = {k: str(q.get(k, ""))[:20000] for k in ("code", "imagine", "reel", "verdict")}
                MEMORY.parent.mkdir(exist_ok=True)
                with open(MEMORY, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(date=datetime.now().isoformat(timespec="seconds"), modele=engine.model, **keep),
                                       ensure_ascii=False) + "\n")
                return self.reply(200, dict(ok=True))
            self.reply(404, dict(erreur="introuvable"))

        def chat(self, q):
            """Une ligne JSON par morceau de réponse."""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            send = lambda *x: (self.wfile.write(json.dumps(x, ensure_ascii=False).encode() + b"\n"), self.wfile.flush())
            parts = engine.stream(q["messages"], q.get("temperature", .6), q.get("reflechir", False), q.get("limite", 4096))
            try:
                for kind, text in parts:
                    send(kind, text)
            except (BrokenPipeError, ConnectionResetError):
                pass                                # bouton « Stop » : on coupe aussi le moteur
            except urllib.error.HTTPError as e:
                send("erreur", e.read().decode(errors="replace")[:500])
            except OSError as e:
                send("erreur", f"le moteur ne répond pas ({e})")
            finally:
                parts.close()

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Jaris, chatbot local qui code")
    ap.add_argument("--taille", choices=SIZES, default="moyen")
    ap.add_argument("--modele", help="autre modèle : dépôt Hugging Face GGUF ou fichier .gguf")
    ap.add_argument("--moteur", help="adresse d'un serveur déjà lancé (API OpenAI)")
    ap.add_argument("--contexte", type=int, default=16384, help="mémoire de la conversation, en tokens")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--sans-navigateur", action="store_true")
    a = ap.parse_args()
    engine = Engine(a)
    atexit.register(engine.stop)                    # ne jamais laisser le moteur tourner tout seul
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(engine, a.port))
    print(f"Jaris : http://localhost:{a.port}   (modèle {engine.model}, Ctrl+C pour arrêter)")
    print("Au premier lancement, le modèle se télécharge : ça peut prendre quelques minutes.")
    if not a.sans_navigateur:
        threading.Timer(1, webbrowser.open, [f"http://localhost:{a.port}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
