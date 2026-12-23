"""Discuter avec Jaris, sur ton ordinateur, sans internet.

    python chat.py                      ouvre la page de discussion
    python chat.py --modele autre.pt    avec un autre modèle entraîné

Quand un programme apparaît (le tien ou celui que Jaris vient d'écrire), Jaris imagine
ligne par ligne ce qu'il va faire, puis le vrai Python le lance pour vérifier.
"""
import argparse
import ast
import json
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jaris import tokenizer as tok
from jaris.model import load
from jaris.versions import latest
from jaris.world import Unknown, canon, trace

ROOT = Path(__file__).parent
WEB = ROOT / "web"
MEMORY = ROOT / "data" / "experiences.jsonl"        # ce que Jaris a imaginé / ce qui s'est vraiment passé
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
SAFE = (ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.While, ast.If, ast.Name, ast.Constant, ast.List,
        ast.BinOp, ast.UnaryOp, ast.Compare, ast.Subscript, ast.Call, ast.Attribute, ast.Load, ast.Store,
        ast.operator, ast.cmpop, ast.USub)


def find_code(text):
    """Cherche un programme dans un message. Renvoie (question, code) ; code vaut None s'il n'y en a pas."""
    if "```" in text:
        head, _, rest = text.partition("```")
        body = rest.partition("```")[0]
        first, _, after = body.partition("\n")
        return head.strip(), (after if first.strip().isalpha() or not first.strip() else body).strip("\n")
    lines = text.strip("\n").split("\n")
    for i in range(len(lines)):                     # une question, puis du code collé sans ```
        code = "\n".join(lines[i:])
        try:
            if harmless(canon(code)):
                return "\n".join(lines[:i]).strip(), code
        except Unknown:
            pass
    return text.strip(), None


def harmless(code):
    """Vrai si le code ne contient que du mini-Python : il ne peut alors toucher à rien sur l'ordinateur."""
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node, SAFE):
            return False
        if isinstance(node, ast.Call):
            f = node.func
            if not (isinstance(f, ast.Name) and f.id in ("print", "len", "range")
                    or isinstance(f, ast.Attribute) and f.attr == "append" and isinstance(f.value, ast.Name)):
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr != "append":
                return False
        elif isinstance(node, ast.Expr) and not isinstance(node.value, ast.Call):
            return False
    return True


def really_run(code):
    """Lance le programme avec le vrai Python (seulement si `harmless` a dit oui). Renvoie (sortie, erreur)."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=5)
        return r.stdout.rstrip("\n"), r.stderr.strip().splitlines()[-1] if r.returncode else ""
    except subprocess.TimeoutExpired:
        return "", "le programme ne s'arrête pas"


class Brain:
    def __init__(self, path):
        self.model, self.info = load(path)
        self.name = Path(path).stem
        self.lock = threading.Lock()
        self.size = sum(p.numel() for p in self.model.parameters())

    def write(self, ids):
        """Les morceaux de texte que le modèle écrit après `ids`."""
        with self.lock:
            for i in self.model.write(ids, stop=tok.END):
                yield i

    def reply(self, text):
        """Répond à un message. Renvoie des événements (sorte, contenu) au fur et à mesure."""
        question, code = find_code(text)
        if code is None:
            ids = tok.dialog(question)
            if len(ids) > self.model.config["context"] - 40:
                yield "note", "Ton message est trop long pour moi."
                return
            out = []
            for i in self.write(ids):
                out.append(i)
                yield "texte", tok.piece(i)
            if tok.CODE not in out:
                return
            body = out[out.index(tok.CODE) + 1:]
            code = tok.decode(body[:body.index(tok.CODE_END)] if tok.CODE_END in body else body)
            question = ""
        yield from self.imagine(code, question)

    def imagine(self, code, question=""):
        """Le world model : imagine l'exécution, puis la compare à la vraie."""
        try:
            code = canon(code)
            safe = harmless(code)
            real_trace, _ = trace(code) if safe else (None, None)
        except Unknown as e:
            yield "note", f"Je ne peux pas imaginer ce programme : {e}."
            return
        if not safe:
            yield "note", "Ce programme utilise des instructions que je n'ai pas encore apprises. Je ne le simule pas et je ne le lance pas."
            return
        ids = tok.dialog(question or "Que va afficher ce programme ?", code)
        if len(ids) > self.model.config["context"] - 60:
            yield "note", "Ce programme est trop long pour moi."
            return
        yield "monde", code
        thought = ""
        for i in self.write(ids):
            thought += tok.piece(i)
            yield "trace", tok.piece(i)
        steps, _, guess = thought.partition("\nSortie :\n")
        real, error = really_run(code)
        verdict = "erreur" if error else "juste" if guess == real else "surprise"
        yield "verdict", dict(verdict=verdict, imagine=guess, reel=real, erreur=error,
                              trace_ok=steps.split("\n") == real_trace, vraie_trace=real_trace)
        MEMORY.parent.mkdir(exist_ok=True)
        with open(MEMORY, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(date=datetime.now().isoformat(timespec="seconds"), code=code, imagine=guess,
                                    reel=real, verdict=verdict), ensure_ascii=False) + "\n")


def make_handler(brain, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, code, body, kind="application/json"):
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
            self.send(403, dict(erreur="accès refusé"))
            return False

        def do_GET(self):
            if not self.allowed():
                return
            if self.path == "/api/etat":
                return self.send(200, dict(version=brain.name, parametres=brain.size, exemples=brain.info.get("exemples"),
                                           minutes=brain.info.get("minutes"), note=brain.info.get("note")))
            f = (WEB / (self.path.split("?")[0].lstrip("/") or "index.html")).resolve()
            if f.is_relative_to(WEB.resolve()) and f.is_file() and f.suffix in TYPES:
                return self.send(200, f.read_bytes(), TYPES[f.suffix])
            self.send(404, dict(erreur="introuvable"))

        def do_POST(self):
            if not self.allowed():
                return
            try:
                text = str(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))["message"])
            except (ValueError, KeyError, TypeError):
                return self.send(400, dict(erreur="message manquant"))
            if self.path != "/api/chat":
                return self.send(404, dict(erreur="introuvable"))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            events = brain.reply(text)
            try:                                    # une ligne JSON par événement
                for event in events:
                    self.wfile.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass                                # bouton « Stop »
            finally:
                events.close()

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Discuter avec Jaris")
    ap.add_argument("--modele", help="par défaut : la dernière version dans models/")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--sans-navigateur", action="store_true")
    a = ap.parse_args()
    path = Path(a.modele) if a.modele else latest()
    if not path or not path.is_file():
        sys.exit("Pas de modèle. Entraîne-le d'abord : python -m jaris.train")
    brain = Brain(path)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(brain, a.port))
    print(f"Jaris {brain.name} ({brain.size:,} paramètres) : http://localhost:{a.port}   (Ctrl+C pour arrêter)")
    if not a.sans_navigateur:
        threading.Timer(1, webbrowser.open, [f"http://localhost:{a.port}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
