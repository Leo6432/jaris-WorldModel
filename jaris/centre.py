"""Le centre : le serveur qui garde le modèle commun et reçoit le travail des PC.

    python -m jaris.centre --modele models/commun.pt

Ce qu'il fait :
- il donne le modèle commun (un fichier de nombres) et dit où en est l'entraînement ;
- il distribue les morceaux de textes, pour que deux PC ne lisent pas les mêmes ;
- il reçoit le travail de chaque PC, le relit avec méfiance, fait la moyenne des travaux et ne la garde que si
  le modèle ne recule pas sur des textes jamais lus (jaris/commun.py).

Il ne reçoit et n'envoie jamais de programme : seulement des nombres et de petites fiches. Les PC qui aident
lancent jaris/poste.py.
"""
import argparse
import collections
import hashlib
import json
import os
import secrets
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

from . import commun, tokenizer as tok
from .flux import PARTS, Flux
from .grand import PER_PARAMETER, WORDS, rate, save_file, top_rate
from .model import SIZES, Jaris

PROTOCOL = 1                    # change quand les PC et le centre ne se comprendraient plus
SMALL = 64_000                  # taille maximale d'une petite fiche reçue, en octets
QUEUE = 32                      # travaux en attente au plus
RECENT = 2 * 3600               # le débit annoncé (jetons par seconde, tous les PC ensemble) est celui des 2 dernières heures


def fresh(size, seed=1):
    """Un modèle tout neuf (poids tirés au hasard), quand le centre démarre sans base : la sauvegarde qu'un seul PC aurait écrite."""
    spec = WORDS.read_text(encoding="utf-8")
    tok.use(spec)
    dim, layers, heads, context = SIZES[size]
    torch.manual_seed(seed)
    model = Jaris(tok.VOCAB, dim, layers, heads, context, horizon=8)
    return dict(model=model.state_dict(), config=model.config, tokenizer=spec, taille=size, jetons=0, version=0)


def mark(spec):
    """L'empreinte d'un tokenizer : le centre et les PC doivent avoir exactement le même."""
    return hashlib.sha256((spec or "").encode()).hexdigest()[:16]


class Hub:
    def __init__(self, model, folder, minutes=30., window=30., seqs=4, batches=4, planned=None, top=None, net=None, say=print, size=None):
        self.folder, self.minutes, self.window, self.say = Path(folder), minutes, window, say
        (self.folder / "travaux").mkdir(parents=True, exist_ok=True)
        kept = self.folder / "commun.pt"
        if kept.exists() or (model and Path(model).exists()):
            ck = torch.load(kept if kept.exists() else model, map_location="cpu", weights_only=True)
        elif size:
            ck = fresh(size)                                    # aucun modèle nulle part : l'entraînement commun commence ici
        else:
            raise SystemExit(f"Aucun modèle commun : ni {kept}, ni {model}. Donne --taille pour en commencer un.")
        tok.use(ck["tokenizer"])
        self.spec, self.size = ck["tokenizer"], ck.get("taille", "")
        net_model = Jaris(**ck["config"])
        net_model.load_state_dict(ck["model"])
        params = sum(p.numel() for p in net_model.parameters())
        flux = Flux(self.folder / "flux", net_model.config["context"], net=net)
        fixed = np.random.default_rng(0)
        checks = [flux.batch(seqs, fixed, "val") for _ in range(batches)]      # toujours les mêmes textes jamais lus
        self.centre = commun.Centre(net_model, checks, 0, top or top_rate(params), planned or PER_PARAMETER * params)
        self.centre.tokens, self.centre.version = ck.get("jetons", 0), ck.get("version", 0)      # la version voyage avec les poids
        self.params, self.lock, self.busy = params, threading.Lock(), threading.Lock()
        self.leases, self.exams, self.pending, self.results, self.seen, self.first = {s: 0 for s in PARTS}, [], set(), {}, {}, None
        self.limit = commun.packed_size({n: tuple(p.shape) for n, p in net_model.named_parameters()}) + 4096
        self.marks = collections.deque([(time.time(), self.centre.tokens)], maxlen=500)      # (quand, jetons lus) à chaque fusion
        state = self.folder / "etat.json"
        if state.exists():
            old = json.loads(state.read_text(encoding="utf-8"))
            self.leases, self.exams = {**self.leases, **old["morceaux"]}, old["examens"]
        self.file = None
        self.publish()

    # -- ce que le centre donne
    def publish(self):
        """Écrit le modèle commun dans un fichier que les PC téléchargent. L'ancien fichier reste le temps des téléchargements en cours."""
        path = self.folder / f"modele.{self.centre.version}.bin"
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            commun.pack_to(tmp, {n: p.detach() for n, p in self.centre.model.named_parameters()})
            os.replace(tmp, path)
        old, self.file = self.file, path
        for other in self.folder.glob("modele.*.bin"):
            if other not in (path, old):
                other.unlink(missing_ok=True)

    def save(self):
        c = self.centre
        save_file(dict(model={n: p.detach() for n, p in c.model.named_parameters()}, config=c.model.config, tokenizer=self.spec,
                       taille=self.size, jetons=c.tokens, version=c.version, minutes=0, exemples=None,
                       note=dict(erreur_textes_jamais_vus=round(c.error, 4))),
                  self.folder / "commun.pt")
        tmp = self.folder / "etat.tmp"
        tmp.write_text(json.dumps(dict(version=c.version, morceaux=self.leases, examens=self.exams[-5000:])), encoding="utf-8")
        os.replace(tmp, self.folder / "etat.json")

    def flow(self, now=None):
        """Jetons lus par seconde, tous les PC ensemble, sur les deux dernières heures (None tant qu'on ne sait pas)."""
        now = now or time.time()
        recent = [m for m in self.marks if now - m[0] <= RECENT]
        if len(recent) < 2 or recent[-1][0] - recent[0][0] < 60:
            return None
        return round((recent[-1][1] - recent[0][1]) / (recent[-1][0] - recent[0][0]), 1)

    def status(self):
        c, now = self.centre, time.time()
        return dict(protocole=PROTOCOL, version=c.version, jetons=c.tokens, prevu_jetons=c.planned, avancement=round(c.tokens / c.planned, 6),
                    erreur=round(c.error, 4), taille=self.size, parametres=self.params, config=c.model.config, vocabulaire=mark(self.spec),
                    minutes=self.minutes, vitesse=rate(c.top, c.tokens, c.planned), attente=len(c.waiting), ecartes=c.refused,
                    postes=sum(now - t < 2 * self.minutes * 60 + 600 for t in self.seen.values()), examens=self.exams[-300:],
                    journal=c.journal[-20:], taille_modele=self.file.stat().st_size, debit=self.flow(now))

    def full(self):
        """Plus de place pour un travail de plus ? Il faut la sienne, celle d'un nouveau fichier du modèle et d'une sauvegarde."""
        return shutil.disk_usage(self.folder).free < 5 * self.limit or len(self.centre.waiting) >= QUEUE

    def lend(self, who):
        with self.lock:
            self.seen[str(who)[:40]] = time.time()
            c = self.centre
            return dict(version=c.version, vitesse=rate(c.top, c.tokens, c.planned), minutes=self.minutes)

    def lease(self, source):
        if source not in self.leases:
            raise ValueError("source inconnue")
        with self.lock:
            self.leases[source] += 1
            return self.leases[source] - 1

    # -- ce que le centre reçoit
    def take(self, path, version, tokens, who):
        """Un travail vient d'arriver dans un fichier. Renvoie (ticket, "") s'il est mis en attente, sinon (None, pourquoi)."""
        try:
            change = commun.opened(path)
            limit = 2 * self.minutes * 60 * 200_000             # aucun PC ne lit autant de jetons en un tour
            if not 0 < tokens <= limit:
                raise ValueError("nombre de jetons impossible")
            with self.lock:
                if len(self.centre.waiting) >= QUEUE:
                    raise ValueError("trop de travaux en attente, réessaie plus tard")
            why = self.centre.check(change, version, 0)             # la lecture du fichier peut être longue : hors du verrou
        except (ValueError, KeyError, OSError) as e:
            why = str(e) or "envoi illisible"
        if why:
            Path(path).unlink(missing_ok=True)
            return None, why
        ticket = secrets.token_hex(8)
        with self.lock:
            self.centre.waiting.append(dict(change=change, version=version, tranche=0, jetons=tokens, qui=str(who)[:40], part=0.,
                                            ticket=ticket, fichier=str(path)))
            self.pending.add(ticket)
            self.first = self.first or time.time()
        return ticket, ""

    def exam(self, report):
        """Un PC rapporte la note du modèle commun à l'examen. On ne garde que des nombres plausibles."""
        version, note = int(report["version"]), float(report["note"])
        levels = {str(k)[:40]: float(v) for k, v in dict(report["niveaux"]).items()}
        if not (0 <= version <= self.centre.version and 0 <= note <= 100 and len(levels) <= 8 and all(0 <= v <= 100 for v in levels.values())):
            raise ValueError("note impossible")
        with self.lock:
            self.exams.append(dict(version=version, jetons=self.centre.tokens, quand=round(time.time()), note=round(note, 1),
                                   niveaux={k: round(v, 1) for k, v in levels.items()}))

    def result(self, ticket):
        return self.results.get(ticket) or dict(etat="attente" if ticket in self.pending else "inconnu")

    def tick(self):
        """De temps en temps : fusionner les travaux arrivés. Un seul à la fois, et jamais pendant qu'on répond à un PC."""
        if not self.first or time.time() - self.first < self.window or not self.busy.acquire(blocking=False):
            return False
        try:
            with self.lock:                                         # ce qui arrive pendant la fusion attendra la suivante
                works, self.centre.waiting, self.first = self.centre.waiting, [], None
            before = self.centre.version
            parts = self.centre.merge(works)
            for w in works:
                Path(w["fichier"]).unlink(missing_ok=True)
                w.pop("change", None)
            if self.centre.version != before:
                self.publish()
                self.marks.append((time.time(), self.centre.tokens))
            self.save()
            for w, part in zip(works, parts):                       # le verdict, une fois le nouveau modèle écrit sur le disque
                self.results[w["ticket"]] = dict(etat="garde" if part else "ecarte", part=part, version=self.centre.version)
                self.pending.discard(w["ticket"])
            while len(self.results) > 2000:
                self.results.pop(next(iter(self.results)))
            self.say(f"fusion : {sum(bool(p) for p in parts)} travail(aux) gardé(s) sur {len(parts)}, version {self.centre.version}, "
                     f"erreur {self.centre.error:.4f}, {self.centre.tokens / 1e6:.1f} millions de jetons")
            return True
        finally:
            self.busy.release()


def make_handler(hub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def send(self, code, body):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def small(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not 0 <= size <= SMALL:
                raise ValueError("fiche trop grande")
            body = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("fiche incomprise")
            return body

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/etat":
                return self.send(200, hub.status())
            if url.path == "/":                                 # pour une personne qui ouvre l'adresse : le serveur est-il en vie ?
                s = hub.status()
                return self.send(200, dict(jaris="serveur commun de l'entraînement", version=s["version"], postes=s["postes"],
                                           avancement=s["avancement"], erreur=s["erreur"], parametres=s["parametres"]))
            if url.path == "/travail":
                return self.send(200, hub.result(parse_qs(url.query).get("ticket", [""])[0]))
            if url.path == "/modele":
                path = hub.file
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(path.stat().st_size))
                self.send_header("X-Version", path.name.split(".")[1])
                self.end_headers()
                with open(path, "rb") as f:
                    while piece := f.read(1 << 20):
                        self.wfile.write(piece)
                return
            self.send(404, dict(erreur="introuvable"))

        def do_POST(self):
            url = urlparse(self.path)
            try:
                if url.path == "/pret":
                    return self.send(200, hub.lend(self.small().get("qui", "")))
                if url.path == "/morceau":
                    return self.send(200, dict(numero=hub.lease(self.small().get("source"))))
                if url.path == "/examen":
                    hub.exam(self.small())
                    return self.send(200, dict(recu=True))
                if url.path == "/travail":
                    q = parse_qs(url.query)
                    size = int(self.headers.get("Content-Length") or 0)
                    if not 0 < size <= hub.limit:                   # refusé avant d'en lire un seul octet
                        self.close_connection = True
                        return self.send(413, dict(recu=False, pourquoi="envoi trop gros"))
                    if hub.full():                                  # pareil : jamais un disque rempli par des envois
                        self.close_connection = True
                        return self.send(503, dict(recu=False, pourquoi="trop de travaux en attente, réessaie plus tard"))
                    path = hub.folder / "travaux" / f"{secrets.token_hex(8)}.bin"
                    with open(path, "wb") as f:
                        left = size
                        while left:
                            piece = self.rfile.read(min(left, 1 << 20))
                            if not piece:
                                break
                            f.write(piece)
                            left -= len(piece)
                    if left:
                        path.unlink(missing_ok=True)
                        return self.send(400, dict(recu=False, pourquoi="envoi interrompu"))
                    ticket, why = hub.take(path, int(q["version"][0]), int(q["jetons"][0]), q.get("qui", [""])[0])
                    return self.send(200 if ticket else 422, dict(recu=bool(ticket), ticket=ticket, pourquoi=why))
            except (ValueError, KeyError, TypeError, IndexError) as e:
                return self.send(400, dict(erreur=str(e) or "demande incomprise"))
            self.send(404, dict(erreur="introuvable"))

    return Handler


def serve(hub, port, host="0.0.0.0"):
    """Lance le serveur et la fusion régulière. Renvoie le serveur (server.shutdown() pour l'arrêter)."""
    server = ThreadingHTTPServer((host, port), make_handler(hub))
    server.daemon_threads = True

    def clock():
        while not getattr(server, "over", False):
            try:
                hub.tick()
            except Exception as e:                              # une fusion ratée ne doit pas arrêter le centre
                hub.say(f"fusion impossible : {type(e).__name__} : {e}")
            time.sleep(1)

    threading.Thread(target=clock, daemon=True).start()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    ap = argparse.ArgumentParser(description="Le centre de l'entraînement à plusieurs")
    ap.add_argument("--modele", default="models/commun.pt", help="la base commune, si un PC en a déjà entraîné une")
    ap.add_argument("--taille", choices=SIZES, help="sans base : commencer un modèle neuf de cette taille")
    ap.add_argument("--sequences", type=int, default=4, help="textes jamais lus par lot, pour vérifier chaque fusion")
    ap.add_argument("--lots", type=int, default=4, help="lots de textes jamais lus (moins = fusion plus rapide, mesure moins fine)")
    ap.add_argument("--dossier", default="data/centre")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--minutes", type=float, default=30, help="durée d'un tour sur chaque PC")
    ap.add_argument("--attente", type=float, default=30, help="secondes d'attente d'autres travaux avant de fusionner")
    ap.add_argument("--jetons", type=float, help="plan complet, en jetons (par défaut : 20 par paramètre)")
    a = ap.parse_args()
    hub = Hub(a.modele, a.dossier, a.minutes, a.attente, a.sequences, a.lots, planned=int(a.jetons) if a.jetons else None, size=a.taille)
    server = serve(hub, a.port)
    s = hub.status()
    print(f"Centre prêt sur le port {a.port} : version {s['version']}, {s['parametres'] / 1e6:.0f} millions de paramètres, "
          f"erreur {s['erreur']}, {s['avancement']:.2%} du plan. Ctrl+C pour arrêter.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.over = True
        server.shutdown()
        hub.save()


if __name__ == "__main__":
    main()
