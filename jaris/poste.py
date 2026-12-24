"""Le poste : un PC qui aide à entraîner le modèle commun.

    python -m jaris.poste --centre https://…        (l'application Jaris le lance pour toi)

Tour après tour : il prend le modèle commun au centre (jaris/centre.py), l'entraîne un moment sur des textes
que personne d'autre ne lit, puis renvoie ce qui a changé. Le centre garde ce travail s'il ne fait pas
reculer le modèle.

Ce PC n'envoie que des nombres calculés à partir de textes publics, la note du modèle à l'examen et un
identifiant tiré au hasard. Il ne reçoit jamais de programme, seulement des nombres relus avec méfiance.
"""
import argparse
import json
import math
import os
import secrets
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch

from . import commun, examen, tokenizer as tok
from .centre import PROTOCOL, mark
from .flux import Flux
from .grand import WORDS, Calm, Engine
from .mesure import METHODS
from .model import Jaris

BIGGEST_MODEL = 2_000_000_000       # un centre qui annoncerait un modèle plus gros que ça serait refusé


class Web:
    """Les échanges avec le centre : de petites fiches, et deux gros fichiers de nombres (le modèle, le travail)."""

    def __init__(self, address, tries=4):
        if not address.startswith(("http://", "https://")):
            raise SystemExit("L'adresse du centre doit commencer par http:// ou https://")
        self.address, self.tries = address.rstrip("/"), tries

    def ask(self, path, body=None, data=None, headers=None, timeout=60):
        """Une demande. Les réponses « non » du centre (travail refusé…) sont rendues telles quelles ; une panne est réessayée."""
        wait = 2
        for attempt in range(self.tries):
            try:
                payload = json.dumps(body).encode() if body is not None else data() if data else None
                request = urllib.request.Request(self.address + path, data=payload, headers=headers or {},
                                                 method="POST" if payload is not None else "GET")
                with urllib.request.urlopen(request, timeout=timeout) as answer:
                    return json.loads(answer.read(4_000_000))
            except urllib.error.HTTPError as e:
                try:
                    return json.loads(e.read(100_000))
                except ValueError:
                    problem = f"le centre a répondu {e.code}"
            except (urllib.error.URLError, OSError, ValueError) as e:
                problem = f"{type(e).__name__} : {e}"
            finally:
                if data and payload is not None:
                    payload.close()
            if attempt < self.tries - 1:
                time.sleep(wait)
                wait *= 3
        raise ConnectionError(f"Le centre ne répond pas ({problem}).")

    def download(self, path, to, expected):
        """Télécharge le modèle commun dans un fichier. Renvoie sa version. Refuse un fichier qui n'a pas la taille attendue."""
        tmp = Path(str(to) + ".tmp")
        with urllib.request.urlopen(self.address + path, timeout=120) as answer:
            if int(answer.headers.get("Content-Length") or -1) != expected:
                raise ValueError("le modèle proposé par le centre n'a pas la taille attendue")
            version, left = int(answer.headers["X-Version"]), expected
            with open(tmp, "wb") as f:
                while left:
                    piece = answer.read(min(left, 1 << 20))
                    if not piece:
                        raise ConnectionError("téléchargement interrompu")
                    f.write(piece)
                    left -= len(piece)
        os.replace(tmp, to)
        return version

    def upload(self, path, file):
        size = os.path.getsize(file)
        return self.ask(path, data=lambda: open(file, "rb"), timeout=3600,
                        headers={"Content-Length": str(size), "Content-Type": "application/octet-stream"})


def identity(folder):
    """Un identifiant tiré au hasard, gardé dans le dossier : il ne dit rien de la personne ni du PC."""
    path = folder / "poste.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return dict(qui=secrets.token_hex(8), jetons=0, tours=0, gardes=0)


def work(a, net=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folder = Path(a.dossier)
    folder.mkdir(parents=True, exist_ok=True)
    board, stop, start = folder / "poste.suivi.json", folder / "poste.stop", time.time()
    stop.unlink(missing_ok=True)
    web, me = Web(a.centre), identity(folder)
    tok.use(Path(a.vocabulaire).read_text(encoding="utf-8"))
    hub = web.ask("/etat")
    if hub.get("protocole") != PROTOCOL:
        raise SystemExit("Cette version de Jaris ne sait plus parler au centre de l'entraînement : il faut mettre Jaris à jour.")
    if hub.get("vocabulaire") != mark(tok.NOW.spec):
        raise SystemExit("Ce Jaris n'a pas le même tokenizer que le modèle commun : il faut mettre Jaris à jour.")
    config = hub["config"]
    if config["vocab"] != tok.VOCAB or hub["parametres"] > BIGGEST_MODEL or not 16 <= config["context"] <= 8192:
        raise SystemExit("Le modèle annoncé par le centre est impossible.")
    model = Jaris(**config)
    sizes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    expected, limit = commun.packed_size(sizes), a.heures * 3600 if a.heures else None
    seen_by = dict(methode=a.methode, appareil=torch.cuda.get_device_name(0) if device == "cuda" else "processeur",
                   parametres=hub["parametres"], taille=hub.get("taille", ""), historique=[], prevu=round(limit / 60, 2) if limit else None)
    session = dict(jetons=0, tours=0, gardes=0)

    def over():
        return stop.exists() or (limit and time.time() - start >= limit) or (a.tours and session["tours"] >= a.tours)

    def report(etat, **more):
        seen_by.update(etat=etat, minutes=round((time.time() - start) / 60, 2), maj=time.time(), jetons=session["jetons"],
                       tours=session["tours"], gardes=session["gardes"], mes_jetons=me["jetons"], **more)
        seen_by["commun"] = {k: hub.get(k) for k in ("version", "jetons", "prevu_jetons", "avancement", "erreur", "postes", "examens")}
        board.with_suffix(".tmp").write_text(json.dumps(seen_by, ensure_ascii=False), encoding="utf-8")
        os.replace(board.with_suffix(".tmp"), board)

    def say(line):
        print(line, flush=True)

    report("connexion")
    flux = Flux(folder / "flux", config["context"], device, net=net,
                lease=lambda source: web.ask("/morceau", dict(source=source))["numero"])
    engine, base, version, seqs, group = None, None, None, a.sequences, a.groupe
    calm = Calm(a.puissance, a.chaleur if device == "cuda" else 0, say, stop.exists)
    rng, examined, pause, end = np.random.default_rng(int(me["qui"], 16) % 2 ** 32 + me["tours"]), 0., a.examen * 60, "arrêté"
    say(f"Connecté au centre : modèle de {hub['parametres'] / 1e6:.0f} millions de paramètres, version {hub['version']}, "
        f"{hub['postes']} PC actif(s). Façon d'entraîner : {a.methode}, sur {seen_by['appareil']}.")
    try:
        while not over():
            loan = web.ask("/pret", dict(qui=me["qui"]))
            if version != loan["version"]:
                report("téléchargement")
                say(f"Je télécharge le modèle commun (version {loan['version']}, {expected / 2 ** 30:.2f} Go)…")
                version = web.download("/modele", folder / "modele.bin", expected)
                base = commun.opened(folder / "modele.bin")
                if base.shapes != sizes:
                    raise ValueError("le modèle reçu n'a pas la forme annoncée")
            if engine is None:
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        p.copy_(base[name])
                engine = Engine(model, a.methode, loan["vitesse"], device)
                report("textes")
                flux.wait(say)
            else:
                engine.load(base)                           # on repart toujours du modèle commun, jamais d'un travail refusé
            if time.time() - examined > pause:              # l'examen du modèle commun, sans y passer plus de 3 % du temps
                try:
                    with engine.cast():
                        note = examen.take(engine.model, device, per=a.questions)
                    web.ask("/examen", dict(version=version, note=note["note"], niveaux=note["niveaux"], qui=me["qui"]))
                    say(f"      examen du modèle commun : {note['note']} sur 100 ({note['secondes']:.0f} s)")
                    pause = max(a.examen * 60, min(3600, note["secondes"] / .03))
                except Exception as e:
                    say(f"      examen impossible pour l'instant : {type(e).__name__} : {str(e)[:150]}")
                examined = time.time()

            report("en cours", version=version)
            finish, tokens, log, last = time.time() + loan["minutes"] * 60, 0, [], time.time()
            while time.time() < finish and not over():
                try:
                    made = engine.step(lambda: flux.batch(seqs, rng), group, loan["vitesse"], a.monde, calm)
                except torch.cuda.OutOfMemoryError:
                    if seqs == 1:
                        raise
                    seqs, group = max(1, seqs // 2), group * 2
                    engine.forget()
                    say(f"      mémoire de la carte graphique pleine : je passe à {seqs} séquence(s) par calcul")
                    continue
                log += made
                tokens += sum(m[2] for m in made)
                if not math.isfinite(made[-1][0]):
                    raise RuntimeError("le calcul a donné des nombres invalides")
                if time.time() - last > a.journal:
                    error, speed = sum(l[0] for l in log) / len(log), sum(l[2] for l in log) / (time.time() - last)
                    seen_by["historique"] = (seen_by["historique"] + [[round((time.time() - start) / 60, 2), round(error, 4)]])[-600:]
                    session["jetons"] += sum(l[2] for l in log)
                    report("en cours", erreur=round(error, 4), vitesse=round(speed), version=version, textes=dict(souci=flux.trouble),
                           temperature=calm.last, puissance=calm.power)
                    session["jetons"] -= sum(l[2] for l in log)
                    log, last = [], time.time()
            if not tokens:
                break
            session["jetons"] += tokens
            report("envoi")
            weights = engine.weights()
            size = commun.pack_to(folder / "travail.bin", commun.Lazy(sizes, lambda name: weights[name] - base[name]))
            say(f"Tour fini : {tokens / 1e6:.2f} millions de jetons lus. J'envoie mon travail ({size / 2 ** 30:.2f} Go)…")
            answer = web.upload(f"/travail?version={version}&jetons={tokens}&qui={me['qui']}", folder / "travail.bin")
            (folder / "travail.bin").unlink(missing_ok=True)
            session["tours"] += 1
            me["tours"] += 1
            if not answer.get("recu"):
                say(f"      le centre n'a pas pris ce travail : {answer.get('pourquoi') or answer.get('erreur')}")
                continue
            report("attente")
            waited, result = time.time(), dict(etat="attente")
            while result.get("etat") == "attente" and time.time() - waited < a.patience and not stop.exists():
                time.sleep(a.pause)
                result = web.ask(f"/travail?ticket={answer['ticket']}")
            if result.get("etat") == "garde":
                session["gardes"] += 1
                me.update(jetons=me["jetons"] + tokens, gardes=me["gardes"] + 1)
            hub = web.ask("/etat")
            say(f"      travail {'gardé' if result.get('etat') == 'garde' else 'non gardé'} ; modèle commun : version {hub['version']}, "
                f"erreur {hub['erreur']}, {hub['avancement']:.3%} du plan")
        end = "pause" if limit and time.time() - start >= limit else "arrêté"
    finally:
        stop.unlink(missing_ok=True)
        (folder / "poste.json").write_text(json.dumps(me), encoding="utf-8")
        flux.close()
        if flux.ready():
            flux.save()
        report(end)
    say(f"Séance finie : {session['tours']} tour(s), dont {session['gardes']} gardé(s) par le centre, "
        f"{session['jetons'] / 1e6:.2f} millions de jetons lus.")
    return session


def main():
    ap = argparse.ArgumentParser(description="Aider à entraîner le modèle commun de Jaris")
    ap.add_argument("--centre", required=True, help="adresse du centre de l'entraînement")
    ap.add_argument("--dossier", default="data/poste")
    ap.add_argument("--methode", choices=METHODS, default="deporte", help="voir python -m jaris.mesure")
    ap.add_argument("--heures", type=float, help="durée de cette séance (sans : jusqu'à l'arrêt)")
    ap.add_argument("--tours", type=int, help="s'arrêter après ce nombre de tours")
    ap.add_argument("--sequences", type=int, default=2)
    ap.add_argument("--groupe", type=int, default=16)
    ap.add_argument("--monde", type=float, default=.2)
    ap.add_argument("--puissance", type=float, default=1., help="part du temps où la carte graphique travaille (0.5 = chauffe moins, deux fois plus lent)")
    ap.add_argument("--chaleur", type=float, default=83, help="température de la carte (°C) à partir de laquelle on fait une pause ; 0 = jamais")
    ap.add_argument("--examen", type=float, default=5, help="examen du modèle commun au plus toutes les … minutes")
    ap.add_argument("--questions", type=int, default=examen.PER_TEST)
    ap.add_argument("--journal", type=float, default=60, help="écrire où j'en suis toutes les … secondes")
    ap.add_argument("--patience", type=float, default=1800, help="secondes d'attente du verdict du centre")
    ap.add_argument("--pause", type=float, default=3, help="secondes entre deux questions au centre pendant l'attente")
    ap.add_argument("--vocabulaire", default=str(WORDS))
    work(ap.parse_args())


if __name__ == "__main__":
    main()
