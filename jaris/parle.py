"""Jaris répond à une question : pour l'essayer en direct, pendant ou après son entraînement.

    python -m jaris.parle                         le grand modèle (dossier JarisModele)
    python -m jaris.parle --modele chemin.pt      un autre modèle

Le programme garde le modèle chargé et lit une question par ligne, en JSON :   {"id": 1, "texte": "Bonjour"}
Il écrit, toujours une ligne de JSON à la fois :
    {"pret": true, "appareil": "...", "jetons": ..., "minutes": ...}      une fois le modèle chargé
    {"id": 1, "morceau": "Bon"}                                           la réponse, morceau par morceau
    {"id": 1, "fin": true, "reponse": "Bonjour ! ..."}                    la réponse entière
    {"id": 1, "erreur": "..."}                                            si la question n'a pas pu être traitée

Pendant un entraînement, c'est le programme d'entraînement lui-même qui répond (jaris/grand.py), avec ces mêmes
fonctions : la carte graphique n'a pas la place pour deux copies du modèle.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from . import tokenizer as tok
from .versions import GRAND

LIMIT = 200                                     # jetons d'une réponse, au plus
LONGEST = 4000                                  # caractères d'une question, au plus


def words(model, text, limit=LIMIT, temperature=.7):
    """La réponse de Jaris à `text`, morceau par morceau."""
    room = max(8, model.config["context"] - limit - 2)
    ids = [tok.YOU] + tok.encode(text.strip()[:LONGEST])[-room:] + [tok.ME]         # une question trop longue : on garde sa fin
    limit, writer = min(limit, model.config["context"] - len(ids)), tok.Writer()
    with torch.no_grad():
        for _, i in zip(range(limit), model.write(ids, stop=tok.END, temperature=temperature)):
            piece = writer.feed(i)
            if piece:
                yield piece


def reply(model, text, limit=LIMIT, temperature=.7):
    """La réponse entière."""
    return "".join(words(model, text, limit, temperature)).strip()


def serve(model, lines, say, limit=LIMIT):
    """Répond à chaque question lue. Une question mal écrite ne doit jamais arrêter le programme."""
    for line in lines:
        if not line.strip():
            continue
        ask = None
        try:
            ask = json.loads(line)
            said = []
            for piece in words(model, str(ask["texte"]), limit):
                said.append(piece)
                say(dict(id=ask.get("id"), morceau=piece))
            say(dict(id=ask.get("id"), fin=True, reponse="".join(said).strip()))
        except Exception as e:
            say(dict(id=ask.get("id") if isinstance(ask, dict) else None, erreur=f"{type(e).__name__} : {str(e)[:300]}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default=str(GRAND / "commun.pt"))
    ap.add_argument("--processeur", action="store_true", help="ne pas utiliser la carte graphique")
    ap.add_argument("--jetons", type=int, default=LIMIT, help="longueur d'une réponse, au plus")
    a = ap.parse_args()
    for stream in (sys.stdin, sys.stdout, sys.stderr):           # Windows : sans ça, les accents arrivent abîmés
        stream.reconfigure(encoding="utf-8", errors="replace")

    def say(thing):
        print(json.dumps(thing, ensure_ascii=False), flush=True)

    from .deporte import half
    from .model import load
    path = Path(a.modele)
    if not path.exists():
        say(dict(erreur=f"Il n'y a pas encore de modèle sauvegardé ({path})."))
        raise SystemExit(1)
    model, ck = load(path, "cpu")
    device = "processeur"
    if torch.cuda.is_available() and not a.processeur:
        params = sum(p.numel() for p in model.parameters())
        if torch.cuda.mem_get_info()[0] > 2 * params + 2 ** 30:      # la copie en demi-précision tient dans la carte
            model, device = half(model, "cuda"), torch.cuda.get_device_name(0)
    say(dict(pret=True, appareil=device, jetons=ck.get("jetons", 0), minutes=ck.get("minutes", 0), taille=ck.get("taille", "")))
    serve(model.eval(), sys.stdin, say, a.jetons)


if __name__ == "__main__":
    main()
