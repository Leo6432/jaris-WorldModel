"""Note Jaris sur des exemples mis de côté, que l'entraînement n'a jamais vus.

    python -m jaris.evaluate models/jaris.pt

Pour le world model, on le laisse aussi écrire tout seul, puis on compare ce qu'il annonce
avec ce que le vrai Python affiche.
"""
import contextlib
import io
import json
import sys
from pathlib import Path

from . import data, tokenizer as tok
from .model import load
from .train import score


def real(code):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})                              # sans danger : ce sont nos programmes en mini-Python
    return out.getvalue().rstrip("\n")


def imagine(model, code):
    """Ce que le modèle annonce : (trace, sortie)."""
    text = tok.decode(model.write(tok.dialog("Que va afficher ce programme ?", code), stop=tok.END))
    steps, _, out = text.partition("\nSortie :\n")
    return steps, out


def main(path, n=200):
    model, ck = load(path)
    test = data.held_out()
    note = score(model, test)
    programs = [s["code"] for s in test if s["kind"] == "monde"][:n]
    right = sum(imagine(model, code)[1] == real(code) for code in programs)
    note["monde"]["sortie_exacte_en_ecrivant_seul"] = round(right / len(programs), 4)
    note["monde"]["programmes_lances"] = len(programs)
    result = dict(parametres=sum(p.numel() for p in model.parameters()), minutes=ck["minutes"], exemples=ck["exemples"], note=note)
    print(json.dumps(result, indent=1, ensure_ascii=False))
    Path(path).with_suffix(".json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models/jaris.pt")
