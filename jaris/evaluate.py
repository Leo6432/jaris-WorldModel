"""Note Jaris sur des exemples mis de côté, que l'entraînement n'a jamais vus.

    python -m jaris.evaluate            note la dernière version
    python -m jaris.evaluate models/v1.pt

Pour le world model, on le laisse aussi écrire tout seul, puis on compare ce qu'il annonce
avec ce que le vrai Python affiche.
"""
import contextlib
import io
import json
import sys
from datetime import date
from pathlib import Path

from . import data, tokenizer as tok
from .model import load
from .train import score
from .versions import latest
from .world import trace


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


def main(path=None, n=200):
    path = Path(path or latest() or sys.exit("Aucun modèle. Entraîne-le d'abord : python -m jaris.train"))
    model, ck = load(path)
    test = data.held_out()
    note = score(model, test)
    programs = [s["code"] for s in test if s["kind"] == "monde"][:n]
    right, shown = 0, {}
    for code in programs:
        steps, out = imagine(model, code)
        truth, real_out = trace(code)
        assert real_out == real(code)
        right += out == real_out
        kind = "rate" if out != real_out else "reussi" if steps.split("\n") == truth else None
        if kind and kind not in shown and 7 <= len(truth) <= 16 and ("for " in code or "while " in code):
            shown[kind] = dict(code=code, imagine=steps.split("\n")[:40], vrai=truth, sortie_imaginee=out[:200], vraie_sortie=real_out)
    note["monde"]["sortie_exacte_en_ecrivant_seul"] = round(right / len(programs), 4)
    note["monde"]["programmes_lances"] = len(programs)
    result = dict(date=date.today().isoformat(), parametres=sum(p.numel() for p in model.parameters()), config=model.config,
                  minutes=ck["minutes"], exemples=ck["exemples"], note=note, exemples_montres=shown)
    print(json.dumps({k: v for k, v in result.items() if k != "exemples_montres"}, indent=1, ensure_ascii=False))
    path.with_suffix(".json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
