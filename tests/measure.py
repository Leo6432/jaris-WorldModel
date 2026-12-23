"""Mesure le world model : combien de fois Jaris prédit-il exactement le résultat d'un programme ?

    python tests/measure.py --moteur http://127.0.0.1:8089 --n 40
"""
import argparse
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from jaris import Engine                                                       # noqa: E402
from programs import make                                                      # noqa: E402

STYLES = {
    "direct": "Sans exécuter ce programme Python, écris exactement ce qu'il affiche, dans un bloc ```text et rien d'autre.",
    "pas à pas": "Sans exécuter ce programme Python, suis-le pas à pas : note brièvement la valeur des variables à chaque étape. "
                 "Termine par exactement ce qu'il affiche, dans un bloc ```text.",
}


def prompt(style, code):
    return [dict(role="user", content=f"{STYLES[style]}\n\n```python\n{code}\n```")]


def answer(text):
    blocks = re.findall(r"```(?:text|txt|output)?\n(.*?)(?:```|$)", text, re.S)
    return clean(blocks[-1] if blocks else text)


def clean(s):
    return "\n".join(l.rstrip() for l in s.strip().splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moteur", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parallele", type=int, default=4)
    ap.add_argument("--styles", nargs="*", default=list(STYLES))
    ap.add_argument("--voir", action="store_true")
    a = ap.parse_args()
    e = Engine(argparse.Namespace(moteur=a.moteur, modele="m", taille="moyen", contexte=8192))
    codes = make(a.n, a.seed)
    truth = [clean(subprocess.run([sys.executable, "-I", "-c", c], capture_output=True, text=True).stdout) for c in codes]
    for style in a.styles:
        t = time.time()
        with ThreadPoolExecutor(a.parallele) as pool:
            out = list(pool.map(lambda c: "".join(x for k, x in e.stream(prompt(style, c), 0, False, 1200) if k == "texte"), codes))
        ok = [answer(o) == v for o, v in zip(out, truth)]
        print(f"{style:10s} {sum(ok)}/{len(ok)} exacts   ({time.time() - t:.0f} s)", flush=True)
        if a.voir:
            for c, o, v, k in zip(codes, out, truth, ok):
                if not k:
                    print("-" * 60, c, "| VRAI", v, "| IMAGINÉ", answer(o), sep="\n")


if __name__ == "__main__":
    main()
