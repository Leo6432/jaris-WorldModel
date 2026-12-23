"""Fait passer à Jaris les vrais tests de lm-evaluation-harness (EleutherAI).

    pip install lm-eval
    python -m jaris.official                             tous les tests, sur la dernière version
    python -m jaris.official --modele models/v1.pt --tests humaneval mbpp

Jaris doit devenir un assistant qui parle, cherche et code. Les tests sont rangés ainsi :

  parler     french_bench_grammar, french_bench_vocab   choisir la phrase correcte (QCM)
             french_bench_trivia                        culture générale en français
  chercher   french_bench_fquadv2                       trouver la réponse dans un texte donné
             french_bench_reading_comp                  comprendre un texte (QCM)
  coder      humaneval, mbpp                            écrire une fonction qui passe des tests
  imaginer   cruxeval_output                            deviner ce que renvoie une fonction (world model)

Les questions, les réglages et la notation sont ceux de lm-evaluation-harness, sans changement.
Attention : les tests de code exécutent ce que le modèle écrit.
"""
import argparse
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from lm_eval.api.model import LM

from . import tokenizer as tok
from .model import load
from .versions import latest

ABILITIES = {
    "parler": ["french_bench_grammar", "french_bench_vocab", "french_bench_trivia"],
    "chercher": ["french_bench_fquadv2", "french_bench_reading_comp"],
    "coder": ["humaneval", "mbpp"],
    "imaginer": ["cruxeval_output"],
}
MAIN = ["acc,none", "pass@1,create_test", "pass_at_1,none", "exact,none"]          # la note retenue pour chaque test
MODEL = None


def start(path):
    global MODEL
    torch.set_num_threads(1)
    MODEL = load(path)[0]


def prompt(context, room):
    """Jaris lit la question comme un message. Si elle est trop longue pour lui, il n'en voit que la fin."""
    keep = MODEL.config["context"] - room - 2
    return [tok.YOU] + tok.encode(context)[-keep:] + [tok.ME]


def answer(job):
    i, context, opts = job
    until = opts.get("until") or []
    until = [until] if isinstance(until, str) else until
    limit = min(int(opts.get("max_gen_toks", 256)), MODEL.config["context"] // 4)
    hot = float(opts.get("temperature") or 0) if opts.get("do_sample") else 0.
    torch.manual_seed(i)                              # chaque essai d'une même question tire au sort différemment
    text = ""
    for n, t in enumerate(MODEL.write(prompt(context, limit), stop=tok.END, temperature=hot)):
        text += tok.piece(t)
        if n + 1 >= limit or any(u in text for u in until):
            break
    for u in until:
        text = text.split(u)[0]
    return text


class JarisLM(LM):
    """Ce que lm-evaluation-harness attend d'un modèle : écrire une suite, ou dire si une suite est probable."""

    def __init__(self, path, workers=4):
        super().__init__()
        self.path, self.workers = str(path), workers
        start(self.path)

    def generate_until(self, requests, disable_tqdm=False):
        jobs = [(i, r.args[0], r.args[1]) for i, r in enumerate(requests)]
        with ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), start, (self.path,)) as pool:
            return list(pool.map(answer, jobs, chunksize=16))

    @torch.no_grad()
    def loglikelihood(self, requests, disable_tqdm=False):
        out = []
        for r in requests:
            context, continuation = r.args
            end = tok.encode(continuation)[:MODEL.config["context"] // 2]
            ids = prompt(context, len(end)) + end
            scores = MODEL(torch.tensor([ids[:-1]]))[0][0, -len(end):].log_softmax(-1)
            target = torch.tensor(end)
            out.append((float(scores[range(len(end)), target].sum()), bool((scores.argmax(-1) == target).all())))
        return out

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        return [self.loglikelihood([type("R", (), dict(args=("", r.args[0])))()])[0][0] for r in requests]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele")
    ap.add_argument("--tests", nargs="*", default=[t for group in ABILITIES.values() for t in group])
    ap.add_argument("--limite", type=int, help="pour un essai rapide : seulement les premières questions (rien n'est enregistré)")
    a = ap.parse_args()
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    import lm_eval
    path = Path(a.modele or latest() or sys.exit("Aucun modèle. Entraîne-le d'abord : python -m jaris.train"))
    r = lm_eval.simple_evaluate(model=JarisLM(path), tasks=a.tests, limit=a.limite, confirm_run_unsafe_code=True,
                                bootstrap_iters=0, log_samples=True)
    out = path.with_suffix(".officiel.json")
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else dict(tests={})
    result["outil"] = f"lm-evaluation-harness {lm_eval.__version__}"
    for name, scores in r["results"].items():
        samples = r["samples"][name]
        args = [list(s["arguments"].values()) if isinstance(s["arguments"], dict) else s["arguments"] for s in samples]
        pairs = [[list(x.values()) if isinstance(x, dict) else x for x in arg] for arg in args]
        notes = {k: round(v, 4) for k, v in scores.items() if isinstance(v, float)}
        choices = r["configs"][name]["output_type"] == "multiple_choice"
        result["tests"][name] = dict(
            questions=len({s["doc_id"] for s in samples}), notes=notes,
            principale=next((k for k in MAIN if k in notes), next(iter(notes), None)),
            hasard=round(sum(1 / len(p) for p in pairs) / len(pairs), 4) if choices else 0,
            exemple=dict(question=str(pairs[0][0][0])[-500:], reponse="" if choices else str(samples[0]["resps"][0][0])[:300]))
        t = result["tests"][name]
        print(f"{name:28s} {t['questions']:4d} questions   {t['principale']} = {notes.get(t['principale'])}"
              + (f"   (au hasard : {t['hasard']})" if choices else ""), flush=True)
    if not a.limite:
        out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
