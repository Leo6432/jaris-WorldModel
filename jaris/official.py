"""L'examen de Jaris : les vrais tests de lm-evaluation-harness (EleutherAI).

    pip install lm-eval langdetect immutabledict rouge_score
    python -m jaris.official                    tout l'examen, sur la dernière version
    python -m jaris.official --tests humaneval  un seul test
    python -m jaris.official --modele CHEMIN/commun.pt --sortie models/grand.officiel.json      le grand modèle

Le grand modèle pèse 4 Go : sur un processeur, il passe l'examen dans un seul processus (plusieurs copies ne
tiendraient pas en mémoire) et il lui faut environ une journée. Les tests déjà faits restent dans le fichier de résultat :
on peut donc le faire passer en plusieurs fois, avec --tests.

Jaris doit devenir un assistant. L'examen note six capacités, sur 100 points :

  modèle seul (65 points)                                     agent complet (35 points, pas encore testé)
    parler français            15   FrenchBench                 chercher sur Internet   15   GAIA, niveau 1
    comprendre les consignes   15   IFEval (en anglais)         utiliser des outils     20   BFCL V4
    coder                      20   HumanEval, MBPP
    raisonner                  15   ARC et MMLU en français

Les questions, les réglages et la notation de chaque test sont ceux de lm-evaluation-harness, sans
changement. Les points d'une capacité = la moyenne de ses tests × son poids. Ce protocole est figé :
il doit rester le même d'une version à l'autre, sinon les notes ne se comparent plus.
Attention : les tests de code exécutent ce que le modèle écrit.
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from lm_eval.api.model import LM

from . import tokenizer as tok
from .model import load
from .versions import latest

# FrenchBench sans 5 de ses 18 tests : ARC est compté dans « raisonner », les 2 tests de perplexité ne donnent pas
# une note sur 100, et les 2 tests de résumé (orangesum) ne se chargent plus avec les versions récentes de `datasets`.
FRENCH = ["boolqa", "fquadv2", "fquadv2_bool", "fquadv2_genq", "fquadv2_hasAns", "grammar", "hellaswag", "multifquad",
          "reading_comp", "topic_based_nli", "trivia", "vocab", "xnli"]
EXAM = [
    dict(nom="Parler français", poids=15, tests=["french_bench_" + t for t in FRENCH]),
    dict(nom="Comprendre les consignes", poids=15, tests=["ifeval"]),
    dict(nom="Coder", poids=20, tests=["humaneval", "mbpp"]),
    dict(nom="Raisonner", poids=15, tests=["french_bench_arc_challenge", "global_mmlu_fr"]),
    dict(nom="Chercher sur Internet", poids=15, tests=[], plus_tard="GAIA, niveau 1"),
    dict(nom="Utiliser des outils", poids=20, tests=[], plus_tard="BFCL V4"),
]
BONUS = ["cruxeval_output"]                       # hors note : deviner ce que renvoie une fonction (côté world model)
MAIN = ["acc,none", "exact,none", "rouge1,none", "pass@1,create_test", "pass_at_1,none", "prompt_level_strict_acc,none"]
MODEL = None


def start(path, threads=1):
    global MODEL
    torch.set_num_threads(threads)
    MODEL = load(path)[0]


def free_memory():
    """La mémoire libre du PC, en octets (None si on ne sait pas la lire)."""
    try:
        for line in open("/proc/meminfo", encoding="ascii"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def crew(size, cores, free):
    """Combien de processus font passer l'examen, et combien de fils chacun : (processus, fils).

    Chaque processus charge sa copie du modèle, et il lui faut un peu plus de deux fois sa taille le temps de la charger.
    Un petit modèle : un processus par cœur, jusqu'à 4. Un gros : ce qui tient en mémoire, et les cœurs restants en fils.
    """
    cores = max(1, cores or 1)
    fit = 4 if free is None and size < 500e6 else 1 if free is None else int(free // (2.2 * size + 1e9))
    workers = max(1, min(4, cores, fit))
    return workers, max(1, cores // workers)


def prompt(context, room):
    """Jaris lit la question comme un message. Si elle est trop longue pour lui, il n'en voit que la fin."""
    keep = MODEL.config["context"] - room - 2
    return [tok.YOU] + tok.encode(context)[-keep:] + [tok.ME]


def answer(job):
    """Écrit la réponse à une question."""
    i, context, opts = job
    until = opts.get("until") or []
    until = [until] if isinstance(until, str) else until
    limit = min(int(opts.get("max_gen_toks", 256)), MODEL.config["context"] // 4)
    hot = float(opts.get("temperature") or 0) if opts.get("do_sample") else 0.
    torch.manual_seed(i)                              # chaque essai d'une même question tire au sort différemment
    text, writer = "", tok.Writer()
    for n, t in enumerate(MODEL.write(prompt(context, limit), stop=tok.END, temperature=hot)):
        text += writer.feed(t)
        if n + 1 >= limit or any(u in text for u in until):
            break
    for u in until:
        text = text.split(u)[0]
    return text


@torch.no_grad()
def likely(job):
    """Pour un QCM : à quel point cette réponse est-elle probable après cette question ?"""
    context, continuation = job
    end = tok.encode(continuation)[:MODEL.config["context"] // 2] or [tok.END]
    ids = prompt(context, len(end)) + end
    scores = MODEL(torch.tensor([ids[:-1]]))[0][0, -len(end):].log_softmax(-1)
    target = torch.tensor(end)
    return float(scores[range(len(end)), target].sum()), bool((scores.argmax(-1) == target).all())


@torch.no_grad()
def rolling(text):
    """Probabilité d'un long texte, lu par morceaux de la taille du contexte."""
    ids, size, total = tok.encode(text), MODEL.config["context"] - 1, 0.
    for i in range(0, len(ids), size):
        chunk = ids[i:i + size]
        scores = MODEL(torch.tensor([[tok.ME] + chunk[:-1]]))[0][0].log_softmax(-1)
        total += float(scores[range(len(chunk)), torch.tensor(chunk)].sum())
    return total


class JarisLM(LM):
    """Ce que lm-evaluation-harness attend d'un modèle. Le travail est réparti sur plusieurs processus."""

    def __init__(self, path, workers=None, threads=None):
        super().__init__()
        best = crew(Path(path).stat().st_size, os.cpu_count(), free_memory())
        self.workers, self.threads = workers or best[0], threads or (best[1] if not workers else max(1, (os.cpu_count() or 1) // workers))
        self.pool = ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), start, (str(path), self.threads))

    def generate_until(self, requests, disable_tqdm=False):
        return list(self.pool.map(answer, [(i, *r.args) for i, r in enumerate(requests)], chunksize=16))

    def loglikelihood(self, requests, disable_tqdm=False):
        return list(self.pool.map(likely, [r.args for r in requests], chunksize=32))

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        return list(self.pool.map(rolling, [r.args[0] for r in requests], chunksize=4))


def record(name, r):
    """Résume le résultat d'un test : nombre de questions, notes, niveau du hasard, un exemple."""
    samples = [s for group in r["samples"].values() for s in group]
    scores = r["results"].get(name) or next(iter(r["results"].values()))
    notes = {k: round(float(v), 4) for k, v in scores.items() if isinstance(v, (int, float)) and "stderr" not in k}
    pairs = [[list(x.values()) if isinstance(x, dict) else list(x) for x in
              (s["arguments"].values() if isinstance(s["arguments"], dict) else s["arguments"])] for s in samples]
    choices = all(c["output_type"] == "multiple_choice" for c in r["configs"].values())
    return dict(questions=len(samples), notes=notes, principale=next((k for k in MAIN if k in notes), None),
                hasard=round(sum(1 / len(p) for p in pairs) / len(pairs), 4) if choices else 0,
                exemple=dict(question=str(pairs[0][0][0])[-500:], reponse="" if choices else str(samples[0]["resps"][0][0])[:300]))


def summarize(tests):
    """Les points de chaque capacité, et le total du modèle seul."""
    parts, points, chance, top = [], 0, 0, 0
    for c in EXAM:
        part = dict(nom=c["nom"], poids=c["poids"])
        done = [tests[t] for t in c["tests"] if tests.get(t, {}).get("principale")]
        if not c["tests"]:
            part["plus_tard"] = c["plus_tard"]
        elif len(done) < len(c["tests"]):
            part["manque"] = [t for t in c["tests"] if not tests.get(t, {}).get("principale")]
        else:
            part["points"] = round(c["poids"] * sum(t["notes"][t["principale"]] for t in done) / len(done), 2)
            part["hasard"] = round(c["poids"] * sum(t["hasard"] for t in done) / len(done), 2)
            points, chance, top = points + part["points"], chance + part["hasard"], top + c["poids"]
        parts.append(part)
    return dict(capacites=parts, modele_seul=dict(points=round(points, 2), sur=top, hasard=round(chance, 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele")
    ap.add_argument("--tests", nargs="*", default=[t for c in EXAM for t in c["tests"]] + BONUS)
    ap.add_argument("--limite", type=int, help="essai rapide sur les premières questions (résultat non officiel)")
    ap.add_argument("--sortie", help="fichier de résultat (par défaut : à côté du modèle, en .officiel.json)")
    ap.add_argument("--processus", type=int, help="copies du modèle qui travaillent en même temps (par défaut : ce qui tient en mémoire, 4 au plus)")
    a = ap.parse_args()
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    import lm_eval
    path = Path(a.modele or latest() or sys.exit("Aucun modèle. Entraîne-le d'abord : python -m jaris.train")).resolve()
    out = Path(a.sortie) if a.sortie else None if a.limite else path.with_suffix(".officiel.json")
    result = json.loads(out.read_text(encoding="utf-8")) if out and out.exists() else dict(tests={})
    result.update(outil=f"lm-evaluation-harness {lm_eval.__version__}", protocole=1)
    lm = JarisLM(path, a.processus)
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)          # sans charger les poids : seulement de quoi dire quel modèle c'est
    result["modele"] = {k: ck[k] for k in ("taille", "jetons", "minutes") if k in ck}
    del ck
    print(f"{path.name} : {lm.workers} processus de {lm.threads} fil(s)", flush=True)
    for name in a.tests:
        t = time.time()
        try:
            r = lm_eval.simple_evaluate(model=lm, tasks=[name], limit=a.limite, confirm_run_unsafe_code=True,
                                        bootstrap_iters=0, log_samples=True)
            result["tests"][name] = x = record(name, r)
            line = f"{x['questions']:5d} questions   {x['principale']} = {x['notes'].get(x['principale'])}   hasard {x['hasard']}"
        except Exception as e:                           # un test qui ne se charge pas n'arrête pas les autres
            result["tests"][name] = dict(erreur=f"{type(e).__name__}: {e}"[:300])
            line = "ERREUR " + result["tests"][name]["erreur"]
        print(f"{name:34s} {line}   ({time.time() - t:.0f} s)", flush=True)
        result.update(summarize(result["tests"]))
        if out:
            out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summarize(result["tests"]), indent=1, ensure_ascii=False))
    lm.pool.shutdown()


if __name__ == "__main__":
    main()
