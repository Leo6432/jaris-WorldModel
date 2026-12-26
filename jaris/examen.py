"""L'examen à 4 niveaux : une note sur 100, calculée en quelques secondes, pour suivre l'entraînement.

Jaris n'écrit rien ici. Chaque question a plusieurs suites possibles, et on regarde laquelle il trouve la
plus probable (c'est la méthode « choix multiple » de lm-evaluation-harness, avec les mêmes questions).

  1. Français             grammaire et vocabulaire (FrenchBench)
  2. Compréhension        lire un texte, deviner la suite logique d'une situation (FrenchBench)
  3. Savoir et raisonner  sciences (ARC en français), culture générale (Global MMLU en français)
  4. Code                 reconnaître la bonne exécution d'un programme (notre mini-Python), et
                          trouver ce que renvoie une vraie fonction Python (CRUXEval)

Note d'un niveau : 0 = il répond au hasard, 100 = tout est juste. La note finale est la moyenne des 4.
Les premiers niveaux montent tôt dans l'entraînement, les derniers beaucoup plus tard.

    python -m jaris.examen models/v2.pt
"""
import ast
import json
import random
import re
import sys
import time
from functools import lru_cache

import torch

from . import data, tokenizer as tok

SOURCE = "manu/french-bench-grammar-vocab-reading"
FILES = {
    "grammaire": (SOURCE, "data/Grammar-00000-of-00001-1b3667841d70df82.parquet"),
    "vocabulaire": (SOURCE, "data/Vocabulary-00000-of-00001-8b228c3d484c6cf3.parquet"),
    "lecture": (SOURCE, "data/Reading-00000-of-00001-6ec75512c22ddcfa.parquet"),
    "suite": ("manu/french_bench_hellaswag", "data/validation-00000-of-00001.parquet"),
    "sciences": ("manu/french_bench_arc_challenge", "data/test-00000-of-00001.parquet"),
    "culture": ("CohereLabs/Global-MMLU-Lite", "fr/test-00000-of-00001.parquet"),
    "execution": ("cruxeval-org/cruxeval", "test.jsonl"),
}
LEVELS = [("Français", ["grammaire", "vocabulaire"]), ("Compréhension", ["lecture", "suite"]),
          ("Savoir et raisonner", ["sciences", "culture"]), ("Code", ["programmes", "execution"])]
PER_TEST, SEED = 100, 2026                  # figés : toutes les versions passent les mêmes questions
PACK = 2048                                 # jetons dont on calcule les scores à la fois


def rows(test):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    repo, name = FILES[test]
    path = hf_hub_download(repo, name, repo_type="dataset")
    if name.endswith(".jsonl"):
        return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return pq.read_table(path).to_pylist()


def tidy(text):
    """Le nettoyage de FrenchBench pour les situations tirées de WikiHow."""
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def letters(row):
    return [row[f"answer{c}"] for c in "ABCD"], "ABCD".index(row["answer"])


def question(test, row):
    """Une question -> (début, suites possibles, numéro de la bonne). Le début reprend celui de lm-evaluation-harness."""
    if test in ("grammaire", "vocabulaire"):
        options, right = letters(row)
        start = "La phrase suivante est correcte grammaticalement:\n" if test == "grammaire" else "La phrase suivante est logique sémantiquement:\n"
        return start, [row["question"].replace("<...>", o) for o in options], right
    if test == "lecture":
        options, right = letters(row)
        q = row["question"]
        return f"Context: {row['context']}\n\n", [q.replace("<...>", o) if "<...>" in q else f"{q} {o}" for o in options], right
    if test == "suite":
        endings = row["endings"] if isinstance(row["endings"], list) else ast.literal_eval(row["endings"])
        start = tidy(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
        return start, [" " + tidy(e) for e in endings], int(row["label"])
    if test == "sciences":
        return f"Question: {row['question']}\nRéponse:", [" " + c for c in row["choices"]], "ABCD".index(row["answerKey"])
    if test == "culture":
        return f"Question: {row['question']}\nRéponse:", [" " + row[f"option_{c}"] for c in "abcd"], "ABCD".index(row["answer"])
    raise KeyError(test)


def programs(r, n):
    """Niveau Code : le bon déroulement d'un programme, contre trois déroulements où un seul chiffre est faux."""
    out = []
    for s in data.held_out():
        places = [i for i, c in enumerate(s["answer"]) if c.isdigit()] if s["kind"] == "monde" else []
        if len(places) < 1:
            continue
        wrong = set()
        while len(wrong) < 3:
            i = r.choice(places)
            wrong.add(s["answer"][:i] + r.choice([d for d in "0123456789" if d != s["answer"][i]]) + s["answer"][i + 1:])
        options = [s["answer"]] + sorted(wrong)
        order = r.sample(range(4), 4)
        out.append(dict(question=s["question"], code=s["code"], choices=[options[i] for i in order], right=order.index(0)))
    return r.sample(out, min(n, len(out)))


def kind(text):
    try:
        return type(ast.literal_eval(text)).__name__
    except (ValueError, SyntaxError):
        return "autre"


def executions(r, n):
    """Niveau Code : ce que renvoie une vraie fonction Python, contre trois résultats d'autres fonctions (du même type)."""
    found = rows("execution")
    by_kind = {}
    for row in found:
        by_kind.setdefault(kind(row["output"]), []).append(row["output"])
    out = []
    for row in found:
        others = sorted(set(by_kind[kind(row["output"])]) - {row["output"]})
        if len(others) < 3:
            continue
        options = [row["output"]] + r.sample(others, 3)
        order = r.sample(range(4), 4)
        out.append(dict(start=f"{row['code']}\nassert f({row['input']}) ==", choices=[" " + options[i] for i in order],
                        right=order.index(0)))
    return r.sample(out, min(n, len(out)))


@lru_cache(maxsize=None)
def questions(per=PER_TEST):
    """Toutes les questions de l'examen, toujours les mêmes et dans le même ordre."""
    out = {}
    for _, tests in LEVELS:
        for test in tests:
            r = random.Random(f"{SEED} {test}")
            if test in ("programmes", "execution"):
                out[test] = (programs if test == "programmes" else executions)(r, per)
                continue
            found = [question(test, row) for row in rows(test)]
            found = [q for q in found if len(set(q[1])) == len(q[1])]
            out[test] = [dict(start=s, choices=c, right=k) for s, c, k in r.sample(found, min(per, len(found)))]
    return out


SPAN = {"grammaire": 10, "vocabulaire": 10, "lecture": 10, "sciences": 10, "culture": 10, "suite": 20}      # mots à la suite qui font reconnaître une question
STRIDE = 5                                  # pour « suite », on ne note qu'un morceau sur cinq : 24 mots à la suite suffisent à en contenir un
HEAD = 6


def plain_words(text):
    return re.findall(r"[a-zàâçéèêëîïôûùüÿœ0-9]+", text.lower())


@lru_cache(maxsize=None)
def fragments():
    """Des morceaux de toutes les questions des épreuves en français (pas seulement les 100 tirées au sort).

    Renvoie (débuts, {longueur: morceaux}) : `débuts` sert à écarter vite un texte qui n'en contient aucun.
    Une question courte y figure en entier ; une longue, par ses suites de SPAN mots.
    """
    known = {}
    for test, n in SPAN.items():
        for row in rows(test):
            start, choices, _ = question(test, row)
            texts = choices if test in ("grammaire", "vocabulaire") else [start + c for c in choices] if test == "suite" else [row["question"]]
            for text in texts:
                w = plain_words(text)
                if HEAD <= len(w) < n:
                    known.setdefault(len(w), set()).add(" ".join(w))
                for i in range(0, len(w) - n + 1, STRIDE if test == "suite" else 1):
                    known.setdefault(n, set()).add(" ".join(w[i:i + n]))
    return {" ".join(f.split()[:HEAD]) for found in known.values() for f in found}, known


def seen_in(text):
    """Vrai si ce texte contient un morceau d'une question de l'examen : l'entraînement ne doit pas le lire."""
    heads, known = fragments()
    w = plain_words(text)
    for i in range(len(w) - HEAD + 1):
        if " ".join(w[i:i + HEAD]) in heads and any(" ".join(w[i:i + n]) in found for n, found in known.items() if i + n <= len(w)):
            return True
    return False


def pieces(q):
    """Une question en jetons : le début, puis chaque suite."""
    if "code" in q:
        return tok.dialog(q["question"], q["code"]), [tok.encode(c) + [tok.END] for c in q["choices"]]
    return tok.encode(q["start"]), [tok.encode(c) for c in q["choices"]]


@torch.no_grad()
def likely(model, pairs, device, budget):
    """Pour chaque (début, suite) : à quel point le modèle s'attend à cette suite (somme des log-probabilités).

    Les scores de tout le vocabulaire ne sont calculés qu'aux jetons de la suite, par petits paquets :
    avec un grand vocabulaire, les calculer partout ne tiendrait pas en mémoire.
    """
    context, scores = model.config["context"], [0.] * len(pairs)
    todo = []
    for k, (start, end) in enumerate(pairs):
        end = end[-(context - 1):]
        ids = (start + end)[-context:]
        todo.append((k, ids, min(len(end), len(ids) - 1)))      # le tout premier jeton n'est deviné par personne
    todo.sort(key=lambda t: len(t[1]))
    words, at = model.embed.weight, 0
    while at < len(todo):
        group = [todo[at]]
        while at + len(group) < len(todo) and (len(group) + 1) * len(todo[at + len(group)][1]) <= budget:
            group.append(todo[at + len(group)])
        at += len(group)
        width = len(group[-1][1])
        x = torch.tensor([ids + [tok.PAD] * (width - len(ids)) for _, ids, _ in group], device=device)
        state = model.read(x)
        rows = torch.cat([torch.full((n,), r, device=device) for r, (_, _, n) in enumerate(group)])
        cols = torch.cat([torch.arange(len(ids) - n, len(ids), device=device) for _, ids, n in group])
        marks = torch.cat([(state[rows[i:i + PACK], cols[i:i + PACK] - 1] @ words.T).float().log_softmax(-1)
                           .gather(1, x[rows[i:i + PACK], cols[i:i + PACK]][:, None])[:, 0] for i in range(0, len(rows), PACK)])
        start = 0
        for k, _, n in group:
            scores[k] = marks[start:start + n].sum().item()
            start += n
    return scores


def take(model, device="cpu", per=PER_TEST, budget=None):
    """Fait passer l'examen. Renvoie la note sur 100, la note de chaque niveau et le détail de chaque test."""
    was, t0 = model.training, time.time()
    model.eval()
    if not budget:                                          # jetons lus à la fois : moins pour un gros modèle, qui prend plus de place
        params = sum(p.numel() for p in model.parameters())
        budget = max(2_000, int((60_000 if device != "cpu" else 12_000) * min(1., 5e7 / params)))
    all_q, details = questions(per), {}
    for test, qs in all_q.items():
        split = [pieces(q) for q in qs]
        marks = likely(model, [(start, end) for start, ends in split for end in ends], device, budget)
        good, at = 0, 0
        for q, (_, ends) in zip(qs, split):
            mine = marks[at:at + len(ends)]
            good += mine.index(max(mine)) == q["right"]
            at += len(ends)
        chance = sum(1 / len(q["choices"]) for q in qs) / len(qs)
        details[test] = dict(juste=round(good / len(qs), 4), hasard=round(chance, 4), questions=len(qs))
    levels = {}
    for name, tests in LEVELS:
        above = [(details[t]["juste"] - details[t]["hasard"]) / (1 - details[t]["hasard"]) for t in tests]
        levels[name] = round(100 * max(0., sum(above) / len(above)), 1)      # en dessous du hasard = 0
    model.train(was)
    return dict(note=round(sum(levels.values()) / len(levels), 1), niveaux=levels, details=details,
                secondes=round(time.time() - t0, 1))


def main():
    from .model import load
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load(sys.argv[1], device)
    print(json.dumps(take(model, device), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
