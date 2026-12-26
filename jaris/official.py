"""L'examen de Jaris : les vrais tests de lm-evaluation-harness (EleutherAI).

    pip install lm-eval langdetect immutabledict rouge_score
    python -m jaris.official                    l'examen complet, sur la dernière version
    python -m jaris.official --rapide           l'examen rapide : les mêmes tests, 100 questions par test tirées au sort une fois pour toutes
    python -m jaris.official --grand --rapide   … pour le grand modèle de ce PC
    python -m jaris.official --tests humaneval  un seul test
    python -m jaris.official --modele CHEMIN/commun.pt --sortie models/grand.officiel.json      une sauvegarde précise

S'il y a une carte graphique, l'examen s'en sert (--processeur pour s'en passer, par exemple pendant un entraînement) : le
modèle y répond à plusieurs questions à la fois. Sans carte, le grand modèle (4 Go) passe l'examen dans un seul processus,
plusieurs copies ne tiendraient pas en mémoire, et il lui faut environ une journée. Les tests déjà faits restent dans le
fichier de résultat : on peut donc faire passer l'examen en plusieurs fois, avec --tests.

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
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from lm_eval.api.model import LM

from . import tokenizer as tok
from .deporte import half
from .model import load
from .versions import GRAND, latest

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
# Hors note : deviner ce que renvoie une fonction (côté world model), et des problèmes de maths en français (MGSM).
BONUS = ["cruxeval_output", "mgsm_direct_fr"]
MAIN = ["acc,none", "exact,none", "rouge1,none", "pass@1,create_test", "pass_at_1,none", "prompt_level_strict_acc,none",
        "exact_match,flexible-extract"]
QUICK = 100                                       # questions par test dans l'examen rapide
MODEL, DEVICE = None, "cpu"
CPU_BUDGET = 4_096                                # sur un processeur : jetons lus à la fois pour un QCM


def start(path, threads=1, device="cpu"):
    """Charge le modèle. Sur une carte graphique, un gros modèle est mis en demi-précision, comme pendant son entraînement."""
    global MODEL, DEVICE
    torch.set_num_threads(threads)
    MODEL, DEVICE = load(path)[0], device
    if device != "cpu":
        big = sum(p.numel() for p in MODEL.parameters()) > 5e8
        MODEL = half(MODEL, device) if big and torch.cuda.is_bf16_supported() else MODEL.to(device)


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


def settings(opts):
    """Les réglages d'une réponse à écrire : où s'arrêter, combien de jetons au plus, quel tirage au sort (0 = aucun)."""
    until = opts.get("until") or []
    until = [until] if isinstance(until, str) else until
    limit = min(int(opts.get("max_gen_toks", 256)), MODEL.config["context"] // 4)
    return until, limit, float(opts.get("temperature") or 0) if opts.get("do_sample") else 0.


def answer(job):
    """Écrit la réponse à une question."""
    i, context, opts = job
    until, limit, hot = settings(opts)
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
    scores = MODEL(torch.tensor([ids[:-1]], device=DEVICE))[0][0, -len(end):].float().log_softmax(-1)
    target = torch.tensor(end, device=DEVICE)
    return float(scores[range(len(end)), target].sum()), bool((scores.argmax(-1) == target).all())


@torch.no_grad()
def rolling(text):
    """Probabilité d'un long texte, lu par morceaux de la taille du contexte."""
    ids, size, total = tok.encode(text), MODEL.config["context"] - 1, 0.
    for i in range(0, len(ids), size):
        chunk = ids[i:i + size]
        scores = MODEL(torch.tensor([[tok.ME] + chunk[:-1]], device=DEVICE))[0][0].float().log_softmax(-1)
        total += float(scores[range(len(chunk)), torch.tensor(chunk, device=DEVICE)].sum())
    return total


def packs(todo, fits, most):
    """Découpe un travail trié du plus court au plus long en paquets : `fits(nombre, le plus long)` dit si un paquet tient."""
    at = 0
    while at < len(todo):
        n = 1
        while at + n < len(todo) and n < most and fits(n + 1, todo[at + n]):
            n += 1
        yield todo[at:at + n]
        at += n


@torch.no_grad()
def likelies(jobs):
    """Comme `likely`, pour plusieurs questions à la fois : les plus courtes ensemble, complétées à droite par des jetons
    vides (un jeton ne regarde jamais à sa droite, ils ne changent donc rien)."""
    todo = []
    for k, (context, continuation) in enumerate(jobs):
        end = tok.encode(continuation)[:MODEL.config["context"] // 2] or [tok.END]
        todo.append((k, prompt(context, len(end)) + end, len(end)))
    todo.sort(key=lambda t: len(t[1]))
    budget = 16_384 if DEVICE != "cpu" else CPU_BUDGET     # jetons lus à la fois
    out, words = [None] * len(jobs), MODEL.embed.weight
    for group in packs(todo, lambda n, last: n * len(last[1]) <= budget, 256):
        width = len(group[-1][1])
        x = torch.tensor([ids + [tok.PAD] * (width - len(ids)) for _, ids, _ in group], device=DEVICE)
        state = MODEL.read(x[:, :-1])
        for row, (k, ids, n) in enumerate(group):           # les scores de tout le vocabulaire, seulement aux jetons de la réponse
            scores = (state[row, len(ids) - n - 1:len(ids) - 1] @ words.T).float().log_softmax(-1)
            target = x[row, len(ids) - n:len(ids)]
            out[k] = float(scores.gather(1, target[:, None]).sum()), bool((scores.argmax(-1) == target).all())
    return out


def step(ids, past=None, mask=None):
    """Fait avancer plusieurs textes à la fois : les scores du prochain jeton de chacun, et la mémoire pour continuer."""
    start = past[0][0].shape[2] if past else 0
    turn = MODEL.turn[:, start:start + ids.shape[1]]
    x, memory = MODEL.embed(ids), []
    for i, block in enumerate(MODEL.blocks):
        x, kv = block(x, turn, past[i] if past else None, mask)
        memory.append(kv)
    return (MODEL.norm(x[:, -1]) @ MODEL.embed.weight.T).float(), memory


def slots():
    """Combien de jetons la mémoire d'écriture peut garder, tous textes confondus, avec la place libre en ce moment."""
    c = MODEL.config
    each = c["layers"] * 2 * c["dim"] * MODEL.embed.weight.element_size() * 2      # deux tableaux par couche, et autant le temps de les rallonger
    free = torch.cuda.mem_get_info()[0] if DEVICE != "cpu" else free_memory() or 4e9
    return max(c["context"], int(.5 * free / each))


@torch.no_grad()
def answers(jobs):
    """Comme `answer`, pour plusieurs questions à la fois.

    Les questions d'un paquet n'ont pas la même longueur : les plus courtes sont complétées à gauche par des jetons vides,
    que personne ne regarde. Le modèle ne compte que l'écart entre deux jetons, pas leur place : ce décalage ne change donc
    pas les réponses. Une réponse tirée au sort s'écrit seule, comme avant, pour garder le même tirage.
    """
    out, todo, room = [None] * len(jobs), [], slots()
    for k, (i, context, opts) in enumerate(jobs):
        until, limit, hot = settings(opts)
        if hot:
            out[k] = answer((i, context, opts))
        else:
            todo.append((k, prompt(context, limit), until, limit))
    todo.sort(key=lambda t: len(t[1]))
    for limit in sorted({t[3] for t in todo}):
        same = [t for t in todo if t[3] == limit]
        for group in packs(same, lambda n, last: n * (len(last[1]) + limit) <= room, 64 if DEVICE != "cpu" else 32):
            width = len(group[-1][1])
            ids = torch.tensor([[tok.PAD] * (width - len(p)) + p for _, p, _, _ in group], device=DEVICE)
            keep = torch.tensor([[False] * (width - len(p)) + [True] * len(p) for _, p, _, _ in group], device=DEVICE)
            see = torch.ones(width, width, dtype=torch.bool, device=DEVICE).tril()[None] & keep[:, None, :]
            see = see | torch.eye(width, dtype=torch.bool, device=DEVICE)       # un jeton vide se regarde lui-même, sinon son calcul n'a pas de sens
            scores, past = step(ids, None, see[:, None])
            texts, writers, done = [""] * len(group), [tok.Writer() for _ in group], [False] * len(group)
            alive = list(range(len(group)))                 # à quelle question correspond chaque ligne encore calculée
            for n in range(limit):
                nxt = scores.argmax(-1)
                for g, t in zip(alive, nxt.tolist()):
                    if done[g]:
                        continue
                    if t == tok.END:
                        done[g] = True
                        continue
                    texts[g] += writers[g].feed(t)
                    done[g] = n + 1 >= limit or any(u in texts[g] for u in group[g][2])
                going = [row for row, g in enumerate(alive) if not done[g]]
                if not going:
                    break
                if len(going) <= len(alive) // 2:           # la moitié a fini : on ne calcule plus que les autres
                    rows = torch.tensor(going, device=DEVICE)
                    nxt, keep, past = nxt[rows], keep[rows], [(k[rows], v[rows]) for k, v in past]
                    alive = [alive[row] for row in going]
                keep = torch.cat([keep, keep.new_ones(len(alive), 1)], 1)
                scores, past = step(nxt[:, None], past, keep[:, None, None, :])
            del past
            for g, (k, _, until, _) in enumerate(group):
                text = texts[g]
                for u in until:
                    text = text.split(u)[0]
                out[k] = text
    return out


class JarisLM(LM):
    """Ce que lm-evaluation-harness attend d'un modèle.

    Sur une carte graphique, ou quand une seule copie du modèle tient en mémoire, le modèle est chargé ici et répond à
    plusieurs questions à la fois. Sinon (un petit modèle sur un processeur), le travail est réparti sur plusieurs processus.
    """

    def __init__(self, path, workers=None, threads=None, place="cpu"):
        super().__init__()
        best = crew(Path(path).stat().st_size, os.cpu_count(), free_memory())
        self.workers, self.threads = workers or best[0], threads or (best[1] if not workers else max(1, (os.cpu_count() or 1) // workers))
        self.place, self.pool = place, None
        if place != "cpu" or self.workers == 1:
            self.workers = 1
            start(str(path), self.threads, place)
        else:
            self.pool = ProcessPoolExecutor(self.workers, multiprocessing.get_context("spawn"), start, (str(path), self.threads))

    def generate_until(self, requests, disable_tqdm=False):
        jobs = [(i, *r.args) for i, r in enumerate(requests)]
        return list(self.pool.map(answer, jobs, chunksize=16)) if self.pool else answers(jobs)

    def loglikelihood(self, requests, disable_tqdm=False):
        jobs = [r.args for r in requests]
        return list(self.pool.map(likely, jobs, chunksize=32)) if self.pool else likelies(jobs)

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        jobs = [r.args[0] for r in requests]
        return list(self.pool.map(rolling, jobs, chunksize=4)) if self.pool else [rolling(text) for text in jobs]

    def close(self):
        if self.pool:
            self.pool.shutdown()

    def where(self):
        """En une phrase : sur quoi le modèle passe l'examen."""
        if self.place != "cpu":
            return f"sur la carte graphique ({torch.cuda.get_device_name(0)})"
        return f"sur le processeur, {self.workers} processus de {self.threads} fil(s)"


def spread(n, per, name=""):
    """Les numéros des questions de l'examen rapide : `per` questions tirées au sort une fois pour toutes.

    Le test est coupé en `per` tranches égales et une question est tirée dans chacune : tout le test est couvert, et un
    test rangé de façon régulière (par exemple une bonne réponse sur trois) ne fausse pas le choix. Le tirage dépend
    seulement du nom et de la taille du test : il est le même sur toutes les machines et pour toutes les versions.
    """
    if n <= per:
        return list(range(n))
    draw = random.Random(f"jaris rapide {name} {n}")       # seul random() est garanti identique d'une version de Python à l'autre
    edges = [i * n // per for i in range(per + 1)]         # des tranches qui ne se chevauchent pas : jamais deux fois la même question
    return [low + int(draw.random() * (high - low)) for low, high in zip(edges, edges[1:])]


def chosen(sizes, per, name=""):
    """Les questions de l'examen rapide pour un test fait de plusieurs parties : {partie: taille} -> {partie: numéros}.

    Les `per` questions sont tirées sur l'ensemble : chaque partie en reçoit selon sa taille, et au moins une
    (lm-evaluation-harness ferait passer en entier une partie sans aucun numéro).
    """
    picked, start = {}, 0
    marks = spread(sum(sizes.values()), per, name)
    for part, n in sizes.items():
        picked[part] = [m - start for m in marks if start <= m < start + n] or [0]
        start += n
    return picked


def parts(name, manager):
    """Les parties d'un test et leur nombre de questions (presque tous les tests n'en ont qu'une)."""
    from lm_eval.tasks import get_task_dict
    sizes = {}

    def walk(found):
        for task in found.values():
            if isinstance(task, dict):
                walk(task)
            else:
                sizes[task.config.task] = len(task.eval_docs)
    walk(get_task_dict([name], manager))
    return sizes


def record(name, r):
    """Résume le résultat d'un test : nombre de questions, notes, niveau du hasard, un exemple."""
    samples = [s for group in r["samples"].values() for s in group]
    scores = r["results"].get(name) or next(iter(r["results"].values()))
    notes = {k: round(float(v), 4) for k, v in scores.items() if isinstance(v, (int, float)) and "stderr" not in k}
    pairs = [[list(x.values()) if isinstance(x, dict) else list(x) for x in
              (s["arguments"].values() if isinstance(s["arguments"], dict) else s["arguments"])] for s in samples]
    choices = all(c["output_type"] == "multiple_choice" for c in r["configs"].values())
    asked = {(part, s.get("doc_id", n)) for part, group in r["samples"].items() for n, s in enumerate(group)}      # un test noté de deux façons liste chaque question deux fois
    return dict(questions=len(asked), notes=notes, principale=next((k for k in MAIN if k in notes), None),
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
    ap.add_argument("--grand", action="store_true", help=f"le grand modèle de ce PC ({GRAND / 'commun.pt'})")
    ap.add_argument("--rapide", action="store_true", help=f"l'examen rapide : les mêmes tests, {QUICK} questions par test, toujours les mêmes")
    ap.add_argument("--tests", nargs="*", help="seulement ces tests")
    ap.add_argument("--limite", type=int, help="essai sur les premières questions (résultat non officiel)")
    ap.add_argument("--sortie", help="fichier de résultat (par défaut : à côté du modèle, en .officiel.json ou .rapide.json)")
    ap.add_argument("--processus", type=int, help="copies du modèle qui travaillent en même temps (par défaut : ce qui tient en mémoire, 4 au plus)")
    ap.add_argument("--processeur", action="store_true", help="ne pas se servir de la carte graphique (par exemple pendant un entraînement)")
    a = ap.parse_args()
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    import lm_eval
    path = Path(a.modele or (GRAND / "commun.pt" if a.grand else latest()) or sys.exit("Aucun modèle. Entraîne-le d'abord : python -m jaris.train")).resolve()
    path.exists() or sys.exit(f"Je ne trouve pas le modèle {path}")
    mode = "rapide" if a.rapide else "complet"
    tests = a.tests or [t for c in EXAM for t in c["tests"]] + BONUS
    out = Path(a.sortie) if a.sortie else None if a.limite else path.with_suffix(f".{'rapide' if a.rapide else 'officiel'}.json")
    result = json.loads(out.read_text(encoding="utf-8")) if out and out.exists() else dict(tests={})
    if result["tests"] and result.get("mode", "complet") != mode:
        sys.exit(f"{out} contient déjà un examen {result.get('mode', 'complet')} : donne un autre fichier avec --sortie")
    result.update(outil=f"lm-evaluation-harness {lm_eval.__version__}", protocole=1, mode=mode)
    if a.rapide:
        result["questions_par_test"] = QUICK
    lm = JarisLM(path, a.processus, place="cuda" if torch.cuda.is_available() and not a.processeur else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)          # sans charger les poids : seulement de quoi dire quel modèle c'est
    result["modele"] = {k: ck[k] for k in ("taille", "jetons", "minutes") if k in ck}
    del ck
    result["machine"] = lm.where()
    print(f"{path.name} : examen {mode} {lm.where()}", flush=True)
    from lm_eval.tasks import TaskManager
    manager = TaskManager()                              # la liste de tous les tests : longue à dresser, on ne le fait qu'une fois
    for name in tests:
        t = time.time()
        try:
            r = lm_eval.simple_evaluate(model=lm, tasks=[name], limit=a.limite, samples=chosen(parts(name, manager), QUICK, name) if a.rapide else None,
                                        task_manager=manager, confirm_run_unsafe_code=True, bootstrap_iters=0, log_samples=True)
            result["tests"][name] = x = record(name, r)
            line = f"{x['questions']:5d} questions   {x['principale']} = {x['notes'].get(x['principale'])}   hasard {x['hasard']}"
        except Exception as e:                           # un test qui ne se charge pas n'arrête pas les autres
            result["tests"][name] = dict(erreur=f"{type(e).__name__}: {e}"[:300])
            line = "ERREUR " + result["tests"][name]["erreur"]
        result["tests"][name]["secondes"] = round(time.time() - t)
        print(f"{name:34s} {line}   ({time.time() - t:.0f} s)", flush=True)
        result.update(summarize(result["tests"]))
        if out:
            out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summarize(result["tests"]), indent=1, ensure_ascii=False))
    lm.close()


if __name__ == "__main__":
    main()
