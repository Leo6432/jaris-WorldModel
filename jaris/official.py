"""L'examen de Jaris : les vrais tests de lm-evaluation-harness (EleutherAI).

    pip install lm-eval langdetect immutabledict rouge_score
    python -m jaris.official                    l'examen complet, sur la dernière version
    python -m jaris.official --rapide           l'examen rapide : les mêmes tests, 100 questions par test tirées au sort une fois pour toutes
    python -m jaris.official --grand --rapide   … pour le grand modèle de ce PC
    python -m jaris.official --tests humaneval  un seul test
    python -m jaris.official --rapide --reference toutes      le même examen pour trois autres modèles, pour comparer
                                                (chacun une seule fois en rapide, une seule fois en complet)

Pendant l'examen, le programme dit le temps qu'il reste, et l'écrit dans un petit fichier que le tableau de bord relit.
Un examen interrompu reprend où il s'était arrêté : les tests déjà passés par la même sauvegarde ne sont pas refaits.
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
Attention : les tests de code exécutent ce que le modèle écrit. Sous Windows, la vérification de Hugging Face refuse de
tourner : Programs la remplace, avec les mêmes précautions (un processus à part, un temps limité, les fonctions qui
effacent ou lancent des programmes neutralisées).
"""
import argparse
import json
import multiprocessing
import os
import random
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from lm_eval.api.model import LM

from . import tokenizer as tok
from .bareme import BONUS, CAP, COST, EXAM, GUESS, HEAVY, OTHERS, QUICK, REFERENCES, SIZE, gather, merged, past, planned
from .deporte import half
from .model import load
from .versions import GRAND, latest

MAIN = ["acc,none", "exact,none", "rouge1,none", "pass@1,create_test", "pass_at_1,none", "prompt_level_strict_acc,none",
        "exact_match,flexible-extract"]
MODEL, DEVICE = None, "cpu"
REPORT = None                                     # pendant un test : appelé avec la part déjà faite (entre 0 et 1)
CPU_BUDGET = 4_096                                # sur un processeur : jetons lus à la fois pour un QCM


# Les précautions de Hugging Face (code_eval, « reliability_guard »), recopiées : avant d'exécuter ce que le modèle a écrit,
# on retire au programme de quoi effacer, déplacer ou lancer quoi que ce soit.
GUARD = """import builtins, os, shutil, subprocess, sys
builtins.exit = builtins.quit = None
os.environ["OMP_NUM_THREADS"] = "1"
for _name in ("kill", "system", "putenv", "remove", "removedirs", "rmdir", "fchdir", "setuid", "fork", "forkpty", "killpg", "rename", "renames",
              "truncate", "replace", "unlink", "fchmod", "fchown", "chmod", "chown", "chroot", "lchflags", "lchmod", "lchown", "getcwd", "chdir",
              "startfile", "popen", "spawnl", "spawnv", "execv", "execl"):
    setattr(os, _name, None)
shutil.rmtree = shutil.move = shutil.chown = None
subprocess.Popen = subprocess.run = subprocess.call = None
builtins.help = None
for _name in ("ipdb", "joblib", "resource", "psutil", "tkinter"):
    sys.modules[_name] = None
del _name
"""


class Programs:
    """Le test « ce programme marche-t-il ? » des épreuves de code, pour Windows.

    Même appel et même réponse que la mesure « code_eval » de Hugging Face, qui refuse de tourner sous Windows : chaque programme
    écrit par le modèle est suivi de ses vérifications et lancé dans un processus à part, dans un dossier vide, pour un temps
    limité. Il est juste s'il se termine sans erreur.
    """

    def run(self, program, timeout):
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "programme.py"
            path.write_text(GUARD + program, encoding="utf-8", errors="replace")
            try:
                done = subprocess.run([sys.executable, "-I", str(path)], cwd=folder, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL)
            except subprocess.TimeoutExpired:
                return "timed out"
            return "passed" if done.returncode == 0 else "failed: " + done.stderr.decode("utf-8", "replace").strip().split("\n")[-1][:200]

    def compute(self, references, predictions, k=(1, 10, 100), num_workers=4, timeout=10.0):
        from concurrent.futures import ThreadPoolExecutor
        jobs = [(task, n, candidate + "\n" + tests) for task, (candidates, tests) in enumerate(zip(predictions, references)) for n, candidate in enumerate(candidates)]
        with ThreadPoolExecutor(num_workers) as pool:
            said = list(pool.map(lambda job: self.run(job[2], timeout), jobs))
        results = {}
        for (task, n, _), result in zip(jobs, said):
            results.setdefault(task, []).append((n, dict(task_id=task, passed=result == "passed", result=result, completion_id=n)))
        total, correct = [len(r) for r in results.values()], [sum(x[1]["passed"] for x in r) for r in results.values()]

        def chance(n, c, k):                                 # la part des tirages de k réponses, parmi n, qui en contiennent une juste
            missed = 1.
            for i in range(n - c + 1, n + 1):
                missed *= 1. - k / i
            return 1. if n - c < k else 1. - missed
        ks = [k] if isinstance(k, int) else list(k)
        return {f"pass@{k}": sum(chance(n, c, k) for n, c in zip(total, correct)) / max(1, len(total)) for k in ks if total and min(total) >= k}, results


def checker(force=None):
    """Sous Windows, donne aux épreuves de code notre vérification (Programs) à la place de celle de Hugging Face. Renvoie vrai si c'est fait."""
    if not (os.name == "nt" or os.environ.get("JARIS_PROGRAMMES")) if force is None else not force:
        return False
    import evaluate
    real = evaluate.load
    if getattr(real, "jaris", False):
        return True                                          # déjà fait
    evaluate.load = lambda path, *args, **more: Programs() if path == "code_eval" else real(path, *args, **more)
    evaluate.load.jaris = True
    return True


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
    out, words, seen = [None] * len(jobs), MODEL.embed.weight, 0
    for group in packs(todo, lambda n, last: n * len(last[1]) <= budget, 256):
        seen += len(group)
        width = len(group[-1][1])
        x = torch.tensor([ids + [tok.PAD] * (width - len(ids)) for _, ids, _ in group], device=DEVICE)
        state = MODEL.read(x[:, :-1])
        for row, (k, ids, n) in enumerate(group):           # les scores de tout le vocabulaire, seulement aux jetons de la réponse
            scores = (state[row, len(ids) - n - 1:len(ids) - 1] @ words.T).float().log_softmax(-1)
            target = x[row, len(ids) - n:len(ids)]
            out[k] = float(scores.gather(1, target[:, None]).sum()), bool((scores.argmax(-1) == target).all())
        REPORT and REPORT(seen / len(jobs))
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
    pas les réponses. Une réponse tirée au sort a son propre tirage, qui dépend seulement de son numéro : elle est la même
    seule ou dans un paquet, sur n'importe quelle machine. (Un test demande 10 réponses tirées au sort par question :
    écrites une par une, elles prenaient à elles seules plus de temps que tout le reste de l'examen.)
    """
    out, todo, room = [None] * len(jobs), [], slots()
    for k, (i, context, opts) in enumerate(jobs):
        until, limit, hot = settings(opts)
        todo.append((k, prompt(context, limit), until, limit, hot, i))
    todo.sort(key=lambda t: len(t[1]))
    seen = 0
    for limit in sorted({t[3] for t in todo}):
        same = [t for t in todo if t[3] == limit]
        for group in packs(same, lambda n, last: n * (len(last[1]) + limit) <= room, 64 if DEVICE != "cpu" else 32):
            width = len(group[-1][1])
            ids = torch.tensor([[tok.PAD] * (width - len(t[1])) + t[1] for t in group], device=DEVICE)
            keep = torch.tensor([[False] * (width - len(t[1])) + [True] * len(t[1]) for t in group], device=DEVICE)
            draws = [torch.Generator().manual_seed(t[5]) if t[4] else None for t in group]      # le tirage de chaque réponse tirée au sort
            see = torch.ones(width, width, dtype=torch.bool, device=DEVICE).tril()[None] & keep[:, None, :]
            see = see | torch.eye(width, dtype=torch.bool, device=DEVICE)       # un jeton vide se regarde lui-même, sinon son calcul n'a pas de sens
            scores, past = step(ids, None, see[:, None])
            texts, writers, done = [""] * len(group), [tok.Writer() for _ in group], [False] * len(group)
            alive = list(range(len(group)))                 # à quelle question correspond chaque ligne encore calculée
            for n in range(limit):
                nxt = scores.argmax(-1)
                if any(draws[g] for g in alive):            # tirage au sort parmi les 40 jetons les plus probables, comme Jaris.write
                    best = scores.topk(min(40, scores.shape[-1]), dim=-1)
                    values, choices, picked = best.values.cpu(), best.indices.cpu(), nxt.tolist()
                    for row, g in enumerate(alive):
                        if draws[g] and not done[g]:
                            picked[row] = int(choices[row, torch.multinomial((values[row] / group[g][4]).softmax(-1), 1, generator=draws[g])])
                    nxt = torch.tensor(picked, device=DEVICE)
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
            for g, (k, _, until, *_) in enumerate(group):
                text = texts[g]
                for u in until:
                    text = text.split(u)[0]
                out[k] = text
            seen += len(group)
            REPORT and REPORT(seen / len(jobs))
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

    def share(self, work, jobs, chunk):
        """Répartit un travail sur les processus, en disant où il en est."""
        out = []
        for done in self.pool.map(work, jobs, chunksize=chunk):
            out.append(done)
            if REPORT and len(out) % (4 * chunk) == 0:
                REPORT(len(out) / len(jobs))
        return out

    def generate_until(self, requests, disable_tqdm=False):
        jobs = [(i, *r.args) for i, r in enumerate(requests)]
        return self.share(answer, jobs, 16) if self.pool else answers(jobs)

    def loglikelihood(self, requests, disable_tqdm=False):
        jobs = [r.args for r in requests]
        return self.share(likely, jobs, 32) if self.pool else likelies(jobs)

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        jobs = [r.args[0] for r in requests]
        return self.share(rolling, jobs, 4) if self.pool else [rolling(text) for text in jobs]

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


def marks(r, main):
    """La note de chaque question d'un test, pour sa mesure principale : {numéro de la question : note} (« partie:numéro » s'il a plusieurs parties).

    Deux examens qui ont la même note peuvent ne pas réussir les mêmes questions : garder ces notes permet de voir lesquelles
    ont basculé d'un examen à l'autre. Vide quand le test ne note pas question par question (les programmes, notés en bloc).
    """
    metric, _, kind = (main or "").partition(",")
    seen = {}
    for part, group in r["samples"].items():
        for n, s in enumerate(group):
            value = s.get(metric)
            if s.get("filter", kind) != kind or isinstance(value, bool) is False and not isinstance(value, (int, float)):
                continue
            number = s.get("doc_id", n)
            seen[str(number) if len(r["samples"]) == 1 else f"{part}:{number}"] = round(float(value), 3)
    return seen


def replies(r, main):
    """Ce que le modèle a répondu à chaque question d'un test, avec la question et la réponse attendue.

    Léo : « peut-être il a eu bon mais compté faux ». Avec seulement « juste » ou « faux », on ne peut pas le savoir : ici on garde,
    pour chaque question, la fin de la question, la réponse du modèle (le choix retenu pour un test à choix), la réponse attendue
    et la note. Une question d'une forme inattendue est laissée de côté : l'examen ne s'arrête jamais pour ça.
    """
    metric, _, kind = (main or "").partition(",")
    said = {}
    for part, group in r["samples"].items():
        for n, s in enumerate(group):
            if s.get("filter", kind) != kind:
                continue
            try:
                asked = [list(x.values()) if isinstance(x, dict) else list(x) for x in (s["arguments"].values() if isinstance(s["arguments"], dict) else s["arguments"])]
                target = s.get("target")
                if len(asked) > 1 and all(isinstance(x[1], str) for x in asked):          # un test à choix : le choix le plus probable pour le modèle
                    scores = [float(x[0][0]) for x in s["resps"]]
                    answer = asked[scores.index(max(scores))][1]
                    wanted = asked[int(target)][1] if isinstance(target, int) and 0 <= target < len(asked) else target
                else:                                                                    # une réponse écrite
                    given = (s.get("filtered_resps") or s["resps"])[0]
                    answer, wanted = given[0] if isinstance(given, (list, tuple)) else given, target
                value = s.get(metric)
                number = s.get("doc_id", n)
                said[str(number) if len(r["samples"]) == 1 else f"{part}:{number}"] = dict(
                    question=str(asked[0][0])[-400:], reponse=str(answer)[:600], attendu=str(wanted)[:300],
                    note=round(float(value), 3) if isinstance(value, (bool, int, float)) else None)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    return said


def beside(out, kind="reponses"):
    """Le fichier des réponses d'un examen, rangé à côté de son résultat (commun.rapide.json → commun.rapide.reponses.json)."""
    return out.with_name(out.name[:-len(".json")] + f".{kind}.json")


def noted(out, model, test, said):
    """Ajoute les réponses d'un test au fichier des réponses de l'examen en cours (repris tel quel si c'est le même modèle)."""
    path = beside(out)
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
        kept = kept if kept.get("modele") == model else None
    except (OSError, ValueError, AttributeError):
        kept = None
    kept = kept or dict(modele=model, tests={})
    kept["tests"][test] = said
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def filed(out, result):
    """Un examen rapide terminé : ses réponses sont rangées sous le nombre de jetons lus par le modèle, pour les comparer plus tard
    à celles d'un autre examen (commun.rapide.reponses.2971205632.json). Renvoie ce fichier, ou None s'il n'y a pas de réponses."""
    tokens, path = (result.get("modele") or {}).get("jetons"), beside(out)
    if tokens is None or not path.exists():
        return None
    kept = path.with_name(path.name[:-len(".json")] + f".{tokens}.json")
    kept.write_bytes(path.read_bytes())
    return kept


def misses(model, test, say=print, limit=10):
    """Montre des réponses de Jaris au dernier examen rapide : pour un test, les premières questions ratées, avec ce qui était attendu."""
    path = beside(model.with_suffix(".rapide.json"))
    try:
        tests = json.loads(path.read_text(encoding="utf-8"))["tests"]
    except (OSError, ValueError, KeyError):
        say(f"Pas encore de réponses gardées ({path}) : repasse l'examen rapide avec cette version du programme.")
        return None
    if test not in tests:
        say("Donne le nom d'un de ces tests : " + ", ".join(sorted(tests)))
        return None
    missed = {k: a for k, a in tests[test].items() if a.get("note") != 1}
    say(f"{test} : {len(tests[test]) - len(missed)} réussies sur {len(tests[test])}. Les {min(limit, len(missed))} premières ratées :")
    for key, a in list(missed.items())[:limit]:
        say(f"\n— Question {key} : … {' '.join(a['question'].split())[-300:]}\n  Jaris : {' '.join(a['reponse'].split())[:300]}\n  Attendu : {' '.join(a['attendu'].split())[:200]}")
    return missed


def flips(before, after):
    """Ce qui a changé entre deux examens rapides, question par question : pour chaque test, les questions gagnées et perdues.

    `before` et `after` sont deux lignes de la liste des examens passés. Une question est réussie quand sa note vaut 1 ; les
    tests notés autrement (une ressemblance entre 0 et 1, par exemple) ne sont comptés que s'ils sont notés en tout ou rien.
    """
    changed = {}
    old, new = before.get("questions") or {}, after.get("questions") or {}
    for test in sorted(set(old) & set(new)):
        shared = sorted(set(old[test]) & set(new[test]))
        if not shared or any(v not in (0, 1) for marks_ in (old[test], new[test]) for v in marks_.values()):
            continue
        changed[test] = dict(questions=len(shared), gagnees=[q for q in shared if new[test][q] > old[test][q]],
                             perdues=[q for q in shared if new[test][q] < old[test][q]], reussies=sum(new[test][q] for q in shared))
    return changed


def told(log, say=print):
    """Dit ce qui a basculé entre les examens rapides gardés avec leurs questions : depuis le précédent, et depuis le tout premier.

    Renvoie le détail depuis le précédent (rien s'il manque un examen).
    """
    kept = [e for e in past(log) if e.get("mode") == "rapide" and e.get("questions")]
    if len(kept) < 2:
        say("Il faut deux examens rapides passés avec cette version du programme pour voir ce qui a basculé : "
            f"il y en a {len(kept)} pour l'instant.")
        return None

    def shown(before, after):
        changed = flips(before, after)
        say(f"Entre l'examen à {before.get('jetons')} jetons lus ({before.get('points')} points) et celui à {after.get('jetons')} ({after.get('points')} points) :")
        for test, c in changed.items():
            say(f"  {test:34s} {len(c['gagnees']):3d} gagnées   {len(c['perdues']):3d} perdues   {int(c['reussies']):3d} réussies sur {c['questions']}")
        won, lost = sum(len(c["gagnees"]) for c in changed.values()), sum(len(c["perdues"]) for c in changed.values())
        say(f"  En tout : {won} questions gagnées, {lost} perdues, sur {sum(c['questions'] for c in changed.values())} notées en tout ou rien.")
        return changed
    last = shown(kept[-2], kept[-1])
    if len(kept) > 2:                                    # … et le chemin parcouru depuis le premier examen gardé
        say("")
        shown(kept[0], kept[-1])
    return last


def record(name, r):
    """Résume le résultat d'un test : nombre de questions, notes, niveau du hasard, un exemple, et la note de chaque question."""
    samples = [s for group in r["samples"].values() for s in group]
    scores = r["results"].get(name) or next(iter(r["results"].values()))
    notes = {k: round(float(v), 4) for k, v in scores.items() if isinstance(v, (int, float)) and "stderr" not in k}
    pairs = [[list(x.values()) if isinstance(x, dict) else list(x) for x in
              (s["arguments"].values() if isinstance(s["arguments"], dict) else s["arguments"])] for s in samples]
    choices = all(c["output_type"] == "multiple_choice" for c in r["configs"].values())
    asked = {(part, s.get("doc_id", n)) for part, group in r["samples"].items() for n, s in enumerate(group)}      # un test noté de deux façons liste chaque question deux fois
    main = next((k for k in MAIN if k in notes), None)
    return dict(questions=len(asked), notes=notes, principale=main, details=marks(r, main),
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


def lasts(seconds):
    """Une durée en mots : « moins d'une minute », « 12 min », « 2 h 05 »."""
    minutes = round(seconds / 60)
    return "moins d'une minute" if seconds < 50 else f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d}"


class Eta:
    """Où en est l'examen, et le temps qu'il reste : le temps déjà passé, rapporté à la part du travail déjà faite.

    Chaque test pèse son nombre de questions fois ce que coûte une question (COST). Tant que trop peu est fait pour
    le calculer, il donne `guess` (secondes pour tout l'examen), s'il y en a un. Ce qu'il sait est écrit dans `path`,
    que le tableau de bord relit.
    """

    def __init__(self, tests, quick, path=None, guess=None, clock=time.time, **about):
        size = lambda t: min(QUICK, SIZE.get(t, 500)) if quick else SIZE.get(t, 500)
        self.work = {t: COST.get(t, 4) * size(t) for t in tests}
        self.total, self.done, self.inside, self.test = sum(self.work.values()) or 1, 0., 0., None
        self.path, self.guess, self.clock, self.about = path, guess, clock, about
        self.start, self.told, self.count = clock(), 0, 0

    def share(self):
        """La part du travail déjà faite, entre 0 et 1."""
        return min(1., (self.done + (self.work[self.test] * self.inside if self.test else 0)) / self.total)

    def left(self):
        """Les secondes qu'il reste, ou None si rien ne permet encore de le dire."""
        share, spent = self.share(), self.clock() - self.start
        if share >= .03 and spent >= 15:
            return spent * (1 - share) / share
        return self.guess * (1 - share) if self.guess else None

    def begin(self, test):
        self.test, self.inside, self.count = test, 0., self.count + 1
        self.tell(force=True)

    def move(self, part):
        self.inside = max(self.inside, min(1., part))
        self.tell()

    def end(self, test):
        self.done, self.test, self.inside = self.done + self.work[test], None, 0.
        self.tell(force=True)

    def tell(self, state="en cours", force=False):
        """Écrit l'avancement pour le tableau de bord (au plus toutes les 2 secondes pendant un test)."""
        now = self.clock()
        if not self.path or not (force or now - self.told >= 2):
            return
        self.told, left = now, self.left()
        seen = dict(self.about, etat=state, test=self.test, numero=self.count, sur=len(self.work), part=round(self.share(), 4),
                    reste=None if left is None else round(left), debut=round(self.start), maj=round(now))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = self.path.with_name(self.path.name + ".part")
            fresh.write_text(json.dumps(seen, ensure_ascii=False), encoding="utf-8")
            fresh.replace(self.path)                     # d'un coup : le tableau de bord ne lit jamais un fichier à moitié écrit
        except OSError:
            pass


def lighter(name, room, have=None):
    """Faut-il charger ce modèle de comparaison allégé en 4 bits ? Oui quand il est trop gros pour la carte.

    `room` est la mémoire de la carte, en gigaoctets. Un modèle a besoin de ses poids et d'un quart en plus pour travailler. Allégé,
    il répond un peu moins bien que l'original : le résultat le dit, pour qu'on ne compare pas sans le savoir.
    """
    if name not in HEAVY or room is None or room >= HEAVY[name] * 1.25:
        return False
    import importlib.util
    if not (have or importlib.util.find_spec)("bitsandbytes"):
        raise RuntimeError(f"{name} pèse {HEAVY[name]:g} Go et la carte n'en a que {room:.0f} : pour le charger allégé, tape d'abord : pip install bitsandbytes")
    return True


def four_bits(kwargs):
    """Les options de chargement d'un modèle, avec la demande de l'alléger en 4 bits.

    Vu chez Léo : les versions récentes de transformers refusent l'ancienne option « load_in_4bit » (« got an unexpected keyword
    argument »). Elles veulent une configuration à part, que toutes les versions comprennent.
    """
    from transformers import BitsAndBytesConfig
    return {**{k: v for k, v in kwargs.items() if not k.startswith(("load_in_", "bnb_"))},
            "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)}


def other(name, place):
    """Un autre modèle, pour comparer : il passe l'examen dans les conditions de Jaris.

    La question lui arrive comme un message (son propre format de discussion), il ne « réfléchit » pas avant de répondre,
    et une réponse écrite fait au plus CAP jetons.
    """
    from lm_eval.models.huggingface import HFLM

    card = place != "cpu"
    light = lighter(name, torch.cuda.mem_get_info()[1] / 2 ** 30) if card else False

    class Other(HFLM):
        def _create_model(self, *args, **kwargs):
            return HFLM._create_model(self, *args, **(four_bits(kwargs) if light else kwargs))

        def pieces(self, run, requests, size):
            out = []
            for i in range(0, len(requests), size):       # par morceaux, pour dire où on en est
                out += run(requests[i:i + size])
                REPORT and REPORT(min(1., (i + size) / len(requests)))
            return out

        def generate_until(self, requests, disable_tqdm=False):
            for r in requests:
                r.args[1]["max_gen_toks"] = min(int(r.args[1].get("max_gen_toks", CAP)), CAP)
            return self.pieces(lambda some: HFLM.generate_until(self, some, disable_tqdm=True), requests, 64)

        def loglikelihood(self, requests, disable_tqdm=False):
            return self.pieces(lambda some: HFLM.loglikelihood(self, some, disable_tqdm=True), requests, 256)

    lm = Other(pretrained=REFERENCES[name], device=place, dtype="auto" if card else "float32", batch_size=16 if card and not light else 4,
               enable_thinking=False)
    lm.where = lambda: (f"sur la carte graphique ({torch.cuda.get_device_name(0)})" if card else "sur le processeur") + (", allégé en 4 bits" if light else "")
    lm.close = lambda: None
    return lm


def identity(path):
    """De quoi reconnaître une sauvegarde de Jaris sans charger ses poids : sa taille et ce qu'elle a déjà lu."""
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return {k: ck[k] for k in ("taille", "jetons", "minutes") if k in ck}


def remember(log, result, mode):
    """Ajoute un examen terminé à la liste des examens passés (une ligne par sauvegarde et par sorte d'examen)."""
    whole = result.get("modele_seul") or {}
    if not log or whole.get("sur") != sum(c["poids"] for c in EXAM if c["tests"]):
        return                                           # il manque des tests : pas encore une note
    line = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), mode=mode, jetons=(result.get("modele") or {}).get("jetons"), machine=result.get("machine"),
                secondes=sum(t.get("secondes", 0) for t in result["tests"].values()), points=whole["points"], sur=whole["sur"], hasard=whole.get("hasard"),
                capacites={c["nom"]: c["points"] for c in result["capacites"] if "points" in c},
                hasards={c["nom"]: c.get("hasard") for c in result["capacites"] if "points" in c})
    if mode == "rapide":                                 # toujours les mêmes questions : leurs notes disent ce qui a basculé d'un examen à l'autre
        line["questions"] = {test: t["details"] for test, t in result["tests"].items() if t.get("details")}
    log.write_text(json.dumps(merged(past(log), [line]), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def expected(log, mode, machine, big, card):
    """Combien de secondes l'examen devrait durer : ce qu'il a duré la dernière fois sur cette machine, sinon un ordre de grandeur."""
    try:
        same = [e for e in past(log) if e.get("mode") == mode and e.get("machine") == machine and e.get("secondes")]
        if same:
            return max(same, key=lambda e: str(e.get("date") or ""))["secondes"]
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return 60 * GUESS[("carte" if card else "processeur", mode)] if big else None


def bring(depot, folder, follow=None, say=print):
    """Avant l'examen : si la sauvegarde en ligne (le relais) est plus avancée que celle de cette machine, elle est téléchargée.

    Sans ça, un PC qui a passé le relais à une carte prêtée ferait passer l'examen à sa vieille copie. Une sauvegarde
    plus avancée ici n'est jamais remplacée. Sans Internet, l'examen se fait avec ce qu'il y a sur la machine.
    """
    from .relais import Relay, kept
    try:
        relay = Relay(depot, say=say)
        online = {} if relay.missing() else relay.state() or {}
        if int(online.get("jetons") or 0) <= kept(folder):
            return False
        if follow:
            Path(follow).parent.mkdir(parents=True, exist_ok=True)
            Path(follow).write_text(json.dumps(dict(etat="copie", qui="Jaris", maj=round(time.time())), ensure_ascii=False), encoding="utf-8")
        say(f"Je télécharge d'abord la dernière sauvegarde, gardée en ligne ({100 * float(online.get('avancement') or 0):.2f} % de l'entraînement)…")
        relay.fetch(folder)
        return True
    except Exception as e:                               # pas d'Internet, dépôt injoignable : on ne bloque pas l'examen pour ça
        say(f"Je n'ai pas pu récupérer la sauvegarde en ligne ({type(e).__name__}) : l'examen se fait avec celle de cette machine.")
        return False


def collect(depot, home, say=print):
    """Avant l'examen : reprend les résultats gardés en ligne s'ils sont plus avancés que ceux d'ici (un modèle déjà mesuré ne l'est pas deux fois)."""
    from .relais import Relay
    try:
        relay = Relay(depot, say=say)
        return [] if relay.missing() else gather(relay, home)
    except Exception as e:
        say(f"Je n'ai pas pu lire les résultats gardés en ligne ({type(e).__name__}) : je fais avec ceux de cette machine.")
        return []


def publish(depot, out, log=None, who=None, say=print):
    """Après l'examen : garde le résultat en ligne, à côté de la sauvegarde, pour le retrouver sur une autre machine."""
    from .relais import Relay
    try:
        relay = Relay(depot, say=say)
        if relay.missing():
            return False
        relay.keep(out, f"references/{out.name}" if who else out.name)
        if log and log.exists():
            relay.keep(log, log.name)
        say("Le résultat est gardé en ligne, à côté de la sauvegarde.")
        return True
    except Exception as e:
        say(f"Le résultat n'a pas pu être gardé en ligne ({type(e).__name__}) : il reste sur cette machine.")
        return False


def share(depot, path, say=print):
    """Garde en ligne les réponses de Jaris à un examen rapide : rangées à part (dossier « reponses »), les autres machines ne les recopient pas."""
    from .relais import Relay
    try:
        relay = Relay(depot, say=say)
        if relay.missing() or not path or not path.exists():
            return False
        relay.post(f"reponses/{path.name}", json.loads(path.read_text(encoding="utf-8")))
        return True
    except Exception as e:
        say(f"Les réponses n'ont pas pu être gardées en ligne ({type(e).__name__}) : elles restent sur cette machine.")
        return False


def sit(a, lm_eval, who=None):
    """Fait passer l'examen à Jaris, ou à un autre modèle (`who`, un nom de REFERENCES)."""
    mode, kind = "rapide" if a.rapide else "complet", "rapide" if a.rapide else "officiel"
    place = "cuda" if torch.cuda.is_available() and not a.processeur else "cpu"
    tests = a.tests or planned(a.rapide)
    if who:
        path, about = None, dict(nom=who, depot=REFERENCES[who])
        out = Path(a.sortie) if a.sortie else None if a.limite else OTHERS / f"{who}.{kind}.json"
        if a.depot:
            collect(a.depot, GRAND)
    else:
        path = Path(a.modele or (GRAND / "commun.pt" if a.grand else latest()) or sys.exit("Aucun modèle. Entraîne-le d'abord : python -m jaris.train")).absolute()
        if a.depot:
            bring(a.depot, path.parent, a.suivi)
            collect(a.depot, path.parent)
        path.exists() or sys.exit(f"Je ne trouve pas le modèle {path}")
        out, about = Path(a.sortie) if a.sortie else None if a.limite else path.with_suffix(f".{kind}.json"), identity(path)
    result = json.loads(out.read_text(encoding="utf-8")) if out and out.exists() else dict(tests={})
    if result["tests"] and result.get("mode", "complet") != mode:
        sys.exit(f"{out} contient déjà un examen {result.get('mode', 'complet')} : donne un autre fichier avec --sortie")
    if not who and result["tests"] and result.get("modele", about) != about:
        result = dict(tests={})                          # le modèle a appris depuis : ses anciens résultats ne sont plus les siens
    again = (a.refaire and not who) or a.limite          # --refaire ne vaut que pour Jaris : un modèle de comparaison ne se mesure qu'une fois
    todo = [t for t in tests if again or not result["tests"].get(t, {}).get("principale")]
    name = who or path.name
    if not todo and who:
        print(f"{name} : déjà mesuré à l'examen {mode} ({out}). Un modèle de comparaison ne se mesure qu'une fois.", flush=True)
        return result
    if not todo and a.tests:
        print(f"{name} : ces tests de l'examen {mode} sont déjà passés ({out}). Ajoute --refaire pour les repasser.", flush=True)
        return result
    if not todo:                                         # Jaris a déjà tout passé avec cette sauvegarde : il repasse l'examen en entier, quand on veut
        result, todo = dict(tests={}), list(tests)
    result.update(outil=f"lm-evaluation-harness {lm_eval.__version__}", protocole=1, mode=mode)
    if a.rapide:
        result["questions_par_test"] = QUICK
    lm = other(who, place) if who else JarisLM(path, a.processus, place=place)
    if who:
        about["parametres"] = sum(p.numel() for p in lm.model.parameters())
    result.update(modele=about, machine=lm.where())
    log = None if who or not out else out.with_name(out.name.split(".")[0] + ".examens.json")
    big = bool(who) or path.stat().st_size > 2e9
    guess = expected(log, mode, result["machine"], big, place != "cpu") if not a.tests and not a.limite else None
    follow = Path(a.suivi) if a.suivi else out.with_name(out.name.split(".")[0] + ".examen.json") if out else None
    eta = Eta(todo, a.rapide, follow, guess, mode=mode, qui=who or "Jaris")
    global REPORT
    REPORT = eta.move
    print(f"{name} : examen {mode} {lm.where()}" + (f", environ {lasts(guess)}" if guess else ""), flush=True)
    manager = lm_eval.tasks.TaskManager()                # la liste de tous les tests : longue à dresser, on ne le fait qu'une fois
    said = None
    try:
        watched(a, lm_eval, lm, eta, manager, todo, result, out, who)
        if not a.limite and not a.tests:
            remember(log, result, mode)
            said = filed(out, result) if a.rapide and not who else None
    finally:                                             # même arrêté en route : ce qui est passé est gardé en ligne
        if a.depot and out and out.exists() and not a.limite:
            publish(a.depot, out, log, who)
            if said:
                share(a.depot, said)
    print(json.dumps(summarize(result["tests"]), indent=1, ensure_ascii=False), flush=True)
    return result


def watched(a, lm_eval, lm, eta, manager, todo, result, out, who):
    """Les tests, l'un après l'autre : chaque résultat est écrit aussitôt, et le temps restant mis à jour."""
    global REPORT
    try:
        for test in todo:
            t = time.time()
            eta.begin(test)
            try:
                r = lm_eval.simple_evaluate(model=lm, tasks=[test], limit=a.limite, samples=chosen(parts(test, manager), QUICK, test) if a.rapide and not a.limite else None,
                                            task_manager=manager, apply_chat_template=bool(who), confirm_run_unsafe_code=True, bootstrap_iters=0,
                                            log_samples=True)
                result["tests"][test] = x = record(test, r)
                if out and a.rapide and not who:         # les réponses de Jaris, à part du résultat : un fichier plus gros, que le tableau de bord ne lit pas
                    try:
                        noted(out, result.get("modele"), test, replies(r, x["principale"]))
                    except Exception as e:               # jamais une raison de perdre un test passé
                        print(f"Les réponses de {test} n'ont pas pu être gardées ({type(e).__name__}).", flush=True)
                line = f"{x['questions']:5d} questions   {x['principale']} = {x['notes'].get(x['principale'])}   hasard {x['hasard']}"
            except Exception as e:                       # un test qui ne se charge pas n'arrête pas les autres
                result["tests"][test] = dict(erreur=f"{type(e).__name__}: {e}"[:300])
                line = "ERREUR " + result["tests"][test]["erreur"]
            result["tests"][test]["secondes"] = round(time.time() - t)
            eta.end(test)
            left = eta.left()
            print(f"{test:34s} {line}   ({time.time() - t:.0f} s)" + (f"   reste {'environ ' if left >= 50 else ''}{lasts(left)}" if left and test != todo[-1] else ""), flush=True)
            result.update(summarize(result["tests"]))
            if out:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    finally:
        REPORT = None
        eta.tell("fini" if eta.done >= eta.total else "arrêté", force=True)
        lm.close()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele")
    ap.add_argument("--grand", action="store_true", help=f"le grand modèle de ce PC ({GRAND / 'commun.pt'})")
    ap.add_argument("--reference", choices=[*REFERENCES, "toutes"], help="faire passer l'examen à un autre modèle, pour comparer (une seule fois en rapide, une seule fois en complet)")
    ap.add_argument("--rapide", action="store_true", help=f"l'examen rapide : les mêmes tests, {QUICK} questions par test, toujours les mêmes")
    ap.add_argument("--tests", nargs="*", help="seulement ces tests")
    ap.add_argument("--limite", type=int, help="essai sur les premières questions (résultat non officiel)")
    ap.add_argument("--sortie", help="fichier de résultat (par défaut : à côté du modèle, en .officiel.json ou .rapide.json)")
    ap.add_argument("--suivi", help="fichier où écrire l'avancement et le temps restant (par défaut : à côté du résultat)")
    ap.add_argument("--refaire", action="store_true", help="repasser aussi les tests déjà passés (Jaris seulement : un autre modèle ne se mesure qu'une fois)")
    ap.add_argument("--depot", help="avant l'examen, récupérer la sauvegarde gardée en ligne dans ce dépôt (le relais) si elle est plus avancée")
    ap.add_argument("--processus", type=int, help="copies du modèle qui travaillent en même temps (par défaut : ce qui tient en mémoire, 4 au plus)")
    ap.add_argument("--processeur", action="store_true", help="ne pas se servir de la carte graphique (par exemple pendant un entraînement)")
    ap.add_argument("--bascules", action="store_true", help="ne pas passer d'examen : dire quelles questions ont été gagnées ou perdues entre les deux derniers examens rapides")
    ap.add_argument("--reponses", metavar="TEST", help="ne pas passer d'examen : montrer les questions ratées d'un test au dernier examen rapide, avec la réponse de Jaris et celle attendue")
    a = ap.parse_args(argv)
    if a.bascules or a.reponses:
        model = Path(a.modele) if a.modele else GRAND / "commun.pt" if a.grand else latest() or sys.exit("Aucun modèle.")
        if a.reponses:
            misses(model, a.reponses)
        else:
            told(model.with_name(model.name.split(".")[0] + ".examens.json"))
        return
    os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
    checker()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))       # arrêté depuis le tableau de bord : le temps de dire « arrêté » et de fermer proprement
    import lm_eval
    import lm_eval.tasks                                 # noqa: F401  (pour lm_eval.tasks.TaskManager)
    if a.sortie and a.reference == "toutes":
        sys.exit("--sortie ne va qu'avec un seul modèle")
    names, failed = list(REFERENCES) if a.reference == "toutes" else [a.reference], []
    for who in names:
        try:
            sit(a, lm_eval, who)
        except Exception as e:                           # un modèle qui ne se charge pas n'empêche pas de mesurer les autres
            if len(names) == 1:
                raise
            failed.append(who)
            print(f"{who} : impossible de le mesurer ({type(e).__name__}: {e})"[:400], flush=True)
    if failed:
        sys.exit(f"Pas mesuré : {', '.join(failed)}. Les autres résultats sont gardés.")


if __name__ == "__main__":
    main()
