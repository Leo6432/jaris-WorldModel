"""L'entraînement du grand Jaris (jusqu'à 1 milliard de paramètres) sur une seule carte graphique.

    python -m jaris.grand                  démarre, ou reprend là où il s'était arrêté
    python -m jaris.grand --heures 12      s'arrête tout seul au bout de 12 heures ; on reprend quand on veut

Ce qui change par rapport à la version 2 :
- les textes arrivent d'Internet au fil de l'eau (jaris/flux.py), avec un tokenizer fixé une fois pour toutes
  (jaris/vocabulaire.json) : il sera le même sur tous les PC ;
- la façon d'entraîner dépend de la place dans la carte (jaris/mesure.py). Pour 1 milliard sur 8 Go, c'est
  « deporte » : l'optimiseur vit dans la mémoire du PC ;
- le plan se compte en jetons lus, pas en heures. On peut arrêter et reprendre autant de fois qu'on veut,
  l'entraînement suit le même plan.
"""
import argparse
import contextlib
import gc
import json
import math
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import examen, tokenizer as tok
from .annonce import Announcer, machine
from .deporte import RAM_PER_PARAMETER, Deported, half
from .flux import CONTROLS, FAST, REREADS, Flux
from .mesure import GB, METHODS, ram
from .model import SIZES, Jaris
from .parle import LIMIT, inbox
from .train import duration, speak
from .versions import BOOK, GRAND

WORDS = Path(__file__).with_name("vocabulaire.json")      # le tokenizer du grand modèle, le même pour tout le monde
PER_PARAMETER = 20                                         # jetons à lire par paramètre pour un entraînement correct
WARM = 30_000_000                                          # jetons lus pendant la montée en vitesse du début
BACK = .2                                                  # hausse de l'erreur sur les textes jamais lus qui fait revenir à la dernière sauvegarde
RETRIES = 3                                                # retours en arrière de suite, sans sauvegarde réussie entre eux, avant d'arrêter
MEASURE = 2                                                # la façon de mesurer l'erreur de contrôle. 1 : des textes tirés selon le réglage de la
#                                                            machine ; 2 : toujours les mêmes (Flux.controls). Deux façons ne se comparent pas.


class Backward(Exception):
    """Le modèle a nettement reculé depuis la dernière sauvegarde : on ne garde pas ce travail, on y revient."""

    def __init__(self, why, progress):
        super().__init__(why)
        self.progress = progress                           # une sauvegarde a-t-elle réussi depuis le dernier retour en arrière ?


def top_rate(params):
    """La vitesse d'apprentissage la plus haute : plus le modèle est gros, plus elle est basse."""
    return min(2e-3, 3e-4 * (1e9 / params) ** .25)


def rate(top, tokens, planned):
    """Montée douce au début, puis descente lente jusqu'à un dixième à la fin du plan."""
    done = min(1., tokens / planned)
    return top * min(1., (tokens + 1) / min(WARM, .01 * planned + 1)) * (.1 + .9 * .5 * (1 + math.cos(math.pi * done)))


def broken(error):
    """Cette erreur vient-elle d'un plantage de la carte graphique (et pas d'un simple manque de place) ?"""
    return not isinstance(error, torch.cuda.OutOfMemoryError) and (
        isinstance(error, getattr(torch, "AcceleratorError", ())) or "CUDA" in str(error) or "cuda" in type(error).__name__.lower())


TORCH = ("classique", "econome")                           # les façons dont l'optimiseur (AdamW de PyTorch) vit sur la carte
NEEDS = {"classique": 30, "econome": 16, "leger": 10, "deporte": 0}     # Go de carte graphique qu'il faut au moins pour 1 milliard


def pick(room):
    """Les façons d'entraîner à essayer selon la mémoire de la carte (en Go), de la plus rapide à la plus économe."""
    return ["classique", "econome"] if room >= NEEDS["classique"] else ["econome"] if room >= NEEDS["econome"] else ["deporte"]


def measured(path, params, card=None):
    """Ce que `python -m jaris.vitesse` a mesuré pour un modèle de cette taille SUR CETTE CARTE, s'il l'a fait."""
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8"))
        return found if found["parametres"] == params and (card is None or found.get("carte") == card) and "meilleur" in found else {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def quick(path, params, card=None, method=None):
    """Le réglage le plus rapide mesuré pour cette taille, cette carte et cette façon d'entraîner, s'il existe."""
    found = measured(path, params, card)
    return dict(found["meilleur"]) if found and (method is None or found.get("methode", "deporte") == method) else {}


def moments(memory, model):
    """La mémoire de l'optimiseur comme la veut celui de la RAM (lent, large, pas), d'où que vienne la sauvegarde.

    Les deux optimiseurs font le même calcul (AdamW) : seul le rangement de leurs moyennes change. Un entraînement
    peut donc passer d'un PC (optimiseur dans la RAM) à une grosse carte (optimiseur sur la carte) et revenir.
    """
    if "lent" in memory:
        return memory["lent"], memory["large"], memory["pas"]
    params = list(model.parameters())
    where = {id(p): i for i, p in enumerate([p for p in params if p.ndim > 1] + [p for p in params if p.ndim <= 1])}     # l'ordre des deux groupes
    state, slow, wide, steps = memory["opt"]["state"], [], [], 0
    for p in params:
        kept = state.get(where[id(p)])
        slow.append(kept["exp_avg"].to("cpu", torch.float32) if kept else torch.zeros(p.shape))
        wide.append(kept["exp_avg_sq"].to("cpu", torch.float32) if kept else torch.zeros(p.shape))
        steps = max(steps, int(kept["step"])) if kept else steps
    return slow, wide, steps


def adam(opt, memory, model):
    """La même mémoire, rangée pour l'AdamW de PyTorch (voir moments)."""
    if "opt" in memory:
        return memory["opt"]
    state = opt.state_dict()
    where = {id(p): i for i, p in enumerate(p for g in opt.param_groups for p in g["params"])}
    state["state"] = {where[id(p)]: dict(step=torch.tensor(float(memory["pas"])), exp_avg=slow, exp_avg_sq=wide)
                      for p, slow, wide in zip(model.parameters(), memory["lent"], memory["large"])}
    return state


def deaf(back=None):
    """Rend le programme sourd à Ctrl+C (et renvoie ce qu'il faisait avant), ou lui rend l'ouïe avec `back`.

    Vu chez Léo : un second Ctrl+C pendant la toute fin de l'arrêt faisait planter le programme juste après sa sauvegarde.
    """
    try:
        return signal.signal(signal.SIGINT, back if back is not None else signal.SIG_IGN)
    except (ValueError, OSError):                           # hors du fil principal : Ctrl+C n'y arrive pas de toute façon
        return None


def save_file(thing, path):
    """Écrit à côté, puis remplace d'un coup : une coupure de courant ne laisse jamais un fichier à moitié écrit."""
    tmp = Path(str(path) + ".tmp")
    torch.save(thing, tmp)
    os.replace(tmp, path)


def temperature():
    """La température de la carte graphique en °C, lue avec l'outil du pilote NVIDIA. None si on ne peut pas la lire."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return int(out.stdout.strip().splitlines()[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


class Calm:
    """Ménage la carte graphique : un temps de repos après chaque calcul, et une pause quand elle chauffe trop.

    `power` = 1 : pleine puissance. 0.5 : elle se repose autant qu'elle travaille, donc elle chauffe bien moins
    et l'entraînement va deux fois moins vite. `limit` : température (°C) à partir de laquelle on attend qu'elle
    redescende de quelques degrés.
    """

    def __init__(self, power=1., limit=83, say=print, stopped=lambda: False, read=temperature, sleep=time.sleep, state=None):
        self.power, self.limit, self.say, self.stopped, self.read, self.sleep = min(1., max(.1, power)), limit, say, stopped, read, sleep
        self.state = state                                  # appelé avec True quand la pause commence, False quand elle finit
        self.last, self.looked, self.paused = None, 0., 0.

    def after(self, seconds):
        """À appeler après chaque calcul, avec sa durée."""
        if self.power < 1:
            self.sleep(seconds * (1 / self.power - 1))
        if not self.limit or time.time() - self.looked < 15:
            return
        self.looked, self.last = time.time(), self.read()
        if self.last is None or self.last < self.limit:
            return
        start = time.time()
        self.say(f"      carte graphique à {self.last} °C : je fais une pause pour la laisser refroidir")
        if self.state:
            self.state(True)
        while self.last is not None and self.last > self.limit - 8 and not self.stopped():
            self.sleep(5)
            self.last = self.read()
        self.paused += time.time() - start
        if self.state:
            self.state(False)
        self.say(f"      carte graphique à {self.last} °C : je reprends")


class Engine:
    """Le moteur d'entraînement : un modèle, sa façon d'entraîner (voir jaris/mesure.py) et son optimiseur.

    Il sert à l'entraînement seul (plus bas) comme à l'entraînement à plusieurs (jaris/poste.py).
    """

    def __init__(self, model, method, top, device, memory=None, kept=0, pinned=False, overlap=False):
        self.method, self.device, self.names = method, device, [n for n, _ in model.named_parameters()]
        self.spent = [0., 0.]                               # secondes passées à calculer (carte), puis à corriger les poids
        fast, params = device == "cuda", sum(p.numel() for p in model.parameters())
        if fast:                                            # jamais plus que la mémoire libre de la carte : sinon Windows déborde
            free, total = torch.cuda.mem_get_info()         # sur la mémoire du PC, tout ralentit et la carte peut planter
            torch.cuda.set_per_process_memory_fraction(max(.1, min(.98, (free - 300 * 2 ** 20) / total)))
        if method == "deporte":
            ready, missing = ram(), (0 if memory else 8 * params) + GB      # les poids sont déjà chargés ; reste la mémoire de l'optimiseur
            if fast and ready and missing > ready[1]:
                raise SystemExit(f"Ce modèle demande environ {params * RAM_PER_PARAMETER / GB:.0f} Go de mémoire (RAM), et il n'en reste que "
                                 f"{ready[1] / GB:.0f} Go de libre. Ferme d'autres programmes, puis relance.")
            self.opt = Deported(model, top, memory=moments(memory, model) if memory else None,
                                pinned=pinned, overlap=overlap)     # les poids exacts restent dans la RAM…
            model = half(model, device) if fast else model      # … et la carte reçoit leur copie en demi-précision
        else:
            model.to(device)
            if method == "leger":
                self.opt = torch.optim.Adafactor(model.parameters(), lr=top, foreach=False)
            else:
                self.opt = torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.ndim > 1], weight_decay=.1),
                                              dict(params=[p for p in model.parameters() if p.ndim <= 1], weight_decay=0)],
                                             lr=top, betas=(.9, .95), fused=fast)
            if memory:
                self.opt.load_state_dict(memory["opt"] if method == "leger" else adam(self.opt, memory, model))
        model.thrifty, model.kept = method != "classique", kept
        self.model = model.train()
        kind = torch.bfloat16 if fast and torch.cuda.is_bf16_supported() else torch.float16
        mixed = fast and method != "deporte"
        self.cast = (lambda: torch.autocast("cuda", dtype=kind)) if mixed else contextlib.nullcontext
        self.scaler = torch.amp.GradScaler(enabled=mixed and kind == torch.float16)
        if fast:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True

    def step(self, batch, group, speed, world=.2, calm=None):
        """Une correction des poids, après `group` calculs. Renvoie pour chacun (erreur sur les mots, erreur du world model, jetons lus)."""
        model, opt, log = self.model, self.opt, []
        if self.method == "deporte":
            opt.lr = speed
        else:
            for g in opt.param_groups:
                g["lr"] = speed
            opt.zero_grad(set_to_none=True)
        for _ in range(group):
            start = time.time()
            if self.method == "deporte":
                opt.poll()                                  # une correction finie pendant la lecture précédente ? ses poids montent
                self.spent[1] += time.time() - start
                start = time.time()
            x, y = batch()
            with self.cast():
                state = model.read(x)
                words = model.words(state, y)
                ahead = model.foresight(state) if model.config["horizon"] else words.new_zeros(())
                loss = (words + world * ahead) / group
            self.scaler.scale(loss).backward()
            log.append((words.item(), ahead.item(), x.numel()))
            self.spent[0] += time.time() - start
            if calm:
                calm.after(time.time() - start)
        start = time.time()
        if self.method == "deporte":
            opt.step()
        else:
            self.scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            self.scaler.step(opt)
            self.scaler.update()
        if self.device == "cuda":
            torch.cuda.synchronize()
        self.spent[1] += time.time() - start
        return log

    def forget(self):
        """Après une carte graphique pleine : on jette le calcul en cours."""
        for p in self.model.parameters():
            p.grad = None
        torch.cuda.empty_cache()

    def settle(self):
        """Attend qu'une correction en cours soit finie et arrivée sur la carte (avant de sauvegarder ou de noter le modèle)."""
        if self.method == "deporte":
            self.opt.land()

    def weights(self):
        """Les poids exacts, en précision normale, dans la RAM (pour sauvegarder ou comparer)."""
        self.settle()
        if self.method == "deporte":
            return dict(zip(self.names, self.opt.exact))
        return {n: p.detach().float().cpu() for n, p in self.model.named_parameters()}

    @torch.no_grad()
    def load(self, weights):
        """Remplace les poids par ceux-là (un tableau à la fois), en gardant l'élan de l'optimiseur."""
        self.settle()
        exact = self.opt.exact if self.method == "deporte" else [None] * len(self.names)
        for name, p, e in zip(self.names, self.model.parameters(), exact):
            w = weights[name]
            if e is not None:
                e.copy_(w)
            p.copy_(w.to(p.dtype))

    def memory(self):
        """Ce que l'optimiseur doit retrouver pour reprendre."""
        self.settle()
        if self.method == "deporte":
            return dict(lent=self.opt.slow, large=self.opt.wide, pas=self.opt.steps)
        return dict(opt=self.opt.state_dict())


def train(a, net=None):
    """Entraîne le modèle. S'il recule nettement, revient à la dernière sauvegarde et continue avec d'autres textes."""
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in (".stop", ".question.json", ".reponse.json"):       # restes d'une séance précédente
        out.with_suffix(old).unlink(missing_ok=True)
    until, streak = (time.time() + a.heures * 3600 if a.heures else None), 0
    while True:
        try:
            return session(a, net, streak, until)
        except Backward as e:
            why, streak = str(e), 1 if e.progress else streak + 1
        gc.collect()                                        # hors du « except » : c'est ici que l'ancien modèle quitte la mémoire
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if streak > RETRIES:
            raise SystemExit(f"{why} C'est le {streak}e retour en arrière de suite : j'arrête. La dernière sauvegarde est intacte.")
        print(f"{why} Je reviens à la dernière sauvegarde et je continue avec d'autres textes.", flush=True)


def session(a, net, streak, until):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast = device == "cuda"
    out = Path(a.out)
    suite, board, stop = out.with_suffix(".suite.pt"), out.with_suffix(".suivi.json"), out.with_suffix(".stop")
    ask, said = out.with_suffix(".question.json"), out.with_suffix(".reponse.json")
    resume = out.exists() and suite.exists()
    if resume:
        ck = torch.load(out, map_location="cpu", weights_only=True)
        rest = torch.load(suite, map_location="cpu", weights_only=True)
        tok.use(ck["tokenizer"])
        model = Jaris(**ck["config"])
        model.load_state_dict(ck["model"])
        size, saved = ck["taille"], rest["methode"]
        del ck
    else:
        tok.use(Path(a.vocabulaire).read_text(encoding="utf-8"))
        size, saved, rest = a.taille, None, {}
        dim, layers, heads, context = SIZES[size]
        torch.manual_seed(a.seed)
        model = Jaris(tok.VOCAB, dim, layers, heads, a.contexte or context, horizon=a.horizon)
    config, params = model.config, sum(p.numel() for p in model.parameters())
    planned = rest.get("prevu") or a.jetons or PER_PARAMETER * params
    top = a.lr or rest.get("vitesse") or top_rate(params)       # demandée exprès, elle remplace celle de la sauvegarde (jaris/reglage.py)
    card = torch.cuda.get_device_name(0) if fast else "processeur"
    room = torch.cuda.get_device_properties(0).total_memory / GB if fast else 0
    asked = getattr(a, "methode", None)
    if asked == "auto":                                     # la plus rapide qui tient : celle mesurée sur cette carte, sinon d'après sa mémoire
        asked = measured(out.parent / "vitesse.json", params, card).get("methode") or pick(room)[0]
    method = asked or saved or "deporte"
    if saved and not asked and fast and room < NEEDS.get(saved, 0):      # sauvegarde venue d'une plus grosse carte : elle ne tiendrait pas ici
        method = pick(room)[0]
    if saved and method != saved:
        if "leger" in (method, saved):
            raise SystemExit(f"Cette sauvegarde a été entraînée façon « {saved} » : sa mémoire d'optimiseur ne peut pas servir à la façon « {method} ».")
        print(f"La sauvegarde vient de la façon « {saved} » ; ici je continue façon « {method} ». C'est le même calcul : "
              "la mémoire de l'optimiseur est seulement rangée autrement.", flush=True)
    moved = bool(saved) and (method != saved or rest.get("carte", card) != card)       # autre carte ou autre façon : ses réglages ne valent pas ici
    fast_way = quick(out.parent / "vitesse.json", params, card, method) if fast else {}     # le réglage le plus rapide mesuré sur cette carte
    here = {} if moved else rest
    seqs = a.sequences or fast_way.get("sequences") or here.get("sequences") or 2
    group = a.groupe or fast_way.get("groupe") or here.get("groupe") or 16
    # Des corrections `big` fois plus grosses : autant de fois plus de textes lus avant chaque correction des poids. La vitesse en jetons par
    # seconde ne change pas ; c'est ce que le modèle apprend à chaque correction qui change. Le choix reste dans la sauvegarde.
    big = max(1, int(getattr(a, "grossir", None) or rest.get("grossir") or 1))
    kept = a.libres if a.libres is not None else fast_way.get("libres", 0)
    done = {k: rest.get(k, 0) for k in ("jetons", "minutes", "etapes")}
    overlap = a.chevauche if a.chevauche is not None else bool(fast_way.get("chevauche"))
    pinned = a.epingle if getattr(a, "epingle", None) is not None else bool(fast_way.get("epingle"))
    engine = Engine(model, method, top, device, rest, kept, pinned and fast, overlap)
    model, cast = engine.model, engine.cast

    limit = max(0., (until - time.time()) / 60) if until else None
    print(f"Jaris « {size} » : {params / 1e6:.0f} millions de paramètres, façon « {method} », sur {card}. "
          f"{seqs} texte(s) par calcul, {group * big} calculs par correction, {kept} couche(s) gardée(s) en mémoire"
          + (" (réglage mesuré sur cette carte)." if fast_way else "."), flush=True)
    print(f"Plan : {planned / 1e9:.1f} milliards de jetons à lire, dont {done['jetons'] / 1e9:.2f} déjà lus. "
          f"Cette fois : {duration(limit) if limit else 'jusqu’à ce que tu arrêtes'}. Fichier : {out}", flush=True)

    old = json.loads(board.read_text(encoding="utf-8")) if (resume or streak) and board.exists() else {}
    # Ce qui a été noté après la dernière sauvegarde (plantage, retour en arrière) n'existe plus dans le modèle : on ne le montre plus.
    seen_by = dict(sortie=str(out), taille=size, parametres=params, methode=method, appareil=card, sequences=seqs, grossir=big, apprentissage=top,
                   prevu=round(done["minutes"] + limit, 2) if limit is not None else None,      # la minute (depuis le tout début) où cette séance finit
                   prevu_jetons=planned, historique=[h for h in old.get("historique", []) if h[0] <= done["minutes"] + .01],
                   controles=[c for c in old.get("controles", []) if c.get("jetons", 0) <= done["jetons"]],
                   examens=[e for e in old.get("examens", []) if e.get("jetons", 0) <= done["jetons"]], reculs=old.get("reculs", []))
    start = time.time()
    tokens, step = done["jetons"], done["etapes"]

    def minutes():
        return done["minutes"] + (time.time() - start) / 60

    def report(etat="en cours", **more):
        """Écrit où en est l'entraînement, pour la page de pilotage (studio.py)."""
        seen_by.update(etat=etat, minutes=round(minutes(), 2), seance=round((time.time() - start) / 60, 2), etape=step, jetons=tokens,
                       avancement=round(tokens / planned, 6), maj=time.time(), **more)
        if public:                                          # l'application Jaris a-t-elle bien reçu les derniers chiffres ?
            seen_by["annonce"] = dict(envoi=public.sent or None, panne=public.failed)
        board.with_suffix(".tmp").write_text(json.dumps(seen_by, ensure_ascii=False), encoding="utf-8")
        os.replace(board.with_suffix(".tmp"), board)
        if public and etat != "textes":                     # l'annonce publique (jaris/annonce.py) : au plus toutes les 10 minutes
            public.tell(seen_by, force=etat in ("pause", "arrêté", "fini"), wait=20 if etat in ("pause", "arrêté", "fini") else 0)

    public = Announcer(say=lambda line: print(line, flush=True)) if getattr(a, "annonce", False) else None
    report("textes")
    print("Je vais chercher les premiers textes…", flush=True)
    flux = Flux(a.textes, config["context"], device, net=net, book=out.parent / BOOK, planned=planned, done=done["jetons"])
    if flux.taught:                                     # un cahier de leçons (jaris/lecons.py) est posé à côté du modèle
        fr = lambda number: f"{number:,}".replace(",", " ")
        some = f"{fr(flux.taught['lecons'])} leçons, environ {fr(flux.taught['jetons'])} jetons"
        times, part = flux.used.get("lecons", 0) / max(1, flux.taught["jetons"]), 100 * flux.taught["part"]
        print(f"Leçons : le cahier est encore trop petit pour être lu ({some})." if flux.taught["petit"] else
              f"Leçons : {some}. Jaris lit d'abord le cahier {FAST} fois de suite (il en est à {times:.1f}) : {part:.2f} % de sa lecture pendant ce temps. "
              f"Ensuite il le relira de loin en loin, jusqu'à {REREADS} fois en tout." if times < FAST else
              f"Leçons : {some}, déjà lus {times:.1f} fois. Elles font {part:.3f} % de la lecture, pour arriver à {REREADS} fois en tout à la fin.", flush=True)
    flux.wait(lambda line: print(line, flush=True))
    rng = np.random.default_rng(a.seed + step + 7919 * streak)         # après un retour en arrière : d'autres textes
    saves = 0                                                          # sauvegardes réussies pendant cette séance

    @torch.no_grad()
    def check():
        """L'erreur sur des textes jamais lus, et un petit essai de conversation."""
        model.eval()
        with cast():                                        # toujours les mêmes textes, quel que soit le réglage de la machine
            seen = [(model.words(model.read(x), y).item(), len(x)) for x, y in flux.controls(seqs, a.controle)]
        loss = sum(error * n for error, n in seen) / sum(n for _, n in seen)
        try:
            said = speak(model, "Bonjour ! Comment vas-tu ?")
        except Exception as e:
            said = f"({type(e).__name__})"
        model.train()
        return round(loss, 4), said

    def exam():
        """L'examen à 4 niveaux. S'il ne peut pas se passer (pas d'Internet pour ses questions), on continue sans lui."""
        engine.settle()
        try:
            with cast():
                note = examen.take(model, device, per=a.questions)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("      examen remis à plus tard : pas assez de mémoire libre dans la carte graphique", flush=True)
            return None
        except Exception as e:
            if broken(e):                                   # la carte graphique a planté : continuer cacherait où et pourquoi
                raise
            print(f"      examen impossible pour l'instant : {type(e).__name__} : {str(e)[:150]}", flush=True)
            return None
        seen_by["examens"].append(dict(minutes=round(minutes(), 1), jetons=tokens, note=note["note"], niveaux=note["niveaux"],
                                       secondes=note["secondes"]))
        print(f"      examen : {note['note']} sur 100  " + "  ".join(f"{k} {v}" for k, v in note["niveaux"].items())
              + f"  ({note['secondes']:.0f} s)", flush=True)
        return note

    def back(why, error=None, before=None):
        """Le modèle a reculé : on note pourquoi, et on laisse train() revenir à la dernière sauvegarde."""
        seen_by["reculs"].append(dict(minutes=round(minutes(), 1), jetons=tokens, erreur=error, avant=before))
        report("recul")
        flux.close()
        raise Backward(why, saves > 0)

    def answer():
        """Une question posée depuis l'application : c'est le modèle en cours d'entraînement qui répond. Renvoie les secondes passées."""
        engine.settle()
        with cast():
            return inbox(model, ask, said, getattr(a, "reponse", LIMIT), dict(minutes=round(minutes(), 1), jetons=tokens), broken)

    def save():
        nonlocal saves
        engine.settle()
        try:
            loss, tried = check()
            print(f"      contrôle : erreur {loss:.3f} sur des textes jamais lus\n      « Bonjour ! Comment vas-tu ? » -> {tried}", flush=True)
        except torch.cuda.OutOfMemoryError:                 # le contrôle peut attendre, la sauvegarde non
            torch.cuda.empty_cache()
            model.train()
            loss = None
            print("      contrôle remis à plus tard : pas assez de mémoire libre dans la carte graphique", flush=True)
        if loss is not None:
            good = [c["erreur"] for c in seen_by["controles"] if c.get("erreur") is not None and c.get("mesure", 1) == MEASURE]
            if not math.isfinite(loss):
                back("Le contrôle a donné des nombres invalides.", None, good[-1] if good else None)
            if good and loss > good[-1] + BACK:             # mêmes textes jamais lus qu'à la dernière sauvegarde : une vraie hausse
                back(f"Le modèle a reculé : erreur {loss:.3f} sur les textes jamais lus, contre {good[-1]:.3f} à la dernière sauvegarde.",
                     loss, good[-1])
            seen_by["controles"].append(dict(minutes=round(minutes(), 1), jetons=tokens, erreur=loss, essai=tried, mesure=MEASURE))
        weights, more = engine.weights(), engine.memory()
        save_file(dict(model=weights, config=config, tokenizer=tok.NOW.spec, taille=size, minutes=round(minutes(), 1), jetons=tokens,
                       note=dict(erreur_textes_jamais_vus=loss), exemples=None, corpus=dict(flux=dict(flux.read))), out)
        save_file(dict(methode=method, carte=card, prevu=planned, vitesse=top, sequences=seqs, groupe=group, grossir=big, jetons=tokens,
                       minutes=round(minutes(), 2), etapes=step, **more), suite)
        flux.save()
        saves += 1
        seen_by["sauve"] = tokens                           # jetons lus à la dernière sauvegarde (le suivi, lui, continue d'avancer)

    log, last, pause = [], time.time(), a.examen * 60
    saved = time.time() - max(0, a.sauver * 60 - 600)        # première sauvegarde après 10 minutes, puis à l'intervalle choisi
    calm = Calm(a.puissance, a.chaleur if fast else 0, lambda line: print(line, flush=True), stop.exists,
                state=lambda hot: report("refroidit" if hot else "en cours", temperature=calm.last))
    seen_by["chaleur"] = calm.limit                         # la température où l'entraînement fait une pause (0 : jamais)
    seen_by["machine"] = machine()                        # « PC » ou « Colab » : qui entraîne en ce moment (pour le relais)
    try:                                                    # par tours (jaris/colab.py) : le début et la fin de la séance ENTIÈRE, pour la page
        begin, finish = (float(x) for x in str(getattr(a, "seance", None) or "").split(","))
        seen_by["tours"] = dict(debut=begin, fin=finish or None)
    except ValueError:
        pass
    examined = time.time() - pause + 60              # premier examen après une minute d'entraînement
    end = "fini"
    try:
        while tokens < planned:
            if limit is not None and (time.time() - start) / 60 >= limit:
                end = "pause"
                break
            try:
                made = engine.step(lambda: flux.batch(seqs, rng), group * big, rate(top, tokens, planned), a.monde, calm)
            except torch.cuda.OutOfMemoryError:             # la carte graphique est pleine : on réduit et on continue
                engine.forget()
                if method == "classique":                   # tout garder en mémoire ne tient pas : on refait les calculs intermédiaires
                    method = engine.method = seen_by["methode"] = "econome"
                    model.thrifty, model.kept = True, config["layers"] // 2
                    print(f"      mémoire de la carte graphique pleine : je passe à la façon « econome », {model.kept} couche(s) gardée(s) en mémoire", flush=True)
                elif model.kept:                            # d'abord : garder moins de calculs en mémoire (un peu plus lent)
                    model.kept //= 2
                    print(f"      mémoire de la carte graphique pleine : je ne garde plus que {model.kept} couche(s) en mémoire", flush=True)
                elif seqs > 1:                              # ensuite : lire moins de textes à la fois
                    seqs, group = max(1, seqs // 2), group * 2
                    print(f"      mémoire de la carte graphique pleine : je passe à {seqs} texte(s) par calcul", flush=True)
                    seen_by["sequences"] = seqs
                else:
                    raise
                continue
            log += made
            tokens += sum(m[2] for m in made)
            step += 1
            if not math.isfinite(log[-1][0]):
                good = [c["erreur"] for c in seen_by["controles"] if c.get("erreur") is not None and c.get("mesure", 1) == MEASURE]
                back("Le calcul a donné des nombres invalides.", None, good[-1] if good else None)
            if stop.exists():                               # bouton « Arrêter » de la page de pilotage
                stop.unlink(missing_ok=True)
                raise KeyboardInterrupt
            if ask.exists():                                # une question posée au modèle pendant qu'il s'entraîne
                last += answer()
            if step % max(1, round(a.journal / big)) == 0:  # des corrections plus grosses : moins d'étapes entre deux lignes, le même temps
                t = time.time()
                speed = sum(l[2] for l in log) / (t - last)
                error = sum(l[0] for l in log) / len(log)
                left = (planned - tokens) / max(1., speed) / 60
                history = seen_by["historique"]
                history.append([round(minutes(), 2), round(error, 4)])
                if len(history) > 2400:                     # sur des mois : on garde toute la courbe, en moins fin
                    history[:] = [[round((a[0] + b[0]) / 2, 2), round((a[1] + b[1]) / 2, 4)] for a, b in zip(history[::2], history[1::2])]
                report(erreur=round(error, 4), monde=round(sum(l[1] for l in log) / len(log), 4), vitesse=round(speed),
                       reste=round(left), textes=dict(lus=dict(flux.read), souci=flux.trouble, lecons=dict(flux.taught, lus=flux.used.get("lecons", 0)) if flux.taught else None),
                       temperature=calm.last,
                       puissance=calm.power, repos=round(calm.paused), prochain_examen=round(examined + pause),
                       prochaine_sauvegarde=round(saved + a.sauver * 60))
                print(f"{minutes():8.1f} min  étape {step:7d}  erreur {error:.3f}  {speed:,.0f} jetons/s  "
                      f"{100 * tokens / planned:.3f} % du plan  reste {left / 1440:.1f} jours à ce rythme"
                      + (f"  (textes : {flux.trouble})" if flux.trouble else ""), flush=True)
                log, last = [], t
            if time.time() - examined > pause:
                note = exam()
                examined = time.time()                      # l'examen ne doit pas prendre plus de 3 % du temps
                pause = max(a.examen * 60, min(3600, (note["secondes"] if note else 30) / .03))
                last += note["secondes"] if note else 0
            if time.time() - saved > a.sauver * 60:
                report("sauvegarde")
                save()
                report()
                saved = time.time()
    except KeyboardInterrupt:
        end = "arrêté"
        print("Arrêt demandé : je sauvegarde. Pour continuer plus tard, relance la même commande.", flush=True)
    except Backward:
        raise
    except Exception as e:                                  # pour comprendre un plantage : où en était la machine
        free = ram()
        print(f"Erreur après {(time.time() - start) / 60:.0f} min de séance, à l'étape {step}. Carte graphique : {temperature()} °C"
              + (f", {torch.cuda.max_memory_allocated() / GB:.1f} Go utilisés au plus" if fast and not broken(e) else "")
              + (f". Mémoire du PC libre : {free[1] / GB:.0f} Go" if free else "") + ". La dernière sauvegarde est intacte.", flush=True)
        raise
    before = deaf()                                         # un second Ctrl+C ne doit ni couper la sauvegarde de fin, ni planter après elle
    try:
        report("sauvegarde")
        try:
            save()
        except Backward as e:                               # la séance se termine : on ne repart pas, on garde seulement la bonne sauvegarde
            print(f"{e} Ce dernier travail n'est pas gardé : la dernière sauvegarde reste intacte.", flush=True)
            report(end)
            return
        flux.close()
        report(end)
        print(f"Sauvegardé dans {out} : {step} étapes, {tokens / 1e6:.1f} millions de jetons lus "
              f"({100 * tokens / planned:.3f} % du plan).", flush=True)
    finally:
        if before is not None:
            deaf(before)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taille", choices=SIZES, default="milliard")
    ap.add_argument("--methode", choices=[*METHODS, "auto"], help="façon d'entraîner (voir python -m jaris.mesure). Par défaut : « deporte » pour un "
                    "nouvel entraînement, celle de la sauvegarde pour une reprise. « auto » : la plus rapide qui tient dans cette carte")
    ap.add_argument("--heures", type=float, help="durée de cette séance (sans : jusqu'à l'arrêt)")
    ap.add_argument("--seance", help="donné par jaris/colab.py : « début,fin » de la séance entière quand elle se fait en plusieurs tours (fin = 0 : libre)")
    ap.add_argument("--jetons", type=float, help="nombre de jetons à lire en tout (par défaut : 20 par paramètre)")
    ap.add_argument("--sequences", type=int, help="textes lus à chaque calcul (par défaut : le réglage mesuré par jaris.vitesse, sinon 2)")
    ap.add_argument("--groupe", type=int, help="calculs avant chaque correction des poids (par défaut : mesuré, sinon 16)")
    ap.add_argument("--libres", type=int, help="couches dont on garde les calculs en mémoire, pour aller plus vite (par défaut : mesuré, sinon 0)")
    ap.add_argument("--epingle", action=argparse.BooleanOptionalAction, help="mémoire de transfert vers la carte gardée en place, pour corriger plus vite (par défaut : mesuré)")
    ap.add_argument("--chevauche", action=argparse.BooleanOptionalAction, help="la carte continue de lire pendant que la RAM corrige les poids (par défaut : mesuré)")
    ap.add_argument("--contexte", type=int, help="longueur des textes lus (par défaut : celle de la taille choisie)")
    ap.add_argument("--lr", type=float, help="vitesse d'apprentissage la plus haute (par défaut : selon la taille)")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--monde", type=float, default=.2)
    ap.add_argument("--sauver", type=float, default=30, help="sauvegarde toutes les … minutes (la première après 10 minutes)")
    ap.add_argument("--puissance", type=float, default=1., help="part du temps où la carte graphique travaille (0.5 = chauffe moins, deux fois plus lent)")
    ap.add_argument("--chaleur", type=float, default=83, help="température de la carte (°C) à partir de laquelle l'entraînement fait une pause ; 0 = jamais")
    ap.add_argument("--examen", type=float, default=5, help="examen à 4 niveaux au plus toutes les … minutes")
    ap.add_argument("--questions", type=int, default=examen.PER_TEST, help="questions par test de l'examen")
    ap.add_argument("--annonce", action=argparse.BooleanOptionalAction, default=True,
                    help="dire au public où en est le modèle (un petit fichier de nombres, relu par l'application Jaris)")
    ap.add_argument("--reponse", type=int, default=LIMIT, help="longueur (en jetons) d'une réponse à une question posée pendant l'entraînement")
    ap.add_argument("--controle", type=int, default=CONTROLS, help="textes jamais lus sur lesquels mesurer l'erreur (toujours les mêmes)")
    ap.add_argument("--grossir", type=int, help="des corrections N fois plus grosses : N fois plus de textes lus avant chaque correction des poids "
                    "(par défaut : comme dans la sauvegarde, sinon 1). Voir jaris/reglage.py")
    ap.add_argument("--journal", type=int, default=5, help="une ligne de journal toutes les … étapes")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--textes", help="dossier où le flux garde ses textes (par défaut : à côté du modèle)")
    ap.add_argument("--vocabulaire", default=str(WORDS))
    ap.add_argument("--out", default=str(GRAND / "commun.pt"), help=f"le fichier du modèle (par défaut dans {GRAND})")
    a = ap.parse_args()
    a.jetons = int(a.jetons) if a.jetons else None
    a.textes = a.textes or str(Path(a.out).parent / "flux")
    train(a)


if __name__ == "__main__":
    main()
