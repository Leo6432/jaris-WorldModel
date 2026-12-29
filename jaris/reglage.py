"""Essayer plusieurs réglages d'apprentissage sur la vraie sauvegarde, avant de continuer l'entraînement.

    python -m jaris.reglage --depot --local DOSSIER

Pourquoi. À 9,6 % de l'entraînement de Léo, Jaris n'apprenait presque plus : son erreur sur des textes jamais lus était de 3,03 à
5,5 % et de 2,97 à 9,6 % (12 heures de carte louée), et sa note à l'examen officiel restait vers 9 sur 65. Sa lecture était saine.
La piste : chaque correction des poids se fait sur 32 textes, avec une vitesse d'apprentissage prévue pour des corrections bien
plus grosses (les recettes connues, pour un modèle de cette taille, en lisent 250 à 500). Au début, cela fait avancer vite ; ensuite
le modèle piétine, parce que chaque correction est trop bruitée pour le pas qu'elle fait.

Ce que fait l'essai. Chaque réglage repart de la même sauvegarde, lit les mêmes textes jamais lus, dans le même ordre, et on mesure
l'erreur avant, pendant et après, sur trois jeux de textes qui ne servent qu'à mesurer :
  - « controle »      tous les textes du contrôle de l'entraînement (des pages web non triées, Wikipédia, du code…) ;
  - « controle_128 »  les 128 textes du contrôle que l'entraînement mesure désormais (jaris/flux.py, Flux.controls) ;
  - « frais »         des textes des sources de l'entraînement, mis de côté ici, que personne n'a lus.
Rien n'est gardé des essais : l'entraînement reprend ensuite de la sauvegarde, comme si de rien n'était.

Comment il se lance. Sur une carte louée, vast.sh l'appelle avant chaque démarrage. Il ne fait quelque chose que si une demande
est gardée en ligne (le relais, fichier « essais/demande.json ») et n'a pas encore de résultat complet. Le résultat va au même
endroit (« essais/reglage.json »), après chaque réglage : une coupure ne fait perdre que le réglage en cours.

Le réglage retenu se range ensuite en ligne (« reglage.json ») : l'entraînement le relit à chaque tour (jaris/colab.py).
"""
import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import flux, tokenizer as tok
from .annonce import machine
from .grand import Engine, measured, pick, quick, rate, top_rate
from .mesure import GB
from .model import Jaris
from .relais import REPO, TRIALS, Relay, kept

ASK, ANSWER = f"{TRIALS}/demande.json", f"{TRIALS}/reglage.json"
TOKENS = 40_000_000              # jetons lus par chaque réglage : une demi-heure sur une A100
HELD = 256                       # textes frais mis de côté pour mesurer
CHECKS = 4                       # mesures pendant chaque essai, à intervalles réguliers (en plus de celle du départ)
SLICE = 2_000_000                # jetons par tranche, pour suivre l'erreur de lecture au fil de l'essai
WORLD = .2                       # le poids de l'erreur du world model, comme dans jaris/grand.py
# Les réglages essayés. `grossir` : des corrections N fois plus grosses que celles de départ (32 textes) ; `lr` : la vitesse
# d'apprentissage, par rapport à celle de la sauvegarde. Une demande peut en donner d'autres.
ARMS = [dict(nom="actuel", grossir=1, lr=1.),
        dict(nom="corrections 4 fois plus grosses", grossir=4, lr=1.),
        dict(nom="corrections 8 fois plus grosses", grossir=8, lr=1.),
        dict(nom="vitesse d'apprentissage divisée par 3", grossir=1, lr=1 / 3)]
AHEAD = {"code": 6}              # tours d'avance sur la lecture en cours (12 pour les autres) : ces textes-là, l'entraînement ne les a pas lus


def restore(folder):
    """Le modèle de la sauvegarde, et ce qu'il faut pour reprendre (la mémoire de l'optimiseur, le plan…)."""
    out = Path(folder) / "commun.pt"
    ck = torch.load(out, map_location="cpu", weights_only=True)
    rest = torch.load(out.with_suffix(".suite.pt"), map_location="cpu", weights_only=True)
    tok.use(ck["tokenizer"])
    model = Jaris(**ck["config"])
    model.load_state_dict(ck["model"])
    return model, rest


def cursors(folder):
    """Où en est la lecture de chaque source, d'après la sauvegarde (0 pour une source jamais lue)."""
    try:
        with np.load(Path(folder) / "flux" / "flux.npz") as state:
            return {s: int(state[f"{s}.at"][2]) if f"{s}.at" in state else 0 for s in flux.PARTS}
    except (OSError, ValueError, KeyError):
        return {s: 0 for s in flux.PARTS}


def ahead(source, cursor, net):
    """Le premier morceau de l'essai pour cette source : loin devant la lecture en cours."""
    if source == "monde":
        return cursor + 1_000_000
    if source == "conversations":
        return cursor + len(flux.tour()) // 2
    files = len(net.files(*flux.REPOS[source]))
    return (cursor // files + AHEAD.get(source, 12)) * files


def corpus(context, tokens, held, cursor, net=None, workers=4, say=print, seed=0):
    """Les textes de l'essai, les mêmes pour tous les réglages : des fenêtres qui ne se chevauchent pas, dans les proportions de la lecture.

    Renvoie (les fenêtres à lire, déjà mêlées ; les fenêtres fraîches mises de côté, par source ; les morceaux pris à chaque source).
    Avec le vrai Internet (net=None), plusieurs processus vont chercher les morceaux en même temps.
    """
    width, parts = context + 1, flux.PARTS
    real, pool = net is None, None
    net = net or flux.Net()
    if real:
        import multiprocessing
        pool = multiprocessing.get_context("spawn").Pool(workers)
    reading, fresh, taken = [], {}, {}
    try:
        for source, part in parts.items():
            aside = max(1, round(held * part))
            need = math.ceil(tokens / context * part) + aside
            k = first = ahead(source, cursor.get(source, 0), net)
            got, have, empty = [], 0, 0
            while have < need * width:
                wave = list(range(k, k + (workers if real else 1)))
                k = wave[-1] + 1
                found = (pool.starmap(flux.remote, [(source, j, tok.NOW.spec, False, None) for j in wave]) if real
                         else [flux.tokens(flux.piece(source, j, net)) for j in wave])
                for ids in found:
                    got.append(ids)
                    have += len(ids)
                empty = 0 if any(len(ids) for ids in found) else empty + len(wave)
                if empty > 800:
                    raise RuntimeError(f"Je ne trouve plus de textes pour la source « {source} » (morceaux {first} à {k}).")
            rows = np.concatenate(got)[:need * width].reshape(need, width)
            fresh[source], taken[source] = rows[-aside:], [first, k - 1]
            reading.append(rows[:-aside])
            say(f"   textes de l'essai : {source}, {need * width / 1e6:.1f} millions de jetons (morceaux {first} à {k - 1})")
    finally:
        if pool:
            pool.terminate()
    reading = np.concatenate(reading)                       # mêlées, puis juste le compte demandé (chaque source a été arrondie vers le haut)
    return reading[np.random.default_rng(seed).permutation(len(reading))][:tokens // context], fresh, taken


def texts(folder, key, build):
    """Les textes de l'essai, gardés sur le disque : relancé après une coupure, l'essai retrouve exactement les mêmes."""
    path = Path(folder) / "essai" / "textes.npz"
    try:
        with np.load(path) as kept_there:
            if str(kept_there["cle"]) == key:
                return (kept_there["lire"], {s: kept_there[f"frais.{s}"] for s in flux.PARTS},
                        {s: kept_there[f"morceaux.{s}"].tolist() for s in flux.PARTS})
    except (OSError, ValueError, KeyError):
        pass
    reading, fresh, taken = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".tmp.npz"), cle=np.array(key), lire=reading, **{f"frais.{s}": rows for s, rows in fresh.items()},
             **{f"morceaux.{s}": np.array(k) for s, k in taken.items()})
    path.with_suffix(".tmp.npz").replace(path)
    return reading, fresh, taken


def checks(folder, context, fresh):
    """Les jeux de textes qui ne servent qu'à mesurer (voir en haut du fichier)."""
    d, width = np.load(Path(folder) / "flux" / "controle.npy"), context + 1
    starts = np.linspace(0, len(d) - width, flux.CONTROLS).astype(np.int64)
    sets = dict(controle=d[:len(d) // width * width].reshape(-1, width), controle_128=np.stack([d[j:j + width] for j in starts]))
    sets.update({f"frais.{s}": rows for s, rows in fresh.items()})
    return sets


@torch.no_grad()
def error(model, cast, rows, n, device):
    """L'erreur moyenne du modèle sur ces fenêtres, lues par lots de n."""
    total = 0.
    for i in range(0, len(rows), n):
        x = torch.from_numpy(rows[i:i + n].astype(np.int64)).to(device)
        with cast():
            total += model.words(model.read(x[:, :-1]), x[:, 1:]).item() * len(x)
    return total / max(1, len(rows))


def measure(engine, sets, n, device):
    """L'erreur sur chaque jeu de mesure ; « frais » est la moyenne des sources, chacune à sa part."""
    engine.settle()
    model = engine.model.eval()
    try:
        seen = {name: error(model, engine.cast, rows, n, device) for name, rows in sets.items()}
    finally:
        model.train()
    sizes = {name: len(rows) for name, rows in sets.items() if name.startswith("frais.")}
    seen["frais"] = sum(seen[name] * size for name, size in sizes.items()) / max(1, sum(sizes.values()))
    return {name: round(value, 4) for name, value in seen.items()}


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def trial(arm, folder, reading, sets, way, device, say=print):
    """Un essai : repart de la sauvegarde, lit `reading` dans l'ordre avec ce réglage, et mesure à intervalles réguliers."""
    model, rest = restore(folder)
    params, context, seqs = sum(p.numel() for p in model.parameters()), model.config["context"], way["sequences"]
    top, planned, before = rest.get("vitesse") or top_rate(params), rest["prevu"], rest["jetons"]
    engine = Engine(model, way["methode"], top, device, rest, way["libres"])
    del model, rest
    # Les corrections de départ : 32 textes pour un texte de 1 024 jetons, quel que soit le nombre de textes par calcul de la machine.
    group = max(1, round(way["correction"] / seqs)) * arm["grossir"]
    position, start = 0, time.time()

    def batch():
        nonlocal position
        x = torch.from_numpy(reading[position:position + seqs].astype(np.int64)).to(device)
        position += seqs
        return x[:, :-1], x[:, 1:]

    out = dict(nom=arm["nom"], grossir=arm["grossir"], lr=arm["lr"], textes_par_correction=seqs * group, vitesse=top * arm["lr"],
               mesures=[dict(jetons=0, **measure(engine, sets, seqs, device))], lecture=[], etapes=0, fini=False)
    say(f"   « {arm['nom']} » : {seqs * group} textes par correction, vitesse d'apprentissage {top * arm['lr']:.2e}. "
        f"Au départ : contrôle {out['mesures'][0]['controle']:.3f}, textes frais {out['mesures'][0]['frais']:.3f}")
    marks = [round(len(reading) * (q + 1) / CHECKS) for q in range(CHECKS)]
    slice_sum, slice_tokens, lost = 0., 0, False
    while position + seqs * group <= len(reading) and not lost:
        made = engine.step(batch, group, rate(top, before + position * context, planned) * arm["lr"], WORLD)
        out["etapes"] += 1
        for words, _, n in made:
            lost = lost or not math.isfinite(words)
            slice_sum, slice_tokens = slice_sum + words * n, slice_tokens + n
            if slice_tokens >= SLICE:
                out["lecture"].append(round(slice_sum / slice_tokens, 4))
                slice_sum, slice_tokens = 0., 0
        if marks and position >= marks[0] and not lost:
            marks = [m for m in marks if m > position]
            out["mesures"].append(dict(jetons=position * context, **measure(engine, sets, seqs, device)))
            say(f"      {position * context / 1e6:5.1f} millions de jetons : contrôle {out['mesures'][-1]['controle']:.3f}, "
                f"textes frais {out['mesures'][-1]['frais']:.3f}")
    if lost:
        out["invalide"] = True                              # le calcul a donné des nombres invalides : ce réglage ne tient pas
        say("      le calcul a donné des nombres invalides : ce réglage ne tient pas")
    elif out["mesures"][-1]["jetons"] < position * context:
        out["mesures"].append(dict(jetons=position * context, **measure(engine, sets, seqs, device)))
    out.update(jetons=position * context, secondes=round(time.time() - start), fini=True)
    del engine
    free()
    return out


def setting(folder, launch=subprocess.Popen, say=print):
    """La façon d'entraîner et le nombre de textes par calcul de cette carte : ceux que l'entraînement prendra (jaris/grand.py)."""
    folder, fast = Path(folder), torch.cuda.is_available()
    card = torch.cuda.get_device_name(0) if fast else "processeur"
    room = torch.cuda.get_device_properties(0).total_memory / GB if fast else 0
    params = json.loads((folder / "commun.suivi.json").read_text(encoding="utf-8"))["parametres"]
    path = folder / "vitesse.json"
    if fast and launch and not measured(path, params, card):        # comme jaris/colab.py : une fois par sorte de carte
        say(f"Je cherche d'abord le réglage le plus rapide de cette carte ({card})…")
        launch([sys.executable, "-m", "jaris.vitesse", "--methode", "auto", "--out", str(path)]).wait()
    method = measured(path, params, card).get("methode") or pick(room)[0]
    best = quick(path, params, card, method) if fast else {}
    return dict(methode=method, sequences=best.get("sequences") or 2, libres=best.get("libres", 0), carte=card)


def table(result):
    """Le résultat, en quelques lignes à lire."""
    lines = [f"Essai de réglage « {result['id']} », depuis la sauvegarde à {100 * result['sauvegarde']['avancement']:.2f} % :"]
    for arm in result["essais"]:
        first, last = arm["mesures"][0], arm["mesures"][-1]
        lines.append(f"  {arm['nom']:<40} {arm['textes_par_correction']:>4} textes par correction   contrôle {first['controle']:.3f} -> {last['controle']:.3f}"
                     f"   textes frais {first['frais']:.3f} -> {last['frais']:.3f}" + ("   (nombres invalides)" if arm.get("invalide") else ""))
    return "\n".join(lines)


def main(argv=None, relay=None, net=None, say=print, launch=subprocess.Popen):
    ap = argparse.ArgumentParser(description="Essayer plusieurs réglages d'apprentissage sur la sauvegarde, si un essai est demandé en ligne")
    ap.add_argument("--depot", nargs="?", const=REPO, default=REPO, metavar="DÉPÔT", help="le relais où sont gardés la sauvegarde, la demande et le résultat")
    ap.add_argument("--local", required=True, help="le dossier de travail, sur le disque rapide de la machine")
    a = ap.parse_args(argv)
    relay, local = relay or Relay(a.depot, say=say), Path(a.local)
    ask = relay.note(ASK)
    if not isinstance(ask, dict) or not ask.get("id"):
        return 0                                            # personne n'a demandé d'essai : rien à faire
    result = relay.note(ANSWER) or {}
    if result.get("id") == ask["id"] and result.get("fini"):
        return 0                                            # déjà fait
    say(f"Un essai de réglage est demandé (« {ask['id']} ») : je le fais avant de reprendre l'entraînement.")
    online = relay.state()
    if online and int(online.get("jetons") or 0) > kept(local):
        say(f"Je vais chercher la sauvegarde gardée en ligne ({100 * float(online.get('avancement') or 0):.3f} % de l'entraînement fait)…")
        relay.fetch(local)
    if not kept(local):
        say("Pas de sauvegarde sur laquelle essayer : l'essai attendra.")
        return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    way = setting(local, launch, say)
    model, rest = restore(local)
    context, saved = model.config["context"], dict(jetons=int(rest["jetons"]), avancement=round(rest["jetons"] / rest["prevu"], 6))
    way["correction"] = int(rest.get("groupe") or 16) * int(rest.get("sequences") or 2)      # textes par correction au départ (sans « grossir »)
    del model, rest
    free()
    arms = [dict(nom=str(x["nom"]), grossir=max(1, int(x.get("grossir") or 1)), lr=float(x.get("lr") or 1.)) for x in ask.get("essais") or ARMS]
    tokens, held = int(ask.get("jetons") or TOKENS), int(ask.get("frais") or HELD)
    if result.get("id") != ask["id"] or result.get("sauvegarde") != saved:      # un autre essai, ou la sauvegarde a avancé depuis : on repart de zéro
        result = dict(id=ask["id"], sauvegarde=saved, essais=[])
    cursor = cursors(local)
    key = json.dumps([ask["id"], saved["jetons"], tokens, held, context, cursor], sort_keys=True)
    say("Je vais chercher les textes de l'essai (jamais lus, les mêmes pour chaque réglage)…")
    reading, fresh, taken = texts(local, key, lambda: corpus(context, tokens, held, cursor, net, say=say))
    sets = checks(local, context, fresh)
    result.update(machine=machine(), reglage=way, fini=False, maj=round(time.time()),
                  textes=dict(jetons=int(len(reading) * context), fenetres=len(reading), morceaux=taken, mesure={name: len(rows) for name, rows in sets.items()}))
    done = {arm["nom"] for arm in result["essais"] if arm.get("fini")}
    result["essais"] = [arm for arm in result["essais"] if arm["nom"] in done]

    def publish():
        result["maj"] = round(time.time())
        (local / "essai").mkdir(parents=True, exist_ok=True)
        (local / "essai" / "reglage.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        try:
            relay.post(ANSWER, result)
        except Exception as e:                              # pas d'Internet : le résultat reste sur la machine, on réessaiera au réglage suivant
            say(f"      le résultat n'a pas pu partir en ligne ({type(e).__name__}) : je réessaierai.")

    for arm in arms:
        if arm["nom"] in done:
            say(f"   « {arm['nom']} » : déjà fait.")
            continue
        while True:
            try:
                result["essais"].append(trial(arm, local, reading, sets, way, device, say))
                break
            except torch.cuda.OutOfMemoryError:             # la carte est pleine : moins de textes à la fois, les mêmes corrections
                free()
                if way["sequences"] == 1:
                    raise
                way["sequences"] //= 2
                say(f"      mémoire de la carte graphique pleine : je recommence ce réglage avec {way['sequences']} texte(s) par calcul")
        publish()
    result["fini"] = True
    publish()
    say(table(result))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:                                  # un essai raté ne doit jamais empêcher l'entraînement de reprendre
        print(f"L'essai de réglage s'est arrêté sur un problème ({type(e).__name__} : {str(e)[:300]}).", flush=True)
        sys.exit(1)
