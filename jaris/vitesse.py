"""Cherche, sur ta carte graphique, le réglage qui entraîne le grand modèle le plus vite.

    python -m jaris.vitesse

Le modèle et la façon d'entraîner ne changent pas, donc ce qu'il apprend non plus. Seuls changent :
- le nombre de textes lus à chaque calcul ;
- le nombre de couches dont on garde les calculs dans la carte au lieu de les refaire (plus de mémoire,
  moins de travail) ;
- la façon de faire voyager les nombres entre la carte et la mémoire du PC.

Le test dure quelques minutes, à pleine puissance. Il ne touche pas aux sauvegardes. Le meilleur réglage
est écrit dans models/vitesse.json, et l'entraînement (jaris/grand.py) le reprend tout seul.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch

from . import tokenizer as tok
from .grand import WORDS, Engine, temperature, top_rate
from .versions import GRAND
from .mesure import GB, ram
from .model import SIZES, Jaris

PER_UPDATE = 32_768             # jetons lus entre deux corrections des poids : on le garde, quel que soit le réglage
SHARES = (1., .75, .5, .25, 0.)   # part des couches dont on garde les calculs, de la plus gourmande à la plus économe
NEAR = .9                       # un réglage « presque aussi rapide » : au moins cette part de la meilleure vitesse


def choose(found):
    """Parmi les réglages presque aussi rapides que le meilleur, celui qui prend le moins de mémoire.

    Le plus rapide remplit souvent la carte à ras bord : le moindre programme qui prend un peu de mémoire le ferait
    déborder. Quelques pour cent de vitesse en moins valent bien cette marge, sur des semaines d'entraînement.
    """
    top = max(r["vitesse"] for r in found)
    return min((r for r in found if r["vitesse"] >= NEAR * top), key=lambda r: (r["memoire"], -r["vitesse"]))


SEQUENCES = {"classique": "4,8,16,32,64", "econome": "1,2,4,8,16", "deporte": "1,2,3,4"}       # textes par calcul à essayer


def pick(room):
    """Les façons d'entraîner à essayer selon la mémoire de la carte (en Go), de la plus rapide à la plus économe."""
    return ["classique", "econome"] if room >= 30 else ["econome"] if room >= 16 else ["deporte"]


def spaced(n):
    return f"{n:,d}".replace(",", " ")


def clean():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def trial(engine, seqs, kept, rounds, device):
    """Quelques calculs avec ce réglage, sans rien apprendre. Renvoie les secondes par calcul et la mémoire prise, ou None s'il ne tient pas."""
    config = engine.model.config
    engine.model.kept = kept
    clean()

    def batch():
        x = torch.randint(8, config["vocab"], (seqs, config["context"] + 1), device=device)
        return x[:, :-1], x[:, 1:]

    try:
        engine.step(batch, 2, 0.)                           # échauffement
        engine.spent = [0., 0.]
        log = engine.step(batch, rounds, 0.)
    except torch.cuda.OutOfMemoryError:
        engine.forget()
        return None
    if not all(l[0] == l[0] and abs(l[0]) < 1e4 for l in log):
        raise RuntimeError("le calcul a donné des nombres invalides")
    return dict(calcul=engine.spent[0] / rounds, correction=engine.spent[1],
                memoire=round(torch.cuda.max_memory_allocated() / GB, 2) if device == "cuda" else 0)


def speed(tokens, calcul, correction):
    """Jetons par seconde pour de bon : `group` calculs, puis une correction des poids."""
    group = max(1, round(PER_UPDATE / tokens))
    return group, group * tokens / (group * calcul + correction)


def search(engine, device, seqs_to_try=(1, 2, 3, 4), rounds=6, say=print):
    """Pour chaque nombre de textes : la plus grande part de couches gardées qui tient, mesurée. Renvoie les mesures."""
    layers, context, found = engine.model.config["layers"], engine.model.config["context"], []
    for seqs in seqs_to_try:
        for share in SHARES:
            kept = round(layers * share)
            r = trial(engine, seqs, kept, rounds, device)
            if r:
                r.update(sequences=seqs, libres=kept, jetons=seqs * context, chaleur=temperature() if device == "cuda" else None)
                found.append(r)
                say(f"   {seqs} texte(s) par calcul, {kept:2d} couche(s) gardée(s) : {r['calcul']:.2f} s par calcul, {r['memoire']:.1f} Go")
                break
        else:
            say(f"   {seqs} texte(s) par calcul : ne tient pas dans la carte")
            break                                           # plus de textes ne tiendra pas non plus
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--taille", choices=SIZES, default="milliard")
    ap.add_argument("--methode", default="deporte", help="classique, econome, deporte… ou auto : la plus rapide qui tient dans cette carte")
    ap.add_argument("--out", default=str(GRAND / "vitesse.json"))
    ap.add_argument("--essai", action="store_true", help="vérifie le test lui-même, avec un tout petit modèle, sans carte graphique")
    ap.add_argument("--chevauche", action="store_true", help="retenir le chevauchement s'il est plus rapide (il apprend un peu moins bien)")
    ap.add_argument("--textes", help="nombres de textes par calcul à essayer, séparés par des virgules (par défaut : selon la façon d'entraîner)")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda" and not a.essai:
        print("Pas de carte graphique utilisable par PyTorch : ce test ne peut pas tourner ici.\nLance d'abord : python -m jaris.pc")
        return
    room = torch.cuda.get_device_properties(0).total_memory / GB if device == "cuda" else 0
    method = pick(room)[0] if a.methode == "auto" else a.methode
    try:
        wanted = tuple(sorted({int(n) for n in (a.textes or SEQUENCES.get(method, SEQUENCES["deporte"])).split(",") if int(n) > 0}))
    except ValueError:
        wanted = ()
    if not wanted:
        print("--textes attend des nombres séparés par des virgules, par exemple 4,8,16")
        return
    tok.use(WORDS.read_text(encoding="utf-8"))
    dim, layers, heads, context = (64, 4, 2, 64) if a.essai else SIZES[a.taille]
    print("Je prépare le modèle (une à deux minutes pour 1 milliard de paramètres)…", flush=True)
    torch.manual_seed(0)
    model = Jaris(tok.VOCAB, dim, layers, heads, context, horizon=8)
    params = sum(p.numel() for p in model.parameters())
    engine = Engine(model, method, top_rate(params), device)
    card, start = (torch.cuda.get_device_name(0) if device == "cuda" else "processeur"), temperature()
    free = ram()
    print(f"{card}" + (f" ({room:.0f} Go)" if room else "") + f" : modèle de {params / 1e6:.0f} millions de paramètres, façon « {method} ». Carte à {start} °C"
          + (f", {free[1] / GB:.0f} Go de RAM libres" if free else "") + ". Ferme les jeux et Jaris pendant le test.\n", flush=True)

    found = search(engine, device, wanted, rounds=3 if a.essai else 6)
    if not found and method == "classique":                 # trop juste pour tout garder en mémoire : on refait les calculs intermédiaires
        method = engine.method = "econome"                  # (même modèle, même optimiseur : seule la mémoire prise change)
        engine.model.thrifty = True
        if not a.textes:
            wanted = tuple(int(n) for n in SEQUENCES["econome"].split(","))
        print("   La façon « classique » ne tient pas dans cette carte : j'essaie la façon « econome », qui prend moins de mémoire.\n", flush=True)
        found = search(engine, device, wanted, rounds=3 if a.essai else 6)
    if not found:
        print("Aucun réglage ne tient dans la carte : libère de la mémoire et relance"
              + ("." if method == "deporte" else ", ou essaie : python -m jaris.vitesse --methode deporte"))
        return
    correction = sum(r["correction"] for r in found) / len(found)      # la même pour tous : elle ne dépend que du modèle
    pinned = None
    if method == "deporte" and device == "cuda":                     # et avec des transferts par une zone de RAM réservée ?
        engine.opt.pinned = True
        again = trial(engine, found[0]["sequences"], found[0]["libres"], 6, device)
        pinned = again["correction"] if again else None
        if pinned is None or pinned >= correction:
            engine.opt.pinned = False
    best_correction = min(correction, pinned) if pinned else correction
    for r in found:
        r["groupe"], r["vitesse"] = speed(r["jetons"], r["calcul"], best_correction)
        r["vitesse"] = round(r["vitesse"])
    found.sort(key=lambda r: -r["vitesse"])
    best = choose(found)

    print(f"\nCorrection des poids {'dans la RAM' if method == 'deporte' else 'sur la carte'} : {correction:.2f} s"
          + (f" ({pinned:.1f} s avec la zone réservée)" if pinned else ""))
    print("\nClassement (jetons par seconde, corrections des poids comprises)")
    for r in found:
        days = 20e9 / r["vitesse"] / 86400
        print(f"   {spaced(r['vitesse']):>6} jetons/s   {r['sequences']} texte(s) par calcul, {r['libres']:2d} couche(s) gardée(s), "
              f"{r['groupe']:2d} calculs par correction, {r['memoire']:.1f} Go   ({days:.0f} jours pour 20 milliards de jetons)", flush=True)

    if best is not found[0]:
        print(f"\nJe retiens le réglage à {spaced(best['vitesse'])} jetons/s : presque aussi rapide que le premier, et il laisse "
              f"{found[0]['memoire'] - best['memoire']:.1f} Go de marge en plus dans la carte.")

    # le réglage retenu, pour de bon : de vraies corrections des poids, à son rythme
    config = engine.model.config
    engine.model.kept = best["libres"]
    updates = 2 if a.essai else 3

    def batch():
        x = torch.randint(8, config["vocab"], (best["sequences"], config["context"] + 1), device=device)
        return x[:, :-1], x[:, 1:]

    def real(overlap):
        """Jetons par seconde sur de vraies corrections, la dernière comprise jusqu'à son arrivée sur la carte."""
        if method == "deporte":
            engine.opt.overlap = overlap
        clean()
        began, seen = time.time(), 0
        for _ in range(updates):
            log = engine.step(batch, best["groupe"], 1e-5)
            seen += sum(l[2] for l in log)
            if not all(l[0] == l[0] for l in log):
                raise RuntimeError("le calcul a donné des nombres invalides avec le réglage retenu")
        engine.settle()
        return round(seen / (time.time() - began))

    plain, together = real(False), None
    free = ram()
    if method == "deporte" and (device == "cuda" or a.essai) and (not free or free[1] > 4 * params + 2 * GB):
        try:                                                # et si la carte continuait de lire pendant que la RAM corrige ?
            together = real(True)
        except (RuntimeError, MemoryError) as e:
            print(f"   chevauchement impossible ici : {type(e).__name__} : {str(e)[:120]}")
            engine.opt.job = engine.opt.fault = None
    # Le chevauchement va plus vite, mais le modèle apprend un peu moins bien à chaque lecture (mesuré sur un petit
    # modèle : environ 5 % de lectures en plus pour le même résultat). On ne le retient donc que s'il est demandé.
    overlap = bool(a.chevauche and together and together > plain)
    if method == "deporte":
        engine.opt.overlap = overlap
    speed_now, hot = (together if overlap else plain), temperature() if device == "cuda" else None
    print(f"\nVérifié sur {updates} corrections complètes : {spaced(plain)} jetons par seconde avec le réglage retenu"
          + (f". Carte à {hot} °C à la fin du test." if hot else "."))
    if together:
        print(f"Avec chevauchement (la carte lit pendant que la RAM corrige) : {spaced(together)} jetons par seconde. "
              + ("Retenu, comme demandé." if overlap else "Non retenu : le modèle apprend alors un peu moins bien, et le gain réel est presque nul."))
    print(f"Je garde : {spaced(speed_now)} jetons par seconde ({20e9 / speed_now / 86400:.0f} jours pour 20 milliards de jetons).")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not a.essai:
        out.write_text(json.dumps(dict(carte=card, parametres=params, methode=method, pytorch=torch.__version__, mesures=found,
                                       correction=round(correction, 2), correction_epinglee=round(pinned, 2) if pinned else None,
                                       verifie=plain, verifie_chevauche=together, chaleur=[start, hot],
                                       meilleur=dict(sequences=best["sequences"], groupe=best["groupe"], libres=best["libres"],
                                                     epingle=bool(engine.opt.pinned) if method == "deporte" else False, chevauche=overlap)),
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nC'est écrit dans {out} : l'entraînement prendra ce réglage tout seul. Envoie une capture de ce résultat.")
    return found


if __name__ == "__main__":
    main()
