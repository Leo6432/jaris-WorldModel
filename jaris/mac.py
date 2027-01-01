"""Un essai rapide : à quelle vitesse cette machine entraînerait-elle le grand modèle ? Fait pour un Mac à puce Apple.

    python3 -m jaris.mac

Il ne touche à rien : pas de sauvegarde, pas de téléchargement, pas de jeton. Il fabrique le grand modèle avec des poids
tirés au hasard, lui fait lire des suites de jetons tirés au hasard pendant quelques calculs (lire, mesurer l'erreur,
corriger les poids), et dit combien de jetons il traite par seconde.

Ce n'est pas l'entraînement : celui-ci (jaris/grand.py) est écrit pour les cartes NVIDIA. L'essai donne un ordre de
grandeur, un peu optimiste : le vrai entraînement garde en plus deux copies des poids pour son optimiseur (8 Go), prépare
ses textes et se sauvegarde.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from .model import SIZES, Jaris

PLAN = 19_810_219_520               # jetons du plan du grand modèle
VOCAB, HORIZON = 32_768, 8          # le vocabulaire et la tête « world model » du grand modèle : avec eux, il fait bien 990 millions de paramètres
KNOWN = {"une A100 louée": 19_200, "le PC de Léo (RTX 3070)": 2_503}       # vitesses mesurées avec le vrai entraînement


def num(n):
    """Un nombre entier écrit à la française : 19 200."""
    return f"{n:,.0f}".replace(",", " ")


def place():
    """La puce qui calculera : celle d'Apple (« mps »), sinon une carte NVIDIA, sinon le processeur."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def wait(device):
    """Attend que la puce ait vraiment fini : sans ça, le chronomètre s'arrêterait avant la fin du calcul."""
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def step(model, seqs, context, vocab, device, half):
    """Un calcul complet : lire `seqs` textes, mesurer l'erreur, corriger les poids (sans optimiseur : la correction la plus simple)."""
    x = torch.randint(8, vocab, (seqs, context + 1), device=device)
    with torch.autocast(device_type=device, dtype=torch.float16 if device == "mps" else torch.bfloat16, enabled=half):
        scores, _ = model(x[:, :-1])
        loss = F.cross_entropy(scores.float().view(-1, vocab), x[:, 1:].reshape(-1))
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-1e-9)
                p.grad = None
    wait(device)
    return float(loss.detach())


def measure(model, seqs, context, vocab, device, half, rounds, clock=time.perf_counter):
    """Jetons par seconde avec `seqs` textes à la fois : un calcul pour rien (la mise en route), puis `rounds` calculs chronométrés."""
    step(model, seqs, context, vocab, device, half)
    start = clock()
    for _ in range(rounds):
        step(model, seqs, context, vocab, device, half)
    return seqs * context * rounds / max(1e-9, clock() - start)


def main(argv=None, say=print):
    ap = argparse.ArgumentParser(description="Essai rapide : la vitesse d'entraînement du grand modèle sur cette machine")
    ap.add_argument("--taille", default="milliard", choices=list(SIZES))
    ap.add_argument("--textes", default="1,2,4", help="nombres de textes à lire à la fois, à essayer dans l'ordre")
    ap.add_argument("--tours", type=int, default=3, help="calculs chronométrés pour chaque essai")
    ap.add_argument("--contexte", type=int, help="longueur des textes, en jetons (par défaut : celle du modèle)")
    a = ap.parse_args(argv)
    device = place()
    dim, layers, heads, context = SIZES[a.taille]
    context = a.contexte or context
    say(f"Puce : {dict(mps='Apple (Metal)', cuda='NVIDIA', cpu='processeur seul')[device]}. PyTorch {torch.__version__}.")
    say(f"Je fabrique le modèle « {a.taille} » ({layers} couches, largeur {dim})…")
    model = Jaris(VOCAB, dim, layers, heads, context, horizon=HORIZON).to(device).train()
    say(f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} millions de paramètres.")
    half = device != "cpu"
    if half:
        try:                                              # les nombres courts vont plus vite, quand la puce les accepte
            step(model, 1, min(context, 64), VOCAB, device, True)
        except Exception as e:
            half = False
            say(f"Les nombres courts ne passent pas ici ({type(e).__name__}) : l'essai se fait en précision entière, plus lente.")
    found = {}
    for seqs in [int(n) for n in a.textes.split(",")]:
        try:
            found[seqs] = measure(model, seqs, context, VOCAB, device, half, a.tours)
            say(f"  {seqs} texte(s) à la fois : {num(found[seqs])} jetons par seconde")
        except RuntimeError as e:                         # plus de mémoire : on s'arrête au réglage d'avant
            say(f"  {seqs} texte(s) à la fois : pas assez de mémoire ({str(e)[:60]}…).")
            break
    if not found:
        say("Aucun essai n'a tenu en mémoire : cette machine est trop petite pour ce modèle.")
        return None
    best = max(found.values())
    say(f"\nVitesse : environ {num(best)} jetons par seconde, soit {100 * best * 3600 / PLAN:.2f} % de l'entraînement par heure.")
    for name, speed in KNOWN.items():
        say(f"  Par rapport à {name} ({num(speed)} jetons par seconde) : {best / speed:.2f} fois.")
    say("C'est un ordre de grandeur, un peu optimiste : le vrai entraînement fait plus de travail à chaque calcul.")
    return dict(puce=device, courts=half, vitesses=found, vitesse=best)


if __name__ == "__main__":
    main()
