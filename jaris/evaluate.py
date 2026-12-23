"""Note le world model sur des niveaux jamais vus.   python -m jaris.evaluate models/jaris.pt"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .export import load
from .game import COIN, DIRT, GRASS, PALETTE, SHIRT, SKIN, SLIME, record
from .model import HISTORY

SEED = 900_001                                                     # l'entraînement part de 1000


def place(img, colors, area=slice(4, None)):
    """Centre des pixels de ces couleurs (sous la barre de score) ; NaN si absent."""
    m = np.isin(img[..., area, :], colors)
    n = m.sum((-1, -2)).astype(float)
    n[n == 0] = np.nan
    y, x = np.arange(m.shape[-2]), np.arange(m.shape[-1])
    return np.stack([(m.sum(-2) * x).sum(-1) / n, (m.sum(-1) * y).sum(-1) / n], -1)


def score(img):
    return (img[..., 1, 16:48:4] == COIN).sum(-1)


def count(img, color):
    return (img[..., 4:, :] == color).sum((-1, -2))


@torch.no_grad()
def one_step(m, n=1200):
    f, a, e = record(n, 48, SEED)
    rng = np.random.default_rng(0)
    out = {}
    for name, pick in dict(tout=e >= 0, piece=e == 1, mort=e == 2).items():
        g, t = np.nonzero(pick)
        j = rng.permutation(len(g))[:1500]
        g, t = g[j], t[j]
        past = torch.from_numpy(f[g[:, None], np.maximum(t[:, None] + np.arange(1 - HISTORY, 1), 0)])
        act, nxt = torch.from_numpy(a[g, t]).long(), f[g, t + 1]
        pred = torch.cat([m.dream(p, q) for p, q in zip(past.split(250), act.split(250))]).numpy()
        moved = nxt != f[g, t]
        p, q = place(pred, [SHIRT, SKIN]), place(nxt, [SHIRT, SKIN])
        out[name] = dict(
            exemples=len(g),
            image_parfaite=(pred == nxt).all((1, 2)).mean(),
            pixels_qui_bougent=(pred == nxt)[moved].mean(),
            joueur_exact=(np.abs(p - q) < .01).all(-1).mean(),
            score_exact=(score(pred) == score(nxt)).mean(),
            nb_pieces_exact=(count(pred, COIN) == count(nxt, COIN)).mean())
    return out


@torch.no_grad()
def long_dream(m, n=48, steps=300):
    """Mêmes touches dans le vrai jeu et dans le rêve ; le rêve ne revoit jamais la vraie image."""
    f, a, _ = record(n, steps, SEED + 10, banded=True)
    past = torch.from_numpy(f[:, :1]).repeat(1, HISTORY, 1, 1)
    gen = torch.Generator().manual_seed(0)
    dream = [f[:, 0]]
    for t in range(steps):
        img = m.dream(past, torch.from_numpy(a[:, t]).long(), gen=gen)
        past = torch.cat([past[:, 1:], img[:, None]], 1)
        dream.append(img.numpy())
    d = np.stack(dream, 1)
    p, q = place(d, [SHIRT, SKIN]), place(f, [SHIRT, SKIN])
    gap = np.linalg.norm(p - q, axis=-1)
    gap[np.isnan(gap)] = 64
    synced = np.logical_and.accumulate(gap < .01, 1)
    solid = lambda x: np.isin(x[:, :, 4:], [DIRT, GRASS])
    keep = [t for t in (10, 30, 100, 200, 300) if t <= steps]
    res = dict(
        parties=n,
        joueur_au_pixel_pres_depuis_le_debut={t: synced[:, t].mean() for t in keep},
        ecart_median_px={t: float(np.median(gap[:, t])) for t in keep},
        decor_intact={t: (solid(d)[:, t] == solid(f)[:, t]).all((1, 2)).mean() for t in keep},
        un_seul_joueur={t: (count(d[:, t], SKIN) == count(f[:, t], SKIN)).mean() for t in keep},
        nb_slimes_exact={t: (count(d[:, t], SLIME) == count(f[:, t], SLIME)).mean() for t in keep},
        nb_pieces_exact={t: (count(d[:, t], COIN) == count(f[:, t], COIN)).mean() for t in keep})
    return res, f, d


def film(f, d, path, games=3, steps=150):
    """GIF : vrai jeu en haut, rêve en bas."""
    gap = np.full((64, 4, 3), 255, np.uint8)
    row = lambda x, t: np.concatenate([p for i in range(games) for p in (PALETTE[x[i, t]], gap)][:-1], 1)
    ims = []
    for t in range(steps):
        a, b = row(f, t), row(d, t)
        im = np.concatenate([a, np.full((4, a.shape[1], 3), 255, np.uint8), b])
        ims.append(Image.fromarray(im).resize((im.shape[1] * 3, im.shape[0] * 3), 0).quantize(16, dither=0))
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=70, loop=0)


def main(path):
    m = load(path)
    r = dict(une_image=one_step(m))
    r["long_reve"], f, d = long_dream(m)
    txt = json.dumps(r, indent=1, default=lambda v: round(float(v), 4))
    print(txt)
    out = Path(path).with_suffix(".json")
    out.write_text(txt)
    film(f, d, Path(path).with_suffix(".gif"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models/jaris.pt")
