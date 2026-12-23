"""Entraînement.   python -m jaris.train --minutes 40

Phase 1 : prédire l'image suivante à partir de vraies images.
Phase 2 : prédire à partir de ses propres images rêvées, pour apprendre à
          corriger ses petites erreurs au lieu de les laisser s'accumuler.
"""
import argparse
import math
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .game import N_COLORS, record
from .model import HISTORY, WorldModel, loss_fn


class Data:
    """Parties fraîches en continu : un nouveau lot de niveaux est joué en arrière-plan."""

    def __init__(self, seed, games=3072, steps=48):
        self.seed, self.games, self.steps = seed, games, steps
        self.rng = np.random.default_rng(seed)
        self._make()
        self._swap()

    def _make(self):
        self.next = record(self.games, self.steps, self.seed)
        self.seed += 10

    def _swap(self):
        self.frames, self.actions, self.events = self.next
        self.used = 0
        self.thread = threading.Thread(target=self._make, daemon=True)
        self.thread.start()

    def batch(self, b, length=1, rare=.3):
        """b extraits de HISTORY + length images ; `rare` = part centrée sur une pièce ou une mort."""
        self.used += b
        if self.used > self.games * self.steps // 2 and not self.thread.is_alive():
            self._swap()
        r = self.rng
        g = r.integers(0, self.games, b)
        t = r.integers(0, self.steps - length + 1, b)              # t = première touche jouée
        k = int(b * rare)
        eg, et = np.nonzero(self.events)
        j = r.integers(0, len(eg), k)
        g[:k], t[:k] = eg[j], np.clip(et[j] - r.integers(0, length, k), 0, self.steps - length)
        idx = np.maximum(t[:, None] + np.arange(-HISTORY + 1, length + 1), 0)  # début : image répétée
        return (torch.from_numpy(self.frames[g[:, None], idx]),
                torch.from_numpy(self.actions[g[:, None], t[:, None] + np.arange(length)]).long())


def corrupt(past, p):
    """Abîme quelques pixels du passé pour que le réseau apprenne à réparer."""
    bad = torch.rand(past.shape) < p * torch.rand(len(past), 1, 1, 1)
    return torch.where(bad, torch.randint(0, N_COLORS, past.shape, dtype=torch.uint8), past)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dreams", type=float, default=.35, help="part du temps passée en phase 2")
    ap.add_argument("--unroll", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out", default="models/jaris.pt")
    ap.add_argument("--resume")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    model = WorldModel()
    if a.resume:
        model.load_state_dict(torch.load(a.resume)["model"])
    print(f"{sum(p.numel() for p in model.parameters()):,} paramètres", flush=True)
    ema = {k: v.clone() for k, v in model.state_dict().items()}    # moyenne glissante, plus stable
    decay = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=.01), dict(params=other, weight_decay=0)],
                            lr=a.lr, betas=(.9, .98))
    data, start, step, seen, log = Data(a.seed), time.time(), 0, 0, []
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    def save():
        torch.save(dict(model=ema, config=model.config, step=step, seen=seen), a.out)

    last = start
    while (done := (time.time() - start) / 60 / a.minutes) < 1:
        for grp in opt.param_groups:
            grp["lr"] = a.lr * min(1, (step + 1) / 200) * (.03 + .97 * .5 * (1 + math.cos(math.pi * done)))
        dreaming = done > 1 - a.dreams
        n = int(np.random.randint(1, a.unroll + 1)) if dreaming else 1
        frames, actions = data.batch(a.batch, n)
        past = corrupt(frames[:, :HISTORY], .02)
        for i in range(n - 1):                                     # rêve quelques images, sans apprendre
            past = torch.cat([past[:, 1:], model.dream(past, actions[:, i], frames[:, HISTORY + i])[:, None]], 1)
        loss, info = loss_fn(model, past, actions[:, n - 1], frames[:, HISTORY + n - 1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 50.)
        opt.step()
        step, seen = step + 1, seen + a.batch
        m = min(.998, step / (step + 20))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                ema[k].lerp_(v, 1 - m)
        log.append((loss.item(), info["draw"], info["dice"],
                    info["pred"][info["changed"]].float().mean().item()))
        if step % 200 == 0:
            l = np.nanmean(log, 0)
            now = time.time()
            print(f"{(now - start) / 60:5.1f} min  étape {step:6d}  {'rêve' if dreaming else 'réel'}  "
                  f"perte {l[0]:7.2f}  dessin {l[1]:7.2f}  dé {l[2]:5.2f}  "
                  f"pixels qui bougent {l[3]:.2%}  {200 * a.batch / (now - last):.0f} ex/s", flush=True)
            log, last = [], now
        if step % 1000 == 0:
            save()
    save()
    print("fini", step, "étapes,", seen, "exemples", flush=True)


if __name__ == "__main__":
    main()
