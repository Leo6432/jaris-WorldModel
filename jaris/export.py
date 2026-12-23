"""Prépare la page web.   python -m jaris.export models/jaris.pt

Écrit web/model.js : le moteur WebAssembly, les poids (en 16 bits) et des niveaux de
départ que le réseau n'a jamais vus, le tout en texte base64 pour que la page
s'ouvre d'un double-clic.
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .game import Game, PALETTE
from .model import WorldModel

WEB = Path(__file__).parent.parent / "web"


def load(path):
    ck = torch.load(path, map_location="cpu")
    m = WorldModel(**ck["config"])
    m.load_state_dict(ck["model"])
    return m.eval()


def flat_weights(m):
    """Les poids à la suite, dans l'ordre attendu par engine.c (init)."""
    dim = m.config["dim"]
    out = [m.look.table.weight, m.act.weight, m.place]
    for b in [*m.before, *m.after]:
        out += [b.near.weight.view(dim, 25).T, b.near.bias, b.scale,
                b.up.weight.T, b.up.bias, b.all.weight.T, b.down.weight.T, b.down.bias]
    out += [m.guess.weight, m.guess.bias, m.dice, m.draw.weight.T, m.draw.bias, m.keep]
    return np.concatenate([p.detach().numpy().ravel() for p in out]).astype(np.float32)


def main(path):
    m = load(path)
    b64 = lambda raw: base64.b64encode(raw).decode()
    levels = Game(12, seed=777_001, banded=True, slimes=1)         # niveaux jamais vus
    levels.score[:] = 0
    data = dict(config=m.config, palette=PALETTE.tolist(),
                engine=b64((WEB / "engine.wasm").read_bytes()),
                weights=b64(flat_weights(m).astype(np.float16).tobytes()),
                levels=[b64(f.tobytes()) for f in levels.render()])
    out = WEB / "model.js"
    out.write_text("// Fichier généré par jaris/export.py\nwindow.JARIS = " + json.dumps(data) + ";\n")
    print(out, f"{out.stat().st_size / 1e6:.1f} Mo")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "models/jaris.pt")
