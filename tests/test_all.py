"""python -m pytest -q"""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from jaris.export import load
from jaris.game import COIN, GONE, PH, SLIME, Game, record
from jaris.model import to_cells, to_image

ROOT = Path(__file__).parent.parent


def test_cells_roundtrip():
    x = torch.randint(0, 8, (2, 64, 64), dtype=torch.uint8)
    assert torch.equal(to_image(to_cells(x)), x)
    assert torch.equal(to_cells(x)[0, 17], x[0, 4:8, 4:8].flatten())


def test_jump_height_and_gravity():
    g = Game(300, seed=1, slimes=0, coins=0)
    free = ~g.px[:, 10:60, 2:6].any((1, 2))                        # couloir de gauche dégagé
    g.x[:], g.y[:], g.vy[:] = 2, 60 - PH, 0
    ys = []
    for t in range(14):
        g.step(np.full(300, 3 if t == 0 else 0))
        ys.append(g.y[free].copy())
    ys = np.array(ys)
    assert free.sum() > 50 and (ys.min(0) == 60 - PH - 15).all() and (ys[-1] == 60 - PH).all()


def test_player_never_inside_a_block():
    g = Game(200, seed=2)
    rng = np.random.default_rng(0)
    for _ in range(80):
        g.step(rng.integers(0, 6, 200))
        assert not g._solid(g.x, g.y, 4, PH).any()


def test_two_images_are_enough():
    """Même images récentes + même touche => même suite : aucun état caché."""
    f, a, e = record(1500, 60, 3)
    seen = {}
    for i in range(len(f)):
        for t in range(1, 60):
            if e[i, t]:
                continue
            k = (f[i, t - 1].tobytes(), f[i, t].tobytes(), int(a[i, t]))
            nxt = f[i, t + 1].tobytes()
            assert seen.setdefault(k, nxt) == nxt


def test_coin_and_death():
    g = Game(400, seed=4, slimes=1, coins=1)
    ok = g.cx[:, 0] != GONE
    g.score[:] = 3
    g.x, g.y = g.cx[:, 0].copy(), np.maximum(g.cy[:, 0], 4)
    before = g.cx[:, 0].copy(), g.cy[:, 0].copy()
    got, dead = g.step(np.zeros(400, int))
    assert got[ok].all()
    assert (g.score[ok & ~dead] == 4).all() and (g.score[dead] == 0).all()
    assert ((g.cx[:, 0] != before[0]) | (g.cy[:, 0] != before[1]))[ok].all()
    img = g.render()
    assert (img[:, 4:] == SLIME).any((1, 2)).mean() > .95 and (img[:, 4:] == COIN).any((1, 2)).mean() > .95


@pytest.mark.skipif(not shutil.which("node"), reason="node absent")
@pytest.mark.skipif(not (ROOT / "models/jaris.pt").exists(), reason="pas de modèle entraîné")
def test_web_engine_matches_pytorch():
    """La page web doit rêver exactement comme PyTorch."""
    m = load(ROOT / "models/jaris.pt")
    js = """
      const fs=require('fs'),vm=require('vm');globalThis.window=globalThis;
      for(const f of ['model.js','engine.js'])vm.runInThisContext(fs.readFileSync('web/'+f,'utf8'));
      JarisEngine.load(JARIS).then(e=>{const out=[];
        for(let l=0;l<4;l++){e.start(JarisEngine.bytes(JARIS.levels[l]));
          for(let t=0;t<40;t++){const a=(t*7+l*3)%11%6;let img=e.step(a,(t*37+l)%256);
            out.push([a,(t*37+l)%256,Buffer.from(img).toString('base64'),Array.from(e.prob)])}}
        console.log(JSON.stringify(out))})"""
    rows = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    import base64
    img = lambda s: torch.from_numpy(np.frombuffer(base64.b64decode(s), np.uint8).reshape(64, 64).copy())
    levels = json.loads((ROOT / "web/model.js").read_text().split("window.JARIS = ")[1].rstrip(";\n"))["levels"]
    same, gap = [], 0
    for l in range(4):
        past = img(levels[l]).repeat(3, 1, 1)
        for a, k, out, prob in rows[l * 40:l * 40 + 40]:
            with torch.no_grad():
                x, logp = m.think(past[None], torch.tensor([a]))
                gap = max(gap, (logp.exp()[0] - torch.tensor(prob)).abs().max().item())
                nxt = to_image(m.paint(x, torch.eye(256)[k][None], past[-1:]).argmax(-1)).to(torch.uint8)[0]
            same.append((nxt == img(out)).float().mean().item())
            past = torch.cat([past[1:], img(out)[None]])           # même passé des deux côtés
    assert gap < .02 and min(same) > .999
