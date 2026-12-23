"""Le world model : (3 dernières images + touche) -> image suivante.

L'image est coupée en 16x16 cases de 4x4 pixels. Chaque case devient un vecteur,
des blocs font circuler l'information entre cases, puis chaque case redessine
ses 16 pixels.

Le hasard du jeu (où réapparaît la pièce ?) passe par un « dé » à 256 faces, une
par case. Pendant l'entraînement le réseau voit où le dé est tombé en regardant
la vraie image suivante ; en parallèle il apprend à deviner les probabilités du
dé sans la voir. En jeu, on lance ce dé deviné.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .game import GRID, N_ACTIONS, N_COLORS, SIZE, TILE

HISTORY = 3
CELLS = GRID * GRID
PATCH = TILE * TILE


def to_cells(img):
    """[B,64,64] -> [B,256,16] : les 16 pixels de chaque case."""
    b = img.shape[0]
    return img.view(b, GRID, TILE, GRID, TILE).permute(0, 1, 3, 2, 4).reshape(b, CELLS, PATCH)


def to_image(cells):
    b = cells.shape[0]
    return cells.view(b, GRID, GRID, TILE, TILE).permute(0, 1, 3, 2, 4).reshape(b, SIZE, SIZE)


class Embed(nn.Module):
    """Chaque pixel (image k, place p, couleur c) ajoute un vecteur appris à sa case."""

    def __init__(self, n_img, dim):
        super().__init__()
        self.table = nn.Embedding(n_img * PATCH * N_COLORS, dim)
        nn.init.normal_(self.table.weight, std=.3)
        self.register_buffer("offset", torch.arange(n_img * PATCH) * N_COLORS, persistent=False)

    def forward(self, imgs):                                       # [B,n_img,64,64]
        b, n = imgs.shape[:2]
        c = to_cells(imgs.reshape(b * n, SIZE, SIZE)).view(b, n, CELLS, PATCH)
        idx = c.permute(0, 2, 1, 3).reshape(b * CELLS, n * PATCH).long() + self.offset
        return F.embedding_bag(idx, self.table.weight, mode="sum").view(b, CELLS, -1)


class Block(nn.Module):
    """Voisinage 5x5, puis petit réseau par case qui voit aussi un résumé de toute l'image."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.near = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.scale = nn.Parameter(torch.ones(dim))
        self.up = nn.Linear(dim, hidden)
        self.all = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim)
        nn.init.normal_(self.down.weight, std=.01)
        nn.init.zeros_(self.down.bias)

    def forward(self, x):                                          # [B,256,dim]
        b, n, d = x.shape
        y = self.near(x.transpose(1, 2).reshape(b, d, GRID, GRID)).view(b, d, n).transpose(1, 2)
        y = y * (y.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * self.scale
        h = F.relu(self.up(y) + self.all(y.amax(1, keepdim=True)))
        return x + self.down(h)


class WorldModel(nn.Module):
    def __init__(self, dim=96, hidden=256, before=3, after=3):
        super().__init__()
        self.config = dict(dim=dim, hidden=hidden, before=before, after=after)
        self.look = Embed(HISTORY, dim)
        self.act = nn.Embedding(N_ACTIONS, dim)
        self.place = nn.Parameter(torch.randn(CELLS, dim) * .1)
        self.before = nn.ModuleList(Block(dim, hidden) for _ in range(before))
        self.guess = nn.Linear(dim, 1)                             # dé deviné (sans voir la suite)
        self.peek = Embed(1, dim)                                  # dé observé (seulement à l'entraînement)
        self.peek_net = nn.Sequential(Block(dim, dim), nn.Linear(dim, 1))
        self.dice = nn.Parameter(torch.randn(dim) * .1)
        self.after = nn.ModuleList(Block(dim, hidden) for _ in range(after))
        self.draw = nn.Linear(dim, PATCH * N_COLORS)
        nn.init.normal_(self.draw.weight, std=.01)
        self.keep = nn.Parameter(torch.tensor(4.))                 # « par défaut, rien ne change »

    def think(self, past, action):
        x = self.look(past) + self.place + self.act(action)[:, None]
        for b in self.before:
            x = b(x)
        return x, self.guess(x).squeeze(-1).log_softmax(-1)

    def observe(self, x, nxt):
        """Où le dé est-il tombé, sachant la vraie image suivante ?"""
        return self.peek_net(x + self.peek(nxt[:, None])).squeeze(-1).log_softmax(-1)

    def paint(self, x, die, last):
        """die [B,256] : 1 sur la case tirée. Renvoie les scores [B,256,16,8] par pixel et couleur."""
        x = x + die[..., None] * self.dice
        for b in self.after:
            x = b(x)
        out = self.draw(x).view(x.shape[0], CELLS, PATCH, N_COLORS)
        return out + self.keep * F.one_hot(to_cells(last).long(), N_COLORS)

    @torch.no_grad()
    def dream(self, past, action, nxt=None, gen=None):
        """Imagine l'image suivante. Si `nxt` est donné, le dé est lu dedans au lieu d'être lancé."""
        x, logp = self.think(past, action)
        if nxt is not None:
            logp = self.observe(x, nxt)
            k = logp.argmax(-1, keepdim=True)
        else:
            k = torch.multinomial(logp.exp(), 1, generator=gen)
        die = torch.zeros_like(logp).scatter_(1, k, 1.)
        return to_image(self.paint(x, die, past[:, -1]).argmax(-1)).to(torch.uint8)


def loss_fn(model, past, action, nxt, moving=5., free=.05):
    """Erreur de dessin (les pixels qui bougent comptent plus) + erreur sur le dé."""
    x, guess = model.think(past, action)
    seen = model.observe(x, nxt)
    p = seen.exp()
    hard = F.gumbel_softmax(seen, hard=True)                       # tirage dérivable
    out = model.paint(x, hard, past[:, -1])
    target = to_cells(nxt).long()
    ce = F.cross_entropy(out.flatten(0, 2), target.flatten(), reduction="none").view(len(nxt), -1)
    changed = (nxt != past[:, -1])
    w = 1 + (moving - 1) * to_cells(changed).flatten(1).float()
    draw = (ce * w).sum(1)
    # le devineur suit l'observateur, et l'observateur évite de dire plus que nécessaire
    kl_guess = (p.detach() * (seen.detach() - guess)).sum(1)
    kl_seen = (p * (seen - guess.detach())).sum(1)
    total = draw + kl_guess + .3 * kl_seen.clamp(min=free)
    return total.mean(), dict(draw=draw.mean().item(), dice=kl_guess.mean().item(),
                              pred=out.detach().argmax(-1).flatten(1) == target.flatten(1), changed=w > 1)
