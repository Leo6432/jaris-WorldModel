"""Le vrai jeu : un mini-platformer 64x64 en 8 couleurs.

Il sert uniquement à fabriquer des exemples (images + touches) et à noter le
world model. Le réseau ne voit jamais ce code, seulement les images.

Tout est vectorisé : un objet `Game` fait tourner `n` parties en parallèle.
"""
import numpy as np

SIZE, TILE = 64, 4            # image 64x64, tuiles de 4 px
GRID = SIZE // TILE           # 16 x 16 tuiles
SKY, DIRT, GRASS, SHIRT, SKIN, EYE, COIN, SLIME = range(8)
N_COLORS = 8
PALETTE = np.array([[27, 31, 59], [122, 78, 62], [94, 196, 106], [232, 74, 95],
                    [255, 211, 176], [16, 16, 28], [255, 205, 64], [150, 110, 255]], np.uint8)

# action = direction (0 rien, 1 gauche, 2 droite) + 3 si saut
N_ACTIONS = 6
DIRS = np.array([0, -1, 1])

PW, PH = 4, 6                 # taille du joueur
SPEED, JUMP, FALL = 2, 5, 4   # px/image
SPAWN_X, SPAWN_Y = 2, 4       # réapparition : en haut à gauche
MAX_SCORE = 8
GONE = -99                    # position d'un objet absent

# dessins (regard vers la droite ; retournés pour la gauche) ; -1 = transparent
_player = np.array([[3, 3, 3, 3], [4, 4, 5, 4], [4, 4, 4, 4], [3, 3, 3, 3], [3, 3, 3, 3], [5, -1, -1, 5]])
_slime = np.array([[-1, 7, 7, -1], [7, 7, 5, 7], [7, 7, 7, 7], [7, 7, 7, 7]])
_coin = np.array([[-1, 6, 6, -1], [6, 6, 6, 6], [6, 6, 6, 6], [-1, 6, 6, -1]])


def make_tiles(rng, banded):
    """Un niveau au hasard : bool[16,16], vrai = bloc solide."""
    t = np.zeros((GRID, GRID), bool)
    t[GRID - 1] = True
    if banded:                                 # étages réguliers, tout est atteignable
        for row in (12, 9, 6, 3):
            col = 2 + rng.integers(0, 4)
            while col < GRID - 1:
                w = rng.integers(3, 6)
                t[row, col:col + w] = True
                col += w + rng.integers(2, 5)
    else:                                      # blocs posés n'importe où
        for _ in range(rng.integers(3, 10)):
            r, c = rng.integers(3, GRID - 1), rng.integers(2, GRID)
            t[r:min(r + rng.integers(1, 3), GRID - 1), c:c + rng.integers(1, 7)] = True
    return t


class Game:
    def __init__(self, n, seed=0, banded=None, coins=None, slimes=None):
        self.n, self.rng = n, np.random.default_rng(seed)
        r, self.i = self.rng, np.arange(n)
        self.tiles = np.stack([make_tiles(r, r.random() < .5 if banded is None else banded) for _ in range(n)])
        self.px = self.tiles.repeat(TILE, 1).repeat(TILE, 2)       # même chose en pixels
        self.background = self._draw_background()

        surface = self._surfaces()                                 # tuiles libres au-dessus d'un bloc
        # joueur : posé quelque part au hasard
        row, col, _ = self._pick(surface & self._two_free())
        self.x, self.y = col * TILE, (row + 1) * TILE - PH
        self.vy = np.zeros(n, int)
        self.face = r.choice([-1, 1], n)
        self.score = r.integers(0, MAX_SCORE + 1, n)
        # slimes : 0 à 2, chacun à une hauteur différente
        self.sx, self.sy = np.full((n, 2), GONE), np.full((n, 2), GONE)
        self.sdir = r.choice([-1, 1], (n, 2))
        count = r.choice(3, n, p=[.1, .5, .4]) if slimes is None else np.full(n, slimes)
        free = surface.copy()
        free[self.i, row] = False
        for k in range(2):
            row, col, ok = self._pick(free)
            ok &= count > k
            self.sx[ok, k], self.sy[ok, k] = col[ok] * TILE, row[ok] * TILE
            free[self.i, row] = False
        # pièces : 1 ou 2
        self.cx, self.cy = np.full((n, 2), GONE), np.full((n, 2), GONE)
        count = r.choice([1, 2], n) if coins is None else np.full(n, coins)
        for k in range(2):
            self._spawn_coin(k, count > k)

    # --- aides -----------------------------------------------------------
    def _surfaces(self):
        s = np.zeros_like(self.tiles)
        s[:, 1:-1] = ~self.tiles[:, 1:-1] & self.tiles[:, 2:]
        return s

    def _two_free(self):
        f = np.zeros_like(self.tiles)
        f[:, 2:] = ~self.tiles[:, 2:] & ~self.tiles[:, 1:-1]
        return f

    def _pick(self, mask):
        """Une tuile au hasard parmi `mask` pour chaque partie."""
        flat = mask.reshape(self.n, -1)
        k = (self.rng.random(flat.shape) * flat).argmax(1)
        return k // GRID, k % GRID, flat.any(1)

    def _spawn_coin(self, k, where):
        """Une pièce flotte 2 tuiles au-dessus d'un bloc, loin du joueur et de l'autre pièce."""
        if not where.any():
            return
        t = self.tiles
        m = np.zeros_like(t)
        m[:, 1:-2] = ~t[:, 1:-2] & ~t[:, 2:-1] & t[:, 3:]
        yy, xx = np.arange(GRID)[None, :, None] * TILE, np.arange(GRID)[None, None] * TILE
        for ox, oy in ((self.x, self.y), (self.cx[:, 1 - k], self.cy[:, 1 - k])):
            m &= (abs(xx - ox[:, None, None]) > 10) | (abs(yy - oy[:, None, None]) > 10)
        row, col, ok = self._pick(m)
        self.cx[where, k] = np.where(ok, col * TILE, GONE)[where]
        self.cy[where, k] = np.where(ok, row * TILE, GONE)[where]

    def _solid(self, x, y, w, h):
        """Le rectangle touche-t-il un bloc ou un bord ? (w, h <= 6)"""
        out = (x < 0) | (x + w > SIZE) | (y < TILE)
        for dy in {0, h // 2, h - 1}:
            for dx in {0, w - 1}:
                out = out | self.px[self.i, np.clip(y + dy, 0, SIZE - 1), np.clip(x + dx, 0, SIZE - 1)]
        return out

    # --- une image de jeu ---------------------------------------------------
    def step(self, action):
        """Avance d'une image. Renvoie (pièce prise, joueur mort)."""
        d, jump = DIRS[action % 3], action >= 3
        ground = self._solid(self.x, self.y + 1, PW, PH)
        self.vy = np.where(ground, np.where(jump, -JUMP, 0), np.minimum(self.vy + 1, FALL))
        self.face = np.where(d != 0, d, self.face)
        for _ in range(SPEED):
            self.x = np.where(self._solid(self.x + d, self.y, PW, PH), self.x, self.x + d)
        s = np.sign(self.vy)
        for k in range(JUMP):
            go = (k < abs(self.vy)) & ~self._solid(self.x, self.y + s, PW, PH)
            self.y = self.y + s * go
        self.vy = np.where((self.vy < 0) & self._solid(self.x, self.y - 1, PW, PH), 0, self.vy)

        for k in range(2):                                         # les slimes patrouillent
            x, y, sd = self.sx[:, k], self.sy[:, k], self.sdir[:, k]
            nx = x + sd
            lead = np.clip(np.where(sd > 0, nx + 3, nx), 0, SIZE - 1)
            floor = self.px[self.i, np.clip(y + 4, 0, SIZE - 1), lead]
            ok = ~self._solid(nx, y, 4, 4) & floor
            here = x != GONE
            self.sx[:, k] = np.where(here & ok, nx, x)
            self.sdir[:, k] = np.where(here & ~ok, -sd, sd)

        got = np.zeros(self.n, bool)
        for k in range(2):
            hit = self._touch(self.cx[:, k], self.cy[:, k])
            self.score = np.where(hit, self.score % MAX_SCORE + 1, self.score)
            self._spawn_coin(k, hit)
            got |= hit
        dead = self._touch(self.sx[:, 0], self.sy[:, 0]) | self._touch(self.sx[:, 1], self.sy[:, 1])
        self.x, self.y = np.where(dead, SPAWN_X, self.x), np.where(dead, SPAWN_Y, self.y)
        self.vy, self.face = np.where(dead, 0, self.vy), np.where(dead, 1, self.face)
        self.score = np.where(dead, 0, self.score)
        return got, dead

    def _touch(self, x, y):
        return (abs(self.x - x) < PW) & (self.y < y + 4) & (y < self.y + PH)

    # --- dessin ----------------------------------------------------------------
    def _draw_background(self):
        img = np.where(self.px, DIRT, SKY).astype(np.uint8)
        top = self.px.copy()
        top[:, 1:] &= ~self.px[:, :-1]
        img[top] = GRASS
        return img

    def _blit(self, img, sprite, x, y, flip):
        h, w = sprite.shape
        i = self.i[x != GONE]
        for dy in range(h):
            for dx in range(w):
                c = np.where(flip[i], sprite[dy, w - 1 - dx], sprite[dy, dx])
                j = c >= 0
                img[i[j], y[i[j]] + dy, x[i[j]] + dx] = c[j]

    def render(self):
        """Images uint8[n,64,64] ; chaque pixel est un numéro de couleur 0..7."""
        img, no = self.background.copy(), np.zeros(self.n, bool)
        for k in range(MAX_SCORE):                                 # barre de score
            img[:, 1:3, 16 + 4 * k:19 + 4 * k] = np.where(k < self.score, COIN, DIRT)[:, None, None]
        for k in range(2):
            self._blit(img, _coin, self.cx[:, k], self.cy[:, k], no)
        for k in range(2):
            self._blit(img, _slime, self.sx[:, k], self.sy[:, k], self.sdir[:, k] < 0)
        self._blit(img, _player, self.x, self.y, self.face < 0)
        return img


class Player:
    """Joueur automatique brouillon : moitié hasard, moitié attiré par les pièces."""

    def __init__(self, game, seed=0):
        self.g, self.rng = game, np.random.default_rng(seed)
        self.chase = self.rng.random(game.n) < .5
        self.dir = self.rng.integers(0, 3, game.n)

    def act(self):
        g, r = self.g, self.rng
        new = r.random(g.n) < .12
        self.dir = np.where(new, r.integers(0, 3, g.n), self.dir)
        toward = np.where(g.cx[:, 0] > g.x + 1, 2, np.where(g.cx[:, 0] < g.x - 1, 1, 0))
        d = np.where(self.chase & (r.random(g.n) < .6), toward, self.dir)
        self.chase ^= r.random(g.n) < .02
        return d + 3 * (r.random(g.n) < .3)


def record(n, steps, seed, **kw):
    """Enregistre n parties : images[n,steps+1,64,64], actions[n,steps], events[n,steps] (1 pièce, 2 mort)."""
    g = Game(n, seed, **kw)
    p = Player(g, seed + 1)
    frames = np.empty((n, steps + 1, SIZE, SIZE), np.uint8)
    actions, events = np.empty((n, steps), np.uint8), np.empty((n, steps), np.uint8)
    frames[:, 0] = g.render()
    for t in range(steps):
        a = p.act()
        got, dead = g.step(a)
        frames[:, t + 1], actions[:, t] = g.render(), a
        events[:, t] = got + 2 * dead
    return frames, actions, events
