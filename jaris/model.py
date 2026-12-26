"""Le cerveau de Jaris : un transformer, vide au départ (poids tirés au hasard).

Il lit une suite de jetons et devine le suivant. Parler, coder et imaginer l'exécution d'un
programme, c'est toujours « deviner la suite ».

Depuis la version 2, il a une deuxième tête, celle du world model : à chaque jeton, il doit aussi
deviner dans quel état il sera lui-même quelques jetons plus tard (`horizon`). Il n'apprend donc pas
seulement le mot suivant, mais aussi à anticiper où va la suite.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import tokenizer as tok

SIZES = {                                   # dim, couches, têtes, contexte    (paramètres avec 16 384 jetons)
    "mini": (192, 6, 6, 640),               # 3 millions : s'entraîne sur un processeur (version 1)
    "petit": (384, 8, 6, 1024),             # 21 millions : petite carte graphique (4 Go)
    "moyen": (512, 12, 8, 1024),            # 47 millions : carte graphique de 6 à 8 Go
    "grand": (768, 12, 12, 1024),           # 98 millions : carte graphique de 10 à 12 Go
    "tres_grand": (1024, 16, 16, 1024),     # 219 millions : carte graphique de 16 à 24 Go
    "milliard": (1664, 28, 26, 1024),       # 990 millions avec 32 768 jetons : voir jaris/grand.py et jaris/mesure.py
}


def rotate(x, turn):
    """Position des jetons : on tourne chaque paire de nombres d'un angle qui dépend de la place."""
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = turn
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    """Attention (chaque jeton regarde les précédents), puis un petit réseau par jeton."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.mix = nn.Linear(dim, dim, bias=False)
        self.up, self.down = nn.Linear(dim, 4 * dim, bias=False), nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x, turn, past=None, mask=None):
        """`mask` (rarement utile) dit quels jetons chacun a le droit de regarder : il sert à écrire plusieurs textes
        de longueurs différentes à la fois (jaris/official.py). Sans lui, chaque jeton regarde tous les précédents."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, turn), rotate(k, turn)
        if past is not None:                          # en écriture : on garde ce qui est déjà calculé
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=past is None and mask is None)
        x = x + self.mix(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.norm2(x)))), (k, v)


class Jaris(nn.Module):
    def __init__(self, vocab, dim, layers, heads, context, horizon=0):
        super().__init__()
        self.config = dict(vocab=vocab, dim=dim, layers=layers, heads=heads, context=context, horizon=horizon)
        self.thrifty = False                          # True : entraîner avec moins de mémoire, un peu plus lentement
        self.kept = 0                                 # mode économe : nombre de couches (les dernières) dont on garde quand même les calculs
        if horizon:                                   # la tête du world model : état actuel -> état futur
            self.world = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.embed = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.RMSNorm(dim)
        half = dim // heads // 2
        angle = torch.arange(context)[:, None] / 10000 ** (torch.arange(half) / half)
        self.register_buffer("turn", torch.stack([angle.cos(), angle.sin()]), persistent=False)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=.02)
        for b in self.blocks:                         # au départ, chaque bloc ne change presque rien
            nn.init.zeros_(b.mix.weight)
            nn.init.zeros_(b.down.weight)

    def forward(self, ids, past=None, state=False):
        """ids [B,T] -> scores du jeton suivant [B,T,vocab], et la mémoire pour continuer à écrire.

        Avec state=True, renvoie aussi l'état interne à chaque jeton (pour la tête du world model).
        """
        start = past[0][0].shape[2] if past else 0
        turn = self.turn[:, start:start + ids.shape[1]]
        x, memory = self.embed(ids), []
        for i, block in enumerate(self.blocks):
            if self.thrifty and self.training and past is None and i < len(self.blocks) - self.kept:
                # Économe : on ne garde pas les calculs de cette couche, on les refera au moment de la corriger.
                x = checkpoint(lambda x, block=block: block(x, turn)[0], x, use_reentrant=False)
                continue
            x, kv = block(x, turn, past[i] if past else None)
            memory.append(kv)
        x = self.norm(x)
        scores = x @ self.embed.weight.T
        return (scores, memory, x) if state else (scores, memory)

    def read(self, ids):
        """ids [B,T] -> l'état interne à chaque jeton, sans calculer les scores des mots (pour l'entraînement)."""
        turn = self.turn[:, :ids.shape[1]]
        x = self.embed(ids)
        for i, block in enumerate(self.blocks):
            if self.thrifty and self.training and i < len(self.blocks) - self.kept:
                # Économe : on ne garde pas les calculs de cette couche, on les refera au moment de la corriger.
                # S'il reste de la place dans la carte, `kept` en dispense les dernières couches : c'est plus rapide.
                x = checkpoint(lambda x, block=block: block(x, turn)[0], x, use_reentrant=False)
            else:
                x = block(x, turn)[0]
        return self.norm(x)

    def words(self, x, targets, pieces=4):
        """L'erreur sur le mot suivant, depuis l'état interne.

        En mode économe, les scores de tout le vocabulaire sont calculés morceau par morceau : ils sont de loin
        le plus gros tableau de l'entraînement, et ainsi ils ne tiennent jamais tous en mémoire à la fois.
        """
        def part(h, y):
            return F.cross_entropy((h @ self.embed.weight.T).flatten(0, 1).float(), y.flatten(), reduction="sum")

        if not (self.thrifty and self.training):
            return part(x, targets) / targets.numel()
        total = 0.
        for h, y in zip(x.chunk(pieces, 1), targets.chunk(pieces, 1)):
            total = total + checkpoint(lambda h, y=y: part(h, y), h, use_reentrant=False)
        return total / targets.numel()

    def foresight(self, x):
        """L'erreur du world model : depuis l'état au jeton t, deviner l'état au jeton t + horizon.

        0 = il devine parfaitement la direction de son état futur, 1 = il ne devine rien.
        """
        k = self.config["horizon"]
        guess, future = self.world(x[:, :-k]), x[:, k:].detach()
        return 1 - F.cosine_similarity(guess.float(), future.float(), dim=-1).mean()

    @torch.no_grad()
    def write(self, ids, stop, temperature=0., top=40):
        """Écrit la suite de `ids`, un jeton à la fois, jusqu'à `stop` ou la fin du contexte.

        temperature = 0 : toujours le jeton le plus probable. Sinon, tirage au sort parmi les `top` meilleurs.
        """
        x, past = torch.tensor([ids], device=self.embed.weight.device), None
        for _ in range(self.config["context"] - len(ids)):
            scores, past = self(x, past)
            scores = scores[0, -1].float()
            if temperature:
                best = scores.topk(min(top, len(scores)))
                nxt = int(best.indices[torch.multinomial((best.values / temperature).softmax(-1), 1)])
            else:
                nxt = int(scores.argmax())
            if nxt == stop:
                return
            yield nxt
            x = torch.tensor([[nxt]], device=x.device)


def load(path, device="cpu"):
    """Charge un modèle sauvegardé, et choisit son tokenizer."""
    ck = torch.load(path, map_location=device, weights_only=True)
    tok.use(ck.get("tokenizer"))
    model = Jaris(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck
