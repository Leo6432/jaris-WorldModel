"""Le cerveau de Jaris : un petit transformer, vide au départ (poids tirés au hasard).

Il lit une suite de jetons et devine le suivant. C'est tout : parler, coder et imaginer
l'exécution d'un programme, c'est toujours « deviner la suite ».
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {                                   # dim, couches, têtes, contexte
    "mini": (192, 6, 6, 640),               # 2,7 millions de paramètres : s'entraîne sur un processeur
    "petit": (384, 8, 6, 1024),             # 14 millions : pour une carte graphique
    "moyen": (768, 12, 12, 2048),           # 85 millions : carte graphique, plusieurs heures
}


def rotate(x, turn):
    """Position des jetons : on tourne chaque paire de nombres d'un angle qui dépend de la place."""
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = turn
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)


class Block(nn.Module):
    """Attention (chaque jeton regarde les précédents), puis un petit réseau par jeton."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.mix = nn.Linear(dim, dim, bias=False)
        self.up, self.down = nn.Linear(dim, 4 * dim, bias=False), nn.Linear(4 * dim, dim, bias=False)

    def forward(self, x, turn, past=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, turn), rotate(k, turn)
        if past is not None:                          # en écriture : on garde ce qui est déjà calculé
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.mix(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.norm2(x)))), (k, v)


class Jaris(nn.Module):
    def __init__(self, vocab, dim, layers, heads, context):
        super().__init__()
        self.config = dict(vocab=vocab, dim=dim, layers=layers, heads=heads, context=context)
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

    def forward(self, ids, past=None):
        """ids [B,T] -> scores du jeton suivant [B,T,vocab], et la mémoire pour continuer à écrire."""
        start = past[0][0].shape[2] if past else 0
        turn = self.turn[:, start:start + ids.shape[1]]
        x, memory = self.embed(ids), []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, turn, past[i] if past else None)
            memory.append(kv)
        return self.norm(x) @ self.embed.weight.T, memory

    @torch.no_grad()
    def write(self, ids, stop, temperature=0.):
        """Écrit la suite de `ids`, un jeton à la fois, jusqu'à `stop` ou la fin du contexte."""
        x, past = torch.tensor([ids], device=self.embed.weight.device), None
        for _ in range(self.config["context"] - len(ids)):
            scores, past = self(x, past)
            scores = scores[0, -1]
            nxt = int(torch.multinomial((scores / temperature).softmax(-1), 1)) if temperature else int(scores.argmax())
            if nxt == stop:
                return
            yield nxt
            x = torch.tensor([[nxt]], device=x.device)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    model = Jaris(**ck["config"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck
