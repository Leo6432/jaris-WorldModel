"""Les tokenizers de Jaris : comment le texte devient des jetons.

  version 1          un jeton par caractère
  depuis la version 2   des morceaux de mots (BPE), appris sur notre propre corpus (voir `learn`)

Les 8 premiers jetons sont spéciaux et les mêmes partout. `use()` choisit le tokenizer du modèle chargé.
"""
import collections
import heapq
import json
import re
import unicodedata

PAD, YOU, ME, END, CODE, CODE_END, UNK, TAB = range(8)      # TAB = 4 espaces au début d'une ligne (version 1)
NAMES = ["<vide>", "<toi>", "<jaris>", "<fin>", "<code>", "</code>", "<?>", "<tab>"]
SHOWN = {PAD: "", YOU: "", ME: "", END: "", CODE: "\n```python\n", CODE_END: "\n```\n", UNK: "?", TAB: "    "}
CHARS = "\n" + "".join(map(chr, range(32, 127))) + "àâäçéèêëîïôöùûüÿœæÀÂÇÉÈÊËÎÏÔÙÛŒ«»…–—€°→"
FIX = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\t": "    ", "\r": "", "\u00a0": " ", "\u202f": " "})
MARK = re.compile("|".join(re.escape(n) for n in NAMES))
FIRST = 8 + 256                                              # premier jeton appris par BPE (après les octets)
# Avant d'apprendre les collages, le texte est découpé en « mots » : un collage ne traverse jamais une coupure.
# Découpage 1 (versions 2 du petit modèle) : chiffre seul, mot, ponctuation, espaces.
# Découpage 2 : quatre coupures inutiles en moins, pour lire environ 5 % de texte en plus avec le même nombre de jetons
#   (mesuré : models/essais_jetons.json). L'apostrophe reste avec le mot qui la précède (« l' », « d' », « qu' ») ;
#   l'espace reste avec le chiffre qui le suit ; le tiret bas reste dans les noms du code (« ma_variable ») ;
#   le trait d'union reste avec le mot qui le suit (« -ce », « -il », « -être »). Les chiffres restent un par un.
WORDS = {1: r"\d| ?[^\W\d_]+| ?[^\s\w<]+|\s+|_|<",
         2: r" ?\d| ?[^\W\d]+'(?=[^\W\d_])| ?[^\W\d]+|-[^\W\d]+| ?[^\s\w<]+|\s+|<"}
CUTS = {k: (re.compile(w), re.compile(MARK.pattern + "|" + w)) for k, w in WORDS.items()}


def clean(text):
    return unicodedata.normalize("NFC", text.translate(FIX))


def plain(text):
    """Empêche un texte de contenir un jeton spécial : « <fin> » tapé par quelqu'un reste du texte ordinaire."""
    return MARK.sub(lambda m: "< " + m.group()[1:], text)


class Chars:
    """Version 1 : un jeton par caractère."""
    spec, words = None, False

    def __init__(self):
        self.ids = {c: i + 8 for i, c in enumerate(CHARS)}
        self.vocab = 8 + len(CHARS)

    def encode(self, text):
        out, nl, space = [], self.ids["\n"], self.ids[" "]
        for k, line in enumerate(text.translate(FIX).split("\n")):
            rest = line.lstrip(" ")
            pad = len(line) - len(rest)
            out += [nl] * (k > 0) + [TAB] * (pad // 4) + [space] * (pad % 4) + [self.ids.get(c, UNK) for c in rest]
        return out

    def decode(self, ids):
        return "".join(SHOWN[i] if i < 8 else CHARS[i - 8] for i in ids)


class Pieces:
    """Depuis la version 2 : des morceaux de mots (BPE), écrits par nous.

    Au départ, un jeton par octet (256). Puis on colle la paire de jetons la plus fréquente pour en faire un
    nouveau jeton, et on recommence : les mots courants finissent par tenir en un seul jeton.
    `spec` est la liste de ces collages, en JSON, avec le numéro du découpage en mots (`split`, 1 s'il n'est pas écrit) :
    un modèle garde ainsi pour toujours le découpage avec lequel il a appris.
    """
    words = True

    def __init__(self, spec):
        self.spec = spec
        told = json.loads(spec)
        self.split, self.split_marked = CUTS[told.get("split", 1)]
        self.merges = [tuple(m) for m in told["merges"]]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.bytes = [b""] * 8 + [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.bytes.append(self.bytes[a] + self.bytes[b])
        self.vocab, self.cache = len(self.bytes), {}

    def word(self, w):
        """Les jetons d'un mot : on refait les collages, du plus ancien au plus récent."""
        out = []
        for k in range(0, len(w), 48):                       # un « mot » interminable est coupé en morceaux
            s = [b + 8 for b in w[k:k + 48].encode("utf-8")]
            while len(s) > 1:
                best = min(zip(s, s[1:]), key=lambda p: self.rank.get(p, 1 << 30))
                if best not in self.rank:
                    break
                s = glue(s, best, FIRST + self.rank[best])
            out += s
        return out

    def encode(self, text, marked=False):
        out, cache = [], self.cache
        for w in (self.split_marked if marked else self.split).findall(clean(text)):
            ids = cache.get(w)
            if ids is None:
                ids = cache[w] = [NAMES.index(w)] if marked and w in NAMES else self.word(w)
            out += ids
        if len(cache) > 2_000_000:
            cache.clear()
        return out

    def marked(self, texts):
        """Pour fabriquer le corpus : des textes où <toi>, <jaris> et <fin> sont déjà écrits."""
        return [self.encode(t, True) for t in texts]

    def decode(self, ids):
        out, run = [], []
        for i in list(ids) + [END]:
            if i >= 8:
                run.append(self.bytes[i])
                continue
            out.append(b"".join(run).decode("utf-8", "replace"))
            out.append(SHOWN[i])
            run = []
        return "".join(out)


def glue(s, pair, new):
    """Remplace chaque paire `pair` de la liste par le jeton `new`."""
    out, j = [], 0
    while j < len(s):
        if j < len(s) - 1 and s[j] == pair[0] and s[j + 1] == pair[1]:
            out.append(new)
            j += 2
        else:
            out.append(s[j])
            j += 1
    return out


def learn(texts, vocab, keep=200_000, split=2):
    """Apprend un tokenizer BPE sur des textes. Renvoie son `spec` (JSON)."""
    words, cut = collections.Counter(), CUTS[split][0]
    for t in texts:
        words.update(cut.findall(clean(t)))
    words = words.most_common(keep)
    seqs, freqs = [[b + 8 for b in w.encode("utf-8")] for w, _ in words], [f for _, f in words]
    pairs, where = collections.Counter(), collections.defaultdict(set)
    for i, s in enumerate(seqs):
        for p in zip(s, s[1:]):
            pairs[p] += freqs[i]
            where[p].add(i)
    heap = [(-c, p) for p, c in pairs.items()]
    heapq.heapify(heap)
    merges = []
    while FIRST + len(merges) < vocab:
        while heap and pairs.get(heap[0][1], 0) != -heap[0][0]:        # entrées périmées
            heapq.heappop(heap)
        if not heap or -heap[0][0] < 2:
            break
        best = heapq.heappop(heap)[1]
        new, changed = FIRST + len(merges), set()
        merges.append(best)
        for i in where.pop(best):
            s, f = seqs[i], freqs[i]
            for p in zip(s, s[1:]):
                pairs[p] -= f
                changed.add(p)
            s = seqs[i] = glue(s, best, new)
            for p in zip(s, s[1:]):
                pairs[p] += f
                where[p].add(i)
                changed.add(p)
        for p in changed:
            if pairs[p] > 0:
                heapq.heappush(heap, (-pairs[p], p))
            else:
                del pairs[p]
    return json.dumps(dict(type="bpe", merges=merges) if split == 1 else dict(type="bpe", split=split, merges=merges))


NOW = Chars()
VOCAB = NOW.vocab


def use(spec=None):
    """Choisit le tokenizer : None pour les caractères (version 1), sinon le JSON d'un tokenizer BPE."""
    global NOW, VOCAB
    if spec != NOW.spec:
        NOW = Pieces(spec) if spec else Chars()
    VOCAB = NOW.vocab
    return NOW


def encode(text):
    return NOW.encode(text)


def decode(ids):
    return NOW.decode(ids)


def piece(i):
    return NOW.decode([i])


class Writer:
    """Transforme les jetons en texte au fur et à mesure (un caractère accentué peut tenir sur deux jetons)."""

    def __init__(self):
        self.wait = []

    def feed(self, i):
        self.wait.append(i)
        text = NOW.decode(self.wait)
        if text.endswith("\ufffd") and len(self.wait) < 4:
            return ""
        self.wait = []
        return text


def numbered(code):
    return "\n".join(f"{k + 1} {line}" for k, line in enumerate(code.split("\n")))


def encode_code(code, number=False):
    """Un programme ; avec number, chaque ligne commence par son numéro (pour suivre l'exécution)."""
    if NOW.words:
        return encode(numbered(code) if number else code)
    out = []
    for k, line in enumerate(code.split("\n")):
        out += [NOW.ids["\n"]] * (k > 0) + (encode(f"{k + 1} ") if number else []) + encode(line)
    return out


def block(code, number=False):
    """Un programme dans un message. Version 1 : entre deux jetons spéciaux. Depuis la version 2 : entre ```."""
    if NOW.words:
        return encode("\n```python\n" + (numbered(code) if number else code) + "\n```")
    return [CODE] + encode_code(code, number) + [CODE_END]


def dialog(question, code=None):
    """Le début d'un échange : la personne parle (et montre parfois un programme), puis c'est à Jaris."""
    return [YOU] + encode(question) + (block(code, True) if code else []) + [ME]


def talk(turns, room):
    """Une conversation entière : [("toi", texte), ("jaris", texte), …]. Les plus vieux messages sautent s'il n'y a plus la place."""
    parts = [([YOU] + encode(text) + [ME]) if who == "toi" else (encode(text) + [END]) for who, text in turns]
    while len(parts) > 1 and sum(map(len, parts)) > room:
        parts = parts[2:] if len(parts) > 2 else parts[-1:]
    return [i for p in parts for i in p][-room:]
