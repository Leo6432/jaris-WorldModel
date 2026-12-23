"""Le tokenizer de Jaris : un jeton par caractère, plus quelques jetons spéciaux."""
CHARS = "\n" + "".join(map(chr, range(32, 127))) + "àâäçéèêëîïôöùûüÿœæÀÂÇÉÈÊËÎÏÔÙÛŒ«»…–—€°→"
PAD, YOU, ME, END, CODE, CODE_END, UNK, TAB = range(8)      # TAB = 4 espaces au début d'une ligne
IDS = {c: i + 8 for i, c in enumerate(CHARS)}
VOCAB = 8 + len(CHARS)
SHOWN = {PAD: "", YOU: "", ME: "", END: "", CODE: "\n```python\n", CODE_END: "\n```\n", UNK: "?", TAB: "    "}
FIX = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "\t": "    ", "\r": "", "\u00a0": " ", "\u202f": " "})


def encode(text):
    out = []
    for k, line in enumerate(text.translate(FIX).split("\n")):
        rest = line.lstrip(" ")
        pad = len(line) - len(rest)
        out += [IDS["\n"]] * (k > 0) + [TAB] * (pad // 4) + [IDS[" "]] * (pad % 4) + [IDS.get(c, UNK) for c in rest]
    return out


def encode_code(code, numbered=False):
    """Un programme ; avec numbered, chaque ligne commence par son numéro (pour suivre l'exécution)."""
    out = []
    for k, line in enumerate(code.split("\n")):
        out += [IDS["\n"]] * (k > 0) + (encode(f"{k + 1} ") if numbered else []) + encode(line)
    return out


def piece(i):
    return SHOWN[i] if i < 8 else CHARS[i - 8]


def decode(ids):
    return "".join(piece(i) for i in ids)


def dialog(question, code=None):
    """Le début d'un échange : la personne parle (et montre parfois un programme), puis c'est à Jaris."""
    return [YOU] + encode(question) + ([CODE] + encode_code(code, True) + [CODE_END] if code else []) + [ME]
