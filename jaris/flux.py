"""Le flux : les textes d'entraînement arrivent d'Internet par petits morceaux, pendant l'entraînement.

Un gros modèle doit lire bien plus de textes qu'un corpus préparé d'avance n'en contient. Ici, chaque
source est découpée en « morceaux » numérotés d'environ mille documents. On en télécharge un quand on en
a besoin (quelques Mo), on le transforme en jetons, et il prend la place de textes déjà lus.

Les sources, et la part de chacune dans ce que le modèle lit :
  web             60 %  FineWeb-2 en français (licence ODC-By) : des pages web triées, qu'on retrie ici
  wiki            15 %  Wikipédia en français (CC BY-SA)
  code            10 %  des fichiers Python de GitHub sous licence permissive (codeparrot/github-code-clean)
  conversations    8 %  angeluriot/french_instruct (MIT), en partie écrites par des chatbots
  monde            7 %  le mini-Python de Jaris, fabriqué sur place

    python -m jaris.flux          montre un morceau de chaque source et ce qui en est gardé
"""
import ast
import random
import re
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from . import data, tokenizer as tok

PARTS = {"web": .60, "wiki": .15, "code": .10, "conversations": .08, "monde": .07}
ROOM = {"web": 16_000_000, "wiki": 8_000_000, "code": 4_000_000, "conversations": 6_000_000, "monde": 2_000_000}   # jetons gardés en mémoire
REPOS = {"web": ("HuggingFaceFW/fineweb-2", "data/fra_Latn/train"), "wiki": ("wikimedia/wikipedia", "20231101.fr"),
         "code": ("codeparrot/github-code-clean", "data")}
UNSEEN = ("HuggingFaceFW/fineweb-2", "data/fra_Latn/test")          # des pages web que l'entraînement ne lit jamais
TALKS = ("angeluriot/french_instruct", "dataset.parquet")
SKIP = {"Logic Inference OA (translated)"}                          # des exercices de logique, pas des conversations
CUT = ["\nNotes et références", "\nVoir aussi", "\nLiens externes", "\nBibliographie", "\nArticles connexes", "\nRéférences\n"]
FREE = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "cc0-1.0", "unlicense"}
EXAMS = ("humaneval", "human_eval", "human-eval", "mbpp", "cruxeval", "openai_humaneval")   # les questions de nos examens ne doivent pas être lues
LONGEST, TALK_ROWS, WORLD_ROWS = 8000, 4000, 3000


# ---- un document -> le texte que Jaris lira (ou None s'il ne vaut pas la peine)
# Ces règles viennent d'une vérification sur 9 000 pages web, 1 900 fichiers Python et toutes les conversations
# (models/audit_textes.json). Elles sont volontairement sévères : il y a bien plus de textes qu'il n'en faut.

COMMON = frozenset("le la les de des du et en un une que qui dans pour est pas au aux sur par avec ce cette ses son sa se ne plus ou "
                   "il elle nous vous ils on a à".split())
WORDS = re.compile(r"[a-zàâçéèêëîïôûùüÿœ]+")
# contenus pour adultes, jeux d'argent, médicaments vendus par courrier : un assistant ne doit pas apprendre ça
ADULT = re.compile(r"\bporn|\bxxx\b|\bsexe? (gratuit|amateur|hard)|plan[s]? cul|\bescort[e]?s?\b|call[- ]girl|\bputes?\b|\bsalopes?\b|\bnichons\b"
                   r"|rencontre[s]? (coquine|sexe|adulte|cougar)|webcam (sexe|coquine)|(femme|mature)s? cougars?|film[s]? (x\b(?!-)|érotique)"
                   r"|casino[s]? en ligne|paris sportifs|bonus sans dépôt|machines? à sous|\bviagra\b|\bcialis\b", re.I)
SHOP = re.compile(r"€|\bprix\b|livraison|panier|promo|acheter|commande|en stock|boutique|tarif|réduction|soldes|code promo|pas cher", re.I)
BROKEN = re.compile(r"[ÃĂ][©¨ȘȘª§¹»¢®´\u00a0\u0080-\u009f]|â€|Ĺ“|ďż˝|\ufffd")       # accents abîmés par une mauvaise conversion
LOCAL = re.compile(r"\b\d{5}\b|\b0\d([ .]?\d\d){4}\b|\bdevis\b", re.I)      # codes postaux, téléphones, « devis » : annuaires et pages d'artisans
LEGAL = re.compile(r"conditions générales|mentions légales|politique de confidentialité|données personnelles|\bcookies\b", re.I)
REFUSAL = re.compile(r"^(je suis désolée?|désolée?[, ]|en tant qu'(ia|intelligence|assistant|modèle)|je ne peux pas|as an ai)", re.I)


def french(text):
    """Vrai si le texte est écrit en français : assez de petits mots courants parmi ses premiers et ses derniers mots."""
    words = WORDS.findall(text.lower())
    words = words[:300] + words[-300:] if len(words) > 600 else words
    return len(words) > 20 and sum(w in COMMON for w in words) >= .15 * len(words)


def web(row):
    """Une page web. On ne garde que celles faites surtout de vraies phrases, en français, sans publicité ni contenu pour adultes."""
    if row.get("language_score", 1) < .9:
        return None
    lines, seen = [], set()
    for line in row["text"].split("\n"):
        line = line.strip()
        if line and line not in seen:                   # une ligne répétée est presque toujours un morceau de menu
            seen.add(line)
            lines.append(line)
    total = sum(map(len, lines))
    if total < 600 or sum(len(l) for l in lines if len(l) >= 80) < .6 * total:
        return None                                     # trop court, ou surtout des menus et des listes de liens
    if len(lines) > 10 and sum(len(l) < 40 for l in lines) > .5 * len(lines):
        return None                                     # plus de la moitié des lignes sont des bouts de liste
    text = "\n".join(lines)[:LONGEST]
    if len(ADULT.findall(text)) >= 2 or len(SHOP.findall(text)) >= 2 * len(text) / 1000 or len(BROKEN.findall(text)) >= 3:
        return None                                     # contenu pour adultes, page de boutique, accents abîmés
    if LEGAL.search(text[:300]) or not french(text):
        return None                                     # conditions de vente et autres textes juridiques tout faits ; autre langue
    if len(LOCAL.findall(text)) >= max(3, 2 * len(text) / 1000):
        return None                                     # annuaire ou page fabriquée en série pour chaque ville
    return tok.plain(text) + "<fin>"


def wiki(row):
    text = row["text"]
    for mark in CUT:
        text = text.split(mark)[0]
    text = text[:LONGEST].strip()
    lines = [l for l in text.split("\n") if l.strip()]
    if len(text) < 500 or sum(len(l) for l in lines if len(l) >= 80) < .5 * len(text):
        return None                                     # une ébauche, ou un article fait surtout de listes
    return f"{tok.plain(row['title'])}\n\n{tok.plain(text)}<fin>"


def code(row):
    """Un fichier Python 3 correct, sous licence permissive, écrit à la main (ni données, ni code compressé, ni questions d'examen)."""
    text = row["code"]
    if row["language"] != "Python" or row["license"] not in FREE or not 200 <= len(text) <= 40_000:
        return None
    where = (row["repo_name"] + "/" + row["path"]).lower()
    if any(e in where or e in text[:2000].lower() for e in EXAMS):
        return None
    lines = text.split("\n")
    if max(map(len, lines)) > 300 or sum(c.isascii() for c in text) < .9 * len(text) or len(lines) < 8:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")             # lu, jamais exécuté : écarte le Python 2 et les fichiers cassés
            tree = ast.parse(text)
    except Exception:
        return None
    if len(text) > LONGEST:                             # un fichier trop long est coupé après sa dernière fonction entière
        ends, size = [], 0
        for line in lines:
            size += len(line) + 1
            ends.append(size)
        whole = [n.end_lineno for n in tree.body if ends[n.end_lineno - 1] <= LONGEST]
        text = text[:ends[whole[-1] - 1]] if whole else text[:LONGEST].rsplit("\n", 1)[0]
    return tok.plain(text.rstrip()) + "<fin>"


def talk(row, human=False):
    turns = row["conversation"]
    if row["source"] in SKIP or (human and row["author"] != "human") or len(turns) < 2 or turns[0]["role"] != "user":
        return None
    out, first = [], (row["context"].strip() + "\n\n" if row["context"] and row["context"].strip() else "")
    for a, b in zip(turns[::2], turns[1::2]):
        ask, answer = a["text"].strip(), b["text"].strip()
        if a["role"] != "user" or b["role"] != "assistant" or not ask or not answer:
            break
        if len(answer) < 40 and not out or REFUSAL.match(answer) or (len(answer) > 200 and not french(answer)):
            break                                       # réponse expédiée, refus tout fait, ou réponse restée en anglais
        out.append(f"<toi>{tok.plain(first + ask)}<jaris>{tok.plain(answer)}<fin>")
        first = ""
    return "".join(out) or None


MAKE = {"web": web, "wiki": wiki, "code": code, "conversations": talk}
COLUMNS = {"web": ["text", "language_score"], "wiki": ["title", "text"], "code": ["code", "repo_name", "path", "language", "license"]}


# ---- aller chercher un morceau

class Net:
    """Lit les fichiers des sources sur Hugging Face, un groupe de lignes à la fois, sans télécharger le fichier entier."""

    def __init__(self):
        self.lists, self.talks = {}, None

    def files(self, repo, folder):
        if (repo, folder) not in self.lists:
            from huggingface_hub import list_repo_tree
            found = sorted(f.path for f in list_repo_tree(repo, path_in_repo=folder, repo_type="dataset") if f.path.endswith(".parquet"))
            if not found:
                raise RuntimeError(f"aucun fichier dans {repo}/{folder}")
            self.lists[repo, folder] = found
        return self.lists[repo, folder]

    def rows(self, repo, path, group, columns):
        """Les lignes du groupe `group` d'un fichier (ou du dernier groupe si group = -1), et le nombre de groupes."""
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        with HfFileSystem().open(f"datasets/{repo}/{path}", "rb") as f:
            table = pq.ParquetFile(f)
            groups = table.metadata.num_row_groups
            return table.read_row_group(group % groups, columns=columns).to_pylist(), groups

    def talk_rows(self, k):
        """Les conversations tiennent dans un seul fichier (181 Mo), téléchargé une fois ; le morceau k en est une partie."""
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        if self.talks is None:
            self.talks = pq.ParquetFile(hf_hub_download(*TALKS, repo_type="dataset"))
        pieces = -(-self.talks.metadata.num_rows // TALK_ROWS) - 1          # le dernier morceau est gardé pour le contrôle
        want = pieces if k < 0 else k % pieces
        for i, batch in enumerate(self.talks.iter_batches(batch_size=TALK_ROWS)):
            if i == want:
                return batch.to_pylist()
        return []


WORLD_KINDS = ("monde", "code")     # du mini-Python, le grand modèle ne lit que les programmes : leur déroulement, et comment en écrire


def world(k):
    """Le mini-Python : des exemples tirés au sort (toujours les mêmes pour un même numéro), sans ceux du contrôle.

    Les réponses toutes faites de la version 1 n'en font plus partie : « Salut ! Demande-moi un petit programme », « Je ne
    sais pas encore répondre à ça. Je suis tout petit… ». Elles étaient justes pour un modèle qui ne savait que le
    mini-Python ; au grand modèle, elles apprenaient à se présenter ainsi et à refuser les questions ordinaires (vu chez
    Léo : à « Salut », il répondait « Je ne sais pas encore écrire ce programme… »). Il apprend à parler dans les
    vraies conversations.
    """
    r, hidden, out = random.Random(f"monde {k}"), {(s["question"], s["code"]) for s in data.held_out()}, []
    while len(out) < WORLD_ROWS:
        s = data.sample(r)
        if s["kind"] in WORLD_KINDS and (s["question"], s["code"]) not in hidden:
            out.append(data.to_text(s))
    return out


def piece(source, k, net, human=False):
    """Les textes du morceau numéro k d'une source. k = -1 : le morceau mis de côté pour le contrôle."""
    if source == "monde":
        return [data.to_text(s) for s in data.held_out()] if k < 0 else world(k)
    if source == "conversations":
        return [t for t in (talk(row, human) for row in net.talk_rows(k)) if t]
    repo, folder = UNSEEN if source == "web" and k < 0 else REPOS[source]
    files = net.files(repo, folder)
    if k < 0:                                           # web : un fichier jamais lu ; sinon le dernier groupe du dernier fichier
        rows, _ = net.rows(repo, files[-1], 0 if source == "web" else -1, COLUMNS[source])
    else:
        path, group = files[k % len(files)], k // len(files)
        rows, groups = net.rows(repo, path, group, COLUMNS[source])
        if path == files[-1] and source != "web" and group % groups == groups - 1:
            return []                                   # c'est le morceau du contrôle : l'entraînement ne le lit pas
    return [t for t in map(MAKE[source], rows) if t]


def tokens(texts):
    """Des textes (avec leurs marques <toi>, <jaris>, <fin>) -> un seul tableau de jetons."""
    ids = tok.NOW.marked(texts) if tok.NOW.words else [tok.encode(tok.MARK.sub(" ", t)) + [tok.END] for t in texts]
    return np.concatenate([np.asarray(i, np.uint16) for i in ids]) if ids else np.zeros(0, np.uint16)


_NET = None


def remote(source, k, spec, human):
    """Dans un processus à part : va chercher un morceau et le transforme en jetons, sans ralentir l'entraînement."""
    global _NET
    tok.use(spec)
    _NET = _NET or Net()
    return tokens(piece(source, k, _NET, human))


# ---- la réserve de jetons de chaque source

class Pool:
    """Des jetons en mémoire. Quand elle est pleine, un nouveau morceau remplace les plus anciens."""

    def __init__(self, room):
        self.data, self.size, self.at, self.debt = np.zeros(room, np.uint16), 0, 0, 0

    def add(self, ids):
        ids = ids[-len(self.data):]
        end = self.at + len(ids)
        if end <= len(self.data):
            self.data[self.at:end] = ids
        else:
            cut = len(self.data) - self.at
            self.data[self.at:], self.data[:end - len(self.data)] = ids[:cut], ids[cut:]
        self.at, self.size = end % len(self.data), min(len(self.data), self.size + len(ids))
        self.debt = max(-len(self.data), self.debt - len(ids))

    def hungry(self):
        """Faut-il un nouveau morceau ? Oui tant qu'elle n'est pas pleine, puis à mesure qu'on y puise."""
        return self.size < len(self.data) or self.debt > 0

    def draw(self, n, context, rng):
        starts = rng.integers(0, self.size - context - 1, n)
        self.debt += n * context
        return np.stack([self.data[i:i + context + 1] for i in starts])


class Flux:
    """Donne des lots de textes à l'entraînement, et va chercher de nouveaux morceaux en arrière-plan.

    `lease(source)` donne le numéro du prochain morceau à lire. Seul, c'est un simple compteur ; à plusieurs,
    c'est le centre qui les distribue, pour que deux PC ne lisent pas les mêmes textes.
    """

    def __init__(self, folder, context, device="cpu", parts=PARTS, room=None, lease=None, net=None, human=False):
        self.folder, self.context, self.device, self.human = Path(folder), context, device, human
        self.folder.mkdir(parents=True, exist_ok=True)
        self.parts, self.net, self.helper = dict(parts), net or Net(), None
        self.apart = net is None                        # avec le vrai Internet, le travail se fait dans un processus à part
        self.pools = {s: Pool((room or ROOM)[s]) for s in parts}
        self.cursor, self.read, self.trouble = {s: 0 for s in parts}, {s: 0 for s in parts}, ""
        self.lease, self.lock, self.thread, self.stop = lease or self.count, threading.Lock(), None, False
        self.unseen = None
        state = self.folder / "flux.npz"
        if state.exists():
            self.restore(state)

    def count(self, source):
        self.cursor[source] += 1
        return self.cursor[source] - 1

    # -- en arrière-plan
    def fetch(self, source):
        k = self.lease(source)
        if self.apart:
            if self.helper is None:
                import multiprocessing
                self.helper = multiprocessing.get_context("spawn").Pool(1)
            ids = self.helper.apply_async(remote, (source, k, tok.NOW.spec, self.human)).get(timeout=900)
        else:
            ids = tokens(piece(source, k, self.net, self.human))
        with self.lock:
            if len(ids):
                self.pools[source].add(ids)
            self.read[source] += len(ids)
        return len(ids)

    def hungriest(self):
        need = [(p.size / len(p.data) - (p.debt > 0), s) for s, p in self.pools.items() if p.hungry()]
        return min(need)[1] if need else None

    def work(self):
        wait = 5
        while not self.stop:
            source = self.hungriest()
            if not source:
                time.sleep(.5)
                continue
            try:
                self.fetch(source)
                self.trouble, wait = "", 5
            except Exception as e:                      # panne d'Internet ou du site : on continue avec ce qu'on a, et on réessaie
                self.trouble = f"{source} : {type(e).__name__} : {str(e)[:200]}"
                time.sleep(wait)
                wait = min(300, wait * 2)

    def start(self):
        if not self.thread:
            self.thread = threading.Thread(target=self.work, daemon=True)
            self.thread.start()
        return self

    def close(self):
        self.stop = True
        if self.helper is not None:
            self.helper.terminate()
            self.helper = None

    def ready(self):
        return all(p.size > 4 * (self.context + 1) for p in self.pools.values())

    def wait(self, say=print, limit=1800):
        """Attend d'avoir un peu de chaque source avant de commencer."""
        self.start()
        start, told = time.time(), 0
        while not self.ready():
            if time.time() - start > limit:
                raise RuntimeError("Je n'arrive pas à télécharger les textes. " + (self.trouble or "Vérifie la connexion à Internet."))
            if time.time() - told > 10:
                told = time.time()
                say("   textes : " + ", ".join(f"{s} {p.size / 1e6:.1f} M" for s, p in self.pools.items()) + " jetons"
                    + (f"  (souci : {self.trouble})" if self.trouble else ""))
            time.sleep(.5)

    # -- pour l'entraînement
    def batch(self, n, rng, part="train"):
        if part != "train":
            d = self.checks()
            rows = np.stack([d[i:i + self.context + 1] for i in rng.integers(0, len(d) - self.context - 1, n)])
        else:
            with self.lock:
                names = [s for s, p in self.pools.items() if p.size > self.context + 1]
                weights = np.array([self.parts[s] for s in names])
                which = rng.choice(len(names), n, p=weights / weights.sum())
                rows = np.concatenate([self.pools[names[z]].draw(int((which == z).sum()), self.context, rng)
                                       for z in range(len(names)) if (which == z).any()])
        x = torch.from_numpy(rows.astype(np.int64))
        return x[:, :-1].to(self.device, non_blocking=True), x[:, 1:].to(self.device, non_blocking=True)

    def checks(self, each=400_000):
        """Les textes du contrôle : un morceau de chaque source que l'entraînement ne lit jamais, dans les mêmes proportions."""
        if self.unseen is None:
            path = self.folder / "controle.npy"
            if not path.exists():
                parts = [tokens(piece(s, -1, self.net, self.human))[:int(each * share / max(self.parts.values()))]
                         for s, share in self.parts.items()]
                np.save(path, np.concatenate(parts))
            self.unseen = np.load(path)
        return self.unseen

    # -- reprendre plus tard
    def save(self):
        with self.lock:
            state = {f"{s}.data": p.data[:p.size] if p.size < len(p.data) else p.data for s, p in self.pools.items()}
            state.update({f"{s}.at": np.array([p.at, p.debt, self.cursor[s], self.read[s]]) for s, p in self.pools.items()})
            tmp = self.folder / "flux.tmp.npz"
            np.savez(tmp, **state)
        tmp.replace(self.folder / "flux.npz")

    def restore(self, path):
        with np.load(path) as state:
            for s, p in self.pools.items():
                if f"{s}.data" in state:
                    kept = state[f"{s}.data"][-len(p.data):]
                    p.data[:len(kept)], p.size = kept, len(kept)
                    at, debt, cursor, read = (int(v) for v in state[f"{s}.at"])
                    p.at, p.debt, self.cursor[s], self.read[s] = at % len(p.data), debt, cursor, read


def main():
    net = Net()
    for source in PARTS:
        start = time.time()
        texts = piece(source, 0, net)
        ids = tokens(texts)
        print(f"\n=== {source} : {len(texts)} textes gardés, {len(ids) / 1e3:.0f} milliers de jetons, {time.time() - start:.1f} s")
        if texts:
            print(texts[len(texts) // 2][:600])


if __name__ == "__main__":
    main()
