"""Le flux : les textes d'entraînement arrivent d'Internet par petits morceaux, pendant l'entraînement.

Un gros modèle doit lire bien plus de textes qu'un corpus préparé d'avance n'en contient. Ici, chaque
source est découpée en « morceaux » numérotés d'environ mille documents. On en télécharge un quand on en
a besoin (quelques Mo), on le transforme en jetons, et il prend la place de textes déjà lus.

Les sources, et la part de chacune dans ce que le modèle lit :
  web             63 %  FineWeb2-HQ en français (licence ODC-By) : le dixième des pages de FineWeb-2 le mieux noté, qu'on retrie ici
  wiki            15 %  Wikipédia en français (CC BY-SA)
  code            10 %  des fichiers Python de GitHub sous licence permissive (codeparrot/github-code-clean)
  conversations   10 %  cinq jeux de conversations en français (SETS), aux réponses écrites pour la plupart par des chatbots
  monde            2 %  le mini-Python de Jaris, fabriqué sur place
  lecons           0 à 5 %  les leçons écrites par un professeur (jaris/lecons.py), quand un cahier existe à côté du modèle ;
                            leur place est prise sur les pages web : d'abord dix lectures du cahier de suite, puis de loin en loin

    python -m jaris.flux          montre un morceau de chaque source et ce qui en est gardé
"""
import ast
import functools
import json
import random
import re
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from . import data, tokenizer as tok

# Jusqu'au 26 décembre 2026 : web 60 %, conversations 8 %, monde 7 %. Vu chez Léo après 880 millions de jetons : à « Bonjour »,
# le modèle répondait 4 fois sur 10 « Voici un programme qui… ». Il avait lu 22 bonjours et 110 000 de ces réponses du
# mini-Python, et il allait relire 25 fois le seul fichier de conversations (64 millions de jetons).
PARTS = {"web": .63, "wiki": .15, "code": .10, "conversations": .10, "monde": .02}
ROOM = {"web": 16_000_000, "wiki": 8_000_000, "code": 4_000_000, "conversations": 6_000_000, "monde": 2_000_000,   # jetons gardés en mémoire
        "lecons": 1_000_000}
# Les leçons (jaris/lecons.py) : des questions suivies de leur réponse, écrites par un modèle professeur et contrôlées par programme.
# Leur part dépend de la taille du cahier : il est relu REREADS fois en tout sur le plan (au-delà, Jaris le réciterait par cœur), et les
# leçons ne font jamais plus de MOST de la lecture. Le cahier est d'abord lu FAST fois de suite, en WARM du plan, puis le reste des
# relectures s'étale jusqu'à la fin. Étalées dès le début, 0,2 million de jetons de leçons n'auraient fait que 0,04 % de la lecture :
# une lecture du cahier toutes les douze heures sur une grosse carte, et aucun effet visible avant des semaines.
# Ces nombres sont un choix prudent, pas une mesure : à ajuster avec l'examen officiel, avant et après.
REREADS, MOST = 33, .05
START = 64                       # fenêtres de chaque source à avoir en réserve avant de commencer (ou un quart de la réserve, si elle est petite)
CONTROLS = 128                   # fenêtres du contrôle : toujours les mêmes, prises à intervalles réguliers dans les textes jamais lus
FAST, WARM = 10, .025
PLAN = 19_810_219_520            # jetons du plan du grand modèle, quand celui qui appelle ne le dit pas
LESSON_ROWS = 2000               # leçons par morceau
# Les pages web : jusqu'au 26 décembre 2026, tout FineWeb-2 (HuggingFaceFW/fineweb-2, data/fra_Latn/train). Depuis, FineWeb2-HQ : les 10 % de
# ces mêmes pages qu'un classifieur juge les plus riches en connaissances. Ses auteurs (EPFL, arXiv 2502.10361) ont entraîné des modèles d'un
# milliard de paramètres, la taille de Jaris : même note à MMLU, français compris, avec environ 6 fois moins de jetons. Mêmes colonnes, mêmes
# groupes de 1 000 lignes ; 76 % de ses pages passent notre tri, soit environ 19 milliards de jetons (models/audit_textes.json). On n'en lit
# que les mieux notées (QUALITY).
REPOS = {"web": ("epfml/FineWeb2-HQ@c0c06e94fd3a44ae9e802b2b0fc533817601eb5e", "fra_Latn"), "wiki": ("wikimedia/wikipedia", "20231101.fr"),
         "code": ("codeparrot/github-code-clean", "data")}
UNSEEN = ("HuggingFaceFW/fineweb-2", "data/fra_Latn/test")          # des pages web que l'entraînement ne lit jamais (FineWeb2-HQ ne puise que dans « train »)
TALKS = ("angeluriot/french_instruct", "dataset.parquet")
SKIP = {"Logic Inference OA (translated)"}                          # des exercices de logique, pas des conversations
SLICE = 1000                                                        # conversations par morceau, dans un fichier fait d'un seul bloc
# Les jeux de conversations, lus à tour de rôle : nom -> (dépôt@version vérifiée, [(fichier, groupes de lignes, morceaux par groupe)],
# passages par tour). Mesurés sur un échantillon le 26 décembre 2026 (models/audit_textes.json) : environ 360 millions de jetons.
SETS = {
    "instruct": (TALKS[0], [(TALKS[1], 68, 1)], 1),                 # MIT ; 62 millions de jetons ; lu d'un bloc par Net.talk_rows
    "hermes": ("legmlai/openhermes-fr@67719909a528492d70b699a608b6ae0d7409ed41",        # ODC-By ; 262 millions : des consignes de toutes sortes
               [(f"data/train-0000{i}-of-00003.parquet", 267, 1) for i in range(3)], 1),
    "wildchat": ("openeurollm/Dolci-Instruct-SFT-translated-decontaminated@76408ffd6a75a31bf86d55c0928c56a54f89ecd7",    # Apache-2.0 ; 31 millions :
                 [("fr/shard47-of-50.parquet", 1, 7), ("fr/shard48-of-50.parquet", 1, 10), ("fr/shard49-of-50.parquet", 1, 5)], 1),    # de vraies demandes, traduites
    "alignement": ("CATIE-AQ/facebook-community-alignment-dataset_french_conversation@85377ffe4075d1f8e3c9e1c15db4bd18cea8463e",    # CC-BY ; 5 millions :
                   [("data/train-00000-of-00001.parquet", 12, 1)], 1),                                                              # questions écrites en français
    "quotidien": ("CATIE-AQ/everyday-conversations-llama3.1-2k-in-french@42ffcd31a2f6a2532811ec695b3f50d9f51999cb",     # Apache-2.0 ; 0,4 million :
                  [("data/train-00000-of-00001.parquet", 3, 1)], 9),                    # « Bonjour », « Salut »… et la suite ; lu neuf fois par tour
}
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
BROKEN = re.compile(r"[ÃĂ][©¨ȘȘª§¹»¢®´\u00a0\u0080-\u009f]|â€|Ĺ“|ďż˝|\ufffd|\\u00[0-9a-f]{2}")       # accents abîmés par une mauvaise conversion, ou restés en code
QUALITY = .18                # note de FineWeb2-HQ sous laquelle une page n'est pas lue. Il y a plus de pages que le plan n'en lira (19 milliards de
#                              jetons pour 12) : on écarte donc les 40 % les moins bien notées. Ce ne sont pas des pages ratées, seulement les moins riches.
LOCAL = re.compile(r"\b\d{5}\b|\b0\d([ .]?\d\d){4}\b|\bdevis\b", re.I)      # codes postaux, téléphones, « devis » : annuaires et pages d'artisans
LEGAL = re.compile(r"conditions générales|mentions légales|politique de confidentialité|données personnelles|\bcookies\b", re.I)
REFUSAL = re.compile(r"^(je suis désolée?|désolée?[, ]|en tant qu'(ia|intelligence|assistant|modèle)|je ne peux pas|as an ai)", re.I)
# Jaris n'est aucune de ces IA : une conversation où l'une d'elles est nommée ou se présente n'est pas lue
OTHERS = re.compile(r"\b(chat ?gpt|open ?ai|gpt-?[2345]|olmo|anthropic|deepseek|qwen|ai2|allen institute|openhermes|teknium|llama ?[234]|meta ai|google bard"
                    r"|mistral ai)\b|\b(je suis|je m'appelle|mon nom est)\b[^.\n]{0,40}\b(claude|gemini|bard|bing|copilot|llama|mistral|hermes|alexa|siri)\b", re.I)
HELLO = re.compile(r"^\W*(bonjour|bonsoir|salut|coucou|hello|hey|yo|bien le bonjour)\b", re.I)
# OpenHermes colle au début de la question une consigne adressée à un autre assistant : on l'enlève, personne n'écrit ça à Jaris
LEAD = re.compile(r"^\s*(?:vous êtes|tu es) (?:un|une) (?:assistant|ia\b|intelligence artificielle)[^.\n]*\.\s*"
                  r"(?:(?:l'utilisateur (?:vous|te) (?:donnera|posera)[^.\n]*\.|(?:vous recevrez|tu recevras) une tâche\.|une tâche (?:vous|te) sera (?:confiée|donnée)\."
                  r"|aide[zs]? autant que possible\.|(?:votre|ton) (?:tâche|objectif) est de [^.\n]*\.|vous devez générer une réponse détaillée et longue\."
                  r"|(?:en répondant|pendant que vous effectuez la tâche), réfléchissez étape par étape et justifiez (?:votre réponse|vos étapes)\."
                  r"|fournissez une réponse détaillée afin que l'utilisateur n'ait pas besoin de chercher ailleurs pour comprendre la réponse\.)\s*)*", re.I)


def french(text):
    """Vrai si le texte est écrit en français : assez de petits mots courants parmi ses premiers et ses derniers mots."""
    words = WORDS.findall(text.lower())
    words = words[:300] + words[-300:] if len(words) > 600 else words
    return len(words) > 20 and sum(w in COMMON for w in words) >= .15 * len(words)


def web(row):
    """Une page web. On ne garde que celles faites surtout de vraies phrases, en français, sans publicité ni contenu pour adultes."""
    if row.get("language_score", 1) < .9 or row.get("quality_score", 1) < QUALITY:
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
    head = WORDS.findall(text[:700].lower())
    if len(head) >= 25 and sum(w in COMMON for w in head) < .12 * len(head):
        return None                                     # une page qui commence dans une autre langue, ou par du code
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


def chat(turns, context="", leak=None):
    """Une conversation — des tours (rôle, texte) — écrite comme Jaris la lira, ou None si elle ne vaut pas la peine.

    `leak(texte)` dit si le texte contient une question de l'examen : celles-là ne sont jamais lues.
    """
    turns = [(role, (text or "").strip()) for role, text in turns]
    if turns and turns[0][0] == "system":
        context, turns = (context + "\n" + turns[0][1]).strip(), turns[1:]
    if len(turns) < 2 or turns[0][0] != "user":
        return None
    out, first = [], (context.strip() + "\n\n" if context and context.strip() else "")
    for (a, ask), (b, answer) in zip(turns[::2], turns[1::2]):
        if a != "user" or b != "assistant" or not ask or not answer:
            break
        if OTHERS.search(answer) or OTHERS.search(first + ask):
            return None                                 # une autre IA y est nommée
        if len(answer) < 40 and not out and not HELLO.match(ask) or REFUSAL.match(answer) or (len(answer) > 200 and not french(answer)):
            break                                       # réponse expédiée, refus tout fait, ou réponse restée en anglais
        if len(ask) > 400 and not french(ask):
            break                                       # une longue question qui n'est pas du français : du code collé, une autre langue
        out.append(f"<toi>{tok.plain(first + ask)}<jaris>{tok.plain(answer)}<fin>")
        first = ""
    text = "".join(out)
    return text if text and not (leak and leak(text)) else None


def talk(row, human=False, leak=None):
    """angeluriot/french_instruct."""
    if row["source"] in SKIP or (human and row["author"] != "human"):
        return None
    return chat([(t["role"], t["text"]) for t in row["conversation"]], row["context"] or "", leak)


def hermes(row, human=False, leak=None):
    """legmlai/openhermes-fr : une question, une réponse, et les marques de ceux qui l'ont traduit quand la traduction a raté."""
    if human or row["bad_entry"] or row["bad_prompt_detected"] or row["bad_response_detected"]:
        return None
    return chat([("user", LEAD.sub("", row["prompt"] or "", count=1)), ("assistant", row["accepted_completion"])], "", leak)


def wildchat(row, human=False, leak=None):
    """Dolci en français : on n'y lit que les conversations venues de WildChat. Le reste est surtout fait d'exercices de maths."""
    if human or not row["id"].startswith("wildchat_"):
        return None
    return chat([(m["role"], m["content"]) for m in row["messages"]], "", leak)


def wild(rows):
    """Les lignes venues de WildChat, avant le découpage en morceaux : les trois fichiers en comptent 6 971, 10 000 et 4 556."""
    return [row for row in rows if row["id"].startswith("wildchat_")]


def turns_of(column):
    return lambda row, human=False, leak=None: None if human else chat([(m["role"], m["content"]) for m in row[column]], "", leak)


READ = {"instruct": talk, "hermes": hermes, "wildchat": wildchat, "alignement": turns_of("conversation"), "quotidien": turns_of("messages")}
TALK_COLUMNS = {"hermes": ["prompt", "accepted_completion", "bad_prompt_detected", "bad_response_detected", "bad_entry"], "wildchat": ["id", "messages"],
                "alignement": ["conversation"], "quotidien": ["messages"]}


@functools.lru_cache(maxsize=None)
def tour(human=False):
    """Un tour complet des conversations : chaque morceau (jeu, fichier, groupe, tranche), les jeux bien mêlés les uns aux autres.

    `human` : seulement les conversations écrites par des personnes, donc le seul jeu qui dit lesquelles le sont.
    """
    spots = []
    for name, (_, files, times) in SETS.items():
        if human and name != "instruct":
            continue
        mine = [(name, path, group, part) for path, groups, parts in files for group in range(groups) for part in range(parts)] * times
        spots += [((i + .5) / len(mine), spot) for i, spot in enumerate(mine)]
    return [spot for _, spot in sorted(spots)]


@functools.lru_cache(maxsize=2)
def _lessons(path, stamp):
    out = []
    for line in Path(path).read_text(encoding="utf-8-sig").split("\n"):
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        ask, answer = row.get("question"), row.get("reponse")
        if isinstance(ask, str) and isinstance(answer, str) and ask.strip() and answer.strip() and not OTHERS.search(ask + "\n" + answer):
            out.append(f"<toi>{tok.plain(ask.strip())}<jaris>{tok.plain(answer.strip())}<fin>")
    return out


def lessons(path):
    """Les leçons d'un cahier, écrites comme Jaris les lira : « <toi>question<jaris>réponse<fin> ». Rien si le cahier manque.

    Pas de tri sur la longueur des réponses, comme pour les conversations : une leçon répond souvent en trois mots, exprès.
    """
    try:
        seen = Path(path).stat()
        return _lessons(str(path), (seen.st_mtime_ns, seen.st_size))
    except (OSError, TypeError, ValueError):
        return []


def lesson_piece(path, k, leak=None):
    """Le morceau k des leçons : LESSON_ROWS leçons d'un passage sur tout le cahier. Chaque passage les lit dans un autre ordre,
    pour que Jaris n'apprenne pas quelle leçon suit quelle autre. Le contrôle (k = -1) n'en contient pas : son erreur reste comparable."""
    texts = lessons(path)
    if k < 0 or not texts:
        return []
    pieces = -(-len(texts) // LESSON_ROWS)
    order = list(range(len(texts)))
    random.Random(f"lecons {k // pieces}").shuffle(order)
    return [t for t in (texts[i] for i in order[(k % pieces) * LESSON_ROWS:(k % pieces + 1) * LESSON_ROWS]) if not (leak and leak(t))]


def weigh(path, sample=5000, words=None):
    """La taille d'un cahier : (nombre de leçons, jetons). Les jetons sont comptés sur un échantillon, puis ramenés au tout.

    `words` : un tokenizer à utiliser à la place de celui en service (pour compter sans rien changer au programme).
    """
    texts = lessons(path)
    if not texts:
        return 0, 0
    some = texts if len(texts) <= sample else random.Random("lecons poids").sample(texts, sample)
    size = sum(len(ids) for ids in words.marked(some)) if words else len(tokens(some))
    return len(texts), round(size * len(texts) / len(some))


def share(size, planned=PLAN, used=0, done=0):
    """La part des leçons dans la lecture, à cet instant : pour un cahier de `size` jetons dont Jaris a déjà lu `used` jetons, quand il
    a lu `done` jetons de son plan.

    D'abord vite : le cahier est lu FAST fois de suite, en WARM du plan (plus lentement s'il est gros : MOST de la lecture au plus).
    Ensuite lentement : ce qui reste des REREADS relectures s'étale sur ce qui reste du plan. Tout relu : plus rien.
    """
    if used < FAST * size:
        return min(MOST, FAST * size / max(1., WARM * planned))
    return min(MOST, max(0, REREADS * size - used) / max(1, planned - done))


def enough(size, context=1024):
    """Vrai si un cahier de `size` jetons est assez gros pour être lu : de quoi remplir quelques textes de la longueur que lit le modèle."""
    return size >= 8 * (context + 1)


MAKE = {"web": web, "wiki": wiki, "code": code, "conversations": talk}
COLUMNS = {"web": ["text", "language_score", "quality_score"], "wiki": ["title", "text"], "code": ["code", "repo_name", "path", "language", "license"]}
CHECK_COLUMNS = {"web": ["text", "language_score"]}          # les pages du contrôle viennent de FineWeb-2, qui n'a pas de note de qualité
ROUNDS = 125                 # groupes de lignes du plus gros fichier de FineWeb2-HQ. Les autres en ont de 25 à 125 : un fichier fini attend le tour suivant,
#                              au lieu de recommencer tout de suite (sinon les petits fichiers seraient relus cinq fois avant la fin des gros)


# ---- aller chercher un morceau

class Net:
    """Lit les fichiers des sources sur Hugging Face, un groupe de lignes à la fois, sans télécharger le fichier entier."""

    def __init__(self):
        self.lists, self.talks, self.sizes = {}, None, {}

    def exam(self):
        """La fonction qui reconnaît une question de l'examen dans un texte."""
        from . import examen
        return examen.seen_in

    def files(self, repo, folder):
        if (repo, folder) not in self.lists:
            from huggingface_hub import list_repo_tree
            name, _, version = repo.partition("@")           # « dépôt@version » : une version précise, celle qu'on a vérifiée
            found = sorted(f.path for f in list_repo_tree(name, path_in_repo=folder, repo_type="dataset", revision=version or None) if f.path.endswith(".parquet"))
            if not found:
                raise RuntimeError(f"aucun fichier dans {repo}/{folder}")
            self.lists[repo, folder] = found
        return self.lists[repo, folder]

    def rows(self, repo, path, group, columns, wrap=True):
        """Les lignes du groupe `group` d'un fichier (ou du dernier groupe si group = -1), et le nombre de groupes.

        Au-delà du dernier groupe, on reprend au début du fichier ; avec wrap=False, on ne renvoie rien.
        """
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        if not wrap and group >= self.sizes.get((repo, path), group + 1):
            return [], self.sizes[repo, path]              # on sait déjà que ce fichier est fini : inutile de le rouvrir
        with HfFileSystem().open(f"datasets/{repo}/{path}", "rb") as f:
            table = pq.ParquetFile(f)
            groups = self.sizes[repo, path] = table.metadata.num_row_groups
            if not wrap and group >= groups:
                return [], groups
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


def piece(source, k, net, human=False, book=None):
    """Les textes du morceau numéro k d'une source. k = -1 : le morceau mis de côté pour le contrôle. `book` : le cahier de leçons."""
    if source == "lecons":
        return lesson_piece(book, k, net.exam() if hasattr(net, "exam") else None)
    if source == "monde":
        return [data.to_text(s) for s in data.held_out()] if k < 0 else world(k)
    if source == "conversations":
        name, path, group, part = ("instruct", TALKS[1], -1, 0) if k < 0 else tour(human)[k % len(tour(human))]
        if name == "instruct":
            rows = net.talk_rows(group)
        else:
            rows = net.rows(SETS[name][0], path, group, TALK_COLUMNS[name])[0]
            rows = (wild(rows) if name == "wildchat" else rows)[part * SLICE:(part + 1) * SLICE]
        leak = net.exam() if hasattr(net, "exam") else None
        return [t for t in (READ[name](row, human, leak) for row in rows) if t]
    repo, folder = UNSEEN if source == "web" and k < 0 else REPOS[source]
    files = net.files(repo, folder)
    if k < 0:                                           # web : un fichier jamais lu ; sinon le dernier groupe du dernier fichier
        rows, _ = net.rows(repo, files[-1], 0 if source == "web" else -1, CHECK_COLUMNS.get(source, COLUMNS[source]))
    else:
        path, group = files[k % len(files)], k // len(files)
        if source == "web":                             # des fichiers de tailles très différentes : un passage entier, puis le suivant
            rows, groups = net.rows(repo, path, group % ROUNDS, COLUMNS[source], wrap=False)
        else:
            rows, groups = net.rows(repo, path, group, COLUMNS[source])
        if path == files[-1] and source != "web" and group % groups == groups - 1:
            return []                                   # c'est le morceau du contrôle : l'entraînement ne le lit pas
    return [t for t in map(MAKE[source], rows) if t]


def tokens(texts):
    """Des textes (avec leurs marques <toi>, <jaris>, <fin>) -> un seul tableau de jetons."""
    ids = tok.NOW.marked(texts) if tok.NOW.words else [tok.encode(tok.MARK.sub(" ", t)) + [tok.END] for t in texts]
    return np.concatenate([np.asarray(i, np.uint16) for i in ids]) if ids else np.zeros(0, np.uint16)


_NET = None


def remote(source, k, spec, human, book=None):
    """Dans un processus à part : va chercher un morceau et le transforme en jetons, sans ralentir l'entraînement."""
    global _NET
    tok.use(spec)
    _NET = _NET or Net()
    return tokens(piece(source, k, _NET, human, book))


# ---- la réserve de jetons de chaque source

class Pool:
    """Des textes en réserve, découpés en fenêtres de la longueur que lit le modèle. Chaque fenêtre est donnée une seule fois, au hasard
    parmi celles en réserve.

    Jusqu'à 9,6 % de l'entraînement de Léo, les fenêtres étaient tirées au hasard dans une réserve de jetons, avec remise : environ un
    tiers de ce que le modèle lisait, il l'avait déjà lu quelques minutes plus tôt, et un tiers des textes téléchargés n'était jamais lu.
    """

    def __init__(self, room, context=1024):
        self.width = context + 1
        self.data = np.zeros((max(8, room // self.width), self.width), np.uint16)
        self.size, self.rest = 0, np.zeros(0, np.uint16)   # fenêtres pas encore lues ; fin du dernier morceau, trop courte pour faire une fenêtre

    def add(self, ids):
        """Range un morceau, découpé en fenêtres qui se suivent sans se chevaucher. Ce qui dépasse la place libre n'est pas gardé."""
        ids = np.concatenate([self.rest, np.asarray(ids, np.uint16)])
        whole = len(ids) // self.width * self.width
        rows = ids[:whole].reshape(-1, self.width)[:len(self.data) - self.size]
        self.data[self.size:self.size + len(rows)] = rows
        self.size, self.rest = self.size + len(rows), ids[whole:].copy()

    def hungry(self):
        """Faut-il un nouveau morceau ? Oui dès qu'elle est à moitié vide."""
        return self.size <= len(self.data) // 2

    def tokens(self):
        return self.size * self.width

    def draw(self, n, rng):
        """n fenêtres pas encore lues (moins s'il n'en reste pas assez), retirées de la réserve."""
        n = min(int(n), self.size)
        picked = rng.choice(self.size, n, replace=False) if n else np.zeros(0, np.int64)
        rows, last = self.data[picked].copy(), self.size - n
        stay = np.ones(self.size, bool)
        stay[picked] = False
        self.data[picked[picked < last]] = self.data[last:self.size][stay[last:]]      # les dernières fenêtres bouchent les trous
        self.size = last
        return rows


class Flux:
    """Donne des lots de textes à l'entraînement, et va chercher de nouveaux morceaux en arrière-plan.

    `lease(source)` donne le numéro du prochain morceau à lire. Seul, c'est un simple compteur ; à plusieurs,
    c'est le centre qui les distribue, pour que deux PC ne lisent pas les mêmes textes.
    """

    def __init__(self, folder, context, device="cpu", parts=PARTS, room=None, lease=None, net=None, human=False, book=None, planned=None, done=0):
        self.folder, self.context, self.device, self.human = Path(folder), context, device, human
        self.folder.mkdir(parents=True, exist_ok=True)
        self.parts, self.net, self.helper = dict(parts), net or Net(), None
        self.base = dict(parts)                         # le mélange sans les leçons : celui du contrôle, qui ne doit pas changer avec le cahier
        self.apart = net is None                        # avec le vrai Internet, le travail se fait dans un processus à part
        # Le cahier de leçons, s'il y en a un d'assez gros pour remplir quelques textes : sa part est prise sur la plus grosse source (les pages web).
        self.book, self.taught = (str(book) if book else None), None
        count, size = weigh(self.book) if self.book else (0, 0)
        self.planned, self.before, self.given = planned or PLAN, done, 0      # le plan, ce que le modèle en avait lu avant, et depuis
        self.most = max(self.parts, key=self.parts.get)
        if enough(size, context):
            self.parts = {**self.parts, "lecons": 0.}       # sa part se règle plus bas (pace), une fois connu ce qu'il en a déjà lu
            self.taught = dict(lecons=count, jetons=size, part=0., petit=False)
        elif count:
            self.taught = dict(lecons=count, jetons=size, part=0., petit=True)      # un cahier trop petit pour être lu : on le dit, on ne le lit pas
        parts = self.parts
        self.pools = {s: Pool((room or ROOM).get(s) or ROOM[s], context) for s in parts}
        self.cursor, self.read, self.trouble = {s: 0 for s in parts}, {s: 0 for s in parts}, ""
        self.used = {s: 0 for s in parts}               # jetons de chaque source donnés à l'entraînement (« read » compte ceux téléchargés)
        self.lease, self.lock, self.thread, self.stop = lease or self.count, threading.Lock(), None, False
        self.unseen = None
        state = self.folder / "flux.npz"
        if state.exists():
            self.restore(state)
        self.pace()

    def pace(self):
        """Règle la part des leçons : elle dépend de ce que Jaris en a déjà lu (voir share). Leur place est prise sur la plus grosse source."""
        if "lecons" in self.pools:
            part = share(self.taught["jetons"], self.planned, self.used["lecons"], self.before + self.given)
            self.parts[self.most], self.parts["lecons"], self.taught["part"] = self.base[self.most] - part, part, part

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
            ids = self.helper.apply_async(remote, (source, k, tok.NOW.spec, self.human, self.book)).get(timeout=900)
        else:
            ids = tokens(piece(source, k, self.net, self.human, self.book))
        with self.lock:
            if len(ids):
                self.pools[source].add(ids)
            self.read[source] += len(ids)
        return len(ids)

    def hungriest(self):
        need = [(p.size / len(p.data), s) for s, p in self.pools.items() if p.hungry()]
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
        """Assez de textes pour commencer : quelques fenêtres de chaque source, et un quart de chaque réserve (une réserve presque vide
        donnerait, dans le même lot, des fenêtres du même texte)."""
        return all(p.size >= min(START, max(4, len(p.data) // 4)) for p in self.pools.values())

    def wait(self, say=print, limit=1800):
        """Attend d'avoir un peu de chaque source avant de commencer."""
        self.start()
        start, told = time.time(), 0
        while not self.ready():
            if time.time() - start > limit:
                raise RuntimeError("Je n'arrive pas à télécharger les textes. " + (self.trouble or "Vérifie la connexion à Internet."))
            if time.time() - told > 10:
                told = time.time()
                say("   textes : " + ", ".join(f"{s} {p.tokens() / 1e6:.1f} M" for s, p in self.pools.items()) + " jetons"
                    + (f"  (souci : {self.trouble})" if self.trouble else ""))
            time.sleep(.5)

    # -- pour l'entraînement
    def batch(self, n, rng, part="train"):
        if part != "train":
            d = self.checks()
            rows = np.stack([d[i:i + self.context + 1] for i in rng.integers(0, len(d) - self.context - 1, n)])
        else:
            rows = self.fresh(n, rng)
        x = torch.from_numpy(rows.astype(np.int64))
        return x[:, :-1].to(self.device, non_blocking=True), x[:, 1:].to(self.device, non_blocking=True)

    def fresh(self, n, rng, limit=1800, patience=20):
        """n fenêtres jamais lues, réparties entre les sources selon leurs parts.

        Une source en retard est attendue `patience` secondes ; à sec plus longtemps, elle laisse sa place à la mieux fournie. Si toutes
        le sont (Internet coupé depuis longtemps), on attend le téléchargement plutôt que de relire les mêmes textes ; au bout de `limit`
        secondes, on le dit.
        """
        start, want = time.time(), None
        while True:
            with self.lock:
                if want is None:
                    self.pace()
                    names = [s for s in self.pools if self.parts.get(s, 0) > 0]
                    weights = np.array([self.parts[s] for s in names])
                    want = np.bincount(rng.choice(len(names), n, p=weights / weights.sum()), minlength=len(names))
                have = np.array([self.pools[s].size for s in names], np.int64)
                coming = any(h < w and self.pools[s].hungry() for s, h, w in zip(names, have, want))      # une source à court, qu'on est en train de remplir
                late = self.stop or not coming or time.time() - start > patience
                if (have >= want).all() or (late and have.sum() >= n):
                    take = np.minimum(want, have)
                    while take.sum() < n:                       # ce qu'une source n'a plus, la mieux fournie le donne
                        z = int(np.argmax(have - take))
                        take[z] += min(n - take.sum(), have[z] - take[z])
                    self.given += n * self.context
                    for name, count in zip(names, take):
                        self.used[name] += int(count) * self.context
                    return np.concatenate([self.pools[name].draw(count, rng) for name, count in zip(names, take) if count])
            if self.stop or time.time() - start > limit:
                raise RuntimeError("Il n'y a plus de textes en réserve. " + (self.trouble or "Vérifie la connexion à Internet."))
            self.start()
            time.sleep(.05)

    def controls(self, n, count=None):
        """Les textes du contrôle, par lots de n : `count` fenêtres prises à intervalles réguliers dans tout le contrôle.

        Toujours les mêmes, quelle que soit la machine. Avant, elles étaient tirées `n` à la fois : une machine à 2, 4 ou 8 textes par
        calcul ne mesurait pas sur les mêmes textes, et pour le même modèle l'erreur allait de 2,70 à 2,97 (mesuré à 9,6 %).
        """
        d = self.checks()
        starts = np.linspace(0, len(d) - self.context - 1, count or CONTROLS).astype(np.int64)
        for i in range(0, len(starts), n):
            x = torch.from_numpy(np.stack([d[j:j + self.context + 1] for j in starts[i:i + n]]).astype(np.int64))
            yield x[:, :-1].to(self.device, non_blocking=True), x[:, 1:].to(self.device, non_blocking=True)

    def checks(self, each=400_000):
        """Les textes du contrôle : un morceau de chaque source que l'entraînement ne lit jamais, dans les mêmes proportions."""
        if self.unseen is None:
            path = self.folder / "controle.npy"
            if not path.exists():
                parts = [tokens(piece(s, -1, self.net, self.human))[:int(each * share / max(self.base.values()))]
                         for s, share in self.base.items()]
                np.save(path, np.concatenate(parts))
            self.unseen = np.load(path)
        return self.unseen

    # -- reprendre plus tard
    def save(self):
        with self.lock:
            # « data » reste une suite de jetons et « at » garde ses quatre nombres : un programme d'avant sait encore relire ce fichier.
            state = {f"{s}.data": p.data[:p.size].reshape(-1) for s, p in self.pools.items()}
            state.update({f"{s}.at": np.array([p.tokens(), 0, self.cursor[s], self.read[s]]) for s, p in self.pools.items()})
            state.update({f"{s}.frais": np.array([p.width]) for s, p in self.pools.items()})        # des fenêtres de cette longueur, jamais lues
            state.update({f"{s}.reste": p.rest for s, p in self.pools.items()})
            state.update({f"{s}.servi": np.array([self.used[s]]) for s in self.pools})
            if "lecons" in self.pools:
                state["lecons.cahier"] = np.array([self.taught["lecons"], self.taught["jetons"]])
            tmp = self.folder / "flux.tmp.npz"
            np.savez(tmp, **state)
        tmp.replace(self.folder / "flux.npz")

    def restore(self, path):
        with np.load(path) as state:
            for s, p in self.pools.items():
                if f"{s}.data" in state:
                    at, debt, cursor, read = (int(v) for v in state[f"{s}.at"])
                    self.cursor[s], self.read[s] = cursor, read
                    self.used[s] = int(state[f"{s}.servi"][0]) if f"{s}.servi" in state else 0
                    if s == "lecons" and ("lecons.cahier" not in state or list(state["lecons.cahier"]) != [self.taught["lecons"], self.taught["jetons"]]):
                        continue                        # le cahier a changé depuis : sa réserve repart vide, pour lire tout de suite les nouvelles leçons
                    if f"{s}.frais" not in state or int(state[f"{s}.frais"][0]) != p.width:
                        continue                        # réserve d'avant (des jetons tirés avec remise, déjà lus pour la plupart) : elle repart vide
                    kept = state[f"{s}.data"].reshape(-1, p.width)[-len(p.data):]
                    p.data[:len(kept)], p.size = kept, len(kept)
                    p.rest = np.array(state[f"{s}.reste"], np.uint16) if f"{s}.reste" in state else p.rest


def main():
    net = Net()
    first = {name: next(k for k, spot in enumerate(tour()) if spot[0] == name) for name in SETS}       # le premier morceau de chaque jeu de conversations
    for source, k in [(s, 0) for s in PARTS if s != "conversations"] + [("conversations", k) for k in first.values()]:
        start = time.time()
        texts = piece(source, k, net)
        source = source if source != "conversations" else f"conversations, {tour()[k][0]}"
        ids = tokens(texts)
        print(f"\n=== {source} : {len(texts)} textes gardés, {len(ids) / 1e3:.0f} milliers de jetons, {time.time() - start:.1f} s")
        if texts:
            print(texts[len(texts) // 2][:600])


if __name__ == "__main__":
    main()
