"""Les leçons : des questions suivies de leur réponse, écrites pour Jaris par un modèle « professeur ».

    python -m jaris.lecons cahier.jsonl                        contrôle un cahier : ce qui est gardé, jeté, et pourquoi
    python -m jaris.lecons cahier.jsonl --garder bon.jsonl     … et écrit les leçons gardées
    python -m jaris.lecons lot2.jsonl --deja lot1.jsonl        les questions déjà présentes dans un autre cahier sont jetées
    python -m jaris.lecons cahier.txt --envoyer                … et donne les leçons gardées à lire à Jaris : rangées à côté du grand
                                                               modèle et gardées en ligne, son prochain entraînement les lira

Un cahier est un fichier d'une leçon par ligne : {"type": "consigne", "question": "…", "reponse": "…"}.
Quatre sortes de leçons : « salutation », « consigne » (une contrainte à respecter à la lettre), « texte » (répondre
avec les mots exacts d'un passage, ou dire que c'est impossible) et « savoir » (une réponse courte et exacte).

Un professeur se trompe. Sur les deux premiers cahiers d'essai (94 leçons), une consigne sur sept n'était pas respectée
(« en exactement six mots » : sept mots), une réponse disait « impossible » alors qu'elle était dans le texte, et six
questions revenaient mot pour mot d'un cahier à l'autre. Or une leçon fausse apprend le contraire de ce qu'on veut.
Tout ce qui se vérifie par programme l'est donc ici ; ce qui ne se vérifie pas est compté à part, pour une relecture.
Jaris ne dépend pas de ce fichier pour tourner : il ne sert qu'à préparer ses textes d'entraînement.
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

KINDS = ("salutation", "consigne", "texte", "savoir")
SHOWN = 12                                        # leçons jetées montrées en exemple
RETHROWN = "relue : fausse ou douteuse"
IMPOSSIBLE = "Impossible de répondre avec ce texte."
SHORT = dict(salutation=40, savoir=40)            # mots au plus dans la réponse de ces leçons
NUMBERS = {w: n for n, w in enumerate("zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
                                      "dix-sept dix-huit dix-neuf vingt".split())} | {"une": 1}
N = r"(\d+|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")"
BLIND = False                                     # vrai quand les questions de l'examen n'ont pas pu être lues
ASKS_NAME = re.compile(r"qui (es|êtes)[- ]|tu es qui|t['’]appelles|vous appelez|ton nom|votre nom|pr[ée]sente[sz]?[- ]", re.I)


def number(word):
    return int(word) if word.isdigit() else NUMBERS[word.lower()]


def plain(text):
    """Un texte ramené à l'essentiel pour comparer : minuscules, sans accents, apostrophes et espaces unifiés."""
    text = unicodedata.normalize("NFKD", text.replace("’", "'").replace("\u00a0", " ").replace("\u202f", " ")).lower()
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip()


def words(text):
    """Le nombre de mots d'un texte, compté de deux façons : « l'eau » pour un mot, puis pour deux. Renvoie (le moins, le plus)."""
    text = text.replace("’", "'")
    return len(re.findall(r"[^\W_]+(?:['-][^\W_]+)*", text)), len(re.findall(r"[^\W_]+", text))


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?…])\s+", text.strip()) if re.search(r"[^\W_]", s)]


def passage(question):
    """Le passage d'une leçon « texte » : le plus long morceau entre guillemets, s'il fait au moins deux phrases. Sinon None.

    Un passage cite parfois un mot entre guillemets, et la question aussi (« que signifie « Antiquité tardive » ? ») : on suit donc
    les guillemets qui s'ouvrent et se ferment, et on garde le morceau le plus long.
    """
    spans, depth, start = [], 0, 0
    for i, c in enumerate(question):
        if c == "«":
            start, depth = (i + 1 if depth == 0 else start), depth + 1
        elif c == "»" and depth:
            depth -= 1
            if depth == 0:
                spans.append(question[start:i].strip())
    best = max(spans, key=len, default="")
    return best if len(sentences(best)) >= 2 else None


def asked(question):
    """Vrai si une leçon « texte » pose bien une question sur son passage. Vu dans les premiers vrais cahiers : une leçon « texte » sur
    trente s'arrêtait à « Lis cette notice : « … » », sans rien demander. Une question a un « ? », ou une consigne d'au moins six mots."""
    first, last = question.find("«"), question.rfind("»")
    around = question[:first] + " " + question[last + 1:] if 0 <= first < last else question
    return "?" in around or len(re.findall(r"[^\W_]+", around)) >= 6


def constraints(question):
    """Les contraintes d'une consigne qu'un programme sait vérifier : [(nom, fonction(réponse) -> vrai si respectée)]."""
    q, found = question.replace("’", "'"), []

    def add(name, ok):
        found.append((name, ok))

    for m in re.finditer(rf"exactement {N} mots|phrase de {N} mots|en {N} mots\b", q, re.I):
        n = number(next(g for g in m.groups() if g))
        add(f"{n} mots", lambda a, n=n: words(a) == (n, n))              # juste des deux façons de compter, sinon c'est discutable
    for m in re.finditer(rf"moins de {N} mots", q, re.I):
        n = number(m.group(1))
        add(f"moins de {n} mots", lambda a, n=n: words(a)[1] < n)
    for m in re.finditer(rf"(?:au plus|au maximum|maximum) {N} mots", q, re.I):
        n = number(m.group(1))
        add(f"au plus {n} mots", lambda a, n=n: words(a)[1] <= n)
    for m in re.finditer(rf"(?:exactement |en ){N} phrases?\b", q, re.I):
        n = number(m.group(1))
        add(f"{n} phrases", lambda a, n=n: len(sentences(a)) == n)
    if re.search(r"une seule phrase", q, re.I):
        add("une seule phrase", lambda a: len(sentences(a)) == 1)
    if re.search(r"majuscules", q, re.I):
        add("en majuscules", lambda a: a == a.upper() and any(c.isalpha() for c in a))
    for m in re.finditer(r"commen[cç](?:e|ez|ant)[^«]{0,40}«\s*(.+?)\s*»", q, re.I):
        add(f"commence par « {m.group(1)} »", lambda a, start=m.group(1): plain(a).startswith(plain(start)))
    rows = lambda a: [line.strip() for line in a.split("\n") if line.strip()]
    for m in re.finditer(rf"{N} (?:points|[ée]l[ée]ments num[ée]rot[ée]s|puces)|liste (?:à puces )?de {N}", q, re.I):
        n = number(next(g for g in m.groups() if g))
        add(f"liste de {n}", lambda a, n=n: len(rows(a)) == n and all(re.match(r"([-•*]|\d+[.)])\s", r) for r in rows(a)))
    if re.search(r"liste à puces", q, re.I):
        m = re.search(rf"exactement {N}\b", q, re.I)
        if m:
            add(f"{number(m.group(1))} puces", lambda a, n=number(m.group(1)): len(rows(a)) == n and all(re.match(r"[-•*]\s", r) for r in rows(a)))
    m = re.search(rf"exactement {N} [^.:?!]*séparés par des virgules|{N} [ée]l[ée]ments séparés par des virgules", q, re.I)
    if m:
        n = number(next(g for g in m.groups() if g))
        add(f"{n} éléments séparés par des virgules", lambda a, n=n: len([x for x in a.split(",") if x.strip()]) == n)
    m = re.search(rf"exactement {N} [^.:?!]*chacun sur une ligne", q, re.I)
    if m:
        add(f"{number(m.group(1))} lignes", lambda a, n=number(m.group(1)): len(rows(a)) == n)
    if re.search(r"tableau", q, re.I):
        add("un tableau", lambda a: len([r for r in rows(a) if r.startswith("|") and r.endswith("|")]) >= 3)
    return found


def kind(lesson):
    """La vraie sorte d'une leçon : un professeur range parfois une consigne parmi les salutations."""
    if passage(lesson["question"]):
        return "texte"
    if constraints(lesson["question"]):
        return "consigne"
    return lesson["type"]


def leaked(text):
    """Vrai si ce texte reprend une question de l'examen de Jaris (jaris/examen.py) : il fausserait sa note.

    Les questions de l'examen se téléchargent : sans Internet, ce contrôle est sauté, et le programme le dit une fois.
    """
    global BLIND
    if BLIND:
        return False
    try:
        from .examen import seen_in
        return seen_in(text)
    except Exception as e:
        BLIND = True
        print(f"Attention : je n'ai pas pu lire les questions de l'examen ({type(e).__name__}). Ce contrôle-là est sauté.", file=sys.stderr)
        return False


def check(lesson, seen=()):
    """Contrôle une leçon. Renvoie (verdict, raison) : « gardée », « à relire » (rien de faux, mais pas vérifiable) ou « jetée »."""
    if not isinstance(lesson, dict) or lesson.get("type") not in KINDS:
        return "jetée", "sorte inconnue"
    q, a = lesson.get("question"), lesson.get("reponse")
    if not (isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip()):
        return "jetée", "question ou réponse vide"
    if lesson.get("verifie") is False:                          # quelqu'un l'a relue : fausse, ou trop douteuse pour être apprise
        return "jetée", RETHROWN
    if plain(q) in seen:
        return "jetée", "question déjà vue"
    from .flux import OTHERS
    if OTHERS.search(q) or OTHERS.search(a):
        return "jetée", "nomme une autre IA"
    if leaked(q + "\n" + a):
        return "jetée", "reprend une question de l'examen"
    real, checked = kind(lesson), lesson.get("verifie") is True      # « verifie » : quelqu'un a relu cette leçon et la tient pour juste
    if real == "texte":
        if not passage(q):
            return "jetée", "le passage n'est pas entre guillemets « »"
        if not asked(q):
            return "jetée", "aucune question n'est posée sur le texte"
        if plain(a) == plain(IMPOSSIBLE):
            return ("gardée", "") if checked else ("à relire", "dit « impossible » : vérifier que la réponse manque bien dans le texte")
        if plain(a) not in plain(passage(q)):
            return "jetée", "la réponse n'est pas mot pour mot dans le texte"
        return ("jetée", "réponse trop longue pour une réponse tirée du texte") if words(a)[1] > 25 else ("gardée", "")
    if real == "consigne":
        rules = constraints(q)
        if not rules:                                           # une consigne qu'aucune règle ne sait vérifier
            return ("gardée", "") if checked else ("à relire", "consigne que le programme ne sait pas vérifier")
        failed = [name for name, ok in rules if not ok(a)]
        return ("jetée", "consigne non respectée : " + ", ".join(failed)) if failed else ("gardée", "")
    if words(a)[1] > SHORT[real]:
        return "jetée", "réponse trop longue"
    if real == "salutation" and "jaris" in plain(a) and not ASKS_NAME.search(q) and "jaris" not in plain(q):
        return "jetée", "dit son nom sans qu'on le lui demande"
    return ("à relire", "un fait : le programme ne sait pas s'il est juste") if real == "savoir" and not checked else ("gardée", "")


def read(path):
    """Les leçons d'un cahier, même collé à la main depuis une discussion : seules les lignes qui commencent par une accolade
    comptent (le reste est du bavardage autour), et une leçon illisible, coupée par exemple, devient None."""
    out = []
    for line in Path(path).read_text(encoding="utf-8-sig").split("\n"):       # « -sig » : le Bloc-notes de Windows marque parfois le début du fichier
        line = line.strip().rstrip(",")
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append(None)
    return out


def sort(lessons, before=()):
    """Contrôle un cahier entier. Renvoie les leçons annotées : [(leçon, verdict, raison)], sans doublon de question."""
    seen, out = {plain(q) for q in before}, []
    for lesson in lessons:
        verdict, why = check(lesson, seen)
        if verdict != "jetée":
            seen.add(plain(lesson["question"]))
            lesson = dict(lesson, type=kind(lesson))
        out.append((lesson, verdict, why))
    return out


def ready(lesson, verdict):
    """Vrai si Jaris peut lire cette leçon : le programme l'a vérifiée, ou c'est un fait simple (les 22 des cahiers d'essai étaient tous justes).

    Les autres « à relire » attendent : un « impossible de répondre » sur neuf était faux dans les cahiers d'essai, et une leçon fausse
    apprend le contraire de ce qu'on veut.
    """
    return verdict == "gardée" or (verdict == "à relire" and kind(lesson) == "savoir")


def merged(*books):
    """Plusieurs cahiers en un seul, sans deux fois la même question : la première venue reste."""
    seen, out = set(), []
    for lesson in (x for book in books for x in book):
        if isinstance(lesson, dict) and isinstance(lesson.get("question"), str) and isinstance(lesson.get("reponse"), str) and plain(lesson["question"]) not in seen:
            seen.add(plain(lesson["question"]))
            out.append({name: lesson[name] for name in ("type", "question", "reponse", "a_relire") if name in lesson})
    return out


def gather(done, home, relay=None, weigh=None):
    """Donne à lire à Jaris les leçons d'un cahier contrôlé : elles rejoignent celles déjà rangées à côté du grand modèle (et celles
    gardées en ligne, si `relay` est donné), puis le tout est renvoyé en ligne, avec un résumé pour le tableau de bord.

    `weigh(cahier)` donne ses jetons. Renvoie (leçons prêtes, dont nouvelles, en attente, jetons des leçons prêtes).
    """
    import os
    import tempfile
    from .versions import ASIDE, BOOK, NOTE
    home = Path(home)
    home.mkdir(parents=True, exist_ok=True)
    stored = lambda folder, name: read(Path(folder) / name) if (Path(folder) / name).is_file() else []
    book, aside = stored(home, BOOK), stored(home, ASIDE)
    if relay:                                                   # une autre machine a pu en envoyer d'autres : rien ne se perd
        with tempfile.TemporaryDirectory() as far:
            relay.lessons(far)
            book, aside = book + stored(far, BOOK), aside + stored(far, ASIDE)
    old = len(merged(book))
    book = merged(book, [x for x, verdict, _ in done if ready(x, verdict)])
    known = {plain(x["question"]) for x in book}
    gone = {plain(x["question"]) for x, verdict, why in done if verdict == "jetée" and why == RETHROWN}       # relues et jugées fausses : elles n'attendent plus
    aside = [x for x in merged(aside, [dict(x, a_relire=why) for x, verdict, why in done if verdict == "à relire" and not ready(x, verdict)])
             if plain(x["question"]) not in known | gone]
    for name, lessons in ((BOOK, book), (ASIDE, aside)):
        (home / (name + ".part")).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lessons), encoding="utf-8")
        os.replace(home / (name + ".part"), home / name)
    size = weigh(home / BOOK) if weigh else 0
    (home / NOTE).write_text(json.dumps(dict(lecons=len(book), jetons=size, attente=len(aside))), encoding="utf-8")
    if relay:
        relay.teach(home)
    return len(book), len(book) - old, len(aside), size


def main(argv=None, relay=None):
    ap = argparse.ArgumentParser(description="Contrôler un cahier de leçons écrit par un modèle professeur")
    ap.add_argument("cahier")
    ap.add_argument("--deja", nargs="*", default=[], help="des cahiers déjà contrôlés : leurs questions ne sont pas reprises")
    ap.add_argument("--garder", help="écrire ici les leçons gardées (et celles à relire, si --relire n'est pas donné)")
    ap.add_argument("--relire", help="écrire ici, à part, les leçons que le programme ne sait pas vérifier")
    ap.add_argument("--envoyer", action="store_true", help="donner les leçons gardées à lire à Jaris : rangées à côté du grand modèle et gardées en ligne")
    ap.add_argument("--local", help="avec --envoyer : le dossier du grand modèle sur cette machine (par défaut : JarisModele)")
    ap.add_argument("--depot", help="avec --envoyer : le dépôt privé où les garder en ligne (par défaut : celui du relais, jaris/relais.py)")
    a = ap.parse_args(argv)
    before = [x["question"] for path in a.deja for x in read(path) if isinstance(x, dict) and isinstance(x.get("question"), str)]
    done = sort(read(a.cahier), before)
    count = Counter(verdict for _, verdict, _ in done)
    print(f"{a.cahier} : {len(done)} leçons — {count['gardée']} gardées, {count['à relire']} à relire, {count['jetée']} jetées")
    for why, n in Counter(why for _, verdict, why in done if verdict == "jetée").most_common():
        print(f"   jetées, {why} : {n}")
    thrown = [lesson for lesson, verdict, _ in done if verdict == "jetée" and isinstance(lesson, dict)]
    for lesson in thrown[:SHOWN]:
        print(f"      - {str(lesson.get('question'))[:70]!r} -> {str(lesson.get('reponse'))[:50]!r}")
    if len(thrown) > SHOWN:
        print(f"      … et {len(thrown) - SHOWN} autres")
    for why, n in Counter(why for _, verdict, why in done if verdict == "à relire").most_common():
        print(f"   à relire, {why} : {n}")
    write = lambda path, kept: Path(path).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept), encoding="utf-8")
    if a.garder:
        write(a.garder, [x for x, verdict, _ in done if verdict == "gardée" or (verdict == "à relire" and not a.relire)])
    if a.relire:
        write(a.relire, [dict(x, a_relire=why) for x, verdict, why in done if verdict == "à relire"])
    if a.envoyer:
        from . import flux, tokenizer as tok
        from .grand import WORDS
        from .relais import REPO, Relay
        from .versions import GRAND
        home, fr = Path(a.local or GRAND), lambda n: f"{n:,}".replace(",", " ")
        relay = relay or Relay(a.depot or REPO, say=lambda line: None)
        offline = relay.missing()
        pieces = tok.Pieces(Path(WORDS).read_text(encoding="utf-8"))       # un tokenizer à part : celui du programme n'est pas changé
        weigh = lambda book: flux.weigh(book, words=pieces)[1]
        try:
            total, new, waiting, size = gather(done, home, None if offline else relay, weigh)
        except Exception as e:                                  # pas d'Internet à cet instant : les leçons sont au moins rangées sur cette machine
            offline = f"L'envoi en ligne n'a pas marché ({type(e).__name__})."
            total, new, waiting, size = gather(done, home, None, weigh)
        try:
            planned = int(json.loads((home / "commun.suivi.json").read_text(encoding="utf-8"))["prevu_jetons"])
        except (OSError, ValueError, KeyError, TypeError):
            planned = flux.PLAN
        print(f"Leçons prêtes pour Jaris : {fr(total)} (environ {fr(size)} jetons), dont {fr(new)} nouvelles.")
        if waiting:
            print(f"En attente d'une vérification, pas encore lues : {fr(waiting)}.")
        where = "Elles sont gardées en ligne" if not offline else f"{offline} Les leçons sont rangées sur cette machine seulement"
        if flux.enough(size):
            print(where + (" : le prochain entraînement, sur le PC ou sur une carte prêtée, les lira tout seul." if not offline else
                           " : l'entraînement d'ici les lira, pas celui d'une autre machine."))
            print(f"Jaris lira d'abord le cahier {flux.FAST} fois de suite ({100 * flux.share(size, planned):.2f} % de sa lecture pendant ce temps), "
                  f"puis le relira de loin en loin, jusqu'à {flux.REREADS} fois en tout.")
        else:
            print(where + ".")
            print(f"Le cahier est encore trop petit pour être lu ({fr(size)} jetons) : il en faut au moins 8 200, soit à peu près 250 leçons.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
