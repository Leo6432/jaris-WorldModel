"""Les leçons : des questions suivies de leur réponse, écrites pour Jaris par un modèle « professeur ».

    python -m jaris.lecons cahier.jsonl                        contrôle un cahier : ce qui est gardé, jeté, et pourquoi
    python -m jaris.lecons cahier.jsonl --garder bon.jsonl     … et écrit les leçons gardées
    python -m jaris.lecons lot2.jsonl --deja lot1.jsonl        les questions déjà présentes dans un autre cahier sont jetées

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
    """Le passage d'une leçon « texte » (ce qui est entre guillemets), ou None s'il n'y en a pas."""
    found = re.search(r"«\s*(.+?)\s*»", question, re.S)
    return found.group(1) if found and len(sentences(found.group(1))) >= 2 else None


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
    if plain(q) in seen:
        return "jetée", "question déjà vue"
    from .flux import OTHERS
    if OTHERS.search(q) or OTHERS.search(a):
        return "jetée", "nomme une autre IA"
    if leaked(q + "\n" + a):
        return "jetée", "reprend une question de l'examen"
    real = kind(lesson)
    if real == "texte":
        if plain(a) == plain(IMPOSSIBLE):
            return "à relire", "dit « impossible » : vérifier que la réponse manque bien dans le texte"
        if plain(a) not in plain(passage(q)):
            return "jetée", "la réponse n'est pas mot pour mot dans le texte"
        return ("jetée", "réponse trop longue pour une réponse tirée du texte") if words(a)[1] > 25 else ("gardée", "")
    if real == "consigne":
        rules = constraints(q)
        if not rules:                                           # une consigne qu'aucune règle ne sait vérifier
            return "à relire", "consigne que le programme ne sait pas vérifier"
        failed = [name for name, ok in rules if not ok(a)]
        return ("jetée", "consigne non respectée : " + ", ".join(failed)) if failed else ("gardée", "")
    if words(a)[1] > SHORT[real]:
        return "jetée", "réponse trop longue"
    if real == "salutation" and "jaris" in plain(a) and not ASKS_NAME.search(q) and "jaris" not in plain(q):
        return "jetée", "dit son nom sans qu'on le lui demande"
    return ("à relire", "un fait : le programme ne sait pas s'il est juste") if real == "savoir" else ("gardée", "")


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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Contrôler un cahier de leçons écrit par un modèle professeur")
    ap.add_argument("cahier")
    ap.add_argument("--deja", nargs="*", default=[], help="des cahiers déjà contrôlés : leurs questions ne sont pas reprises")
    ap.add_argument("--garder", help="écrire ici les leçons gardées (et celles à relire, si --relire n'est pas donné)")
    ap.add_argument("--relire", help="écrire ici, à part, les leçons que le programme ne sait pas vérifier")
    a = ap.parse_args(argv)
    before = [x["question"] for path in a.deja for x in read(path) if isinstance(x, dict) and isinstance(x.get("question"), str)]
    done = sort(read(a.cahier), before)
    count = Counter(verdict for _, verdict, _ in done)
    print(f"{a.cahier} : {len(done)} leçons — {count['gardée']} gardées, {count['à relire']} à relire, {count['jetée']} jetées")
    for why, n in Counter(why for _, verdict, why in done if verdict == "jetée").most_common():
        print(f"   jetées, {why} : {n}")
    for lesson, verdict, why in done:
        if verdict == "jetée" and isinstance(lesson, dict):
            print(f"      ✗ {str(lesson.get('question'))[:70]!r} -> {str(lesson.get('reponse'))[:50]!r}")
    for why, n in Counter(why for _, verdict, why in done if verdict == "à relire").most_common():
        print(f"   à relire, {why} : {n}")
    write = lambda path, kept: Path(path).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in kept), encoding="utf-8")
    if a.garder:
        write(a.garder, [x for x, verdict, _ in done if verdict == "gardée" or (verdict == "à relire" and not a.relire)])
    if a.relire:
        write(a.relire, [dict(x, a_relire=why) for x, verdict, why in done if verdict == "à relire"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
