"""L'atelier : fait écrire des leçons à un modèle « professeur », des milliers de fois, et ne garde que les bonnes.

    python -m jaris.atelier --adresse http://localhost:8000/v1 --modele NOM --jetons 30000000
    python -m jaris.atelier --adresse … --modele NOM --essai 5          cinq envois seulement, pour voir ce que ça donne

Le professeur est n'importe quel modèle qui répond à l'adresse donnée dans le format « chat completions » (celui que
parlent vLLM, Ollama, llama.cpp et la plupart des services) : par exemple un modèle libre servi par vLLM sur une carte
prêtée. S'il faut une clé, elle se lit dans la variable d'environnement JARIS_CLE_PROFESSEUR, jamais dans la commande.

À chaque envoi, l'atelier demande une vingtaine de leçons d'une seule sorte, sur un thème, sous un angle et dans un
style tirés au sort (toujours les mêmes pour un même numéro d'envoi) : c'est ce qui évite que le professeur se répète.
Chaque leçon reçue passe par le correcteur (jaris/lecons.py) ; les bonnes s'ajoutent au cahier, une par ligne.
L'atelier s'arrête quand le cahier atteint le nombre de jetons demandé. Relancé, il reprend où il en était.

Jaris ne dépend pas de ce fichier pour tourner : il ne sert qu'à préparer ses textes d'entraînement.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import lecons

KEY = "JARIS_CLE_PROFESSEUR"
BATCH = 20                                        # leçons demandées par envoi
# La part de chaque sorte dans les envois. Les salutations se ressemblent vite : peu d'envois leur suffisent.
SHARE = dict(texte=.45, consigne=.33, savoir=.20, salutation=.02)
THEMES = ["la cuisine et l'alimentation", "les animaux", "les plantes et le jardin", "le corps humain et la santé", "la météo et les saisons",
          "la géographie de la France", "les pays du monde", "l'histoire de France", "l'histoire du monde", "l'espace et les planètes",
          "les calculs du quotidien", "la physique simple", "la chimie du quotidien", "les métiers", "l'école", "les transports",
          "la ville et le logement", "le sport", "la musique", "le cinéma et les livres", "l'informatique et Internet", "l'argent et les achats",
          "la famille et les amis", "les fêtes et les traditions", "l'environnement", "les inventions", "la langue française", "les voyages",
          "la mer et les océans", "les objets du quotidien"]
ANGLES = ["les débuts et les origines", "les chiffres et les mesures", "les personnes qui s'en occupent", "les lieux où ça se passe",
          "les outils et le matériel", "les étapes, dans l'ordre", "les problèmes et les pannes", "les règles et les consignes de sécurité",
          "les comparaisons entre deux choses", "ce qu'on en dit à un enfant", "ce qu'en sait un débutant", "les mots du métier",
          "une journée ordinaire", "un événement inhabituel", "les saisons et le calendrier", "les prix et les quantités",
          "les erreurs fréquentes", "les records et les extrêmes", "hier et aujourd'hui", "les petits détails pratiques"]
STYLES = ["un récit", "un article de journal", "une notice", "une lettre", "une page d'encyclopédie", "un mode d'emploi", "une annonce",
          "un compte rendu", "un courriel", "un dialogue rapporté"]
MOODS = ["le matin", "le soir", "en vouvoyant", "en tutoyant", "sur un ton familier", "sur un ton pressé", "sur un ton timide", "après une longue absence"]
RULES = dict(
    salutation="Ce sont des salutations et des débuts de discussion : bonjour, ça va, merci, au revoir, qui es-tu, que sais-tu faire. "
               "Jaris répond en une ou deux phrases, comme une personne aimable, avec des tournures variées. "
               "Il donne son nom seulement dans les leçons où on lui demande qui il est.",
    consigne="La question impose une contrainte précise, à choisir parmi : un nombre exact de phrases, un nombre exact de mots, un nombre maximal "
             "de mots, une liste à puces d'un nombre exact de points, des éléments séparés par des virgules, un tableau, une réponse tout en "
             "majuscules, un premier mot imposé entre guillemets « ». Pour une contrainte de nombre de mots, écris la réponse avec des mots simples "
             "séparés par des espaces, comme « Le chat dort sur le canapé », puis compte les mots un par un et corrige jusqu'à obtenir le compte exact.",
    texte="La question contient un passage de quatre à dix phrases entre guillemets « », puis une question sur ce passage. "
          "La réponse est un morceau du passage copié lettre pour lettre, long de un à huit mots. "
          "Dans une leçon sur quatre, la question porte sur un détail que le passage laisse de côté (un prix, une date, un nom, une couleur) : "
          "relis alors le passage en entier pour confirmer que ce détail en est absent, puis réponds « " + lecons.IMPOSSIBLE + " »",
    savoir="Chaque question est simple et porte sur un fait précis. La réponse est courte, exacte et vérifiable.")


def order(number):
    """Ce qu'on demande au professeur à l'envoi numéro `number` : toujours pareil pour un même numéro, différent d'un numéro à l'autre."""
    draw = random.Random(f"jaris atelier {number}")
    kind = draw.choices(list(SHARE), weights=list(SHARE.values()))[0]
    found = dict(numero=number, sorte=kind, theme=draw.choice(THEMES), angle=draw.choice(ANGLES))
    if kind == "texte":
        found["style"] = draw.choice(STYLES)
    if kind == "salutation":
        found = dict(numero=number, sorte=kind, ton=draw.choice(MOODS))
    return found


def prompt(work, batch=BATCH):
    """Le texte envoyé au professeur pour cet envoi."""
    lines = [f"Écris {batch} leçons de la sorte \"{work['sorte']}\" pour entraîner un petit assistant francophone appelé Jaris.",
             "Chaque leçon est une question d'un utilisateur suivie de la réponse idéale de Jaris, tout en français."]
    if "theme" in work:
        lines.append(f"Thème : {work['theme']}. Angle : {work['angle']}.")
    if "style" in work:
        lines.append(f"Chaque passage est écrit comme {work['style']}.")
    if "ton" in work:
        lines.append(f"Les utilisateurs écrivent {work['ton']}.")
    lines += [RULES[work["sorte"]],
              "Chaque question est différente des autres. Varie le tutoiement et le vouvoiement, la longueur des questions et les formulations.",
              "Format de sortie : une leçon par ligne, en JSON, avec exactement ces trois champs :",
              json.dumps(dict(type=work["sorte"], question="...", reponse="..."), ensure_ascii=False),
              f"Écris seulement les {batch} lignes JSON."]
    return "\n".join(lines)


def harvest(text):
    """Les leçons d'une réponse du professeur : une par ligne. Ce qui n'est pas une ligne de JSON est laissé de côté."""
    found = []
    for line in text.split("\n"):
        line = line.strip().rstrip(",")
        if line.startswith("{") and line.endswith("}"):
            try:
                found.append(json.loads(line))
            except ValueError:
                pass
    return found


def call(address, model, text, key=None, heat=.9, wait=300):
    """Envoie une demande au professeur. Renvoie (sa réponse, jetons lus, jetons écrits) ; les comptes valent 0 s'il ne les donne pas."""
    body = json.dumps(dict(model=model, messages=[dict(role="user", content=text)], temperature=heat, max_tokens=4096)).encode()
    head = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    request = urllib.request.Request(address.rstrip("/") + "/chat/completions", body, head)
    with urllib.request.urlopen(request, timeout=wait) as answer:
        got = json.loads(answer.read())
    usage = got.get("usage") or {}
    return got["choices"][0]["message"]["content"], int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)


def size(lesson, count):
    """Le nombre de jetons d'une leçon pour Jaris : sa question, sa réponse et les marques de tour de parole."""
    return count(lesson["question"]) + count(lesson["reponse"]) + 3


def counter():
    """Compte les jetons comme Jaris (son vocabulaire) ; à défaut, à peu près, d'après le nombre de caractères."""
    try:
        from . import grand, tokenizer as tok
        pieces = tok.Pieces(Path(grand.WORDS).read_text(encoding="utf-8"))      # un tokenizer à part : celui du programme n'est pas changé
        return lambda text: len(pieces.encode(text))
    except Exception:
        return lambda text: max(1, round(len(text) / 4.7))


def run(ask, out, target, start=0, trial=None, workers=8, count=None, say=print, clock=time.time, state=None):
    """Remplit le cahier `out` jusqu'à `target` jetons, en appelant `ask(texte)` -> (réponse, lus, écrits) autant de fois qu'il faut.

    Reprend un cahier déjà commencé : ses questions ne sont pas reprises, et les envois repartent du numéro noté dans `state`.
    Renvoie le bilan : envois, leçons reçues, gardées, à relire, jetées (et pourquoi), jetons du cahier, jetons lus et écrits par le professeur.
    """
    out, count = Path(out), count or counter()
    state = Path(state) if state else out.with_name(out.name + ".etat.json")
    try:
        memo = json.loads(state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        memo = {}
    kept = [x for x in lecons.read(out) if isinstance(x, dict)] if out.exists() else []
    seen = {lecons.plain(x["question"]) for x in kept}
    bill = dict(envois=0, recues=0, gardees=0, a_relire=0, jetees=0, pourquoi={}, jetons=sum(size(x, count) for x in kept), lus=0, ecrits=0, pannes=0)
    number, began, told = max(start, int(memo.get("suivant", 0))), clock(), clock()
    limit = None if trial is None else number + trial
    out.parent.mkdir(parents=True, exist_ok=True)

    def work(n):
        return n, ask(prompt(order(n)))

    with ThreadPoolExecutor(workers) as pool, open(out, "a", encoding="utf-8") as book:
        waiting = set()
        while True:
            while len(waiting) < workers and bill["jetons"] < target and (limit is None or number < limit):
                waiting.add(pool.submit(work, number))
                number += 1
            if not waiting:
                break
            done = next(as_completed(waiting))
            waiting.discard(done)
            bill["envois"] += 1
            try:
                n, (text, read, written) = done.result()
            except Exception as e:                           # une panne du professeur : on le dit, on continue ; trop de pannes de suite, on s'arrête
                bill["pannes"] += 1
                say(f"   envoi raté ({type(e).__name__}: {str(e)[:120]})")
                if bill["pannes"] >= 20 and bill["pannes"] > bill["envois"] // 2:
                    say("Trop d'envois ratés : j'arrête. Le cahier garde ce qui est déjà écrit.")
                    for other in waiting:
                        other.cancel()
                    break
                continue
            bill["lus"], bill["ecrits"] = bill["lus"] + read, bill["ecrits"] + written
            for lesson in harvest(text):
                bill["recues"] += 1
                verdict, why = lecons.check(lesson, seen)
                if verdict == "jetée":
                    bill["jetees"] += 1
                    bill["pourquoi"][why] = bill["pourquoi"].get(why, 0) + 1
                    continue
                seen.add(lecons.plain(lesson["question"]))
                lesson = dict(type=lecons.kind(lesson), question=lesson["question"], reponse=lesson["reponse"], **({"a_relire": why} if verdict == "à relire" else {}))
                book.write(json.dumps(lesson, ensure_ascii=False) + "\n")
                bill["gardees" if verdict == "gardée" else "a_relire"] += 1
                bill["jetons"] += size(lesson, count)
            book.flush()
            state.write_text(json.dumps(dict(suivant=number - len(waiting))), encoding="utf-8")       # les envois encore en route seront refaits
            if clock() - told >= 30:
                told = clock()
                speed = bill["jetons"] / max(1e-9, clock() - began)
                left = (target - bill["jetons"]) / speed if speed > 0 else None
                say(f"   {bill['envois']} envois · {bill['gardees'] + bill['a_relire']} leçons gardées · {bill['jetons']:,} jetons sur {target:,}".replace(",", " ")
                    + (f" · reste environ {left / 3600:.1f} h" if left and left > 5400 else f" · reste environ {left / 60:.0f} min" if left else ""))
    return bill


def main(argv=None):
    ap = argparse.ArgumentParser(description="Faire écrire des leçons pour Jaris par un modèle professeur")
    ap.add_argument("--adresse", required=True, help="l'adresse du professeur, par exemple http://localhost:8000/v1")
    ap.add_argument("--modele", required=True, help="le nom du modèle à cette adresse")
    ap.add_argument("--sortie", default="cahier.jsonl", help="le cahier à remplir (une leçon par ligne)")
    ap.add_argument("--jetons", type=int, default=30_000_000, help="s'arrêter quand le cahier atteint ce nombre de jetons de Jaris")
    ap.add_argument("--essai", type=int, help="seulement ce nombre d'envois, pour voir ce que ça donne")
    ap.add_argument("--ensemble", type=int, default=8, help="envois faits en même temps")
    a = ap.parse_args(argv)
    key = os.environ.get(KEY)
    bill = run(lambda text: call(a.adresse, a.modele, text, key), a.sortie, a.jetons, trial=a.essai, workers=a.ensemble)
    got = bill["gardees"] + bill["a_relire"]
    print(f"{a.sortie} : {bill['envois']} envois, {bill['recues']} leçons reçues — {bill['gardees']} gardées, {bill['a_relire']} à relire, {bill['jetees']} jetées")
    for why, n in sorted(bill["pourquoi"].items(), key=lambda x: -x[1]):
        print(f"   jetées, {why} : {n}")
    print(f"Le cahier fait {bill['jetons']:,} jetons de Jaris.".replace(",", " ") + (f" Le professeur a lu {bill['lus']:,} jetons et en a écrit {bill['ecrits']:,}.".replace(",", " ") if bill["ecrits"] else ""))
    if got and bill["recues"]:
        print(f"Il garde {100 * got / bill['recues']:.0f} % de ce que le professeur écrit.")
    return 0 if got else 1


if __name__ == "__main__":
    sys.exit(main())
