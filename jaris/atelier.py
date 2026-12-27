"""L'atelier : fait écrire des leçons à un modèle « professeur », des milliers de fois, et ne garde que les bonnes.

    python -m jaris.atelier --adresse http://localhost:8000/v1 --modele NOM --jetons 30000000
    python -m jaris.atelier --adresse … --modele NOM --essai 5          cinq envois seulement, pour voir ce que ça donne
    python -m jaris.atelier --adresse … --modele NOM --essai 5 --reglage service_tier=flex --prix 0.05,0.25
    python -m jaris.atelier --adresse … --modele NOM --relire           fait relire par le professeur les « impossible de répondre » du cahier

Le professeur est n'importe quel modèle qui répond à l'adresse donnée dans le format « chat completions » (celui que
parlent vLLM, Ollama, llama.cpp et la plupart des services) : un modèle libre servi par vLLM sur une carte prêtée, ou
un service payant. S'il faut une clé, l'atelier la demande au clavier sans l'afficher, ou la lit dans la variable
d'environnement JARIS_CLE_PROFESSEUR ; elle ne s'écrit jamais dans la commande. `--reglage nom=valeur` ajoute un
réglage propre au service (un palier de prix, un effort de réflexion) ; `--prix` donne son tarif pour chiffrer le coût.

À chaque envoi, l'atelier demande une vingtaine de leçons d'une seule sorte, sur un thème, sous un angle, avec des
lettres, des prénoms ou des nombres tirés au sort (toujours les mêmes pour un même numéro d'envoi) : c'est ce qui
évite que le professeur se répète. Chaque leçon reçue passe par le correcteur (jaris/lecons.py) ; les bonnes
s'ajoutent au cahier, une par ligne. L'atelier s'arrête quand le cahier atteint le nombre de jetons demandé, ou de
lui-même quand le professeur se répète trop pour que ça vaille la peine. Relancé, il reprend où il en était.

Jaris ne dépend pas de ce fichier pour tourner : il ne sert qu'à préparer ses textes d'entraînement.
"""
import argparse
import getpass
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import lecons
from .versions import GRAND

KEY = "JARIS_CLE_PROFESSEUR"
BOOK = GRAND / "cahier.jsonl"                     # hors du dossier du programme : le retélécharger n'efface pas le cahier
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
LETTERS = "ABCDEFGHIJLMNOPRSTV"
NAMES = ["Léa", "Hugo", "Inès", "Karim", "Chloé", "Malik", "Jeanne", "Tom", "Aïcha", "Louis", "Nora", "Paul", "Sofia", "Yanis", "Emma", "Lucas",
         "Fatou", "Jules", "Clara", "Mehdi", "Alice", "Noé", "Lina", "Adam", "Rose", "Enzo", "Maya", "Théo", "Zoé", "Samir", "Anna", "Rémi",
         "Élise", "Omar", "Camille", "Victor", "Awa", "Basile", "Lou", "Marius"]
MOMENTS = ["en commençant sa journée", "avant un examen", "après une longue journée de travail", "un jour de pluie", "pendant une pause",
           "en rentrant de vacances", "tard dans la nuit", "un jour de fête", "en découvrant l'assistant pour la première fois",
           "après avoir reçu une bonne nouvelle", "en étant de mauvaise humeur", "en étant pressé par le temps", "un dimanche matin",
           "avant de partir en voyage", "en revenant après quelques semaines"]
MOODS = ["le matin", "le soir", "en vouvoyant", "en tutoyant", "sur un ton familier", "sur un ton pressé", "sur un ton timide", "après une longue absence"]
RULES = dict(
    salutation="Ce sont des salutations et des débuts de discussion : bonjour, ça va, merci, au revoir, qui es-tu, que sais-tu faire. "
               "Jaris répond en une ou deux phrases, comme une personne aimable, avec des tournures variées. "
               "Il donne son nom seulement dans les leçons où on lui demande qui il est.",
    # Les tournures que le correcteur sait vérifier (lecons.constraints) : dans les premiers vrais cahiers, une consigne dite autrement restait en attente.
    consigne="La question impose une contrainte précise, écrite avec l'une de ces tournures, où N est un nombre : « Réponds en exactement N mots. », "
             "« Réponds en moins de N mots. », « Réponds en exactement N phrases. », « Réponds en une seule phrase. », « Réponds tout en majuscules. », "
             "« Commence ta réponse par « Demain ». » (ou un autre mot entre guillemets), « Réponds sous forme d'une liste de N points. » (chaque point "
             "sur sa ligne, précédé d'un tiret), « Donne exactement N éléments séparés par des virgules. », « Présente la réponse dans un tableau. » "
             "(un tableau Markdown avec une ligne d'en-tête). Pour une contrainte de nombre de mots, écris la réponse avec des mots simples "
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
    if kind == "salutation":
        return dict(numero=number, sorte=kind, ton=draw.choice(MOODS), moment=draw.choice(MOMENTS), prenoms=draw.sample(NAMES, 3))
    found = dict(numero=number, sorte=kind, theme=draw.choice(THEMES), angle=draw.choice(ANGLES), lettres=sorted(draw.sample(LETTERS, 3)))
    if kind == "texte":
        found.update(style=draw.choice(STYLES), prenoms=draw.sample(NAMES, 3))
    if kind == "consigne":
        found["nombres"] = sorted(draw.sample(range(2, 13), 3))
    return found


def prompt(work, batch=BATCH):
    """Le texte envoyé au professeur pour cet envoi."""
    lines = [f"Écris {batch} leçons de la sorte \"{work['sorte']}\" pour entraîner un petit assistant francophone appelé Jaris.",
             "Chaque leçon est une question d'un utilisateur suivie de la réponse idéale de Jaris, tout en français."]
    if "theme" in work:
        lines.append(f"Thème : {work['theme']}. Angle : {work['angle']}.")
        lines.append(f"Chaque leçon porte sur un sujet différent du thème, dont le nom commence par l'une de ces lettres : {', '.join(work['lettres'])}.")
    if "style" in work:
        lines.append(f"Chaque passage est écrit comme {work['style']}. Prénoms à donner aux personnes : {', '.join(work['prenoms'])}.")
    if "nombres" in work:
        lines.append(f"Pour les contraintes de nombre, utilise ces nombres : {', '.join(map(str, work['nombres']))}.")
    if "ton" in work:
        lines.append(f"Les utilisateurs écrivent {work['ton']}, {work['moment']}. Certains donnent leur prénom : {', '.join(work['prenoms'])}.")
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


class Refused(Exception):
    """Le professeur refuse, et recommencer n'y changerait rien : la clé, le crédit, le nom du modèle ou un réglage."""


def problem(error):
    """Ce que dit un refus du professeur : (son message, le réglage en cause, son code), vides s'il ne dit rien de lisible."""
    try:
        said = json.loads(error.read() or b"{}")
        said = said.get("error", said) if isinstance(said, dict) else {}
        said = dict(message=said) if isinstance(said, str) else said
        return str(said.get("message") or ""), str(said.get("param") or ""), str(said.get("code") or said.get("type") or "")
    except Exception:
        return "", "", ""


def pause(after, attempt):
    """Les secondes à attendre avant de rappeler un professeur débordé : ce qu'il demande, sinon de plus en plus longtemps."""
    try:
        return min(120.0, max(1.0, float(after)))
    except (TypeError, ValueError):
        return min(60.0, 5.0 * 2 ** attempt)


class Teacher:
    """Un professeur : un modèle joint à une adresse au format « chat completions ».

    Il s'adapte au service : certains appellent la limite d'écriture « max_completion_tokens », d'autres n'acceptent
    que leur propre température ; il l'apprend au premier refus. Un service débordé (429, 5xx, coupure) est rappelé
    après une attente. Une clé refusée, un compte sans crédit ou un modèle inconnu arrêtent tout, avec la raison.
    """

    def __init__(self, address, model, key=None, extra=None, heat=.9, most=8192, wait=900, tries=6, sleep=time.sleep):
        self.url, self.model, self.key, self.extra = address.rstrip("/") + "/chat/completions", model, key, dict(extra or {})
        self.limit, self.heat, self.most, self.wait, self.tries, self.sleep = "max_tokens", heat, most, wait, tries, sleep
        self.cut = self.thought = 0                   # réponses coupées avant la fin ; jetons de réflexion (comptés parmi les jetons écrits)
        self.lock = threading.Lock()

    def body(self, text):
        body = {"model": self.model, "messages": [dict(role="user", content=text)], self.limit: self.most}
        if self.heat is not None:
            body["temperature"] = self.heat
        return {**body, **self.extra}

    def adapt(self, body, param, said):
        """Vrai si le refus vient d'un réglage que ce service écrit autrement : la demande peut repartir."""
        if "max_tokens" in body and "max_tokens" not in self.extra and (param == "max_tokens" or "max_completion_tokens" in said):
            self.limit = "max_completion_tokens"
            return True
        if "temperature" in body and "temperature" not in self.extra and (param == "temperature" or "temperature" in said):
            self.heat = None
            return True
        return False

    def ask(self, text):
        """Envoie une demande. Renvoie (la réponse, jetons lus, jetons écrits) ; les comptes valent 0 si le service ne les donne pas."""
        last = None
        for attempt in range(self.tries):
            body = self.body(text)
            head = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, json.dumps(body).encode(), head), timeout=self.wait) as answer:
                    got = json.loads(answer.read())
            except urllib.error.HTTPError as e:
                status, (said, param, code), after = e.code, problem(e), e.headers.get("Retry-After") if e.headers else None
                if status == 400 and self.adapt(body, param, said):
                    continue
                if status in (401, 403):
                    raise Refused("le professeur n'accepte pas la clé") from None
                if status == 404:
                    raise Refused(f"le modèle « {self.model} » n'existe pas à cette adresse") from None
                if status == 429 and "quota" in (code + " " + said).lower():
                    raise Refused("le compte du professeur n'a plus de crédit") from None
                if status in (400, 422):
                    raise Refused(f"le professeur refuse la demande ({said[:200] or status})") from None
                last = RuntimeError(f"le professeur répond {status} {said[:120]}".strip())
                if status != 429 and status < 500:
                    raise last from None
                if attempt + 1 < self.tries:
                    self.sleep(pause(after, attempt))
                continue
            except (OSError, ValueError) as e:              # une coupure, une attente dépassée, une réponse illisible
                last = e
                if attempt + 1 < self.tries:
                    self.sleep(pause(None, attempt))
                continue
            choice, usage = (got.get("choices") or [{}])[0], got.get("usage") or {}
            with self.lock:
                self.cut += choice.get("finish_reason") == "length"
                self.thought += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            return (choice.get("message") or {}).get("content") or "", int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        raise last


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


def run(ask, out, target, start=0, trial=None, workers=8, count=None, say=print, clock=time.time, state=None, window=200, floor=.25, minutes=None):
    """Remplit le cahier `out` jusqu'à `target` jetons, en appelant `ask(texte)` -> (réponse, lus, écrits) autant de fois qu'il faut.

    Reprend un cahier déjà commencé : ses questions ne sont pas reprises, et les envois repartent du numéro noté dans `state`.
    `minutes` : ne plus rien envoyer passé ce temps (le cahier se reprend au prochain lancement).
    S'arrête de lui-même, en disant pourquoi (`arret`), quand le professeur refuse, tombe en panne, ou quand moins de `floor`
    des leçons des `window` derniers envois sont gardées : il se répète, et chaque envoi de plus coûterait pour presque rien.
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
    bill = dict(envois=0, recues=0, gardees=0, a_relire=0, jetees=0, pourquoi={}, jetons=sum(size(x, count) for x in kept), lus=0, ecrits=0, pannes=0,
                secondes=0.0, arret=None)
    bill["avant"] = bill["jetons"]
    number, began, told, recent = max(start, int(memo.get("suivant", 0))), clock(), clock(), deque(maxlen=window)
    limit, late = (None if trial is None else number + trial), (None if minutes is None else began + 60 * minutes)
    out.parent.mkdir(parents=True, exist_ok=True)

    def work(n):
        return n, ask(prompt(order(n)))

    with ThreadPoolExecutor(workers) as pool, open(out, "a", encoding="utf-8") as book:
        waiting = set()
        while True:
            while len(waiting) < workers and bill["jetons"] < target and (limit is None or number < limit) and (late is None or clock() < late):
                waiting.add(pool.submit(work, number))
                number += 1
            if not waiting:
                break
            done = next(as_completed(waiting))
            waiting.discard(done)
            bill["envois"] += 1
            text = None
            try:
                n, (text, read, written) = done.result()
            except Refused as e:                             # la clé, le crédit, le nom du modèle : recommencer n'y changerait rien
                bill["arret"] = str(e)
            except Exception as e:                           # une panne du professeur : on le dit, on continue ; trop de pannes, on s'arrête
                bill["pannes"] += 1
                say(f"   envoi raté ({type(e).__name__}: {str(e)[:120]})")
                if bill["pannes"] >= 20 and bill["pannes"] > bill["envois"] // 2:
                    bill["arret"] = "trop d'envois ratés"
            if text is None:
                if bill["arret"]:
                    break
                continue
            bill["lus"], bill["ecrits"] = bill["lus"] + read, bill["ecrits"] + written
            lessons, before = harvest(text), bill["gardees"] + bill["a_relire"]
            for lesson in lessons:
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
            recent.append((len(lessons), bill["gardees"] + bill["a_relire"] - before))
            if len(recent) == window and sum(k for _, k in recent) < floor * max(1, sum(r for r, _ in recent)):
                bill["arret"] = f"le professeur se répète ou se trompe trop (moins de {100 * floor:.0f} % de leçons gardées sur les {window} derniers envois)"
                break
            if clock() - told >= 30:
                told = clock()
                speed = bill["jetons"] / max(1e-9, clock() - began)
                left = (target - bill["jetons"]) / speed if speed > 0 else None
                say(f"   {bill['envois']} envois · {bill['gardees'] + bill['a_relire']} leçons gardées sur {bill['recues']} reçues · {fr(bill['jetons'])} jetons sur {fr(target)}"
                    + (f" · reste environ {fr(left / 3600, 1)} h" if left and left > 5400 else f" · reste environ {left / 60:.0f} min" if left else ""))
        for other in waiting:                                # après un arrêt : les envois pas encore partis ne partent pas
            other.cancel()
    if bill["arret"]:
        say(f"J'arrête : {bill['arret']}. Le cahier garde ce qui est déjà écrit.")
    bill["secondes"] = clock() - began
    return bill


DOUBT = "dit « impossible »"                      # le début de la raison que donne le correcteur à ces leçons-là
JUDGED = 20                                       # leçons relues par envoi


def review_prompt(lessons):
    """Le texte envoyé au professeur pour relire des leçons « impossible de répondre » : pour chacune, le passage donne-t-il la réponse ?"""
    lines = ["Voici des exercices de lecture numérotés. Chacun contient un passage entre guillemets « » et une question sur ce passage.",
             "Pour chaque exercice, cherche dans le passage la réponse à la question, puis donne ton verdict :",
             '- "oui" : le passage donne la réponse, mot pour mot ou de façon évidente ;',
             '- "non" : cette information est absente du passage ;',
             '- "doute" : la question est ambiguë ou incomplète, ou le passage y répond à moitié.',
             "Format de sortie : une ligne JSON par exercice, dans l'ordre, avec exactement ces champs :",
             '{"n": 1, "verdict": "non", "preuve": "les mots du passage qui répondent, ou rien"}', ""]
    return "\n".join(lines + [f"Exercice {i} : {x['question']}" for i, x in enumerate(lessons, 1)])


def verdicts(text, count):
    """Les verdicts d'une relecture : {numéro: "oui" | "non" | "doute"}, pour les numéros de 1 à `count` seulement."""
    found = {}
    for row in harvest(text):
        if isinstance(row, dict) and isinstance(row.get("n"), int) and 1 <= row["n"] <= count and row.get("verdict") in ("oui", "non", "doute"):
            found[row["n"]] = row["verdict"]
    return found


def review(ask, out, workers=8, batch=JUDGED, say=print):
    """Fait relire par le professeur les leçons « impossible de répondre » du cahier `out` que personne n'a encore relues.

    Le correcteur ne sait pas les juger, et le professeur se trompe en les écrivant : dans les premiers vrais cahiers, la réponse était
    dans le texte une fois sur neuf. Relue, la leçon porte « verifie » : vrai si le passage ne donne pas la réponse (elle sera lue par
    Jaris), faux s'il la donne ou en cas de doute (elle sera jetée). Sans verdict, elle attend la prochaine relecture.
    Renvoie le bilan : relues, justes, fausses, douteuses, sans verdict, jetons lus et écrits par le professeur.
    """
    out = Path(out)
    rows = lecons.read(out) if out.exists() else []
    todo = [i for i, x in enumerate(rows) if isinstance(x, dict) and str(x.get("a_relire", "")).startswith(DOUBT) and "verifie" not in x]
    bill = dict(relues=0, justes=0, fausses=0, douteuses=0, sans_verdict=0, lus=0, ecrits=0, arret=None)
    groups = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def work(group):
        return group, ask(review_prompt([rows[i] for i in group]))

    with ThreadPoolExecutor(workers) as pool:
        for done in as_completed([pool.submit(work, group) for group in groups]):
            try:
                group, (text, read, written) = done.result()
            except Refused as e:
                bill["arret"] = str(e)
                continue
            except Exception as e:                           # une panne : ces leçons-là attendront la prochaine relecture
                say(f"   relecture ratée ({type(e).__name__}: {str(e)[:120]})")
                continue
            bill["lus"], bill["ecrits"] = bill["lus"] + read, bill["ecrits"] + written
            said = verdicts(text, len(group))
            for n, i in enumerate(group, 1):
                if n not in said:
                    bill["sans_verdict"] += 1
                    continue
                rows[i] = dict(rows[i], verifie=said[n] == "non")
                bill["relues"] += 1
                bill[{"non": "justes", "oui": "fausses", "doute": "douteuses"}[said[n]]] += 1
    if bill["relues"]:
        out.with_name(out.name + ".part").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows if isinstance(x, dict)), encoding="utf-8")
        os.replace(out.with_name(out.name + ".part"), out)
    if bill["arret"]:
        say(f"J'arrête : {bill['arret']}.")
    return bill


def fr(number, decimals=0):
    """Un nombre écrit à la française : 1 234 567, ou 34,7 avec une décimale."""
    return f"{number:,.{decimals}f}".replace(",", " ").replace(".", ",")


def money(dollars):
    """Une somme en dollars : au centime, ou au dixième de centime quand elle est toute petite."""
    return fr(dollars, 2 if dollars >= 1 else 3) + " $"


def setting(text):
    """Un réglage « nom=valeur » de la commande : la valeur se lit comme un nombre ou vrai/faux quand c'en est un, sinon comme du texte."""
    name, equals, value = text.partition("=")
    if not equals or not name.strip():
        raise argparse.ArgumentTypeError("un réglage s'écrit nom=valeur, par exemple service_tier=flex")
    try:
        return name.strip(), json.loads(value)
    except ValueError:
        return name.strip(), value


def prices(text):
    """Le tarif du professeur, « LU,ÉCRIT » : des dollars par million de jetons lus, puis écrits."""
    try:
        read, written = (float(x) for x in text.split(","))
        return read, written
    except ValueError:
        raise argparse.ArgumentTypeError("le prix s'écrit LU,ÉCRIT en dollars par million de jetons, par exemple 0.05,0.25") from None


def local(address):
    """Vrai si le professeur tourne sur cette machine : il ne demande alors pas de clé."""
    return urllib.parse.urlsplit(address).hostname in ("localhost", "127.0.0.1", "::1")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Faire écrire des leçons pour Jaris par un modèle professeur")
    ap.add_argument("--adresse", required=True, help="l'adresse du professeur, par exemple http://localhost:8000/v1")
    ap.add_argument("--modele", required=True, help="le nom du modèle à cette adresse")
    ap.add_argument("--sortie", default=str(BOOK), help="le cahier à remplir, une leçon par ligne (par défaut : cahier.jsonl dans le dossier JarisModele)")
    ap.add_argument("--jetons", type=int, default=30_000_000, help="s'arrêter quand le cahier atteint ce nombre de jetons de Jaris")
    ap.add_argument("--essai", type=int, help="seulement ce nombre d'envois, pour voir ce que ça donne")
    ap.add_argument("--ensemble", type=int, default=8, help="envois faits en même temps")
    ap.add_argument("--minutes", type=float, help="s'arrêter après ce temps ; relancé, l'atelier reprend où il en était")
    ap.add_argument("--reglage", type=setting, action="append", default=[], metavar="NOM=VALEUR",
                    help="un réglage propre au service du professeur, par exemple service_tier=flex ; peut se répéter")
    ap.add_argument("--prix", type=prices, metavar="LU,ÉCRIT", help="le tarif du professeur en dollars par million de jetons, pour chiffrer le coût")
    ap.add_argument("--relire", action="store_true", help="au lieu d'écrire des leçons : faire relire par le professeur les « impossible de répondre » du cahier")
    a = ap.parse_args(argv)
    key = os.environ.get(KEY)
    if not key and not local(a.adresse) and sys.stdin.isatty():
        key = getpass.getpass("Colle la clé du professeur, puis appuie sur Entrée (rien ne s'affiche, c'est normal) : ").strip() or None
    teacher = Teacher(a.adresse, a.modele, key, dict(a.reglage))
    print(f"Professeur : {a.modele}" + "".join(f", {name}={value}" for name, value in a.reglage) + f". Cahier : {a.sortie}.", flush=True)
    cost = (lambda read, written: (read * a.prix[0] + written * a.prix[1]) / 1e6) if a.prix else None
    if a.relire:
        bill = review(teacher.ask, a.sortie, workers=a.ensemble)
        print(f"{a.sortie} : {bill['relues']} leçons « impossible de répondre » relues — {bill['justes']} justes, {bill['fausses']} fausses, {bill['douteuses']} douteuses"
              + (f" ; {bill['sans_verdict']} sans verdict, à relire plus tard" if bill["sans_verdict"] else "") + ".")
        if bill["ecrits"]:
            print(f"Le professeur a lu {fr(bill['lus'])} jetons et en a écrit {fr(bill['ecrits'])}" + (f" : environ {money(cost(bill['lus'], bill['ecrits']))}." if cost else "."))
        return 0 if bill["relues"] or not bill["arret"] else 1
    bill = run(teacher.ask, a.sortie, a.jetons, trial=a.essai, workers=a.ensemble, minutes=a.minutes)
    got = bill["gardees"] + bill["a_relire"]
    print(f"{a.sortie} : {bill['envois']} envois, {bill['recues']} leçons reçues — {bill['gardees']} gardées, {bill['a_relire']} à relire, {bill['jetees']} jetées")
    for why, n in sorted(bill["pourquoi"].items(), key=lambda x: -x[1]):
        print(f"   jetées, {why} : {n}")
    print(f"Le cahier fait {fr(bill['jetons'])} jetons de Jaris.")
    if bill["ecrits"]:
        print(f"Le professeur a lu {fr(bill['lus'])} jetons et en a écrit {fr(bill['ecrits'])}" + (f", dont {fr(teacher.thought)} de réflexion" if teacher.thought else "")
              + (f" : environ {money(cost(bill['lus'], bill['ecrits']))}." if cost else "."))
    if teacher.cut:
        print(f"{teacher.cut} réponses ont été coupées avant la fin : le professeur a atteint sa limite d'écriture.")
    if got and bill["recues"]:
        print(f"Il garde {100 * got / bill['recues']:.0f} % de ce que le professeur écrit.")
    gained = bill["jetons"] - bill["avant"]
    if gained > 0 and bill["jetons"] < a.jetons:                 # ce qu'il faudrait pour finir, au rythme de ces envois
        times = (a.jetons - bill["jetons"]) / gained
        print(f"Pour finir le cahier ({fr(a.jetons)} jetons), il faudrait encore environ {fr(times * bill['envois'])} envois et {fr(times * bill['secondes'] / 3600, 1)} h"
              + (f", soit environ {money(cost(times * bill['lus'], times * bill['ecrits']))}" if cost and bill["ecrits"] else "")
              + ", si le professeur se répète aussi peu qu'ici.")
    return 0 if got else 1


if __name__ == "__main__":
    sys.exit(main())
