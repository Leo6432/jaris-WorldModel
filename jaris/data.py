"""Les exemples d'entraînement de Jaris, fabriqués à la volée.

Quatre sortes :
  monde    un programme -> ce qui se passe ligne par ligne, puis ce qu'il affiche (le world model)
  code     une demande en français -> un petit programme
  parle    quelques phrases de discussion
  inconnu  une question hors sujet -> « je ne sais pas encore »
"""
import json
import random
import unicodedata
from pathlib import Path

from . import tokenizer as tok
from .world import WORDS, accept, make_program, word

CONTROL = Path(__file__).with_name("controle.json")
ASK = ["Que va afficher ce programme ?", "Qu'affiche ce programme ?", "Que fait ce programme ?", "Que fait ce code ?",
       "Simule ce programme.", "Exécute ce programme dans ta tête.", "Quel est le résultat de ce code ?",
       "Qu'est-ce que ça affiche ?", "Imagine ce que ce programme affiche.", "Ça affiche quoi ?", ""]
PREFIX = ["Écris un programme qui", "Fais un programme qui", "Code un programme qui", "Écris un code qui",
          "Écris un programme Python qui", "Peux-tu écrire un programme qui", "Je veux un programme qui",
          "Fais-moi un programme qui", "Crée un programme qui", "Donne-moi un programme qui"]
YOU_FORM = {"fait ": "fais ", "écrit ": "écris ", "dit ": "dis ", "met ": "mets "}     # « qui fait » -> « Fais »


def numbers(r, lo=2, hi=6):
    return [r.randint(1, 30) if r.random() < .8 else r.randint(31, 99) for _ in range(r.randint(lo, hi))]


def f_sum(r):
    n = r.randint(2, 12)
    return ["calcule la somme des nombres de 1 à {n}", "additionne les nombres de 1 à {n}", "fait la somme des entiers de 1 à {n}"], \
        dict(n=n), f"total = 0\nfor i in range(1, {n + 1}):\n    total += i\nprint(total)"


def f_factorial(r):
    n = r.randint(2, 6)
    return ["calcule la factorielle de {n}", "calcule {n} factorielle", "multiplie les nombres de 1 à {n}"], \
        dict(n=n), f"f = 1\nfor i in range(1, {n + 1}):\n    f = f * i\nprint(f)"


def f_table(r):
    k = r.randint(2, 9)
    return ["affiche la table de multiplication de {k}", "affiche la table de {k}", "écrit la table de multiplication de {k}"], \
        dict(k=k), f"for i in range(1, 11):\n    print(i * {k})"


def f_count(r):
    a = r.randint(0, 9)
    b = a + r.randint(2, 9)
    return ["compte de {a} à {b}", "affiche les nombres de {a} à {b}", "affiche tous les entiers de {a} à {b}"], \
        dict(a=a, b=b), f"for i in range({a}, {b + 1}):\n    print(i)"


def f_countdown(r):
    n = r.randint(3, 10)
    return ["fait un compte à rebours à partir de {n}", "fait un compte à rebours depuis {n}", "compte de {n} à 1 puis affiche Décollage"], \
        dict(n=n), f"n = {n}\nwhile n > 0:\n    print(n)\n    n -= 1\nprint('Décollage !')"


def f_even(r):
    n, odd = r.randint(4, 18), r.random() < .4
    kind = "impairs" if odd else "pairs"
    return [f"affiche les nombres {kind} jusqu'à {{n}}", f"affiche les nombres {kind} de {int(odd)} à {{n}}",
            f"donne tous les nombres {kind} jusqu'à {{n}}"], dict(n=n), f"for i in range({int(odd)}, {n + 1}, 2):\n    print(i)"


def f_parity(r):
    n = r.randint(0, 99)
    return ["dit si {n} est pair ou impair", "vérifie si {n} est pair", "teste si {n} est pair ou impair"], \
        dict(n=n), f"n = {n}\nif n % 2 == 0:\n    print('pair')\nelse:\n    print('impair')"


def f_bigger(r):
    a, b = r.randint(0, 99), r.randint(0, 99)
    return ["affiche le plus grand nombre entre {a} et {b}", "compare {a} et {b} et affiche le plus grand", "trouve le maximum entre {a} et {b}"], \
        dict(a=a, b=b), f"a = {a}\nb = {b}\nif a > b:\n    print(a)\nelse:\n    print(b)"


def f_max(r):
    t, small = numbers(r, 2, 6), r.random() < .4
    what, sign = ("petit", "<") if small else ("grand", ">")
    return [f"trouve le plus {what} nombre de la liste {{t}}", f"affiche le plus {what} élément de la liste {{t}}",
            f"cherche le plus {what} nombre dans {{t}}"], dict(t=t), \
        f"t = {t}\nm = t[0]\nfor v in t:\n    if v {sign} m:\n        m = v\nprint(m)"


def f_sum_list(r):
    t = numbers(r)
    return ["calcule la somme de la liste {t}", "additionne les nombres de la liste {t}", "fait le total de la liste {t}"], \
        dict(t=t), f"t = {t}\ntotal = 0\nfor v in t:\n    total += v\nprint(total)"


def f_mean(r):
    t = numbers(r)
    return ["calcule la moyenne entière de la liste {t}", "calcule la moyenne arrondie en dessous de la liste {t}"], \
        dict(t=t), f"t = {t}\ntotal = 0\nfor v in t:\n    total += v\nm = total // len(t)\nprint(m)"


def f_count_even(r):
    t = numbers(r)
    return ["compte les nombres pairs de la liste {t}", "dit combien de nombres pairs il y a dans la liste {t}"], \
        dict(t=t), f"t = {t}\nn = 0\nfor v in t:\n    if v % 2 == 0:\n        n += 1\nprint(n)"


def f_double(r):
    t = numbers(r, 2, 5)
    return ["double chaque nombre de la liste {t}", "multiplie par 2 chaque élément de la liste {t}"], \
        dict(t=t), f"t = {t}\nr = []\nfor v in t:\n    d = v * 2\n    r.append(d)\nprint(r)"


def f_vowels(r):
    w = word(r)
    return ["compte les voyelles dans le mot {w}", "compte les voyelles du mot {w}", "dit combien de voyelles il y a dans le mot {w}"], \
        dict(w=w), f"mot = {w!r}\nn = 0\nfor c in mot:\n    if c in 'aeiouy':\n        n += 1\nprint(n)"


def f_reverse(r):
    w = word(r)
    return ["inverse le mot {w}", "écrit le mot {w} à l'envers", "retourne le mot {w}"], \
        dict(w=w), f"mot = {w!r}\nr = ''\nfor c in mot:\n    r = c + r\nprint(r)"


def f_length(r):
    w = word(r)
    return ["affiche la longueur du mot {w}", "compte les lettres du mot {w}", "dit combien de lettres il y a dans le mot {w}"], \
        dict(w=w), f"mot = {w!r}\nprint(len(mot))"


def f_repeat(r):
    w, n = word(r), r.randint(2, 6)
    return ["affiche {n} fois le mot {w}", "répète {n} fois le mot {w}", "écrit {n} fois le mot {w}"], \
        dict(w=w, n=n), f"for i in range({n}):\n    print({w!r})"


def f_squares(r):
    n = r.randint(2, 9)
    return ["affiche les carrés des nombres de 1 à {n}", "calcule le carré de chaque nombre de 1 à {n}"], \
        dict(n=n), f"for i in range(1, {n + 1}):\n    print(i * i)"


def f_fibonacci(r):
    n = r.randint(3, 8)
    return ["affiche les {n} premiers nombres de Fibonacci", "donne les {n} premiers termes de la suite de Fibonacci",
            "calcule les {n} premiers nombres de la suite de Fibonacci"], dict(n=n), \
        f"a = 0\nb = 1\nfor i in range({n}):\n    print(a)\n    c = a + b\n    a = b\n    b = c"


def f_power(r):
    n = r.randint(1, 9)
    return ["calcule 2 puissance {n}", "calcule 2 à la puissance {n}", "multiplie 2 par lui-même {n} fois"], \
        dict(n=n), f"p = 1\nfor i in range({n}):\n    p = p * 2\nprint(p)"


def f_calc(r):
    a, sign = r.randint(0, 99), r.choice("+-*")
    b = r.randint(0, 9) if sign == "*" else r.randint(0, a) if sign == "-" else r.randint(0, 99)
    name = r.choice({"+": ["+", "plus"], "-": ["-", "moins"], "*": ["*", "x", "fois"]}[sign])
    return ["calcule {a} {o} {b}", "affiche le résultat de {a} {o} {b}", "dit combien font {a} {o} {b}"], \
        dict(a=a, b=b, o=name), f"print({a} {sign} {b})"


def f_multiples(r):
    k, n = r.randint(2, 5), r.randint(4, 10)
    return ["affiche les multiples de {k} jusqu'à {n}", "trouve les multiples de {k} entre 1 et {n}"], \
        dict(k=k, n=n), f"for i in range(1, {n + 1}):\n    if i % {k} == 0:\n        print(i)"


def f_divisors(r):
    n = r.randint(2, 10)
    return ["affiche les diviseurs de {n}", "trouve tous les diviseurs de {n}", "cherche les diviseurs de {n}"], \
        dict(n=n), f"for i in range(1, {n + 1}):\n    if {n} % i == 0:\n        print(i)"


def f_hello(r):
    w = r.choice(["Bonjour", "Salut", "Coucou", "Hello", "Bonjour tout le monde", "Bravo", "Bonne nuit"] + WORDS[:8])
    return ["affiche {w}", "écrit {w}", "dit {w}", "affiche le message {w}"], dict(w=w), f"print({w!r})"


def f_triangle(r):
    n = r.randint(2, 7)
    return ["dessine un triangle d'étoiles de hauteur {n}", "affiche un triangle de {n} lignes avec des étoiles",
            "fait un triangle d'étoiles de {n} lignes"], dict(n=n), f"for i in range(1, {n + 1}):\n    print('*' * i)"


def f_join(r):
    a, b = word(r), word(r)
    return ["colle les mots {a} et {b}", "assemble les mots {a} et {b}", "met bout à bout les mots {a} et {b}"], \
        dict(a=a, b=b), f"a = {a!r}\nb = {b!r}\nprint(a + b)"


FAMILIES = [f_sum, f_factorial, f_table, f_count, f_countdown, f_even, f_parity, f_bigger, f_max, f_sum_list, f_mean,
            f_count_even, f_double, f_vowels, f_reverse, f_length, f_repeat, f_squares, f_fibonacci, f_power, f_calc,
            f_multiples, f_divisors, f_hello, f_triangle, f_join]

TALK = [
    (["Salut", "Bonjour", "Coucou", "Hello", "Salut Jaris", "Bonjour Jaris", "Yo", "Bonsoir", "Salut !", "Bonjour !"],
     "Salut ! Je suis Jaris. Demande-moi un petit programme Python, ou montre-m'en un : je te dirai ce qu'il affiche."),
    (["Qui es-tu ?", "Tu es qui ?", "Comment tu t'appelles ?", "Quel est ton nom ?", "C'est quoi ton nom ?", "Présente-toi"],
     "Je m'appelle Jaris. Je suis un petit world model créé de zéro : j'imagine ce que font des programmes Python."),
    (["Que sais-tu faire ?", "Tu sais faire quoi ?", "À quoi tu sers ?", "Qu'est-ce que tu sais faire ?", "Aide", "Aide-moi",
      "Comment ça marche ?", "Tu peux faire quoi ?"],
     "Je sais écrire des petits programmes Python et imaginer ce qu'ils affichent, ligne par ligne. "
     "Essaie : « Écris un programme qui affiche la table de 7 »."),
    (["Merci", "Merci beaucoup", "Merci Jaris", "Super merci", "Top, merci", "Merci !"], "Avec plaisir !"),
    (["Au revoir", "Bye", "À plus", "À bientôt", "Bonne nuit", "À demain", "Ciao"], "À bientôt !"),
    (["Ça va ?", "Comment ça va ?", "Tu vas bien ?", "Comment vas-tu ?", "Ça roule ?"], "Ça va bien, merci ! Tu veux un petit programme ?"),
    (["Qui t'a créé ?", "Qui t'a fabriqué ?", "Tu viens d'où ?", "Qui est ton créateur ?", "Comment tu as été créé ?"],
     "J'ai été entraîné de zéro, en regardant des milliers de petits programmes Python s'exécuter."),
    (["C'est quoi un world model ?", "Qu'est-ce qu'un world model ?", "Un world model c'est quoi ?", "Explique world model"],
     "Un world model imagine ce qui va se passer avant de le faire. Moi, j'imagine ce qu'un programme va afficher avant de le lancer."),
    (["Tu es intelligent ?", "Es-tu intelligent ?", "Tu es fort ?", "Tu es une IA ?"],
     "Je suis une toute petite IA. Je connais seulement un mini-Python, et je me trompe encore."),
    (["Bravo", "Bien joué", "Trop fort", "Génial", "Cool", "Super", "Bien"], "Merci !"),
    (["Tu t'es trompé", "C'est faux", "Faux", "Mauvaise réponse", "Non c'est pas ça", "Tu as tort"],
     "Désolé ! Je me trompe encore. Le bon résultat est celui de la vraie exécution."),
    (["Tu parles français ?", "Tu parles quelle langue ?", "Parles-tu français ?"], "Oui, je parle un peu français, et je lis le Python."),
]
DONT_KNOW = "Je ne sais pas encore répondre à ça. Je suis tout petit : je sais écrire des petits programmes Python et imaginer ce qu'ils affichent."
CANT_CODE = "Je ne sais pas encore écrire ce programme. Demande-moi par exemple une somme, une table de multiplication ou un compte à rebours."
THINGS = ("la France|le Japon|les chats|la Lune|le Soleil|la musique|le football|les dinosaures|la mer|les volcans|Paris|"
          "les robots|la pluie|le chocolat|les étoiles|la guerre|l'argent|l'école|les maths|l'histoire|la cuisine|Mars|"
          "les avions|internet|les jeux vidéo|le cinéma|la politique|la santé|le sport|les voitures|l'amour|le temps").split("|")
QUESTIONS = ["Quelle est la capitale de {x} ?", "Parle-moi de {x}", "Que penses-tu de {x} ?", "Explique-moi {x}",
             "Raconte une histoire sur {x}", "C'est quoi {x} ?", "Tu connais {x} ?", "Donne-moi des infos sur {x}",
             "Écris un poème sur {x}", "Pourquoi {x} ?", "Quel temps fait-il ?", "Quelle heure est-il ?", "Raconte une blague",
             "Qui a gagné le match ?", "Traduis bonjour en anglais", "Quel est le sens de la vie ?", "Tu as quel âge ?",
             "Fais mes devoirs", "Résume ce texte", "Qui est le président ?", "Chante une chanson", "Tu aimes {x} ?"]
HARD_CODE = ["trie une liste", "lit un fichier", "ouvre une page web", "fait un jeu de Snake", "se connecte à internet",
             "envoie un mail", "dessine une image", "joue de la musique", "pirate un compte", "crée un site web",
             "résout une équation", "trace un graphique", "télécharge une vidéo", "fait un chatbot", "calcule pi",
             "trouve les nombres premiers", "joue aux échecs", "traduit un texte", "crée une base de données", "parle avec {x}"]


def messy(r, text):
    """Les gens écrivent sans majuscules, sans accents, sans point : le modèle doit comprendre quand même."""
    if r.random() < .3:
        text = text.lower()
    if r.random() < .25:
        text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return text


def request(r):
    """Une demande de programme : (question, phrase de réponse, code)."""
    while True:
        forms, p, code = r.choice(FAMILIES)(r)
        if accept(code):
            break
    if "w" in p and r.random() < .5:                                   # le mot est parfois entre guillemets
        q = r.choice(['"{}"', "'{}'", "« {} »"])
        forms = [f.replace("{w}", q.format("{w}")) for f in forms]
    form = messy(r, r.choice(forms))
    if r.random() < .65:
        pre = messy(r, r.choice(PREFIX))
        text = f"{pre} {form}" + (" ?" if pre.lower().startswith("peux") else r.choice([".", ".", "", " stp", " s'il te plaît"]))
    else:
        for a, b in YOU_FORM.items():
            form = b + form[len(a):] if form.startswith(a) else form
        text = form[0].upper() + form[1:] + r.choice(["", ".", " stp"]) if r.random() < .7 else form
    return text.format(**p), f"Voici un programme qui {forms[0].format(**p)} :", code


def sample(r):
    """Un exemple au hasard : dict(kind, question, code, answer, answer_code)."""
    k = r.random()
    if k < .72:
        if r.random() < .35:
            code = request(r)[2]
            lines, out = accept(code)
        else:
            code, lines, out = make_program(r)
        return dict(kind="monde", question=messy(r, r.choice(ASK)), code=code,
                    answer="\n".join(lines) + "\nSortie :\n" + out, answer_code=None)
    if k < .92:
        q, a, code = request(r)
        return dict(kind="code", question=q, code=None, answer=a, answer_code=code)
    if k < .96:
        asks, a = r.choice(TALK)
        return dict(kind="parle", question=messy(r, r.choice(asks)), code=None, answer=a, answer_code=None)
    if r.random() < .6:
        return dict(kind="inconnu", question=messy(r, r.choice(QUESTIONS).format(x=r.choice(THINGS))), code=None,
                    answer=DONT_KNOW, answer_code=None)
    q = f"{r.choice(PREFIX)} {r.choice(HARD_CODE).format(x=r.choice(THINGS))}"
    return dict(kind="inconnu", question=messy(r, q), code=None, answer=CANT_CODE, answer_code=None)


def to_ids(s):
    """Un exemple en jetons. Renvoie (jetons, position où commence la réponse de Jaris)."""
    ids = tok.dialog(s["question"], s["code"])
    start = len(ids)
    ids += tok.encode(s["answer"])
    if s["answer_code"]:
        ids += tok.block(s["answer_code"])
    return ids + [tok.END], start


def to_text(s):
    """Le même exemple, écrit en texte avec ses marques, pour le corpus de la version 2."""
    code = f"\n```python\n{tok.numbered(s['code'])}\n```" if s["code"] else ""
    answer = tok.plain(s["answer"]) + (f"\n```python\n{s['answer_code']}\n```" if s["answer_code"] else "")
    return f"<toi>{tok.plain(s['question'])}{code}<jaris>{answer}<fin>"


def held_out():
    """Le contrôle : 600 exemples mis de côté, que l'entraînement ne voit jamais.

    Ils sont figés dans controle.json : toutes les versions sont notées sur les mêmes.
    """
    return json.loads(CONTROL.read_text(encoding="utf-8"))


def make_control(n=600, seed=987_654):
    """À lancer une seule fois : tire les exemples du contrôle et les écrit dans controle.json."""
    r = random.Random(seed)
    CONTROL.write_text(json.dumps([sample(r) for _ in range(n)], ensure_ascii=False, indent=0), encoding="utf-8")
