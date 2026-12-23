# Jaris

Un petit **world model créé de zéro** : au départ, ses poids sont tirés au hasard. Il ne contient
aucun modèle fait par quelqu'un d'autre.

Son monde, c'est un mini-Python. Jaris :

1. **parle** un peu français ;
2. **écrit** de petits programmes quand on lui en demande ;
3. **imagine**, ligne par ligne, ce qu'un programme va faire et afficher.

Ensuite le vrai Python lance le programme, et la page montre si Jaris avait bien imaginé, et à
quelle ligne il s'est trompé.

Tout tourne sur ton ordinateur, sans internet.

## L'essayer

```bash
pip install -r requirements.txt
```

```bash
python chat.py
```

## L'entraîner toi-même

```bash
python -m jaris.train --minutes 50
```

```bash
python -m jaris.evaluate models/jaris.pt
```

L'entraînement fabrique ses exemples tout seul : il invente des programmes, les exécute pour de
vrai, et le modèle apprend à deviner la suite. `--reprendre models/jaris.pt` continue un
entraînement.

| `--taille` | Paramètres | Pour |
|---|---|---|
| `mini` (par défaut) | 2,7 millions | un processeur |
| `petit` | 14 millions | une carte graphique |
| `moyen` | 85 millions | une carte graphique, plusieurs heures |

Seule la taille `mini` a été entraînée et testée.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `jaris/world.py` | le mini-Python : exécute un programme pas à pas, invente des programmes |
| `jaris/data.py` | les exemples : exécutions, demandes de programmes, phrases en français |
| `jaris/tokenizer.py` | transforme le texte en jetons (un par caractère) |
| `jaris/model.py` | le réseau de neurones (un transformer) |
| `jaris/train.py` | l'entraînement |
| `jaris/evaluate.py` | la note, sur des exemples jamais vus |
| `chat.py`, `web/` | la page de discussion |
| `tests/` | `python -m pytest -q` |

## Ce que Jaris ne sait pas faire

- Son Python est minuscule : nombres entiers jusqu'à 999, textes, listes, `for`, `while`, `if`,
  `print`, `len`, `append`. Pas de fonctions, pas de `import`.
- Il connaît une trentaine de sortes de demandes. Hors de ça, il répond qu'il ne sait pas, ou il
  se trompe.
- Il répond à un message à la fois, sans mémoire de la discussion.

<!--NOTE-->
