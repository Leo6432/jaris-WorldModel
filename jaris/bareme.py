"""L'examen officiel, sur le papier : ses tests, ses poids, les modèles de comparaison, et de quoi estimer sa durée.

Rien ici ne fait passer l'examen (c'est jaris/official.py, qui a besoin de lm-evaluation-harness) : ce fichier ne dépend
de rien, pour que le tableau de bord (studio.py) puisse le lire sur un PC où l'examen n'est pas encore installé.
"""
import json
import os
import shutil
from pathlib import Path

from .versions import MODELS

QUICK = 100                                       # questions par test dans l'examen rapide
# FrenchBench sans 5 de ses 18 tests : ARC est compté dans « raisonner », les 2 tests de perplexité ne donnent pas
# une note sur 100, et les 2 tests de résumé (orangesum) ne se chargent plus avec les versions récentes de `datasets`.
FRENCH = ["boolqa", "fquadv2", "fquadv2_bool", "fquadv2_genq", "fquadv2_hasAns", "grammar", "hellaswag", "multifquad",
          "reading_comp", "topic_based_nli", "trivia", "vocab", "xnli"]
EXAM = [
    dict(nom="Parler français", poids=15, tests=["french_bench_" + t for t in FRENCH]),
    dict(nom="Comprendre les consignes", poids=15, tests=["ifeval"]),
    dict(nom="Coder", poids=20, tests=["humaneval", "mbpp"]),
    dict(nom="Raisonner", poids=15, tests=["french_bench_arc_challenge", "global_mmlu_fr"]),
    dict(nom="Chercher sur Internet", poids=15, tests=[], plus_tard="GAIA, niveau 1"),
    dict(nom="Utiliser des outils", poids=20, tests=[], plus_tard="BFCL V4"),
]
# Hors note : deviner ce que renvoie une fonction (côté world model), et des problèmes de maths en français (MGSM).
BONUS = ["cruxeval_output", "mgsm_direct_fr"]
SLOW = ("cruxeval_output",)                       # … le premier demande 10 réponses par question : il ne passe qu'à l'examen complet
CAP = 256                                         # jetons au plus par réponse écrite : la limite de Jaris, donnée aussi aux autres modèles
# D'autres modèles, pour comparer : ils passent le même examen, dans les mêmes conditions. Jaris ne s'en sert jamais.
# Mistral-7B est le premier modèle de Mistral AI (septembre 2023), dans sa version qui répond à des messages : sept fois plus gros que
# Jaris, il ne joue pas dans sa catégorie. Il donne un repère plus haut, pas un rival à battre.
REFERENCES = {"LFM2-700M": "LiquidAI/LFM2-700M", "Qwen3.5-0.8B": "Qwen/Qwen3.5-0.8B", "Mistral-7B": "mistralai/Mistral-7B-Instruct-v0.1"}
HEAVY = {"Mistral-7B": 13.5}                      # gigaoctets de poids en demi-précision : trop pour une carte de 8 Go
OTHERS = MODELS / "references"                    # leurs résultats restent dans le projet : on ne les mesure qu'une fois
# Pour estimer le temps restant : le nombre de questions de chaque test, et ce que coûte une question par rapport
# aux autres (mesuré sur le grand modèle, sur un processeur). Seules les proportions comptent.
SIZE = dict(french_bench_boolqa=178, french_bench_fquadv2=800, french_bench_fquadv2_bool=800, french_bench_fquadv2_genq=400,
            french_bench_fquadv2_hasAns=400, french_bench_grammar=119, french_bench_hellaswag=9338, french_bench_multifquad=400,
            french_bench_reading_comp=71, french_bench_topic_based_nli=600, french_bench_trivia=380, french_bench_vocab=119,
            french_bench_xnli=5010, ifeval=541, humaneval=164, mbpp=500, french_bench_arc_challenge=1169, global_mmlu_fr=400,
            cruxeval_output=800, mgsm_direct_fr=250)
COST = dict(french_bench_grammar=.5, french_bench_vocab=.5, french_bench_reading_comp=7, french_bench_boolqa=3, global_mmlu_fr=3.5,
            french_bench_arc_challenge=1, french_bench_hellaswag=1.5, french_bench_xnli=1.3, french_bench_topic_based_nli=1.5,
            ifeval=8, humaneval=8, mbpp=8,                  # de longues réponses écrites
            cruxeval_output=40)                             # 10 réponses par question
GUESS = {("carte", "rapide"): 10, ("carte", "complet"): 60, ("processeur", "rapide"): 120, ("processeur", "complet"): 720}     # minutes, pour un gros modèle


def planned(quick):
    """Les tests d'un examen, dans l'ordre : ceux de la note, puis ceux hors note (l'examen rapide laisse de côté le plus long)."""
    return [t for c in EXAM for t in c["tests"]] + [t for t in BONUS if not (quick and t in SLOW)]


def passed(path):
    """Ce que contient un résultat d'examen : (jetons lus par le modèle, nombre de tests passés). None s'il est absent ou illisible.

    La liste des examens passés (…examens.json) se compare par son nombre de lignes.
    """
    try:
        seen = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(seen, list):
            return 0, len(seen)
        return int((seen.get("modele") or {}).get("jetons") or 0), sum(1 for t in seen["tests"].values() if t.get("principale"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def past(path):
    """La liste des examens passés gardée dans ce fichier ([] s'il est absent ou illisible)."""
    try:
        seen = json.loads(Path(path).read_text(encoding="utf-8"))
        return [e for e in seen if isinstance(e, dict)] if isinstance(seen, list) else []
    except (OSError, ValueError):
        return []


def merged(here, there):
    """Deux listes d'examens passés réunies : une ligne par sauvegarde et par sorte d'examen (la plus récente), dans l'ordre de l'entraînement."""
    kept = {}
    for e in sorted(list(there) + list(here), key=lambda e: str(e.get("date") or "")):
        kept[(e.get("mode"), e.get("jetons"))] = e
    return sorted(kept.values(), key=lambda e: (e.get("jetons") or 0, str(e.get("mode"))))


def gather(relay, home, others=None):
    """Recopie sur cette machine les résultats d'examen gardés en ligne (relay.exams), quand ils sont plus avancés que ceux d'ici.

    Plus avancé : un modèle qui a lu plus de jetons ou, pour le même modèle, plus de tests passés. Ceux de Jaris vont dans
    `home` (à côté de sa sauvegarde), ceux des modèles de comparaison dans `others`. Renvoie les noms recopiés.
    C'est ce qui permet de mesurer un modèle une seule fois : fait sur une carte prêtée, le résultat se retrouve sur le PC.
    """
    home, others, taken = Path(home), Path(others or OTHERS), []
    cache = home / "en_ligne"
    for name in relay.exams(cache):
        target = others / name[len("references/"):] if name.startswith("references/") else home / name
        if name.endswith(".examens.json"):                # la liste des examens passés : on réunit celles des deux machines
            both = merged(past(target), past(cache / name))
            if both != past(target):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(both, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
                taken.append(name)
            continue
        new, old = passed(cache / name), passed(target)
        if new is not None and (old is None or new > old):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache / name, target.with_name(target.name + ".part"))
            os.replace(target.with_name(target.name + ".part"), target)
            taken.append(name)
    return taken

