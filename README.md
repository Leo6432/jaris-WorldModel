# Jaris

Un chatbot qui discute et qui code, sur ton ordinateur, gratuitement et sans envoyer tes messages sur internet.

C'est aussi un petit **language world model**. Quand il écrit un programme Python, il :

1. **imagine** ce que le programme va afficher ;
2. **lance** le programme dans un bac à sable du navigateur, sans accès à tes fichiers ;
3. **compare**, et se corrige tout seul si le programme plante.

Chaque essai est gardé dans `data/experiences.jsonl`. Ces exemples pourront servir à l'entraîner.

## Lancer Jaris

Il faut Python 3.9 ou plus, et un moteur (un seul des deux) :

- **llama.cpp** : `winget install llama.cpp` (Windows), `brew install llama.cpp` (Mac)
- **Ollama** : <https://ollama.com>

```bash
python jaris.py
```

La page s'ouvre toute seule. Au premier lancement, le modèle se télécharge.

| Option | Modèle | Téléchargement |
|---|---|---|
| `--taille petit` | Qwen3.5 2B | 1,3 Go |
| `--taille moyen` (par défaut) | Qwen3.5 4B | 2,7 Go |
| `--taille grand` | Qwen3.5 9B | environ 6 Go |

Pour un autre modèle : `--modele depot/nom-GGUF:Q4_K_M` ou `--modele fichier.gguf`.

Le cerveau de Jaris est un modèle libre existant, Qwen3.5 (licence Apache 2.0). Il n'a pas encore été
entraîné spécialement pour Jaris.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `jaris.py` | lance le moteur et le petit serveur local |
| `web/app.js` | la discussion, et la boucle imaginer, lancer, comparer |
| `web/python-worker.js` | le bac à sable Python (Pyodide) |
| `tests/test_jaris.py` | tests automatiques, sans modèle : `python -m pytest -q` |
| `tests/measure.py` | prédit-il exactement ce qu'affiche un programme inventé au hasard ? |
| `tests/lm_eval_jaris.py` | scores officiels avec [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) |

<!--SCORES-->
