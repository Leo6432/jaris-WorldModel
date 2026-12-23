"""Note Jaris avec lm-evaluation-harness (EleutherAI).

    pip install "lm-eval[api]"
    python tests/lm_eval_jaris.py --moteur http://127.0.0.1:8089 --limite 40

  cruxeval_output_cot   world model : deviner ce que renvoie une fonction Python
  humaneval_instruct    code : écrire une fonction qui passe les tests
  mgsm_native_cot_fr    français : résoudre un petit problème de maths

Attention : HumanEval et CRUXEval exécutent du code écrit par le modèle, sur la machine
qui lance ce script. À faire de préférence dans une machine virtuelle ou un conteneur.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
import lm_eval                                                                 # noqa: E402
from lm_eval.models.openai_completions import LocalChatCompletion              # noqa: E402
from lm_eval.tasks import TaskManager                                          # noqa: E402

GREEDY = dict(do_sample=False, temperature=0.0, max_gen_toks=700)
TASKS = {
    # CRUXEval fait 10 essais par question ; ici un seul, sans hasard, pour aller vite sur un PC
    "cruxeval_output_cot": dict(repeats=1, generation_kwargs=dict(GREEDY, until=["[/ANSWER]"])),
    "humaneval_instruct": dict(generation_kwargs=dict(GREEDY, until=["\n```"])),
    "mgsm_native_cot_fr": dict(generation_kwargs=dict(GREEDY, until=["Question :"])),
}


class Engine(LocalChatCompletion):
    """HumanEval impose le début de la réponse, et llama.cpp le répète dans son texte : on l'enlève,
    sinon l'outil coupe la réponse trop tôt et compte 0 même quand le code est bon."""

    def generate_until(self, requests, **kw):
        out = super().generate_until(requests, **kw)
        for i, r in enumerate(requests):
            last = json.loads(r.args[0].prompt)[-1]
            start = last["content"].rstrip()
            if last["role"] == "assistant" and out[i].startswith(start):
                out[i] = out[i][len(start):]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moteur", required=True)
    ap.add_argument("--limite", type=int, default=40, help="questions par test")
    ap.add_argument("--tests", nargs="*", default=list(TASKS))
    ap.add_argument("--parallele", type=int, default=4)
    ap.add_argument("--sortie", help="fichier où garder les scores et chaque réponse")
    a = ap.parse_args()
    tasks = TaskManager().load(a.tests)["tasks"]
    for name, task in tasks.items():
        for key, value in TASKS.get(name, {}).items():
            task.set_config(key, value)
    r = lm_eval.simple_evaluate(
        model=Engine(model="jaris", base_url=a.moteur.rstrip("/") + "/v1/chat/completions",
                     num_concurrent=a.parallele, max_retries=2, timeout=900),
        tasks=list(tasks.values()),
        limit=a.limite, apply_chat_template=True, confirm_run_unsafe_code=True, log_samples=True, bootstrap_iters=0)
    for name, s in r["results"].items():
        print(name, {k: round(v, 3) for k, v in s.items() if isinstance(v, float)}, "sur", len(r["samples"][name]), "questions")
    if a.sortie:
        Path(a.sortie).write_text(json.dumps(dict(results=r["results"], samples=r["samples"]), default=str, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
