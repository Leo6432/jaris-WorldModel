"""Fait passer l'examen de Jaris à un AUTRE modèle, pour savoir où Jaris se situe. Jaris ne s'en sert jamais.

    pip install transformers
    python -m jaris.reference Qwen/Qwen3-0.6B

Mêmes questions, même méthode que jaris/examen.py : pour chaque question, le modèle « choisit » la suite qu'il trouve
la plus probable (somme des log-probabilités de ses jetons), et la note retire ce qu'on obtient en répondant au
hasard. Le résultat s'ajoute à models/references.json.
"""
import json
import sys
import time
from pathlib import Path

import torch

from .examen import LEVELS, questions
from .versions import MODELS

OUT = MODELS / "references.json"


def text(q):
    """Une question en texte : le début, puis chaque suite. (Jaris, lui, reçoit les programmes dans son propre format de dialogue.)"""
    if "code" in q:
        return f"{q['question']}\n```python\n{q['code']}\n```\n", list(q["choices"])
    return q["start"], list(q["choices"])


@torch.no_grad()
def likely(model, tokenizer, start, ends, limit=2048):
    """Pour chaque suite : à quel point le modèle s'y attend après ce début (somme des log-probabilités de ses jetons)."""
    head = tokenizer(start, add_special_tokens=False)["input_ids"]
    first = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    scores = []
    for end in ends:
        tail = tokenizer(end, add_special_tokens=False)["input_ids"][-(limit - 1):]
        ids = (first + head + tail)[-limit:]
        count = min(len(tail), len(ids) - 1)                # le tout premier jeton n'est deviné par personne
        logits = model(torch.tensor([ids])).logits[0, -count - 1:-1].float().log_softmax(-1)
        scores.append(logits.gather(1, torch.tensor(ids[-count:])[:, None]).sum().item())
    return scores


def take(model, tokenizer, per=None, say=lambda line: None):
    """L'examen, comme examen.take, pour un modèle qui lit du texte avec son propre découpage en jetons."""
    t0, details = time.time(), {}
    for test, qs in (questions(per) if per else questions()).items():
        good = 0
        for q in qs:
            start, ends = text(q)
            marks = likely(model, tokenizer, start, ends)
            good += marks.index(max(marks)) == q["right"]
        chance = sum(1 / len(q["choices"]) for q in qs) / len(qs)
        details[test] = dict(juste=round(good / len(qs), 4), hasard=round(chance, 4), questions=len(qs))
        say(f"   {test} : {good} justes sur {len(qs)} (au hasard : {chance * len(qs):.0f})")
    levels = {}
    for name, tests in LEVELS:
        above = [(details[t]["juste"] - details[t]["hasard"]) / (1 - details[t]["hasard"]) for t in tests]
        levels[name] = round(100 * max(0., sum(above) / len(above)), 1)
    return dict(note=round(sum(levels.values()) / len(levels), 1), niveaux=levels, details=details, secondes=round(time.time() - t0, 1))


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = sys.argv[1]
    per = int(sys.argv[2]) if len(sys.argv) > 2 else None
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    params = sum(p.numel() for p in model.parameters())
    print(f"{name} : {params / 1e6:.0f} millions de paramètres. L'examen commence…", flush=True)
    found = take(model, tokenizer, per, say=lambda line: print(line, flush=True))
    print(f"{name} : {found['note']} sur 100  " + "  ".join(f"{k} {v}" for k, v in found["niveaux"].items()) + f"  ({found['secondes'] / 60:.0f} min)", flush=True)
    if not per:                                             # seul l'examen complet est gardé
        seen = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
        seen[name] = dict(parametres=params, date=time.strftime("%Y-%m-%d"), **found)
        OUT.write_text(json.dumps(seen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
