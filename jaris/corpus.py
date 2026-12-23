"""Fabrique le corpus de la version 2 : de vraies conversations et de vrais textes en français.

    python -m jaris.corpus --taille moyen

D'où viennent les données :
  conversations   angeluriot/french_instruct (licence MIT) : des conversations en français, traduites de jeux de
                  données connus. Environ 70 % des réponses ont été écrites par des chatbots comme ChatGPT ;
                  --humain garde seulement celles écrites par des humains.
  textes          Wikipédia en français (licence CC BY-SA)
  monde           le mini-Python de Jaris (jaris/world.py) : programmes et exécutions pas à pas, fabriqués sur place

Résultat dans data/corpus/ : tokenizer.json (appris ici, sur ce corpus), train.bin, val.bin et info.json.
"""
import argparse
import json
import multiprocessing
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from . import data, tokenizer as tok

SIZES = {                                 # conversations, articles de Wikipédia, exemples du mini-Python (None = tout)
    "essai": (4_000, 3_000, 4_000),       # pour vérifier que tout marche, en quelques minutes
    "petit": (None, 150_000, 100_000),    # environ 1,5 Go à télécharger
    "moyen": (None, 600_000, 200_000),    # environ 3 Go
    "grand": (None, None, 300_000),       # environ 5 Go : tout Wikipédia en français
}
SKIP = {"Logic Inference OA (translated)"}                  # des exercices de logique, pas des conversations
MARKS = re.compile("|".join(map(re.escape, tok.NAMES)))
CUT = ["\nNotes et références", "\nVoir aussi", "\nLiens externes", "\nBibliographie", "\nArticles connexes", "\nRéférences\n"]


def fetch(repo, name):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, name, repo_type="dataset")


def conversations(limit, human=False):
    import pyarrow.parquet as pq
    n = 0
    print("   Conversations : téléchargement (181 Mo)…", flush=True)
    for batch in pq.ParquetFile(fetch("angeluriot/french_instruct", "dataset.parquet")).iter_batches(batch_size=2000):
        for row in batch.to_pylist():
            turns = row["conversation"]
            if row["source"] in SKIP or (human and row["author"] != "human") or len(turns) < 2 or turns[0]["role"] != "user":
                continue
            out, first = [], (row["context"].strip() + "\n\n" if row["context"] and row["context"].strip() else "")
            for a, b in zip(turns[::2], turns[1::2]):
                if a["role"] != "user" or b["role"] != "assistant" or not a["text"].strip() or not b["text"].strip():
                    break
                out.append(f"<toi>{tok.plain(first + a['text'].strip())}<jaris>{tok.plain(b['text'].strip())}<fin>")
                first = ""
            if out:
                yield "".join(out)
                n += 1
                if limit and n >= limit:
                    return


def articles(limit):
    import pyarrow.parquet as pq
    from huggingface_hub import list_repo_tree
    files = sorted((f.size, f.path) for f in list_repo_tree("wikimedia/wikipedia", path_in_repo="20231101.fr", repo_type="dataset"))
    n = 0
    for k, (size, path) in enumerate(files):                # les plus petits fichiers d'abord
        print(f"   Wikipédia : fichier {k + 1} sur {len(files)} ({size / 1e6:.0f} Mo)…", flush=True)
        for batch in pq.ParquetFile(fetch("wikimedia/wikipedia", path)).iter_batches(batch_size=2000, columns=["title", "text"]):
            for row in batch.to_pylist():
                text = row["text"]
                for mark in CUT:
                    text = text.split(mark)[0]
                if len(text) < 500:
                    continue
                yield f"{tok.plain(row['title'])}\n\n{tok.plain(text[:8000].strip())}<fin>"
                n += 1
                if limit and n >= limit:
                    return


def world(limit, seed=2):
    """Le mini-Python : mêmes exemples que la version 1, sans ceux du contrôle."""
    r, hidden = random.Random(seed), {(s["question"], s["code"]) for s in data.held_out()}
    n = 0
    while n < limit:
        s = data.sample(r)
        if (s["question"], s["code"]) not in hidden:
            yield data.to_text(s)
            n += 1


def batches(docs, n):
    batch = []
    for d in docs:
        batch.append(d)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def sample(sources, each=40_000):
    """Un échantillon de chaque source, pour apprendre le tokenizer."""
    for make in sources.values():
        for k, doc in enumerate(make()):
            if k >= each:
                break
            yield MARKS.sub(" ", doc)


def encode(docs):
    return [np.asarray(ids, np.uint16) for ids in tok.NOW.marked(docs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taille", choices=SIZES, default="moyen")
    ap.add_argument("--humain", action="store_true", help="seulement les conversations écrites par des humains")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--out", default="data/corpus")
    a = ap.parse_args()
    n_talk, n_wiki, n_world = SIZES[a.taille]
    sources = {"conversations": lambda: conversations(n_talk, a.humain), "textes": lambda: articles(n_wiki),
               "monde": lambda: world(n_world)}
    out, start = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)

    print("1. J'apprends le tokenizer sur un échantillon…", flush=True)
    spec = tok.learn(sample(sources), a.vocab)
    (out / "tokenizer.json").write_text(spec, encoding="utf-8")
    pieces = tok.use(spec)
    print(f"   {pieces.vocab} jetons ({(time.time() - start) / 60:.1f} min)", flush=True)

    print("2. Je transforme tout le corpus en jetons…", flush=True)
    info = dict(taille=a.taille, humain=a.humain, vocab=pieces.vocab, sources={})
    workers = max(1, (os.cpu_count() or 2) - 1)
    with open(out / "train.bin", "wb") as train, open(out / "val.bin", "wb") as val, \
            multiprocessing.get_context("spawn").Pool(workers, tok.use, (spec,)) as pool:
        for name, make in sources.items():
            docs = tokens = kept = 0
            for arrays in pool.imap(encode, batches(make(), 500)):               # plusieurs processeurs à la fois
                for ids in arrays:
                    check = docs % 200 == 199                                   # 1 document sur 200 sert à vérifier
                    ids.tofile(val if check else train)
                    docs, tokens, kept = docs + 1, tokens + len(ids), kept + (0 if check else len(ids))
                if docs % 50_000 < 500 and docs >= 50_000:
                    print(f"   {name} : {docs:,} documents…", flush=True)
            info["sources"][name] = dict(documents=docs, jetons=tokens, entrainement=kept)
            print(f"   {name} : {docs:,} documents, {tokens / 1e6:.1f} millions de jetons", flush=True)
    info["jetons"] = sum(s["jetons"] for s in info["sources"].values())
    (out / "info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Corpus prêt dans {out} : {info['jetons'] / 1e6:.0f} millions de jetons ({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
