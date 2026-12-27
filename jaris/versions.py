"""Le carnet des versions de Jaris.

    python -m jaris.versions      réécrit la page versions/index.html

Chaque version est un fichier models/v1.pt, v2.pt, … avec à côté son contrôle maison (v1.json, écrit
par jaris.evaluate) et son examen officiel (v1.officiel.json, écrit par jaris.official). Ce qui a changé d'une version à l'autre s'écrit à la main dans versions/notes.json.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS, PAGE = ROOT / "models", ROOT / "versions"
# Le grand modèle vit hors du dossier du programme : télécharger une nouvelle version du programme ne le perd pas.
GRAND = Path(os.environ.get("JARIS_MODELE") or Path.home() / "JarisModele")
# À côté du grand modèle : le cahier de leçons qu'il lit pendant l'entraînement (jaris/lecons.py), et les leçons qui attendent une vérification.
BOOK, ASIDE = "lecons.jsonl", "lecons.a_relire.jsonl"
NOTE = "lecons.json"             # le résumé du cahier, pour le tableau de bord : combien de leçons, de jetons, et combien attendent


def number(path):
    return int(path.stem[1:])


def latest():
    """Le modèle de la dernière version, ou None s'il n'y en a pas encore."""
    files = sorted((p for p in MODELS.glob("v*.pt") if p.stem[1:].isdigit()), key=number)
    return files[-1] if files else None


def following():
    """Le fichier de la prochaine version à entraîner."""
    last = latest()
    return MODELS / f"v{number(last) + 1 if last else 1}.pt"


def export(path):
    """Écrit les poids d'une version pour le navigateur (versions/v1.bin), dans l'ordre lu par versions/jaris.js."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("tokenizer"):                          # la page ne sait faire tourner que le tokenizer de la version 1
        return None
    w, names = ck["model"], ["embed.weight"]
    for i in range(ck["config"]["layers"]):
        names += [f"blocks.{i}.{n}.weight" for n in ("norm1", "norm2", "qkv", "mix", "up", "down")]
    data = torch.cat([w[n].float().flatten() for n in names + ["norm.weight"]]).numpy().astype("<f4").tobytes()
    out = PAGE / (Path(path).stem + ".bin")
    out.write_bytes(data)
    return out.name


def main():
    notes = json.loads((PAGE / "notes.json").read_text(encoding="utf-8"))
    versions = []
    for f in sorted((p for p in MODELS.glob("v*.json") if p.stem[1:].isdigit()), key=number):       # v1.json, pas v1.officiel.json
        exam = f.with_suffix(".officiel.json")                        # l'examen officiel, s'il a été passé
        versions.append(dict(json.loads(f.read_text(encoding="utf-8")), version=number(f), **notes.get(str(number(f)), {}),
                             examen=json.loads(exam.read_text(encoding="utf-8")) if exam.exists() else None))
    for v in reversed(versions):                    # pour essayer Jaris dans la page : la dernière version assez petite
        model = MODELS / f"v{v['version']}.pt"
        if model.exists() and (name := export(model)):
            v["poids"], v["poids_octets"] = name, (PAGE / name).stat().st_size
            break
    if not versions:
        raise SystemExit("Aucune version notée. Lance d'abord : python -m jaris.evaluate")
    data = json.dumps(versions, ensure_ascii=False).replace("</", "<\\/")
    big = PAGE / "grand.json"                         # la préparation du grand modèle, écrite à la main
    grand = json.dumps(json.loads(big.read_text(encoding="utf-8")) if big.exists() else None, ensure_ascii=False).replace("</", "<\\/")
    out = PAGE / "index.html"
    out.write_text((PAGE / "page.html").read_text(encoding="utf-8").replace('"__VERSIONS__"', data).replace('"__GRAND__"', grand), encoding="utf-8")
    print(out, ":", len(versions), "version(s)")


if __name__ == "__main__":
    main()
