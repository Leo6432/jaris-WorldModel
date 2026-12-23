"""Le carnet des versions de Jaris.

    python -m jaris.versions      réécrit la page versions/index.html

Chaque version est un fichier models/v1.pt, v2.pt, … avec à côté son contrôle maison (v1.json, écrit
par jaris.evaluate) et son examen officiel (v1.officiel.json, écrit par jaris.official). Ce qui a changé d'une version à l'autre s'écrit à la main dans versions/notes.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS, PAGE = ROOT / "models", ROOT / "versions"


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


def main():
    notes = json.loads((PAGE / "notes.json").read_text(encoding="utf-8"))
    versions = []
    for f in sorted((p for p in MODELS.glob("v*.json") if p.stem[1:].isdigit()), key=number):       # v1.json, pas v1.officiel.json
        exam = f.with_suffix(".officiel.json")                        # l'examen officiel, s'il a été passé
        versions.append(dict(json.loads(f.read_text(encoding="utf-8")), version=number(f), **notes.get(str(number(f)), {}),
                             examen=json.loads(exam.read_text(encoding="utf-8")) if exam.exists() else None))
    if not versions:
        raise SystemExit("Aucune version notée. Lance d'abord : python -m jaris.evaluate")
    data = json.dumps(versions, ensure_ascii=False).replace("</", "<\\/")
    out = PAGE / "index.html"
    out.write_text((PAGE / "page.html").read_text(encoding="utf-8").replace('"__VERSIONS__"', data), encoding="utf-8")
    print(out, ":", len(versions), "version(s)")


if __name__ == "__main__":
    main()
