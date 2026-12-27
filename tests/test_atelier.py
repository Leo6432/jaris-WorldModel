"""L'atelier (jaris/atelier.py) : faire écrire des leçons par un modèle professeur, des milliers de fois, sans garder les mauvaises."""
import json
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jaris import atelier, lecons


@pytest.fixture(autouse=True)
def no_exam(monkeypatch):
    monkeypatch.setattr(lecons, "leaked", lambda text: False)                    # les questions de l'examen se téléchargent : pas ici


def professor(text):
    """Un faux professeur : selon la sorte demandée, des leçons justes, une fausse, un doublon, et du bavardage autour."""
    number = int(text.split("série ")[1].split()[0]) if "série " in text else 0
    kind = text.split('sorte "')[1].split('"')[0]
    theme = text.split("Thème : ")[1].split(".")[0] if "Thème : " in text else "bonjour"
    mark = f"{theme} {abs(hash(text)) % 10_000_000}"
    rows = dict(
        savoir=[dict(type="savoir", question=f"Que sait-on sur {mark} ?", reponse="Une chose précise."),
                dict(type="savoir", question="Combien de côtés possède un hexagone ?", reponse="Six.")],             # la même à chaque envoi : un doublon
        consigne=[dict(type="consigne", question=f"En exactement trois mots, décris {mark}.", reponse="Très utile ici."),
                  dict(type="consigne", question=f"En exactement six mots, parle de {mark}.", reponse="Par beau temps, le ciel est bleu.")],      # sept mots
        texte=[dict(type="texte", question=f"Lis ce passage : « Le train {mark} part à neuf heures. Il arrive à midi. Le quai est le numéro deux. » À quelle heure part-il ?", reponse="à neuf heures"),
               dict(type="texte", question=f"Lis ce passage : « Le bus {mark} est rouge. Il roule vite. Il s'arrête souvent. » Quel est son prix ?", reponse=lecons.IMPOSSIBLE)],
        salutation=[dict(type="salutation", question=f"Bonjour, c'est {mark} !", reponse="Bonjour, ravi de te lire !")])[kind]
    return "Voici les leçons :\n```json\n" + "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ",\n{pas du JSON}\n```\nBonne lecture !", 100, 50


def test_each_send_asks_for_something_different_and_always_the_same_for_one_number():
    """Le professeur se répète quand on lui redemande la même chose : chaque envoi a sa sorte, son thème, son angle, son style."""
    orders = [atelier.order(n) for n in range(4000)]
    assert orders[:50] == [atelier.order(n) for n in range(50)]                  # un envoi refait après une panne redemande la même chose
    share = Counter(o["sorte"] for o in orders)
    assert set(share) == set(lecons.KINDS) and share["texte"] > share["consigne"] > share["savoir"] > share["salutation"] > 20
    assert len({json.dumps(o, sort_keys=True) for o in orders if o["sorte"] == "texte"} - {None}) > 1500 or len({(o["theme"], o["angle"], o.get("style")) for o in orders if o["sorte"] == "texte"}) > 1200
    assert all("theme" not in o and o["ton"] in atelier.MOODS for o in orders if o["sorte"] == "salutation")
    assert all(o["theme"] in atelier.THEMES and o["angle"] in atelier.ANGLES for o in orders if o["sorte"] != "salutation")
    text = atelier.prompt(dict(numero=7, sorte="texte", theme="les transports", angle="les problèmes et les pannes", style="une annonce"))
    assert 'Écris 20 leçons de la sorte "texte"' in text and "Thème : les transports. Angle : les problèmes et les pannes." in text and "comme une annonce" in text
    assert lecons.IMPOSSIBLE in text and '{"type": "texte", "question": "...", "reponse": "..."}' in text and text.endswith("Écris seulement les 20 lignes JSON.")
    assert "compte les mots un par un" in atelier.prompt(dict(numero=1, sorte="consigne", theme="le sport", angle="les records et les extrêmes"))
    assert "Les utilisateurs écrivent le soir." in atelier.prompt(dict(numero=2, sorte="salutation", ton="le soir"))


def test_what_the_professor_writes_is_read_line_by_line():
    said = 'Bien sûr !\n```json\n{"type": "savoir", "question": "Q1 ?", "reponse": "R1."},\n  {"type": "savoir", "question": "Q2 ?", "reponse": "R2."}\n{"type": "savoir", "question": "coupée\n```'
    assert [x["question"] for x in atelier.harvest(said)] == ["Q1 ?", "Q2 ?"]
    assert atelier.harvest("") == [] and atelier.harvest("Je préfère écrire un poème.") == []


def test_the_notebook_fills_up_with_checked_lessons_and_stops_at_its_size(tmp_path):
    out, said = tmp_path / "cahiers" / "cahier.jsonl", []
    words = lambda text: len(text.split())
    bill = atelier.run(professor, out, target=600, workers=4, count=words, say=said.append)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert bill["jetons"] >= 600 and bill["jetons"] == sum(atelier.size(r, words) for r in rows)          # il s'arrête dès que le cahier a la taille demandée
    assert bill["gardees"] + bill["a_relire"] == len(rows) and bill["recues"] == len(rows) + bill["jetees"]
    assert bill["pourquoi"].get("consigne non respectée : 6 mots", 0) >= 1 and bill["pourquoi"].get("question déjà vue", 0) >= 1      # la leçon fausse et le doublon n'y sont pas
    assert len({lecons.plain(r["question"]) for r in rows}) == len(rows) and not [r for r in rows if "six mots" in r["question"]]
    assert sum(r["question"] == "Combien de côtés possède un hexagone ?" for r in rows) == 1
    assert {r["a_relire"].split(" :")[0] for r in rows if "a_relire" in r} <= {"un fait", "dit « impossible »"} and any("a_relire" in r for r in rows)
    assert bill["lus"] == 100 * bill["envois"] and bill["ecrits"] == 50 * bill["envois"]

    again = atelier.run(professor, out, target=600, workers=4, count=words, say=said.append)               # déjà rempli : plus rien à demander
    assert again["envois"] == 0 and out.read_text(encoding="utf-8").count("\n") == len(rows)
    more = atelier.run(professor, out, target=1200, workers=4, count=words, say=said.append)               # plus grand : il continue, sans redemander les premiers envois
    rows2 = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows2[:len(rows)] == rows and more["jetons"] >= 1200 and len({lecons.plain(r["question"]) for r in rows2}) == len(rows2)
    assert json.loads((tmp_path / "cahiers" / "cahier.jsonl.etat.json").read_text(encoding="utf-8"))["suivant"] >= bill["envois"] + more["envois"] - 4


def test_counting_tokens_like_jaris_leaves_the_program_tokenizer_alone():
    """Compter les jetons d'une leçon avec le vocabulaire de Jaris ne doit pas changer le tokenizer en service (un autre essai lisait ensuite de travers)."""
    from jaris import tokenizer as tok
    tok.use(None)
    before = tok.encode("Bonjour, ça va ?")
    count = atelier.counter()
    assert 3 <= count("Bonjour, comment allez-vous aujourd'hui ?") <= 12          # des morceaux de mots, pas des lettres
    assert tok.encode("Bonjour, ça va ?") == before and tok.NOW.spec is None


def test_a_trial_sends_a_few_requests_and_a_broken_professor_does_not_run_forever(tmp_path):
    words = lambda text: len(text.split())
    bill = atelier.run(professor, tmp_path / "essai.jsonl", target=10 ** 9, trial=5, workers=2, count=words, say=lambda line: None)
    assert bill["envois"] == 5 and bill["gardees"] > 0

    calls = []

    def flaky(text):
        calls.append(text)
        if len(calls) % 3 == 0:
            raise TimeoutError("le professeur ne répond pas")
        return professor(text)
    said = []
    bill = atelier.run(flaky, tmp_path / "pannes.jsonl", target=400, workers=1, count=words, say=said.append)
    assert bill["pannes"] >= 1 and bill["jetons"] >= 400 and any("envoi raté (TimeoutError" in line for line in said)      # une panne de temps en temps : il continue

    def dead(text):
        raise ConnectionError("adresse injoignable")
    said = []
    bill = atelier.run(dead, tmp_path / "mort.jsonl", target=400, workers=2, count=words, say=said.append)
    assert bill["pannes"] >= 20 and bill["envois"] < 40 and bill["gardees"] == 0 and said[-1].startswith("Trop d'envois ratés")


def test_the_professor_is_reached_over_the_usual_chat_address(tmp_path, monkeypatch, capsys):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers.get("Authorization"), body["model"], body["messages"][0]["role"]))
            text = professor(body["messages"][0]["content"])[0]
            data = json.dumps(dict(choices=[dict(message=dict(role="assistant", content=text))], usage=dict(prompt_tokens=321, completion_tokens=123))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}/v1/"
    try:
        text, read, written = atelier.call(address, "professeur-libre", atelier.prompt(atelier.order(3)), key="clé-d-essai")
        assert "```json" in text and (read, written) == (321, 123)
        assert seen[-1] == ("/v1/chat/completions", "Bearer clé-d-essai", "professeur-libre", "user")
        atelier.call(address, "professeur-libre", atelier.prompt(atelier.order(4)))      # sans clé : pas d'en-tête (un modèle servi sur la machine n'en demande pas)
        assert seen[-1][1] is None
        monkeypatch.setenv(atelier.KEY, "clé-de-l-environnement")                # la clé ne passe jamais par la commande
        out = tmp_path / "cahier.jsonl"
        assert atelier.main(["--adresse", address, "--modele", "professeur-libre", "--sortie", str(out), "--essai", "4", "--ensemble", "2"]) == 0
        assert seen[-1][1] == "Bearer clé-de-l-environnement" and out.exists()
        said = capsys.readouterr().out
        assert "4 envois" in said and "Le professeur a lu 1 284 jetons et en a écrit 492." in said and "Il garde" in said
    finally:
        server.shutdown()
