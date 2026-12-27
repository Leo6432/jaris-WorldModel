"""L'atelier (jaris/atelier.py) : faire écrire des leçons par un modèle professeur, des milliers de fois, sans garder les mauvaises."""
import json
import re
import threading
import types
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jaris import atelier, lecons, versions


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
    """Le professeur se répète quand on lui redemande la même chose : chaque envoi a sa sorte, son thème, son angle, ses lettres, ses prénoms ou ses nombres."""
    orders = [atelier.order(n) for n in range(6000)]
    assert orders[:50] == [atelier.order(n) for n in range(50)]                  # un envoi refait après une panne redemande la même chose
    share = Counter(o["sorte"] for o in orders)
    assert set(share) == set(lecons.KINDS) and share["texte"] > share["consigne"] > share["savoir"] > share["salutation"] > 50
    asked = Counter(atelier.prompt(o) for o in orders)
    assert len(asked) > .99 * len(orders)                                        # presque aucun envoi ne redemande la même chose qu'un autre
    for o in orders:
        if o["sorte"] == "salutation":
            assert "theme" not in o and o["ton"] in atelier.MOODS and o["moment"] in atelier.MOMENTS and len(set(o["prenoms"])) == 3
        else:
            assert o["theme"] in atelier.THEMES and o["angle"] in atelier.ANGLES and len(set(o["lettres"])) == 3 and set(o["lettres"]) <= set(atelier.LETTERS)
        assert ("style" in o) == (o["sorte"] == "texte") and ("nombres" in o) == (o["sorte"] == "consigne")
    text = atelier.prompt(dict(numero=7, sorte="texte", theme="les transports", angle="les problèmes et les pannes", lettres=["B", "M", "T"], style="une annonce",
                               prenoms=["Nora", "Paul", "Sofia"]))
    assert 'Écris 20 leçons de la sorte "texte"' in text and "Thème : les transports. Angle : les problèmes et les pannes." in text and "comme une annonce" in text
    assert "commence par l'une de ces lettres : B, M, T." in text and "Prénoms à donner aux personnes : Nora, Paul, Sofia." in text
    assert lecons.IMPOSSIBLE in text and '{"type": "texte", "question": "...", "reponse": "..."}' in text and text.endswith("Écris seulement les 20 lignes JSON.")
    text = atelier.prompt(dict(numero=1, sorte="consigne", theme="le sport", angle="les records et les extrêmes", lettres=["A", "C", "D"], nombres=[3, 7, 12]))
    assert "compte les mots un par un" in text and "utilise ces nombres : 3, 7, 12." in text
    text = atelier.prompt(dict(numero=2, sorte="salutation", ton="le soir", moment="un jour de pluie", prenoms=["Awa", "Tom", "Lou"]))
    assert "Les utilisateurs écrivent le soir, un jour de pluie. Certains donnent leur prénom : Awa, Tom, Lou." in text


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


def test_the_professor_rereads_the_lessons_the_program_cannot_judge(tmp_path, capsys):
    """« Impossible de répondre avec ce texte. » : une fois sur neuf, la réponse y était. Le professeur les relit ; seules celles qu'il confirme seront lues."""
    text = "« Le train part à neuf heures. Il arrive à midi. Le quai est le numéro deux. »"
    rows = [dict(type="texte", question=f"{text} Combien coûte le billet numéro {i} ?", reponse=lecons.IMPOSSIBLE, a_relire="dit « impossible » : vérifier") for i in range(45)]
    rows[3]["question"] = f"{text} À quelle heure part le train ?"                  # la réponse est dans le texte : leçon fausse
    rows[7]["question"] = f"{text} Est-ce loin ?"                                    # question floue : dans le doute, pas lue
    rows += [dict(type="savoir", question="Qui a écrit Les Misérables ?", reponse="Victor Hugo.", a_relire="un fait : le programme ne sait pas s'il est juste"),
             dict(type="consigne", question="Réponds en exactement trois mots : que fait le train ?", reponse="Il part tôt.")]
    book = tmp_path / "cahier.jsonl"
    book.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    asked = []

    def judge(prompt):
        asked.append(prompt)
        out = []
        for line in prompt.split("\n"):
            if line.startswith("Exercice "):
                n = int(line.split()[1])
                if "numéro 11 ?" in line:
                    continue                                                         # un exercice oublié dans la réponse : il attendra
                out.append(json.dumps(dict(n=n, verdict="oui" if "À quelle heure" in line else "doute" if "Est-ce loin" in line else "non", preuve=""), ensure_ascii=False))
        return "Voici mes verdicts :\n" + "\n".join(out) + '\n{"n": 99, "verdict": "non"}\n{"n": 1, "verdict": "peut-être"}', 900, 300

    bill = atelier.review(judge, book, workers=2, say=lambda line: None)
    assert bill == dict(relues=44, justes=42, fausses=1, douteuses=1, sans_verdict=1, lus=2700, ecrits=900, arret=None) and len(asked) == 3      # 45 leçons, 20 par envoi
    assert "Exercice 1 : « Le train part" in asked[0] and '"verdict": "non"' in asked[0] and "Qui a écrit" not in "".join(asked)                  # seules les « impossible » sont relues
    after = lecons.read(book)
    assert len(after) == 47 and [x.get("verifie") for x in after[:12]] == [True, True, True, False, True, True, True, False, True, True, True, None]
    assert "verifie" not in after[45] and "verifie" not in after[46] and not list(tmp_path.glob("*.part"))
    done = lecons.sort(after)                                                        # ce qu'en fait ensuite le correcteur
    assert [v for _, v, _ in done[:12]] == ["gardée"] * 3 + ["jetée"] + ["gardée"] * 3 + ["jetée"] + ["gardée"] * 3 + ["à relire"]
    again = atelier.review(judge, book, workers=2, say=lambda line: None)            # une seconde relecture ne reprend que la leçon restée sans verdict
    assert again["relues"] == 0 and again["sans_verdict"] == 1 and len(asked) == 4 and asked[-1].count("Exercice ") == 1

    def refusing(prompt):
        raise atelier.Refused("le compte du professeur n'a plus de crédit")
    said = []
    assert atelier.review(refusing, book, say=said.append)["arret"] == "le compte du professeur n'a plus de crédit" and said == ["J'arrête : le compte du professeur n'a plus de crédit."]
    assert atelier.review(judge, tmp_path / "absent.jsonl")["relues"] == 0
    # les consignes demandées au professeur emploient les tournures que le correcteur sait vérifier
    assert "« Réponds en exactement N mots. »" in atelier.RULES["consigne"] and "« Présente la réponse dans un tableau. »" in atelier.RULES["consigne"]
    for asked_for, answer in [("Réponds en exactement 3 mots : que fait le train ?", "Il part tôt."), ("Réponds en moins de 5 mots : où va-t-il ?", "Vers la mer."),
                              ("Réponds en exactement 2 phrases : pourquoi ?", "Il est tard. Il doit partir."), ("Réponds en une seule phrase : pourquoi ?", "Il est tard."),
                              ("Réponds tout en majuscules : où ?", "À LA GARE"), ("Commence ta réponse par « Demain ». Quand part-il ?", "Demain matin."),
                              ("Réponds sous forme d'une liste de 2 points : que voit-on ?", "- un quai\n- un train"),
                              ("Donne exactement 3 éléments séparés par des virgules : que voit-on ?", "un quai, un train, une horloge"),
                              ("Présente la réponse dans un tableau : deux trains.", "| Train | Heure |\n|---|---|\n| A | 9 h |")]:
        assert lecons.check(dict(type="consigne", question=asked_for, reponse=answer)) == ("gardée", ""), asked_for


def test_a_trial_sends_a_few_requests_and_a_broken_professor_does_not_run_forever(tmp_path):
    words = lambda text: len(text.split())
    bill = atelier.run(professor, tmp_path / "essai.jsonl", target=10 ** 9, trial=5, workers=2, count=words, say=lambda line: None)
    assert bill["envois"] == 5 and bill["gardees"] > 0
    ticks = iter(range(0, 10 ** 6, 20))                                           # une horloge qui avance de 20 secondes à chaque regard
    timed = atelier.run(professor, tmp_path / "minute.jsonl", target=10 ** 9, workers=1, count=words, say=lambda line: None, clock=lambda: next(ticks), minutes=2)
    assert 1 <= timed["envois"] <= 6 and timed["arret"] is None                   # « --minutes » : il s'arrête de lui-même, sans se dire en panne
    more = atelier.run(professor, tmp_path / "minute.jsonl", target=10 ** 9, trial=2, workers=1, count=words, say=lambda line: None)
    assert more["avant"] == timed["jetons"] and more["envois"] == 2               # … et reprend où il en était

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
    assert bill["pannes"] >= 20 and bill["envois"] < 40 and bill["gardees"] == 0 and bill["arret"] == "trop d'envois ratés"
    assert said[-1] == "J'arrête : trop d'envois ratés. Le cahier garde ce qui est déjà écrit."


def test_it_stops_by_itself_when_the_professor_repeats_itself_or_refuses(tmp_path):
    """Un professeur qui se répète fait payer chaque envoi pour presque rien : l'atelier s'arrête. Un refus (clé, crédit) l'arrête tout de suite."""
    words, said = lambda text: len(text.split()), []
    same = json.dumps(dict(type="savoir", question="Combien de côtés possède un hexagone ?", reponse="Six."), ensure_ascii=False)
    bill = atelier.run(lambda text: (same + "\n" + same, 10, 10), tmp_path / "pareil.jsonl", target=10 ** 6, workers=2, count=words, say=said.append, window=10)
    assert 10 <= bill["envois"] <= 12 and bill["gardees"] + bill["a_relire"] == 1 and "se répète ou se trompe trop (moins de 25 %" in bill["arret"]
    assert said[-1].startswith("J'arrête : le professeur se répète")
    bill = atelier.run(professor, tmp_path / "varie.jsonl", target=3000, workers=2, count=words, say=said.append, window=10)        # un professeur qui varie va au bout
    assert bill["arret"] is None and bill["jetons"] >= 3000 and bill["envois"] > 10 and bill["secondes"] > 0 and bill["avant"] == 0

    calls, said = [], []

    def refusing(text):
        calls.append(text)
        raise atelier.Refused("le compte du professeur n'a plus de crédit")
    bill = atelier.run(refusing, tmp_path / "refus.jsonl", target=10 ** 6, workers=3, count=words, say=said.append)
    assert bill["arret"] == "le compte du professeur n'a plus de crédit" and len(calls) <= 6 and bill["pannes"] == 0       # pas vingt essais : un seul refus suffit
    assert said == ["J'arrête : le compte du professeur n'a plus de crédit. Le cahier garde ce qui est déjà écrit."]


@pytest.fixture
def service():
    """Un faux service de professeur. `service.rule(corps, en-têtes)` renvoie (statut, réponse, en-têtes en plus) ; `service.seen` garde les demandes."""
    box = types.SimpleNamespace(seen=[], usage=dict(prompt_tokens=321, completion_tokens=123), finish="stop")
    box.good = lambda body: (200, dict(choices=[dict(message=dict(role="assistant", content=professor(body["messages"][0]["content"])[0]), finish_reason=box.finish)],
                                       usage=box.usage), {})
    box.rule = lambda body, head: box.good(body)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            box.seen.append((self.path, self.headers.get("Authorization"), body))
            status, answer, more = box.rule(body, self.headers)
            data = json.dumps(answer).encode()
            self.send_response(status)
            for name, value in {"Content-Type": "application/json", "Content-Length": str(len(data)), **more}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    box.address = f"http://127.0.0.1:{server.server_port}/v1/"
    yield box
    server.shutdown()


def refusal(message, param=None, code=None):
    return dict(error=dict(message=message, type="invalid_request_error", param=param, code=code))


def test_the_professor_is_reached_over_the_usual_chat_address(service):
    text, read, written = atelier.Teacher(service.address, "professeur-libre", key="clé-d-essai").ask(atelier.prompt(atelier.order(3)))
    assert "```json" in text and (read, written) == (321, 123)
    path, key, body = service.seen[-1]
    assert (path, key, body["model"], body["messages"][0]["role"]) == ("/v1/chat/completions", "Bearer clé-d-essai", "professeur-libre", "user")
    assert body["max_tokens"] == 8192 and body["temperature"] == .9
    atelier.Teacher(service.address, "professeur-libre").ask(atelier.prompt(atelier.order(4)))       # sans clé : pas d'en-tête (un modèle servi sur la machine n'en demande pas)
    assert service.seen[-1][1] is None
    atelier.Teacher(service.address, "professeur-libre", extra=dict(service_tier="flex", reasoning_effort="low")).ask(atelier.prompt(atelier.order(5)))
    assert service.seen[-1][2]["service_tier"] == "flex" and service.seen[-1][2]["reasoning_effort"] == "low"     # les réglages propres au service partent avec la demande


def test_the_professor_adapts_to_what_the_service_accepts(service):
    """Certains services appellent la limite d'écriture autrement et n'acceptent que leur propre température : le professeur l'apprend au premier refus."""
    def picky(body, head):
        if "max_tokens" in body:
            return 400, refusal("Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.", "max_tokens", "unsupported_parameter"), {}
        if body.get("temperature", 1) != 1:
            return 400, refusal("Unsupported value: 'temperature' does not support 0.9 with this model. Only the default (1) value is supported.", "temperature", "unsupported_value"), {}
        return service.good(body)
    service.rule, service.finish = picky, "length"
    service.usage = dict(prompt_tokens=300, completion_tokens=2000, completion_tokens_details=dict(reasoning_tokens=1500))
    waits = []
    teacher = atelier.Teacher(service.address, "professeur-payant", key="k", sleep=waits.append)
    text, read, written = teacher.ask(atelier.prompt(atelier.order(3)))
    bodies = [body for _, _, body in service.seen]
    assert "```json" in text and (read, written) == (300, 2000) and waits == []                      # s'adapter n'est pas attendre
    assert ["max_tokens" in b for b in bodies] == [True, False, False] and ["temperature" in b for b in bodies] == [True, True, False]
    assert bodies[-1]["max_completion_tokens"] == 8192
    teacher.ask(atelier.prompt(atelier.order(4)))
    assert len(service.seen) == 4 and (teacher.thought, teacher.cut) == (3000, 2)                    # la deuxième demande part du premier coup, bien écrite


def test_a_busy_service_is_called_again_and_a_refusal_is_explained(service):
    turn, waits = iter([(429, refusal("Rate limit reached for requests", code="rate_limit_exceeded"), {"Retry-After": "7"}),
                        (503, refusal("Resource unavailable"), {})]), []
    service.rule = lambda body, head: next(turn, None) or service.good(body)
    text, _, _ = atelier.Teacher(service.address, "m", sleep=waits.append).ask(atelier.prompt(atelier.order(3)))
    assert "```json" in text and waits == [7.0, 10.0] and len(service.seen) == 3                     # il attend ce que le service demande, sinon de plus en plus

    service.rule, waits = (lambda body, head: (503, refusal("en panne"), {})), []
    with pytest.raises(RuntimeError, match="le professeur répond 503 en panne"):
        atelier.Teacher(service.address, "m", tries=3, sleep=waits.append).ask("x")
    assert waits == [5.0, 10.0]                                                                      # trois essais, deux attentes, puis l'envoi est compté raté

    for status, said, expected in [(401, refusal("Incorrect API key provided", code="invalid_api_key"), "le professeur n'accepte pas la clé"),
                                   (429, refusal("You exceeded your current quota, please check your plan and billing details.", code="insufficient_quota"),
                                    "le compte du professeur n'a plus de crédit"),
                                   (404, refusal("The model `m` does not exist", code="model_not_found"), "le modèle « m » n'existe pas à cette adresse"),
                                   (400, refusal("Flex processing is not available for this model."), "le professeur refuse la demande (Flex processing is not available for this model.)")]:
        service.rule, waits, before = (lambda body, head, status=status, said=said: (status, said, {})), [], len(service.seen)
        with pytest.raises(atelier.Refused) as caught:
            atelier.Teacher(service.address, "m", key="k", sleep=waits.append).ask("x")
        assert str(caught.value) == expected and waits == [] and len(service.seen) == before + 1     # un refus net : une seule demande, pas d'attente
    assert atelier.pause("3", 0) == 3.0 and atelier.pause("999", 0) == 120.0 and atelier.pause(None, 9) == 60.0


def test_the_command_takes_settings_prices_and_a_hidden_key(service, tmp_path, monkeypatch, capsys):
    assert atelier.setting("service_tier=flex") == ("service_tier", "flex") and atelier.setting("top_p=0.9") == ("top_p", .9) and atelier.setting("store=false") == ("store", False)
    assert atelier.prices("0.05,0.25") == (.05, .25) and atelier.local("http://localhost:8000/v1") and not atelier.local("https://api.exemple.com/v1")
    for bad, reader in [("flex", atelier.setting), ("=flex", atelier.setting), ("gratuit", atelier.prices), ("1,2,3", atelier.prices)]:
        with pytest.raises(Exception):
            reader(bad)

    service.usage = dict(prompt_tokens=300_000, completion_tokens=1_000_000, completion_tokens_details=dict(reasoning_tokens=250_000))
    asked = []
    monkeypatch.setattr(atelier.getpass, "getpass", lambda prompt: asked.append(prompt) or "  clé-tapée  ")
    monkeypatch.setattr(atelier.sys, "stdin", types.SimpleNamespace(isatty=lambda: True))
    monkeypatch.setenv(atelier.KEY, "clé-de-l-environnement")                    # la clé ne passe jamais par la commande
    out = tmp_path / "cahier.jsonl"
    command = ["--adresse", service.address, "--modele", "professeur-payant", "--sortie", str(out), "--essai", "4", "--ensemble", "2", "--jetons", "100000",
               "--reglage", "service_tier=flex", "--reglage", "reasoning_effort=low", "--prix", "0.05,0.25"]
    assert atelier.main(command) == 0
    assert asked == [] and service.seen[-1][1] == "Bearer clé-de-l-environnement" and service.seen[-1][2]["service_tier"] == "flex"
    said = capsys.readouterr().out
    assert "Professeur : professeur-payant, service_tier=flex, reasoning_effort=low." in said and "clé" not in said        # la clé ne s'affiche nulle part
    assert "4 envois" in said and "Le professeur a lu 1 200 000 jetons et en a écrit 4 000 000, dont 1 000 000 de réflexion : environ 1,06 $." in said
    size = int(re.search(r"Le cahier fait ([\d ]+) jetons de Jaris", said).group(1).replace(" ", ""))
    left = re.search(r"Pour finir le cahier \(100 000 jetons\), il faudrait encore environ ([\d ]+) envois et [\d ,]+ h, soit environ ([\d ,]+) \$, si le professeur", said)
    times = (100_000 - size) / size
    assert 0 < size < 100_000 and abs(int(left.group(1).replace(" ", "")) - 4 * times) <= 1 and abs(float(left.group(2).replace(" ", "").replace(",", ".")) - 1.06 * times) < .02 * times + .02

    assert atelier.fr(1234567) == "1 234 567" and atelier.fr(34.66, 1) == "34,7" and atelier.money(1234.5) == "1 234,50 $" and atelier.money(.0027) == "0,003 $"
    assert atelier.BOOK == atelier.GRAND / "cahier.jsonl" and versions.ROOT not in atelier.BOOK.parents       # par défaut, hors du projet : le retélécharger n'efface pas le cahier
    monkeypatch.delenv(atelier.KEY)                                              # sans clé gardée : sur la machine, rien n'est demandé…
    assert atelier.main(command[:8] + ["--sortie", str(tmp_path / "local.jsonl")]) == 0 and asked == [] and service.seen[-1][1] is None
    monkeypatch.setattr(atelier, "local", lambda address: False)                 # … pour un service distant, elle se tape sans s'afficher
    assert atelier.main(command[:8] + ["--sortie", str(tmp_path / "distant.jsonl")]) == 0
    assert len(asked) == 1 and "rien ne s'affiche" in asked[0] and service.seen[-1][1] == "Bearer clé-tapée"
    service.rule = lambda body, head: (401, refusal("Incorrect API key provided", code="invalid_api_key"), {})
    capsys.readouterr()
    assert atelier.main(command[:8] + ["--sortie", str(tmp_path / "refus.jsonl")]) == 1
    assert "J'arrête : le professeur n'accepte pas la clé." in capsys.readouterr().out
