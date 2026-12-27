"""Le correcteur des leçons écrites par un modèle professeur (jaris/lecons.py), sur les vraies erreurs des deux premiers cahiers d'essai."""
import json
from pathlib import Path

import pytest

from jaris import lecons


@pytest.fixture(autouse=True)
def no_exam(monkeypatch):
    """Les questions de l'examen se téléchargent : ici, une seule question connue suffit."""
    monkeypatch.setattr(lecons, "leaked", lambda text: "quelle est la formule chimique de l'eau" in text.lower())


def lesson(kind, question, answer):
    return dict(type=kind, question=question, reponse=answer)


def test_a_constraint_is_counted_not_trusted():
    """« En exactement six mots » : le professeur en a écrit sept. Une leçon fausse apprend le contraire de ce qu'on veut."""
    judge = lambda q, a: lecons.check(lesson("consigne", q, a))
    assert judge("En exactement six mots, indique la couleur du ciel par beau temps.", "Par beau temps, le ciel est bleu.") == ("jetée", "consigne non respectée : 6 mots")
    assert judge("Réponds en une phrase de sept mots : que fait une abeille ?", "Une abeille butine les fleurs pour se nourrir.")[0] == "jetée"
    assert judge("En exactement trois mots, donne un avantage de la marche.", "Bonne pour la santé.")[0] == "jetée"
    assert judge("Réponds en exactement quatre mots : pourquoi dort-on ?", "Pour récupérer de l’énergie.")[0] == "jetée"       # quatre ou cinq mots, selon « l’énergie » : discutable, donc jetée
    assert judge("Réponds en exactement quatre mots : pourquoi dort-on ?", "Pour reposer le corps.") == ("gardée", "")
    assert judge("Écris exactement cinq mots en majuscules.", "LE SOLEIL ÉCLAIRE LA TERRE") == ("gardée", "")
    assert judge("Écris exactement cinq mots en majuscules.", "Le soleil éclaire la Terre")[1] == "consigne non respectée : en majuscules"
    assert judge("Réponds en moins de six mots : quelle planète est surnommée la planète rouge ?", "Mars, la planète rouge.")[0] == "gardée"
    assert judge("En moins de vingt mots, explique à quoi sert un thermomètre.", "Un thermomètre mesure " + "très " * 20 + "bien.")[0] == "jetée"
    assert judge("Réponds en exactement deux phrases : comment se forme la pluie ?", "La vapeur se condense. Les gouttes tombent.")[0] == "gardée"
    assert judge("Réponds en exactement trois phrases : pourquoi boire de l’eau ?", "L’eau est utile. Il faut boire.")[1] == "consigne non respectée : 3 phrases"
    assert judge("Commence exactement par « En bref : » et explique pourquoi les feuilles sont vertes.", "En bref : la chlorophylle réfléchit le vert.")[0] == "gardée"
    assert judge("Commence ta réponse par « Demain » et écris une seule phrase.", "Nous irons au parc demain.")[0] == "jetée"
    assert judge("Commence ta réponse par « Demain » et écris une seule phrase.", "Demain, nous irons au parc. Ce sera bien.")[1] == "consigne non respectée : une seule phrase"
    assert judge("Donne quatre conseils pour mieux dormir, sous forme d’une liste de quatre points.", "- Un\n- Deux\n- Trois\n- Quatre")[0] == "gardée"
    assert judge("Donne quatre conseils pour mieux dormir, sous forme d’une liste de quatre points.", "- Un\n- Deux\n- Trois")[0] == "jetée"
    assert judge("Donne exactement trois fruits sous forme de liste à puces.", "- Pomme\n- Poire\n- Cerise")[0] == "gardée"
    assert judge("Réponds avec exactement deux éléments numérotés sur les saisons.", "1. Le printemps.\n2. L’hiver.")[0] == "gardée"
    assert judge("Écris exactement trois animaux, séparés par des virgules.", "Chat, cheval, tortue")[0] == "gardée"
    assert judge("Écris exactement trois animaux, séparés par des virgules.", "Chat, cheval")[0] == "jetée"
    assert judge("Donne exactement trois outils, chacun sur une ligne.", "Marteau\nTournevis\nScie")[0] == "gardée"
    assert judge("Présente dans un tableau le nom et le symbole de deux unités de longueur.", "| Unité | Symbole |\n|---|---|\n| mètre | m |")[0] == "gardée"
    assert judge("Présente dans un tableau le nom et le symbole de deux unités de longueur.", "mètre : m, kilomètre : km")[0] == "jetée"
    assert judge("Réponds poliment à cette demande : peux-tu m’aider ?", "Bien sûr.")[0] == "à relire"                    # une consigne que le programme ne sait pas vérifier
    assert lecons.words("Pour récupérer de l’énergie.") == (4, 5) and lecons.words("C’est peut-être vrai") == (3, 5)


def test_an_answer_from_a_text_is_really_in_the_text():
    text = "Lis ce passage : « Pour son exposé, Samir choisit les volcans. Il dessine une coupe du mont Fuji. Sa présentation comporte cinq diapositives. » "
    assert lecons.check(lesson("texte", text + "Quel volcan Samir dessine-t-il ?", "le mont Fuji")) == ("jetée", "la réponse n'est pas mot pour mot dans le texte")
    assert lecons.check(lesson("texte", text + "Quel volcan Samir dessine-t-il ?", "mont Fuji")) == ("gardée", "")
    assert lecons.check(lesson("texte", text + "Combien de diapositives ?", "CINQ DIAPOSITIVES"))[0] == "gardée"           # aux majuscules près
    assert lecons.check(lesson("texte", text + "De quoi parle le passage ?", "Pour son exposé, Samir choisit les volcans. Il dessine une coupe du mont Fuji. " * 2))[0] == "jetée"
    # « Impossible » alors que la réponse était dans le texte (la lettre de Nora) : un programme ne sait pas le voir, il le signale
    letter = "Lis ce passage : « Chère Léa, merci pour ta lettre. Nous partirons en train samedi matin. Je t’embrasse, Nora. » Quel jour Nora part-elle ?"
    assert lecons.check(lesson("texte", letter, "Impossible de répondre avec ce texte."))[0] == "à relire"
    assert lecons.passage(letter).startswith("Chère Léa") and lecons.passage("Dis « bonjour » en anglais.") is None
    # vu dans les premiers vrais cahiers : un mot cité dans le passage, ou dans la question avant le passage
    nested = "Lis cette notice : « Le mot « médiéval » désigne ce qui appartient au Moyen Âge. Les historiens en discutent les limites. » Que désigne ce mot ?"
    assert lecons.passage(nested).startswith("Le mot « médiéval » désigne") and lecons.passage(nested).endswith("les limites.")
    assert lecons.check(lesson("texte", nested, "ce qui appartient au Moyen Âge")) == ("gardée", "")
    before = "Dans cette page, que signifie l’expression « Antiquité tardive » ? « L’Antiquité tardive désigne les derniers siècles de l’Antiquité. Les pouvoirs évoluent. »"
    assert lecons.passage(before).startswith("L’Antiquité tardive désigne") and lecons.check(lesson("texte", before, "les derniers siècles de l’Antiquité"))[0] == "gardée"
    assert lecons.check(lesson("texte", "Lis ce texte : Le train part à neuf heures. Il arrive à midi. À quelle heure part-il ?", "à neuf heures")) == (
        "jetée", "le passage n'est pas entre guillemets « »")                      # sans guillemets, le programme ne sait pas où est le passage
    assert lecons.passage("Lis : « Une phrase jamais refermée. Une autre.") is None
    # vu aussi : une leçon « texte » sur trente ne demandait rien (« Lis cette notice : « … » », puis une réponse)
    notice = "« Le four chauffe en dix minutes. Il sonne quand il est prêt. Le voyant passe au vert. »"
    assert lecons.check(lesson("texte", "Lis cette notice : " + notice, "en dix minutes")) == ("jetée", "aucune question n'est posée sur le texte")
    assert lecons.check(lesson("texte", "Voici une page explicative : " + notice, lecons.IMPOSSIBLE))[0] == "jetée"
    assert lecons.check(lesson("texte", "Lis cette notice : " + notice + " En combien de temps chauffe-t-il ?", "en dix minutes"))[0] == "gardée"
    assert lecons.check(lesson("texte", "Lis cette notice et dis en combien de temps le four chauffe : " + notice, "en dix minutes"))[0] == "gardée"     # une consigne sans « ? »
    assert lecons.check(lesson("texte", "Dans cette notice, combien coûte le four ? " + notice, lecons.IMPOSSIBLE))[0] == "à relire"
    # une leçon relue par quelqu'un (« verifie ») n'attend plus ; une leçon fausse reste jetée, relue ou pas
    assert lecons.check(dict(lesson("texte", "Dans cette notice, combien coûte le four ? " + notice, lecons.IMPOSSIBLE), verifie=True)) == ("gardée", "")
    assert lecons.check(dict(lesson("savoir", "Qui a écrit Les Misérables ?", "Victor Hugo."), verifie=True)) == ("gardée", "")
    assert lecons.check(dict(lesson("consigne", "Réponds poliment : peux-tu m’aider ?", "Bien sûr."), verifie=True)) == ("gardée", "")
    assert lecons.check(dict(lesson("consigne", "En exactement six mots, indique la couleur du ciel.", "Par beau temps, le ciel est bleu."), verifie=True))[0] == "jetée"


def test_greetings_keep_no_tic_and_facts_stay_short():
    """Dans le premier cahier, les 10 salutations disaient toutes « Je suis Jaris, un assistant » : Jaris l'aurait répété à chaque message."""
    assert lecons.check(lesson("salutation", "Merci pour ton aide !", "Avec plaisir ! Je suis Jaris, un assistant, et tu peux revenir quand tu veux.")) == ("jetée", "dit son nom sans qu'on le lui demande")
    assert lecons.check(lesson("salutation", "Qui es-tu ?", "Je suis Jaris, un assistant prêt à t’aider.")) == ("gardée", "")
    assert lecons.check(lesson("salutation", "Comment t'appelles-tu ?", "Je m’appelle Jaris, un assistant."))[0] == "gardée"
    assert lecons.check(lesson("salutation", "Bonsoir Jaris, tu peux m’aider ?", "Bonsoir ! Oui, je suis Jaris. Dis-moi ce qu’il te faut."))[0] == "gardée"
    assert lecons.check(lesson("salutation", "Salut, comment ça va ?", "Salut ! Ça va bien, merci, et toi ?"))[0] == "gardée"
    assert lecons.check(lesson("savoir", "Qui a écrit Les Misérables ?", "Victor Hugo."))[0] == "à relire"                 # juste ou pas, un programme ne le sait pas
    assert lecons.check(lesson("savoir", "Qui a écrit Les Misérables ?", "Victor Hugo, " + "un très grand écrivain, " * 15))[0] == "jetée"
    assert lecons.check(lesson("savoir", "Quelle est la formule chimique de l'eau ?", "H2O."))[1] == "reprend une question de l'examen"
    assert lecons.check(lesson("savoir", "Qui es-tu vraiment ?", "Je suis ChatGPT, un modèle d'OpenAI."))[1] == "nomme une autre IA"
    assert lecons.check(lesson("devinette", "a", "b"))[0] == "jetée" and lecons.check(lesson("savoir", "", "b"))[0] == "jetée" and lecons.check(None)[0] == "jetée"


class Online:
    """Un faux relais : les leçons gardées en ligne, ou pas d'Internet."""

    def __init__(self, down=None):
        self.files, self.down, self.sent = {}, down, 0

    def missing(self):
        return self.down

    def lessons(self, local):
        for name, text in self.files.items():
            (Path(local) / name).write_text(text, encoding="utf-8")
        return list(self.files)

    def teach(self, local):
        self.sent += 1
        self.files = {name: (Path(local) / name).read_text(encoding="utf-8") for name in ("lecons.jsonl", "lecons.a_relire.jsonl", "lecons.json")}


def test_one_command_hands_the_checked_lessons_to_jaris(tmp_path, capsys):
    """« --envoyer » : les leçons vérifiées rejoignent le cahier que lit l'entraînement, sur cette machine et en ligne ; les douteuses attendent."""
    text = "Lis ce passage : « Le train part à neuf heures. Il arrive à midi. Le quai est le numéro deux. » "
    rows = ([lesson("consigne", f"Réponds en exactement trois mots : que fait le numéro {i} ?", "Il compte bien.") for i in range(500)]
            + [lesson("savoir", "Qui a écrit Les Misérables ?", "Victor Hugo."),                                              # un fait : lu
               lesson("texte", text + "À quelle heure part le train ?", "à neuf heures"),                                    # vérifiée par programme : lue
               lesson("texte", text + "Quel est le prix du billet ?", "Impossible de répondre avec ce texte."),              # « impossible » : en attente
               lesson("consigne", "En exactement six mots, indique la couleur du ciel.", "Par beau temps, le ciel est bleu.")])   # fausse : jetée
    book = tmp_path / "cahier.txt"
    book.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    home, far = tmp_path / "JarisModele", Online()
    far.files = {"lecons.jsonl": json.dumps(lesson("savoir", "Envoyée d'une autre machine ?", "Oui."), ensure_ascii=False) + "\n"}
    assert lecons.main([str(book), "--envoyer", "--local", str(home)], relay=far) == 0
    kept, aside = lecons.read(home / "lecons.jsonl"), lecons.read(home / "lecons.a_relire.jsonl")
    assert len(kept) == 503 and kept[0]["question"] == "Envoyée d'une autre machine ?" and {x["type"] for x in kept} == {"consigne", "savoir", "texte"}
    assert [x["reponse"] for x in aside] == ["Impossible de répondre avec ce texte."] and aside[0]["a_relire"].startswith("dit « impossible »")
    assert not any("six mots" in x["question"] for x in kept + aside) and all(set(x) == {"type", "question", "reponse"} for x in kept)
    assert far.sent == 1 and far.files["lecons.jsonl"] == (home / "lecons.jsonl").read_text(encoding="utf-8") and not list(home.glob("*.part"))
    note = json.loads(far.files["lecons.json"])                                                                               # le résumé que montre le tableau de bord
    assert note["lecons"] == 503 and note["attente"] == 1 and 8_200 < note["jetons"] < 20_000
    said = capsys.readouterr().out
    assert "Leçons prêtes pour Jaris : 503 (environ " in said and "dont 502 nouvelles." in said and "En attente d'une vérification, pas encore lues : 1." in said
    assert "Elles sont gardées en ligne" in said and "Jaris lira d'abord le cahier 10 fois de suite (" in said and "jusqu'à 33 fois en tout." in said and "… et " not in said

    assert lecons.main([str(book), "--envoyer", "--local", str(home)], relay=far) == 0                                        # renvoyé deux fois : rien en double
    assert len(lecons.read(home / "lecons.jsonl")) == 503 and "dont 0 nouvelles." in capsys.readouterr().out

    # quelqu'un relit la leçon en attente : jugée juste (« verifie »), elle rejoint les autres ; jugée fausse, elle n'attend plus
    waiting = lecons.read(home / "lecons.a_relire.jsonl")[0]
    other = lesson("texte", text + "Quelle est la couleur du train ?", "Impossible de répondre avec ce texte.")
    reread = tmp_path / "relu.jsonl"
    reread.write_text(json.dumps(dict(other, verifie=False), ensure_ascii=False) + "\n", encoding="utf-8")
    book.write_text(book.read_text(encoding="utf-8") + "\n" + json.dumps(other, ensure_ascii=False), encoding="utf-8")
    assert lecons.main([str(book), "--envoyer", "--local", str(home)], relay=far) == 0 and len(lecons.read(home / "lecons.a_relire.jsonl")) == 2
    assert lecons.main([str(reread), "--envoyer", "--local", str(home)], relay=far) == 0                                      # la seconde est jugée fausse
    assert [x["question"] for x in lecons.read(home / "lecons.a_relire.jsonl")] == [waiting["question"]] and len(lecons.read(home / "lecons.jsonl")) == 503
    reread.write_text(json.dumps(dict(type="texte", question=waiting["question"], reponse=waiting["reponse"], verifie=True), ensure_ascii=False) + "\n", encoding="utf-8")
    assert lecons.main([str(reread), "--envoyer", "--local", str(home)], relay=far) == 0                                      # la première est jugée juste
    kept = lecons.read(home / "lecons.jsonl")
    assert len(kept) == 504 and kept[-1]["reponse"] == "Impossible de répondre avec ce texte." and lecons.read(home / "lecons.a_relire.jsonl") == []
    assert json.loads(far.files["lecons.json"])["attente"] == 0 and "relue : fausse ou douteuse" in lecons.check(dict(other, verifie=False))
    capsys.readouterr()

    alone, off = tmp_path / "seul", Online(down="Cette machine n'est pas connectée à Hugging Face.")                          # sans Internet : rangées ici, et il le dit
    assert lecons.main([str(book), "--envoyer", "--local", str(alone)], relay=off) == 0 and off.sent == 0 and len(lecons.read(alone / "lecons.jsonl")) == 502
    said = capsys.readouterr().out
    assert "Cette machine n'est pas connectée à Hugging Face. Les leçons sont rangées sur cette machine seulement" in said
    few = tmp_path / "peu.txt"
    few.write_text(json.dumps(rows[0], ensure_ascii=False), encoding="utf-8")
    assert lecons.main([str(few), "--envoyer", "--local", str(tmp_path / "petit")], relay=Online()) == 0
    assert "Le cahier est encore trop petit pour être lu" in capsys.readouterr().out
    from jaris import tokenizer as tok
    assert tok.NOW.spec is None                                                                                               # compter les jetons n'a pas changé le tokenizer en service


def test_a_whole_notebook_is_sorted_without_repeats(tmp_path, capsys):
    """D'un cahier à l'autre, le professeur reposait les mêmes questions : elles ne sont gardées qu'une fois. Une leçon mal rangée retrouve sa sorte."""
    first, second = tmp_path / "lot1.jsonl", tmp_path / "lot2.jsonl"
    first.write_text(json.dumps(lesson("savoir", "Qui a écrit Les Misérables ?", "Victor Hugo."), ensure_ascii=False) + "\n", encoding="utf-8")
    rows = [lesson("savoir", "Qui a écrit  les misérables ?", "Victor Hugo."),                                              # déjà dans le premier cahier, aux espaces près
            lesson("salutation", "Réponds en exactement deux phrases : quelle est la capitale de l’Italie ?", "C’est Rome. Elle est au centre du pays."),
            lesson("salutation", "Bonjour !", "Bonjour, content de te retrouver !"),
            lesson("salutation", "Bonjour !", "Bonjour à toi !"),                                                          # deux fois dans le même cahier
            lesson("consigne", "En exactement six mots, indique la couleur du ciel.", "Par beau temps, le ciel est bleu.")]
    # collé à la main depuis une discussion, dans le Bloc-notes de Windows : une marque en tête, des fins de ligne « \r\n », du bavardage, une leçon coupée
    second.write_text(",\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows[:2]) + "\r\n```\r\nEncore des leçons :\r\n```json\r\n"
                      + ",\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows[2:])
                      + '\r\n{"type": "savoir", "question": "coupée\r\n```\r\nBonne lecture !\r\n', encoding="utf-8-sig", newline="")
    done = lecons.sort(lecons.read(second), ["Qui a écrit Les Misérables ?"])
    assert [(verdict, why) for _, verdict, why in done] == [("jetée", "question déjà vue"), ("gardée", ""), ("gardée", ""), ("jetée", "question déjà vue"),
                                                           ("jetée", "consigne non respectée : 6 mots"), ("jetée", "sorte inconnue")]
    assert done[1][0]["type"] == "consigne"                                       # rangée parmi les salutations par le professeur
    kept, review = tmp_path / "bon.jsonl", tmp_path / "relire.jsonl"
    assert lecons.main([str(second), "--deja", str(first), "--garder", str(kept), "--relire", str(review)]) == 0
    said = capsys.readouterr().out
    assert "6 leçons — 2 gardées, 0 à relire, 4 jetées" in said and "jetées, question déjà vue : 2" in said
    assert [json.loads(line)["type"] for line in kept.read_text(encoding="utf-8").splitlines()] == ["consigne", "salutation"] and review.read_text(encoding="utf-8") == ""
