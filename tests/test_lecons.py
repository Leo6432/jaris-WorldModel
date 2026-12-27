"""Le correcteur des leçons écrites par un modèle professeur (jaris/lecons.py), sur les vraies erreurs des deux premiers cahiers d'essai."""
import json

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
