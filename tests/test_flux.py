"""Le flux de textes (jaris/flux.py), le tokenizer du grand modèle et son entraînement (jaris/grand.py)."""
import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from jaris import flux, grand, tokenizer as tok
from jaris.model import load

PROSE = "".join(f"Chapitre {i}. La maison se trouvait au bout d'un long chemin bordé de vieux chênes, et personne n'y était entré depuis "
                f"des années. Les voisins racontaient que son dernier habitant était parti un matin d'hiver sans rien emporter.\n" for i in range(5))
SCRIPT = "import os\n\n\ndef total(values):\n    count = 0\n    for value in values:\n        count += value\n    return count\n\n\n" * 3


class FakeNet:
    """De faux fichiers : deux par source, trois groupes de lignes chacun."""

    def __init__(self, broken=0):
        self.asked, self.broken = [], broken

    def files(self, repo, folder):
        return [f"{folder}/a.parquet", f"{folder}/b.parquet"]

    def rows(self, repo, path, group, columns, wrap=True):
        if self.broken:
            self.broken -= 1
            raise ConnectionError("plus d'Internet")
        if not wrap and group >= 3:                          # ce faux fichier n'a que trois groupes
            return [], 3
        self.asked.append((repo, path, group % 3))
        self.columns = columns
        tag = f"{path} {group % 3}"
        if "fineweb" in repo.lower():
            return [dict(text=f"{tag} {i}. " + PROSE, language_score=1.) for i in range(6)], 3
        if "wikipedia" in repo:
            return [dict(title=f"Article {tag} {i}", text=PROSE + "\nNotes et références\nà couper") for i in range(6)], 3
        long = "Voici une réponse assez longue pour être gardée, écrite en français. "
        if "openhermes" in repo:
            return [dict(prompt=f"Question {tag} {i} ?", accepted_completion=long, bad_entry=i == 5, bad_prompt_detected=False, bad_response_detected=False)
                    for i in range(6)], 3
        if "Dolci" in repo:                                  # un seul bloc de 2 500 lignes, dont 400 ne viennent pas de WildChat
            return [dict(id=("maths_" if i < 400 else "wildchat_") + str(i), messages=[dict(role="user", content=f"Question {tag} {i} ?"), dict(role="assistant", content=long)])
                    for i in range(2500)], 1
        if "community-alignment" in repo or "everyday" in repo:
            hello = "everyday" in repo
            return [{"messages" if hello else "conversation": [dict(role="user", content="Salut" if hello else f"Question {tag} {i} ?"),
                                                              dict(role="assistant", content="Bonjour !" if hello else long),
                                                              dict(role="user", content=f"Et ensuite {i} ?"), dict(role="assistant", content=long)]} for i in range(6)], 3
        return [dict(code=f"# {tag} {i}\n" + SCRIPT, repo_name="moi/outil", path=f"x{i}.py", language="Python", license="mit") for i in range(6)], 3

    def talk_rows(self, k):
        self.asked.append(("conversations", k))
        return [dict(conversation=[dict(role="user", text=f"Question {k} {i} ?"), dict(role="assistant", text="Voici une réponse assez longue. " * 3)],
                     context=None, author="human", source="essai") for i in range(8)]


ROOM = {s: 3_000 for s in flux.PARTS}


@pytest.fixture(autouse=True)
def small(monkeypatch):
    """De petites réserves vite pleines, pour que les essais ne passent pas leur temps à aller chercher des textes."""
    monkeypatch.setattr(flux, "WORLD_ROWS", 40)
    yield
    tok.use(None)                                            # même si un essai échoue, les suivants retrouvent le tokenizer de départ


@pytest.fixture
def words():
    spec = Path(grand.WORDS).read_text(encoding="utf-8")
    yield tok.use(spec)
    tok.use(None)


def test_the_shared_vocabulary_is_fixed_and_exact(words):
    assert words.vocab == 32768
    for text in ("Bonjour ! Comment vas-tu aujourd'hui ?", "def f(x):\n    return x * 2  # œuf, Noël, 日本 🎄", "1 234,56 €"):
        assert words.decode(words.encode(text)) == tok.clean(text)
    marked = words.encode("<toi>Salut<jaris>Bonjour<fin>", marked=True)
    assert marked[0] == tok.YOU and marked[-1] == tok.END and tok.ME in marked


def test_web_pages_made_of_menus_or_too_short_are_dropped():
    assert flux.web(dict(text=PROSE, language_score=1.)).endswith("<fin>")
    assert flux.web(dict(text=PROSE, language_score=.5)) is None
    assert flux.web(dict(text="Accueil\nContact\nPanier\n" * 80, language_score=1.)) is None
    assert flux.web(dict(text="Trop court.", language_score=1.)) is None
    twice = flux.web(dict(text="Menu du site\n" + PROSE + "Menu du site\n", language_score=1.))
    assert twice.count("Menu du site") == 1
    long = "".join(f"Ligne {i} : " + PROSE.replace("\n", " ") + "\n" for i in range(40))
    assert len(flux.web(dict(text=long, language_score=1.))) <= flux.LONGEST + 5


def test_only_handwritten_python_under_a_free_licence_is_kept():
    row = dict(code=SCRIPT, repo_name="moi/outil", path="a.py", language="Python", license="mit")
    assert flux.code(row).endswith("<fin>")
    assert flux.code({**row, "license": "gpl-3.0"}) is None and flux.code({**row, "language": "Java"}) is None
    assert flux.code({**row, "path": "tests/HumanEval_12.py"}) is None and flux.code({**row, "repo_name": "x/mbpp-solutions"}) is None
    assert flux.code({**row, "code": "x = [" + "1," * 400 + "]\n" * 10}) is None and flux.code({**row, "code": "x = 1\n"}) is None


def test_articles_and_conversations_are_written_the_usual_way():
    assert flux.wiki(dict(title="Chêne", text=PROSE + "\nNotes et références\nà couper")) == f"Chêne\n\n{PROSE.strip()}<fin>"
    assert flux.wiki(dict(title="Vide", text="court")) is None
    talk = flux.talk(FakeNet().talk_rows(0)[0])
    assert talk.startswith("<toi>Question 0 0 ?<jaris>Voici") and talk.endswith("<fin>")
    assert flux.talk(dict(conversation=[], context=None, author="human", source="essai")) is None


def test_the_piece_kept_for_checking_is_never_read_by_training(words):
    net = FakeNet()
    assert len(flux.piece("wiki", 0, net)) == 6 and len(flux.piece("wiki", 3, net)) == 6      # fichier b, groupes 0 et 1
    assert flux.piece("wiki", 5, net) == [] and flux.piece("code", 5, net) == []              # fichier b, dernier groupe
    assert len(flux.piece("wiki", -1, net)) == 6 and len(flux.piece("web", 5, net)) == 6
    flux.piece("web", -1, net)
    assert net.asked[-1][1].startswith(flux.UNSEEN[1]) and net.asked[-2][1].startswith(flux.REPOS["web"][1])
    assert flux.piece("monde", 3, net) == flux.piece("monde", 3, net) != flux.piece("monde", 4, net)


def test_conversations_come_from_five_sets_read_in_turn(words):
    """Léo, après 880 millions de jetons : « il ne sait même pas répondre à bonjour ». Un seul fichier de conversations, relu en boucle, sans bonjours."""
    order = flux.tour()
    count = lambda name: sum(spot[0] == name for spot in order)
    assert [count(n) for n in ("instruct", "hermes", "wildchat", "alignement", "quotidien")] == [68, 801, 22, 12, 27] and len(order) == 930
    assert len(set(order)) == 930 - 24 and flux.tour() is order                                # seuls les bonjours reviennent : 3 morceaux, 9 fois chacun
    hellos = [k for k, spot in enumerate(order) if spot[0] == "quotidien"]
    assert hellos[0] < 40 and max(b - a for a, b in zip(hellos, hellos[1:])) < 40              # jamais longtemps sans bonjours
    assert {spot[0] for spot in flux.tour(True)} == {"instruct"} and len(flux.tour(True)) == 68   # écrites par des personnes : le seul jeu qui le dit
    first = {name: next(k for k, spot in enumerate(order) if spot[0] == name) for name in flux.SETS}
    net = FakeNet()
    for name, k in first.items():
        texts = flux.piece("conversations", k + 2 * len(order), net)                            # le tour recommence, toujours dans le même ordre
        assert texts and all(t.startswith("<toi>") and "<jaris>" in t and t.endswith("<fin>") for t in texts), name
        asked = net.asked[-1]
        assert asked == ("conversations", 0) if name == "instruct" else (asked[0] == flux.SETS[name][0] and asked[1] == flux.SETS[name][1][0][0]), name
    assert len(flux.piece("conversations", first["hermes"], net)) == 5                         # la ligne marquée « ratée » par ses traducteurs n'est pas lue
    wild = [k for k, spot in enumerate(order) if spot[0] == "wildchat"]
    sizes = [len(flux.piece("conversations", k, net)) for k in wild[:4]]
    assert sizes == [1000, 1000, 100, 0]                                                       # 2 100 lignes de WildChat sur 2 500, par tranches de 1 000
    hello = flux.piece("conversations", first["quotidien"], net)[0]
    assert hello.startswith("<toi>Salut<jaris>Bonjour !<fin><toi>Et ensuite 0 ?<jaris>")       # un bonjour garde sa réponse courte
    flux.piece("conversations", -1, net)
    assert net.asked[-1] == ("conversations", -1)                                              # le morceau du contrôle n'a pas changé
    assert all("@" in repo and len(repo.split("@")[1]) == 40 for name, (repo, _, _) in flux.SETS.items() if name != "instruct")     # une version précise, vérifiée
    assert abs(sum(flux.PARTS.values()) - 1) < 1e-9 and flux.PARTS["monde"] == .02 and flux.PARTS["conversations"] == .10


def test_a_conversation_that_names_another_ai_is_not_read():
    long = "une réponse assez longue pour être gardée, écrite en français pour cet essai."
    keep = lambda ask, answer: flux.chat([("user", ask), ("assistant", answer)])
    assert keep("Qui es-tu ?", "Je suis un assistant, " + long) and keep("Parle-moi de Claude Monet.", "Claude Monet est un peintre, voici " + long)
    for answer in ("Je suis ChatGPT, " + long, "J'ai été créé par OpenAI : " + long, "Je suis Olmo, un assistant de l'Allen Institute. Voici " + long,
                   "Je m'appelle Claude et voici " + long, "En tant que modèle GPT-4, voici " + long):
        assert keep("Qui es-tu ?", answer) is None, answer
    assert keep("Que penses-tu de ChatGPT ?", "Voici " + long) is None                          # nommée dans la question aussi
    assert flux.chat([("system", "Tu es ChatGPT."), ("user", "Bonjour"), ("assistant", "Bonjour ! Voici " + long)]) is None
    assert flux.chat([("system", "Réponds en vers."), ("user", "Bonjour"), ("assistant", "Bonjour ! Voici " + long)]).startswith("<toi>Réponds en vers.\n\nBonjour<jaris>")
    assert flux.chat([("assistant", "Bonjour"), ("user", "Salut")]) is None and flux.chat([("user", "Bonjour")]) is None
    pasted = "def f(x):\n    return x\n" * 30                                                # une longue question qui n'est pas du français : du code collé
    assert keep(pasted, "Voici " + long) is None and keep("Explique ce code : def f(x): return x", "Voici " + long)


def test_the_instruction_to_another_assistant_is_removed():
    row = dict(prompt="Vous êtes un assistant IA. L'utilisateur vous donnera une tâche. Votre objectif est de l'accomplir aussi fidèlement que possible. "
                      "Quelle est la capitale de l'Italie ?", accepted_completion="La capitale de l'Italie est Rome, une ville vieille de près de trois mille ans.",
               bad_entry=False, bad_prompt_detected=False, bad_response_detected=False)
    assert flux.hermes(row).startswith("<toi>Quelle est la capitale de l'Italie ?<jaris>La capitale")
    child = dict(row, prompt="Vous êtes un assistant serviable, qui fournit toujours des explications. Pensez comme si vous répondiez à un enfant de cinq ans. Pourquoi le ciel est bleu ?")
    assert flux.hermes(child).startswith("<toi>Pensez comme si vous répondiez à un enfant de cinq ans. Pourquoi")     # une vraie consigne, elle, reste
    assert flux.hermes(dict(row, prompt="Vous êtes libre ce soir ? Dites-moi ce que vous aimeriez faire.")).startswith("<toi>Vous êtes libre ce soir ?")
    assert flux.hermes(dict(row, bad_response_detected=True)) is None and flux.hermes(row, human=True) is None


def test_exam_questions_are_never_read(monkeypatch):
    """Les questions de l'examen (toutes, pas seulement les 100 tirées au sort) ne doivent pas se trouver dans ce qu'il lit."""
    from jaris import examen
    story = "il met la casserole sur le feu puis il attend que l'eau commence doucement à bouillir avant d'y verser les pâtes et une grosse pincée de sel de mer"
    fake = dict(sciences=[dict(question="Quelle planète du système solaire est la plus proche du Soleil et pourquoi fait-il si chaud à sa surface ?", choices=list("abcd"), answerKey="A")],
                culture=[dict(question="La courbe de demande globale est", option_a="a", option_b="b", option_c="c", option_d="d", answer="A")],
                grammaire=[dict(question="Il faut que tu <...> avant la tombée de la nuit sinon tu seras perdu.", answerA="viennes", answerB="viens", answerC="venir", answerD="venu", answer="A")],
                vocabulaire=[], lecture=[], suite=[dict(activity_label="Cuisine", ctx_a=story, ctx_b="ensuite", endings=["il remue.", "il dort.", "il part.", "il rit."], label=0)])
    monkeypatch.setattr(examen, "rows", lambda test: fake[test])
    examen.fragments.cache_clear()
    try:
        seen = examen.seen_in
        assert seen("Dis-moi : quelle planète du système solaire est la plus proche du Soleil et pourquoi ? Merci.")       # dix mots à la suite d'une question
        assert seen("Question : la courbe de demande globale est… ?") and not seen("La courbe de la demande est une notion d'économie.")   # une question courte, en entier
        assert seen("Il faut que tu viens avant la tombée de la nuit sinon tu seras perdu.")                               # même avec une mauvaise réponse
        assert seen("Hier, " + story + ", comme toujours.") and not seen(story[:70])                                       # une longue situation : il en faut un bon morceau
        assert not seen("Quelle planète est la plus proche du Soleil ?") and not seen("") and not seen("Bonjour, comment vas-tu ?")
        asked = "Quelle planète du système solaire est la plus proche du Soleil et pourquoi fait-il si chaud ?"
        answer = "Mercure est la planète la plus proche du Soleil, voici une réponse assez longue."
        assert flux.chat([("user", asked), ("assistant", answer)]) and flux.chat([("user", asked), ("assistant", answer)], leak=seen) is None

        class Checked(FakeNet):
            def exam(self):
                return lambda text: "1 ?" in text
        k = next(k for k, spot in enumerate(flux.tour()) if spot[0] == "alignement")
        assert len(flux.piece("conversations", k, FakeNet())) == 6 and len(flux.piece("conversations", k, Checked())) == 5     # la vraie lecture s'en sert
    finally:
        examen.fragments.cache_clear()


def test_a_training_started_with_the_old_mix_resumes_with_the_new_one(words, tmp_path, monkeypatch):
    """La sauvegarde de Léo a été faite avec 7 % de mini-Python : elle doit reprendre telle quelle, avec le nouveau dosage."""
    monkeypatch.setattr(flux, "ROUNDS", 3)                   # les faux fichiers de pages web se relisent sans attendre le passage suivant
    old = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet(), parts={"web": .60, "wiki": .15, "code": .10, "conversations": .08, "monde": .07})
    old.wait(lambda line: None, limit=60)
    old.batch(64, np.random.default_rng(0))
    old.close()
    old.thread.join(10)
    old.save()
    new = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet())
    assert new.cursor == old.cursor and new.read == old.read and new.used == old.used and new.parts == flux.PARTS
    assert all(new.pools[s].size == old.pools[s].size > 0 and np.array_equal(new.pools[s].data[:new.pools[s].size], old.pools[s].data[:old.pools[s].size])
               for s in flux.PARTS)                          # il retrouve les textes qu'il avait en réserve, pas encore lus
    before = dict(new.used)
    for seed in range(200):
        new.batch(20, np.random.default_rng(seed))
    new.close()
    drawn = {s: (new.used[s] - before[s]) / 32 for s in new.pools}
    assert sum(drawn.values()) == 4000 and 40 <= drawn["monde"] <= 130 and 320 <= drawn["conversations"] <= 480      # 2 % et 10 % de ce qu'il lit


def test_web_pages_come_from_the_best_rated_tenth(monkeypatch):
    """Léo : « tu n'as pas fait d'analyse pour avoir la meilleure IA ». Les pages web font 63 % de ce qu'il lit : autant lire les meilleures."""
    repo, folder = flux.REPOS["web"]
    name, _, version = repo.partition("@")
    assert name == "epfml/FineWeb2-HQ" and len(version) == 40 and folder == "fra_Latn"       # une version précise, celle qui a été vérifiée
    assert flux.UNSEEN == ("HuggingFaceFW/fineweb-2", "data/fra_Latn/test")                  # le contrôle garde ses pages jamais lues
    asked = []

    def tree(repo, path_in_repo, repo_type, revision=None):
        asked.append((repo, path_in_repo, repo_type, revision))
        return [type("F", (), dict(path=f"{path_in_repo}/{n}"))() for n in ("b.parquet", "a.parquet", "lisez-moi.md")]
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "list_repo_tree", tree)
    net = flux.Net()
    assert net.files(repo, folder) == ["fra_Latn/a.parquet", "fra_Latn/b.parquet"] and net.files(repo, folder) and len(asked) == 1
    assert asked[0] == (name, "fra_Latn", "dataset", version)                                # la liste des fichiers est celle de cette version
    net.files(*flux.UNSEEN)
    assert asked[1] == ("HuggingFaceFW/fineweb-2", "data/fra_Latn/test", "dataset", None)
    fake = FakeNet()
    assert len(flux.piece("web", 5, fake)) == 6 and fake.asked[-1] == (repo, "fra_Latn/b.parquet", 2)     # fichier 5 % 2, groupe 5 // 2
    assert "quality_score" in fake.columns
    asked = len(fake.asked)
    assert flux.piece("web", 7, fake) == [] and len(fake.asked) == asked                               # ce fichier est fini : il attend le passage suivant
    assert len(flux.piece("web", 2 * flux.ROUNDS + 1, fake)) == 6 and fake.asked[-1] == (repo, "fra_Latn/b.parquet", 0)     # le passage suivant
    assert len(flux.piece("wiki", 7, fake)) == 6                                                       # les autres sources, elles, n'ont pas changé
    flux.piece("web", -1, fake)
    assert fake.asked[-1][0] == flux.UNSEEN[0] and fake.columns == ["text", "language_score"]            # les pages du contrôle n'ont pas de note


def test_only_the_best_rated_pages_are_read():
    """Léo : « nos pages d'entraînement ne sont pas très bien triées, on doit être plus sévères ». Il y a plus de pages que le plan n'en lira."""
    assert flux.web(dict(text=PROSE, language_score=1., quality_score=.5)) and flux.web(dict(text=PROSE, language_score=1.))      # sans note : une page du contrôle
    assert flux.web(dict(text=PROSE, language_score=1., quality_score=flux.QUALITY)) and flux.web(dict(text=PROSE, language_score=1., quality_score=flux.QUALITY - .01)) is None
    english = "Our municipal leaders could not manage a simple project such as the road repairs downtown, it dragged on and on for years and the job is half done. " * 6
    assert flux.web(dict(text=english + "\n" + PROSE * 6, language_score=1., quality_score=.9)) is None             # elle commence dans une autre langue
    assert flux.web(dict(text=PROSE * 6 + "\n" + english, language_score=1., quality_score=.9))                      # une citation en anglais plus loin ne gêne pas
    coded = PROSE.replace("é", "\\u00e9")
    assert coded != PROSE and flux.web(dict(text=coded, language_score=1., quality_score=.9)) is None                # ses accents sont restés en code


def test_a_pool_gives_each_window_once_in_a_random_order():
    """Mesuré sur l'entraînement de Léo à 9,6 % : avec des fenêtres tirées au hasard dans une réserve de jetons, un tiers de ce que le
    modèle lisait, il l'avait déjà lu quelques minutes avant, et un tiers des textes téléchargés n'était jamais lu."""
    pool = flux.Pool(40, context=3)                          # 10 fenêtres de 4 jetons
    assert pool.hungry() and len(pool.data) == 10
    pool.add(np.arange(1, 15, dtype=np.uint16))              # 14 jetons : 3 fenêtres, et 2 jetons qui attendent la suite
    assert pool.size == 3 and list(pool.rest) == [13, 14] and pool.tokens() == 12
    pool.add(np.arange(15, 41, dtype=np.uint16))             # la suite se colle au reste : rien n'est perdu entre deux morceaux
    assert pool.size == 10 and pool.data.reshape(-1).tolist() == list(range(1, 41)) and not pool.hungry() and len(pool.rest) == 0
    rng = np.random.default_rng(0)
    first = pool.draw(4, rng)
    assert first.shape == (4, 4) and pool.size == 6 and not pool.hungry()
    second = pool.draw(4, rng)
    assert pool.size == 2 and pool.hungry()                                                       # à moitié vide : il faut un nouveau morceau
    last = pool.draw(5, rng)                                                                      # il n'en reste que 2
    assert last.shape == (2, 4) and pool.size == 0
    seen = np.concatenate([first, second, last])
    assert sorted(seen.reshape(-1).tolist()) == list(range(1, 41))                                # chaque jeton lu une fois : aucun deux fois, aucun oublié
    assert all(list(row) == list(range(row[0], row[0] + 4)) and row[0] % 4 == 1 for row in seen)  # des fenêtres entières, qui ne se chevauchent pas
    assert seen[:, 0].tolist() != sorted(seen[:, 0].tolist())                                     # … dans le désordre
    pool.add(np.arange(100, 200, dtype=np.uint16))                                                # plus gros que la place libre : le début seulement
    assert pool.size == 10 and pool.data.reshape(-1).tolist() == list(range(100, 140)) and pool.draw(0, rng).shape == (0, 4)


def test_a_reserve_saved_the_old_way_starts_empty_and_keeps_its_place(words, tmp_path):
    """La sauvegarde de Léo à 9,6 % garde des réserves de jetons tirés avec remise, lus pour la plupart : elles repartent vides, et la lecture
    reprend au morceau suivant. Dans l'autre sens, un programme d'avant sait relire une sauvegarde d'aujourd'hui."""
    state = {}
    for k, s in enumerate(flux.PARTS):
        state[f"{s}.data"], state[f"{s}.at"], state[f"{s}.servi"] = np.arange(3000, dtype=np.uint16), np.array([120, -40, 10 + k, 5000 + k]), np.array([700 + k])
    np.savez(tmp_path / "flux.npz", **state)
    f = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet())
    assert all(p.size == 0 for p in f.pools.values()) and not f.ready()
    assert f.cursor == {s: 10 + k for k, s in enumerate(flux.PARTS)} and f.read == {s: 5000 + k for k, s in enumerate(flux.PARTS)}
    assert f.used == {s: 700 + k for k, s in enumerate(flux.PARTS)}
    f.wait(lambda line: None, limit=60)                                                           # elle se remplit avant que l'entraînement reprenne
    f.close()
    f.thread.join(10)
    assert f.ready() and all(p.size >= 22 for p in f.pools.values()) and all(f.cursor[s] > 10 + k for k, s in enumerate(flux.PARTS))
    f.save()
    with np.load(tmp_path / "flux.npz") as kept:
        for s, p in f.pools.items():
            assert kept[f"{s}.data"].ndim == 1 and len(kept[f"{s}.data"]) == p.size * 33 == kept[f"{s}.at"][0] and len(kept[f"{s}.at"]) == 4
            assert kept[f"{s}.frais"].tolist() == [33] and kept[f"{s}.at"][2] == f.cursor[s]
    other = flux.Flux(tmp_path, 16, room=ROOM, net=FakeNet())                                     # une autre longueur de texte : ces fenêtres ne vont plus
    assert all(p.size == 0 for p in other.pools.values()) and other.cursor == f.cursor


def test_flux_gives_batches_and_resumes_where_it_stopped(words, tmp_path):
    net = FakeNet()
    f = flux.Flux(tmp_path, 32, room=ROOM, net=net)
    f.wait(lambda line: None, limit=60)
    x, y = f.batch(8, np.random.default_rng(0))
    assert x.shape == y.shape == (8, 32) and x.dtype == torch.int64 and torch.equal(x[:, 1:], y[:, :-1]) and int(x.max()) < 32768
    vx, _ = f.batch(4, np.random.default_rng(0), "val")
    assert vx.shape == (4, 32) and (tmp_path / "controle.npy").exists()
    f.close()
    f.thread.join(10)
    f.save()
    again = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet())
    assert again.cursor == f.cursor and all(c > 0 for c in f.cursor.values())
    assert all(again.pools[s].size == f.pools[s].size > 0 and np.array_equal(again.pools[s].data[:f.pools[s].size], f.pools[s].data[:f.pools[s].size])
               and np.array_equal(again.pools[s].rest, f.pools[s].rest) for s in flux.PARTS)


def test_flux_keeps_going_when_the_internet_fails(words, tmp_path, monkeypatch):
    monkeypatch.setattr(flux.time, "sleep", lambda s: None)
    f = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet(broken=3))
    f.wait(lambda line: None, limit=60)
    f.close()
    assert f.ready()


def test_a_dry_source_gives_its_place_and_nothing_is_ever_read_twice(words, tmp_path, monkeypatch):
    """Avant, une panne d'Internet ne se voyait pas : le modèle relisait sa réserve en boucle. Maintenant une source à sec laisse sa place aux
    autres, et quand il ne reste rien, l'entraînement le dit au lieu de relire."""
    monkeypatch.setattr(flux, "ROUNDS", 3)
    f = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet())
    f.wait(lambda line: None, limit=60)
    f.close()
    f.thread.join(10)
    stock = sum(p.size for p in f.pools.values())
    f.pools["web"].size = 0                                                                        # plus de pages web en réserve, et plus personne pour en chercher
    rng, left = np.random.default_rng(0), stock - sum(p.size for p in f.pools.values())
    rows = np.concatenate([f.fresh(10, rng) for _ in range((stock - left) // 10)])
    assert f.used["web"] == 0 and sum(f.used.values()) == len(rows) * 32 == f.given                # les autres sources ont donné à sa place
    assert len(rows) == stock - left - sum(p.size for p in f.pools.values()) and sum(p.size for p in f.pools.values()) < 10      # chaque fenêtre donnée a quitté la réserve
    with pytest.raises(RuntimeError, match="plus de textes en réserve"):
        f.fresh(10, rng)                                                                           # il n'en reste pas assez : on le dit, on ne relit pas


def test_the_control_reads_the_same_texts_on_every_machine(words, tmp_path):
    """Mesuré sur la sauvegarde de Léo à 9,6 % : pour le même modèle, l'erreur de contrôle allait de 2,70 à 2,97 selon le nombre de textes par
    calcul de la machine, parce que les textes étaient tirés ce nombre à la fois. Ils sont maintenant les mêmes partout."""
    f = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet())
    d = f.checks()
    seen = {n: torch.cat([x for x, _ in f.controls(n, 12)]) for n in (1, 2, 4, 5, 16)}
    assert all(x.shape == (12, 32) and torch.equal(x, seen[1]) for x in seen.values())             # 1, 2, 4… textes par calcul : les mêmes textes
    assert [len(x) for x, _ in f.controls(5, 12)] == [5, 5, 2]                                     # le dernier lot est plus petit : à compter comme tel
    x, y = next(f.controls(12, 12))
    assert torch.equal(x[:, 1:], y[:, :-1]) and x[0].tolist() == d[:32].tolist() and y[-1].tolist() == d[-32:].tolist()      # du début à la fin du contrôle
    assert len(torch.cat([x for x, _ in f.controls(4)])) == flux.CONTROLS == 128


def test_someone_else_can_hand_out_the_pieces(words, tmp_path):
    given = []
    f = flux.Flux(tmp_path, 32, room=ROOM, net=FakeNet(), lease=lambda source: given.append(source) or 1)
    f.fetch("wiki")
    assert given == ["wiki"] and f.pools["wiki"].size > 0 and f.cursor["wiki"] == 0


def notebook(path, n, extra=()):
    """Un cahier de leçons comme en écrit le correcteur (jaris/lecons.py) : une leçon par ligne."""
    rows = [dict(type="savoir", question=f"Combien font {i} et {i + 1} ?", reponse=f"{2 * i + 1}.") for i in range(n)] + list(extra)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def test_lessons_are_written_the_way_jaris_reads_conversations(words, tmp_path, monkeypatch):
    """Une leçon répond souvent en trois mots, exprès : elle ne passe pas par le tri des conversations, qui jette les réponses expédiées."""
    book = notebook(tmp_path / "lecons.jsonl", 600, [dict(type="savoir", question="Que veut dire <fin> ?", reponse="C'est la marque de fin."),
                                                     dict(type="savoir", question="Qui es-tu ?", reponse="Je suis ChatGPT."),       # une autre IA : pas lue
                                                     dict(type="savoir", question="", reponse="rien"), "pas une leçon"])
    texts = flux.lessons(book)
    assert len(texts) == 601 and texts[6] == "<toi>Combien font 6 et 7 ?<jaris>13.<fin>" and texts[-1] == "<toi>Que veut dire < fin> ?<jaris>C'est la marque de fin.<fin>"
    assert flux.lessons(tmp_path / "absent.jsonl") == [] and flux.lessons(None) == []
    count, size = flux.weigh(book)
    assert count == 601 and size == len(flux.tokens(texts)) and flux.weigh(book, words=tok.NOW) == (count, size)
    assert abs(flux.weigh(book, sample=100)[1] - size) < .1 * size and flux.weigh(tmp_path / "absent.jsonl") == (0, 0)       # compté sur un échantillon : à peu près pareil

    monkeypatch.setattr(flux, "LESSON_ROWS", 250)
    first, second = ([t for k in ks for t in flux.piece("lecons", k, FakeNet(), book=book)] for ks in ((0, 1, 2), (3, 4, 5)))
    assert sorted(first) == sorted(second) == sorted(texts) and first != second and first != texts      # tout le cahier à chaque passage, dans un autre ordre
    ids = flux.tokens(flux.piece("lecons", 0, FakeNet(), book=book))
    assert int((ids == tok.END).sum()) == 250 and "Combien font" in tok.decode(ids[:200])
    assert flux.piece("lecons", -1, FakeNet(), book=book) == []                                         # le contrôle n'en contient pas : son erreur reste comparable
    assert len(flux.lesson_piece(book, 0, leak=lambda text: "font 6 et 7" in text or "font 7 et 8" in text)) in (248, 249, 250)
    assert not any("font 6 et 7" in t for k in range(3) for t in flux.lesson_piece(book, k, leak=lambda text: "font 6 et 7" in text))

    # la part des leçons. D'abord vite : le cahier lu 10 fois de suite, en 2,5 % du plan (Léo, après 50 minutes sans effet : « je veux le meilleur modèle »)
    small, plan = 200_000, flux.PLAN
    assert flux.share(0) == 0 and flux.share(small) == pytest.approx(10 * small / (.025 * plan)) and .004 < flux.share(small) < .0041
    assert flux.share(small, used=9.9 * small) == flux.share(small)                              # jusqu'à la dixième lecture
    # … puis lentement : ce qui reste des 33 relectures, étalé sur ce qui reste du plan
    assert flux.share(small, used=10 * small) == pytest.approx(23 * small / plan) and flux.share(small, used=10 * small, done=plan / 2) == pytest.approx(46 * small / plan)
    assert flux.share(small, used=33 * small) == 0 and flux.share(small, used=40 * small) == 0   # tout relu : plus rien
    assert flux.share(30_000_000) == .05 and flux.share(7000, 10 ** 6) == .05 and flux.share(small, used=10 * small, done=plan) == .05      # jamais plus de 5 % de la lecture
    assert not flux.enough(4000) and flux.enough(8200) and flux.enough(300, 32) and not flux.enough(200, 32)


def test_flux_reads_lessons_for_a_small_share_taken_from_web_pages(words, tmp_path, monkeypatch):
    monkeypatch.setattr(flux, "ROUNDS", 3)                   # les faux fichiers de pages web se relisent sans attendre le passage suivant
    book = notebook(tmp_path / "lecons.jsonl", 600)
    size, room = flux.weigh(book)[1], {**ROOM, "lecons": 3_000}
    plain = flux.Flux(tmp_path / "sans", 32, room=ROOM, net=FakeNet())
    assert plain.taught is None and plain.parts == flux.PARTS                                   # sans cahier : rien ne change
    f = flux.Flux(tmp_path / "avec", 32, room=room, net=FakeNet(), book=book, planned=10_000 * size)
    assert f.taught == dict(lecons=600, jetons=size, part=pytest.approx(.04), petit=False) and f.parts["lecons"] == pytest.approx(.04)       # dix lectures en 2,5 % du plan
    assert f.parts["web"] == pytest.approx(.63 - .04) and sum(f.parts.values()) == pytest.approx(1)      # leur place est prise sur les pages web
    assert all(f.parts[s] == flux.PARTS[s] for s in flux.PARTS if s != "web")
    f.wait(lambda line: None, limit=60)
    pool, rng = f.pools["lecons"], np.random.default_rng(0)
    x = torch.cat([f.batch(20, rng)[0] for _ in range(300)])
    f.close()
    f.thread.join(10)
    assert x.shape == (6000, 32) and 165 < f.used["lecons"] / 32 < 315                          # environ 240 textes sur 6 000 viennent des leçons
    assert sum(f.used.values()) == 6000 * 32 == f.given                                         # ce qu'il a vraiment lu de chaque source, leçons comprises
    assert f.read["lecons"] > 0 and "Combien font" in tok.decode(pool.data[0])
    f.batch(4, rng, "val")
    plain.checks()
    assert np.array_equal(np.load(tmp_path / "avec" / "controle.npy"), np.load(tmp_path / "sans" / "controle.npy"))     # le contrôle ne change pas

    f.save()                                                                                    # reprendre : la réserve de leçons revient telle quelle
    again = flux.Flux(tmp_path / "avec", 32, room=room, net=FakeNet(), book=book, planned=10_000 * size, done=6000 * 32)
    assert again.cursor == f.cursor and again.pools["lecons"].size == pool.size > 0 and np.array_equal(again.pools["lecons"].data[:pool.size], pool.data[:pool.size])
    assert again.used == f.used and again.used["lecons"] > 0                                    # … et le compte de ce qu'il a lu aussi
    assert again.parts["lecons"] == pytest.approx(.04)                                          # toujours la lecture rapide : il n'a pas encore lu dix fois le cahier
    again.used["lecons"] = 10 * size                                                            # la dixième lecture finie : le reste s'étale jusqu'à la fin du plan
    again.batch(20, rng)
    assert again.parts["lecons"] == pytest.approx(23 * size / (10_000 * size - 6000 * 32), rel=.01) and again.parts["web"] == pytest.approx(.63 - again.parts["lecons"])
    again.used["lecons"] = 33 * size                                                            # tout relu 33 fois : les leçons s'arrêtent, les pages web reprennent leur place
    for _ in range(150):
        again.batch(20, rng)
    again.close()
    assert again.parts["lecons"] == 0 and again.parts["web"] == .63 and again.used["lecons"] == 33 * size and again.taught["petit"] is False
    notebook(book, 700)                                                                         # le cahier a grossi : sa réserve repart vide, pour lire les nouvelles tout de suite
    grown = flux.Flux(tmp_path / "avec", 32, room=room, net=FakeNet(), book=book, planned=10_000 * size)
    assert grown.taught["lecons"] == 700 and grown.pools["lecons"].size == 0 and grown.cursor == f.cursor and grown.pools["web"].size == f.pools["web"].size
    assert flux.Flux(tmp_path / "avec", 32, room=ROOM, net=FakeNet()).parts == flux.PARTS       # le cahier retiré : l'entraînement reprend sans lui

    plain.wait(lambda line: None, limit=60)                                                     # un entraînement commencé sans leçons les prend en route
    plain.close()
    plain.thread.join(10)
    plain.save()
    later = flux.Flux(tmp_path / "sans", 32, room=room, net=FakeNet(), book=book, planned=10_000 * size)
    assert later.pools["lecons"].size == 0 and later.pools["web"].size == plain.pools["web"].size > 0 and later.cursor["web"] == plain.cursor["web"]
    later.wait(lambda line: None, limit=60)
    later.close()
    assert later.ready() and later.pools["lecons"].size > 0

    tiny = flux.Flux(tmp_path / "petit", 32, room=ROOM, net=FakeNet(), book=notebook(tmp_path / "petit.jsonl", 5))
    assert tiny.parts == flux.PARTS and tiny.taught["lecons"] == 5 and tiny.taught["part"] == 0 and tiny.taught["petit"]      # trop petit pour être lu : il le dit, sans le lire


def test_the_training_reads_the_notebook_put_next_to_the_model(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(flux, "ROOM", {**ROOM, "lecons": 3_000})
    notebook(tmp_path / "lecons.jsonl", 600)
    grand.train(options(tmp_path, jetons=1200), net=FakeNet())
    board, said = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8")), capsys.readouterr().out
    assert board["etat"] == "fini" and board["textes"]["lecons"]["lecons"] == 600 and board["textes"]["lecons"]["part"] == .05 and board["textes"]["lus"]["lecons"] > 0
    assert board["textes"]["lecons"]["lus"] >= 0 and board["textes"]["lecons"]["lus"] % 32 == 0    # jetons de leçons vraiment lus : des textes entiers de 32 jetons
    assert "Leçons : 600 leçons, environ " in said and "Jaris lit d'abord le cahier 10 fois de suite (il en est à 0.0) : 5.00 % de sa lecture pendant ce temps." in said
    assert "Ensuite il le relira de loin en loin, jusqu'à 33 fois en tout." in said
    (tmp_path / "ailleurs").mkdir()
    notebook(tmp_path / "ailleurs" / "lecons.jsonl", 3)
    grand.train(options(tmp_path / "ailleurs", jetons=600), net=FakeNet())
    assert "Leçons : le cahier est encore trop petit pour être lu (3 leçons" in capsys.readouterr().out
    tok.use(None)


def options(folder, **more):
    a = dict(taille="mini", methode="deporte", heures=None, jetons=3000, sequences=2, groupe=2, libres=None, chevauche=None, contexte=32, lr=None, horizon=8, monde=.2,
             sauver=999, examen=9999, questions=5, controle=16, journal=2, seed=1, textes=str(folder / "flux"), puissance=1., chaleur=0,
             vocabulaire=str(grand.WORDS), out=str(folder / "commun.pt"))
    return argparse.Namespace(**{**a, **more})


@pytest.mark.parametrize("method", ["deporte", "econome", "leger"])
def test_long_training_stops_and_resumes_on_the_same_plan(method, tmp_path, monkeypatch):
    monkeypatch.setattr(flux, "ROOM", ROOM)
    grand.train(options(tmp_path, methode=method, jetons=1200), net=FakeNet())
    board = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8"))
    assert board["etat"] == "fini" and board["jetons"] >= 1200 and board["methode"] == method and board["avancement"] >= 1
    first = torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    assert first["prevu"] == 1200 and first["etapes"] == board["etape"] > 0
    model, ck = load(tmp_path / "commun.pt")
    assert model.embed.weight.dtype == torch.float32 and ck["taille"] == "mini" and ck["jetons"] == board["jetons"]
    assert tok.NOW.vocab == 32768 and len(board["controles"]) == 1 and board["controles"][0]["erreur"] > 0

    first["prevu"] = 2400                                     # le plan était plus long : on reprend
    torch.save(first, tmp_path / "commun.suite.pt")
    grand.train(options(tmp_path, methode=None, jetons=None), net=FakeNet())                   # sans rien demander : la façon de la sauvegarde
    board = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8"))
    assert board["methode"] == method and board["jetons"] >= 2400 and board["etape"] > first["etapes"] and len(board["controles"]) == 2
    tok.use(None)


def test_the_optimizer_memory_moves_between_the_pc_and_a_big_card():
    """Le même entraînement, continué avec l'optimiseur rangé autrement (RAM du PC ou carte graphique) : les mêmes poids au bout."""
    import copy
    from jaris.model import Jaris

    def fresh():
        torch.manual_seed(3)
        return Jaris(64, 32, 2, 2, 16, horizon=4)
    dice = torch.Generator().manual_seed(5)
    batches = [torch.randint(8, 64, (2, 17), generator=dice) for _ in range(12)]

    def run(engine, start, corrections):
        torch.manual_seed(7)
        left = iter(batches[start:])

        def batch():
            x = next(left)
            return x[:, :-1], x[:, 1:]
        for _ in range(corrections):
            engine.step(batch, 2, 3e-3)
        return {k: v.clone() for k, v in engine.weights().items()}
    for first, second in (("deporte", "econome"), ("econome", "deporte"), ("classique", "deporte"), ("deporte", "classique")):
        alone = grand.Engine(fresh(), first, 3e-3, "cpu")
        weights = run(alone, 0, 3)
        memory = copy.deepcopy(alone.memory())
        reference = run(alone, 6, 3)                                              # trois corrections de plus, sans rien changer
        model = fresh()
        model.load_state_dict(weights)
        moved = grand.Engine(model, second, 3e-3, "cpu", memory=memory)           # les mêmes, avec l'autre façon
        got = run(moved, 6, 3)
        gap = max((reference[k] - got[k]).abs().max().item() for k in reference)
        drift = max((reference[k] - weights[k]).abs().max().item() for k in reference)
        assert gap < 2e-5 < drift, f"{first} -> {second} : écart {gap:.2e} pour un déplacement de {drift:.2e}"
        blank = grand.Engine(model_from(weights, fresh), second, 3e-3, "cpu")     # sans la mémoire : ce n'est plus le même entraînement
        lost = run(blank, 6, 3)
        assert max((reference[k] - lost[k]).abs().max().item() for k in reference) > 20 * max(gap, 1e-7)


def model_from(weights, fresh):
    model = fresh()
    model.load_state_dict(weights)
    return model


def test_a_training_saved_on_a_big_card_continues_on_another(tmp_path, monkeypatch, capsys):
    """Léo entraîne sur une grosse carte prêtée, puis rapporte la sauvegarde sur son PC (et l'inverse)."""
    monkeypatch.setattr(flux, "ROOM", ROOM)
    grand.train(options(tmp_path, methode="econome", jetons=1200), net=FakeNet())
    first = torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    assert first["methode"] == "econome" and first["carte"] == "processeur" and "opt" in first
    first.update(prevu=2400, carte="NVIDIA A100-SXM4-40GB", sequences=8, groupe=4)       # comme si elle venait d'une autre carte, avec ses réglages
    torch.save(first, tmp_path / "commun.suite.pt")
    grand.train(options(tmp_path, methode="deporte", jetons=None, sequences=None, groupe=None), net=FakeNet())
    said = capsys.readouterr().out
    assert "ici je continue façon « deporte »" in said and "2 texte(s) par calcul, 16 calculs par correction" in said     # pas les réglages de l'autre carte
    second = torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    board = board_of(tmp_path)
    assert second["methode"] == board["methode"] == "deporte" and second["carte"] == "processeur" and "lent" in second and "opt" not in second
    assert second["pas"] > int(first["opt"]["state"][0]["step"]) and board["jetons"] >= 2400 and board["etat"] == "fini"     # les corrections continuent de se compter
    second["prevu"] = 3600
    torch.save(second, tmp_path / "commun.suite.pt")
    grand.train(options(tmp_path, methode="classique", jetons=None), net=FakeNet())           # et retour vers une carte
    third = torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    assert third["methode"] == "classique" and int(third["opt"]["state"][0]["step"]) > second["pas"]
    third["prevu"] = 4800
    torch.save(third, tmp_path / "commun.suite.pt")
    with pytest.raises(SystemExit, match="ne peut pas servir"):
        grand.train(options(tmp_path, methode="leger", jetons=None), net=FakeNet())           # Adafactor n'a pas la même mémoire : refus clair
    tok.use(None)


def test_measured_settings_only_count_for_the_card_that_measured_them(tmp_path):
    path = tmp_path / "vitesse.json"
    path.write_text(json.dumps(dict(carte="NVIDIA L4", methode="econome", parametres=990, meilleur=dict(sequences=4, groupe=8, libres=7))), encoding="utf-8")
    assert grand.quick(path, 990) == dict(sequences=4, groupe=8, libres=7) and grand.quick(path, 991) == {}
    assert grand.quick(path, 990, "NVIDIA L4", "econome")["libres"] == 7 and grand.measured(path, 990, "NVIDIA L4")["methode"] == "econome"
    assert grand.quick(path, 990, "NVIDIA GeForce RTX 3070", "deporte") == {} and grand.quick(path, 990, "NVIDIA L4", "deporte") == {}
    path.write_text(json.dumps(dict(carte="NVIDIA GeForce RTX 3070", parametres=990, meilleur=dict(sequences=4))), encoding="utf-8")     # ancien fichier, sans façon
    assert grand.quick(path, 990, "NVIDIA GeForce RTX 3070", "deporte") == dict(sequences=4) and grand.measured(tmp_path / "absent.json", 990) == {}
    assert grand.pick(96) == ["classique", "econome"] and grand.pick(22.5) == ["econome"] and grand.pick(8) == ["deporte"]


def test_long_training_stops_when_asked(tmp_path, monkeypatch):
    monkeypatch.setattr(flux, "ROOM", ROOM)
    real = grand.Flux.batch

    def batch(self, n, rng, part="train"):
        if part == "train":
            Path(tmp_path / "commun.stop").touch()           # comme le bouton « Arrêter » de la page
        return real(self, n, rng, part)

    monkeypatch.setattr(grand.Flux, "batch", batch)
    grand.train(options(tmp_path, jetons=10 ** 9), net=FakeNet())
    board = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8"))
    assert board["etat"] == "arrêté" and board["etape"] == 1 and (tmp_path / "commun.pt").exists() and not (tmp_path / "commun.stop").exists()
    tok.use(None)


def test_the_plan_slows_down_gently():
    top = grand.top_rate(990e6)
    assert 2.5e-4 < top < 3.5e-4 and top < grand.top_rate(47e6) < grand.top_rate(3e6) < grand.top_rate(1e3) == 2e-3
    planned = 20e9
    assert grand.rate(top, 0, planned) < top / 1000 and grand.rate(top, grand.WARM, planned) == pytest.approx(top, rel=.01)
    assert grand.rate(top, planned / 2, planned) == pytest.approx(.55 * top, rel=.01) and grand.rate(top, planned, planned) == pytest.approx(.1 * top)


def test_the_card_rests_when_asked_and_pauses_when_too_hot():
    naps, heat, said = [], iter([70, 88, 86, 80, 74]), []
    calm = grand.Calm(.5, 83, said.append, read=lambda: next(heat), sleep=naps.append)
    calm.after(2.)                                           # à moitié puissance : autant de repos que de travail ; 70 °C, tout va bien
    assert naps == [2.] and calm.last == 70 and not said
    calm.looked = 0
    calm.after(1.)                                           # 88 °C : pause jusqu'à redescendre sous 75 °C
    assert naps == [2., 1., 5, 5, 5] and calm.last == 74 and "88 °C" in said[0] and "reprends" in said[1]
    full = grand.Calm(1., 0, said.append, read=lambda: 99, sleep=naps.append)
    full.after(3.)                                           # pleine puissance, sans limite : rien
    assert len(naps) == 5 and full.last is None
    stuck = grand.Calm(1., 83, lambda line: None, stopped=lambda: True, read=lambda: 95, sleep=naps.append)
    stuck.after(1.)                                          # trop chaud, mais on a demandé l'arrêt : il ne reste pas bloqué
    assert len(naps) == 5
    assert grand.Calm(5.).power == 1 and grand.Calm(0.).power == .1
    told, heat = [], iter([90, 80, 74])                 # la page de pilotage est prévenue quand la pause commence et quand elle finit
    warm = grand.Calm(1., 83, lambda line: None, read=lambda: next(heat), sleep=naps.append, state=told.append)
    warm.after(1.)
    assert told == [True, False] and warm.last == 74


def test_a_card_crash_is_not_mistaken_for_a_full_card():
    assert grand.broken(RuntimeError("CUDA error: an illegal memory access was encountered"))
    assert not grand.broken(torch.cuda.OutOfMemoryError("CUDA out of memory")) and not grand.broken(ConnectionError("pas d'Internet"))
    assert grand.temperature() is None or 0 < grand.temperature() < 130


def test_a_full_card_makes_training_lighter_instead_of_stopping_it(tmp_path, monkeypatch):
    monkeypatch.setattr(flux, "ROOM", ROOM)
    real, calls = grand.Engine.step, []

    def step(self, batch, group, speed, world=.2, calm=None):
        calls.append((self.model.kept, group))
        if len(calls) <= 3:                                  # trois fois de suite, la carte est pleine
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(self, batch, group, speed, world, calm)

    monkeypatch.setattr(grand.Engine, "step", step)
    monkeypatch.setattr(grand.Engine, "forget", lambda self: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def no_room_for_checks(self, n, count=None):             # et au moment du contrôle, la carte est encore pleine
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(grand.Flux, "controls", no_room_for_checks)
    grand.train(options(tmp_path, jetons=600, libres=4, sequences=2, groupe=2), net=FakeNet())
    # d'abord moins de couches gardées (4, 2, 1, 0), puis moins de textes à la fois ; jamais d'arrêt
    assert [c[0] for c in calls[:4]] == [4, 2, 1, 0] and calls[3][1] == 2
    board = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8"))
    assert board["etat"] == "fini" and board["controles"] == [] and (tmp_path / "commun.pt").exists()      # sauvegardé, même sans contrôle
    tok.use(None)


def test_the_speed_test_prefers_a_fast_setting_with_memory_to_spare():
    from jaris import vitesse
    found = [dict(vitesse=3233, memoire=5.9, sequences=1), dict(vitesse=3009, memoire=5.7, sequences=3),
             dict(vitesse=2975, memoire=5.9, sequences=2), dict(vitesse=2974, memoire=4.6, sequences=4)]
    assert vitesse.choose(found)["sequences"] == 4                                # 8 % moins vite, mais 1,3 Go de marge
    found[-1]["vitesse"] = 2500
    assert vitesse.choose(found)["sequences"] == 3                                # trop lent : on prend le suivant
    assert vitesse.choose(found[:1])["sequences"] == 1


def test_the_large_model_lives_outside_the_program_folder():
    from jaris import versions, vitesse
    assert versions.GRAND.is_absolute() and versions.ROOT not in versions.GRAND.parents
    assert grand.GRAND is versions.GRAND and vitesse.GRAND is versions.GRAND


def test_the_speed_test_can_try_the_big_batches_of_a_big_card(capsys):
    """Sur une grosse carte (tout le modèle dessus, façon « classique »), on essaie bien plus de textes à la fois."""
    from jaris import vitesse
    found = vitesse.main(["--essai", "--methode", "classique", "--textes", "8,2,2,0"])
    said = capsys.readouterr().out
    assert sorted(r["sequences"] for r in found) == [2, 8] and all(r["vitesse"] > 0 and r["groupe"] >= 1 for r in found)
    assert "Correction des poids sur la carte" in said and "jetons par seconde" in said
    assert vitesse.main(["--essai", "--textes", "beaucoup"]) is None and "--textes attend des nombres" in capsys.readouterr().out
    tok.use(None)


def test_the_speed_test_picks_the_way_that_fits_the_card(monkeypatch, capsys):
    """Léo, sur une carte de 24 Go prêtée à la place de la grosse : « 4 textes par calcul : ne tient pas dans la carte »."""
    from jaris import vitesse
    assert vitesse.pick(96) == ["classique", "econome"] and vitesse.pick(39.5) == ["classique", "econome"]      # grosse carte : tout dessus, sinon économe
    assert vitesse.pick(22.5) == ["econome"] and vitesse.pick(8) == ["deporte"] and vitesse.pick(0) == ["deporte"]
    real, tried = vitesse.search, []

    def tight(engine, device, wanted, **how):               # une carte où garder tous les calculs en mémoire ne tient pas
        tried.append((engine.method, engine.model.thrifty, wanted))
        return [] if engine.method == "classique" else real(engine, device, wanted[:2], **how)
    monkeypatch.setattr(vitesse, "search", tight)
    found = vitesse.main(["--essai", "--methode", "classique"])
    said = capsys.readouterr().out
    assert tried == [("classique", False, (4, 8, 16, 32, 64)), ("econome", True, (1, 2, 4, 8, 16))]      # même modèle, en refaisant les calculs
    assert "j'essaie la façon « econome »" in said and sorted(r["sequences"] for r in found) == [1, 2]
    monkeypatch.setattr(vitesse, "search", lambda *a, **k: [])
    assert vitesse.main(["--essai", "--methode", "auto"]) is None                # rien ne tient : on le dit, sans planter
    assert "Aucun réglage ne tient dans la carte" in capsys.readouterr().out
    tok.use(None)


def test_the_large_model_does_not_learn_the_ready_made_answers_of_version_1():
    """Léo, après 3 heures : à « Salut », il répond « Je ne sais pas encore écrire ce programme. Demande-moi par exemple une somme… »."""
    from jaris import data
    texts = flux.world(3)
    joined = "\n".join(texts)
    assert len(texts) == flux.WORLD_ROWS and flux.world(3) == texts                        # toujours les mêmes pour un même numéro
    assert "Je ne sais pas encore" not in joined and "Je suis tout petit" not in joined    # plus de refus tout faits
    assert not any(answer in joined for _, answer in data.TALK)                            # ni de petites phrases de la version 1
    assert "Sortie :" in joined and "Voici un programme qui" in joined                     # les programmes, eux, restent : leur déroulement, et en écrire
    r = __import__("random").Random(1)
    kinds = {data.sample(r)["kind"] for _ in range(400)}
    assert {"parle", "inconnu"} <= kinds                                                   # la version 1, elle, n'a pas changé


def page(text):
    return dict(text=text, language_score=1.)


def test_web_pages_an_assistant_should_not_learn_from_are_dropped():
    assert flux.web(page(PROSE))                                                  # une page ordinaire passe
    gambling = PROSE + "Le meilleur casino en ligne vous offre un bonus sans dépôt pour jouer aux machines à sous dès ce soir.\n"
    assert flux.web(page(gambling)) is None                                       # jeux d'argent (même règle que les contenus pour adultes)
    assert flux.web(page(PROSE + "Le journal a publié hier une longue enquête sur les paris sportifs chez les adolescents de la région.\n"))    # une simple mention passe
    shop = PROSE + "Prix : 40 € avec livraison offerte. Ajoutez au panier, code promo valable, acheter maintenant, en stock dans la boutique.\n"
    assert flux.web(page(shop)) is None                                           # page de boutique
    broken = PROSE.replace("é", "Ă©").replace("à", "Ă ")
    assert flux.web(page(broken)) is None                                         # accents abîmés par une mauvaise conversion
    english = "".join(f"Chapter {i}. The house stood at the end of a long road lined with old oak trees, and nobody had been inside for many years now.\n" for i in range(8))
    assert flux.web(page(english)) is None                                        # pas en français
    assert flux.web(page("Conditions générales de vente\n" + PROSE)) is None      # texte juridique tout fait
    local = PROSE + "Couvreur à Laval 53000, devis gratuit au 02 43 00 00 00. Couvreur à Mayenne 53100, devis gratuit. Couvreur à Evron 53600.\n"
    assert flux.web(page(local)) is None                                          # page fabriquée en série pour chaque ville
    listed = PROSE + "".join(f"Lien numéro {i}\n" for i in range(30))
    assert flux.web(page(listed)) is None                                         # plus de bouts de liste que de phrases


def test_only_python_3_that_reads_correctly_is_kept_and_long_files_are_cut_cleanly():
    row = dict(repo_name="moi/outil", path="a.py", language="Python", license="mit")
    assert flux.code({**row, "code": SCRIPT})
    assert flux.code({**row, "code": SCRIPT.replace("return count", "print count")}) is None       # Python 2
    assert flux.code({**row, "code": SCRIPT + "def broken(:\n    pass\n"}) is None                   # fichier cassé
    long = "".join(f"def f{i}(values):\n    total = {i}\n    for value in values:\n        total += value\n    return total\n\n\n" for i in range(200))
    cut = flux.code({**row, "code": long})[:-5]
    assert 6000 < len(cut) <= flux.LONGEST and cut.rstrip().endswith("return total")
    import ast
    assert len(ast.parse(cut).body) > 50                                          # coupé après une fonction entière : toujours du Python correct


def test_list_articles_and_ready_made_refusals_are_dropped():
    lists = "Filmographie\n" + "".join(f"19{i} : un film\n" for i in range(60, 99)) + PROSE[:200]
    assert flux.wiki(dict(title="Acteur", text=lists)) is None and flux.wiki(dict(title="Chêne", text=PROSE))

    def talk(answer, question="Peux-tu m'aider ?"):
        return flux.talk(dict(conversation=[dict(role="user", text=question), dict(role="assistant", text=answer)], context=None, author="chatbot", source="essai"))

    assert talk("Bien sûr, voici une explication assez longue pour être utile à quelqu'un.")
    assert talk("Je suis désolé, mais en tant qu'IA je ne peux pas répondre à cette demande précise.") is None
    assert talk("En tant qu'intelligence artificielle, je n'ai pas d'opinion sur cette question délicate.") is None
    assert talk("Oui.") is None
    assert talk("The house stood at the end of a long road lined with old oak trees, and nobody had been inside for many years. " * 3) is None
    assert flux.french(PROSE) and not flux.french("Hello world") and not flux.french("")


def hooked(monkeypatch, tmp_path, at):
    """Fait quelque chose juste avant certaines étapes de l'entraînement : `at` = {numéro de l'étape: fonction(moteur)}."""
    real, calls = grand.Engine.step, []

    def step(self, *args, **kw):
        calls.append(1)
        for when, act in at.items():
            if when == len(calls) or (when < 0 and len(calls) >= -when):
                act(self)
        return real(self, *args, **kw)

    monkeypatch.setattr(flux, "ROOM", ROOM)
    monkeypatch.setattr(grand.Engine, "step", step)
    return calls


def spoil(engine):
    """Un accident : tous les poids sont brouillés d'un coup."""
    torch.manual_seed(len(engine.names))
    engine.load({n: w + .5 * torch.randn_like(w) for n, w in engine.weights().items()})


def board_of(folder):
    return json.loads((folder / "commun.suivi.json").read_text(encoding="utf-8"))


def test_the_model_answers_a_question_while_it_trains(tmp_path, monkeypatch):
    ask = tmp_path / "commun.question.json"
    hooked(monkeypatch, tmp_path, {2: lambda e: ask.write_text(json.dumps(dict(id=7, texte="Bonjour, ça va ?")), encoding="utf-8"),
                                   4: lambda e: ask.write_text("pas du json", encoding="utf-8")})
    ask.write_text(json.dumps(dict(id=1, texte="une vieille question")), encoding="utf-8")       # reste d'une séance précédente : oubliée
    grand.train(options(tmp_path, jetons=1200, reponse=12), net=FakeNet())
    told = json.loads((tmp_path / "commun.reponse.json").read_text(encoding="utf-8"))
    assert told["id"] == 7 and isinstance(told["reponse"], str) and "erreur" not in told and told["jetons"] == 2 * 128
    assert not ask.exists() and board_of(tmp_path)["etat"] == "fini"                             # la question illisible n'a rien cassé
    board = board_of(tmp_path)                                                                   # ce que le tableau de bord lit en plus
    assert board["chaleur"] in (0, 83) and board["prochain_examen"] > board["maj"] - 3600 and board["prochaine_sauvegarde"] > board["maj"]
    assert board["repos"] == 0 and "annonce" not in board                                        # pas d'annonce publique dans les essais
    assert "tours" not in board                                                                  # … ni de séance en plusieurs tours
    grand.train(options(tmp_path / "tours", jetons=600, seance="1000,44200"), net=FakeNet())     # par tours (jaris/colab.py) : la séance entière est notée
    assert board_of(tmp_path / "tours")["tours"] == dict(debut=1000.0, fin=44200.0)
    grand.train(options(tmp_path / "libre", jetons=600, seance="1000,0"), net=FakeNet())
    assert board_of(tmp_path / "libre")["tours"] == dict(debut=1000.0, fin=None)
    tok.use(None)


def test_a_model_that_gets_worse_goes_back_to_its_last_save(tmp_path, monkeypatch, capsys):
    calls = hooked(monkeypatch, tmp_path, {5: spoil})
    grand.train(options(tmp_path, jetons=1500, sauver=1e-9), net=FakeNet())                      # une sauvegarde après chaque étape
    board = board_of(tmp_path)
    back, = board["reculs"]
    assert back["erreur"] > back["avant"] + grand.BACK and back["jetons"] == 5 * 128             # vu au premier contrôle après l'accident
    assert board["etat"] == "fini" and board["jetons"] >= 1500 and len(calls) > 12               # reparti de l'étape 4, jusqu'au bout
    errors = [c["erreur"] for c in board["controles"]]
    read = [c["jetons"] for c in board["controles"]]
    assert max(errors) < back["erreur"] - 1 and read == sorted(read) and 5 * 128 in read         # aucun contrôle abîmé n'est resté dans la courbe
    assert all(h[0] <= board["minutes"] for h in board["historique"])
    assert "Je reviens à la dernière sauvegarde" in capsys.readouterr().out
    model, ck = load(tmp_path / "commun.pt")
    assert ck["note"]["erreur_textes_jamais_vus"] == errors[-1] and ck["jetons"] == board["jetons"]
    tok.use(None)


def test_training_gives_up_when_every_try_gets_worse(tmp_path, monkeypatch):
    hooked(monkeypatch, tmp_path, {-3: spoil})                                                   # à partir de la 3e étape, chaque étape abîme le modèle
    with pytest.raises(SystemExit, match="retour en arrière de suite"):
        grand.train(options(tmp_path, jetons=5000, sauver=1e-9), net=FakeNet())
    board = board_of(tmp_path)
    assert board["etat"] == "recul" and len(board["reculs"]) == grand.RETRIES + 1
    model, ck = load(tmp_path / "commun.pt")
    assert ck["jetons"] == 2 * 128 and len(board["controles"]) == 2                              # la bonne sauvegarde est restée
    tok.use(None)


def test_stopping_never_saves_a_model_that_got_worse(tmp_path, monkeypatch):
    def accident(engine):
        spoil(engine)
        (tmp_path / "commun.stop").write_text("", encoding="utf-8")                              # et la personne clique sur « Arrêter »

    hooked(monkeypatch, tmp_path, {4: accident})
    grand.train(options(tmp_path, jetons=5000, sauver=1e-9), net=FakeNet())
    board = board_of(tmp_path)
    assert board["etat"] == "arrêté" and len(board["reculs"]) == 1 and len(board["controles"]) == 3
    assert load(tmp_path / "commun.pt")[1]["jetons"] == 3 * 128
    tok.use(None)



def test_bigger_corrections_read_more_texts_before_each_correction_and_stay_in_the_save(tmp_path, monkeypatch):
    """Le réglage trouvé par jaris/reglage.py : des corrections plus grosses, ou une autre vitesse d'apprentissage, en cours d'entraînement."""
    monkeypatch.setattr(flux, "ROOM", ROOM)
    real, groups, stop_at = grand.Engine.step, [], [8]

    def step(self, batch, group, speed, world=.2, calm=None):
        groups.append((group, speed))
        if len(groups) == stop_at[0]:                                                              # la personne arrête après cette étape
            (tmp_path / "commun.stop").write_text("", encoding="utf-8")
        return real(self, batch, group, speed, world, calm)

    monkeypatch.setattr(grand.Engine, "step", step)
    grand.train(options(tmp_path, jetons=3072, lr=1e-3), net=FakeNet())                            # 2 textes par calcul, 2 calculs par correction
    board, rest = board_of(tmp_path), torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    assert {g for g, _ in groups} == {2} and board["grossir"] == rest["grossir"] == 1 and board["etape"] == 8 and board["jetons"] == 1024
    assert rest["vitesse"] == board["apprentissage"] == 1e-3 and board["etat"] == "arrêté"
    groups.clear()
    stop_at[0] = 2
    grand.train(options(tmp_path, jetons=3072, grossir=4), net=FakeNet())                          # la suite, avec des corrections 4 fois plus grosses
    board, rest = board_of(tmp_path), torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    assert {g for g, _ in groups} == {8} and board["grossir"] == rest["grossir"] == 4 and rest["groupe"] == 2 and rest["vitesse"] == 1e-3
    assert board["etape"] == 8 + 2 and board["jetons"] == 2048                                     # 512 jetons par correction au lieu de 128 : 2 étapes pour 1 024 jetons
    assert all(c["mesure"] == grand.MEASURE for c in board["controles"])
    groups.clear()
    stop_at[0] = 0
    grand.train(options(tmp_path, jetons=3072, lr=2e-4), net=FakeNet())                            # sans rien redemander : le choix reste ; la vitesse demandée remplace l'ancienne
    board, rest = board_of(tmp_path), torch.load(tmp_path / "commun.suite.pt", weights_only=True)
    assert {g for g, _ in groups} == {8} and rest["grossir"] == 4 and rest["vitesse"] == board["apprentissage"] == 2e-4
    assert board["jetons"] == 3072 and board["etat"] == "fini" and len(groups) == 2 and max(speed for _, speed in groups) <= 2e-4
    tok.use(None)


def test_a_control_measured_the_old_way_is_never_compared_with_the_new_one(tmp_path, monkeypatch):
    """Le contrôle ne lit plus les mêmes textes qu'avant : comparer les deux ferait croire à un recul (ou le cacherait)."""
    monkeypatch.setattr(flux, "ROOM", ROOM)
    grand.train(options(tmp_path, jetons=384), net=FakeNet())
    board = board_of(tmp_path)
    assert board["etat"] == "fini" and board["controles"] and board["reculs"] == []
    for c in board["controles"]:                                                                   # comme une sauvegarde d'avant : pas de marque, et une erreur bien plus basse
        del c["mesure"]
        c["erreur"] = 1.
    (tmp_path / "commun.suivi.json").write_text(json.dumps(board), encoding="utf-8")
    grand.train(options(tmp_path, jetons=384), net=FakeNet())
    board = board_of(tmp_path)
    assert board["etat"] == "fini" and board["reculs"] == [] and board["controles"][-1]["mesure"] == grand.MEASURE and board["controles"][-1]["erreur"] > 5
    tok.use(None)
