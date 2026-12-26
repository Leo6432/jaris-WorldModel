"""L'examen officiel (jaris/official.py) : répartir le travail selon la machine, répondre à plusieurs questions à la fois, choisir les questions de l'examen rapide."""
import json
import sys

import pytest
import torch

pytest.importorskip("lm_eval")
from jaris import official, tokenizer as tok                 # noqa: E402
from jaris.versions import latest                            # noqa: E402

GO = 1e9
QUESTIONS = ["Bonjour", "Écris un programme qui affiche les nombres de 1 à 5", "Qui es-tu ?", "Que fait ce programme ?\nx = 3\nprint(x + 2)",
             "Écris une boucle qui additionne les nombres de 1 à 10 et affiche le total, puis explique " * 3, "Merci", "a",
             "Écris un programme qui affiche 7", "Quelle est la capitale de la France ? " * 12]


@pytest.fixture(scope="module")
def version_1():
    """La version 1, chargée comme pendant l'examen : un vrai modèle entraîné, où chaque jeton regarde vraiment les précédents."""
    path = latest()
    if path is None:
        pytest.skip("aucune version enregistrée")
    threads = torch.get_num_threads()
    official.start(str(path))
    torch.set_num_threads(threads)                           # l'examen règle le nombre de fils : on le remet pour les autres essais
    yield official.MODEL
    tok.use(None)


def written():
    """Des réponses à écrire de toutes sortes : questions courtes et longues, arrêts différents, longueurs différentes."""
    jobs = []
    for q in QUESTIONS:
        jobs += [(len(jobs), q, dict(until=["\n"], max_gen_toks=40)), (len(jobs) + 1, q, dict(until=[], max_gen_toks=160)),
                 (len(jobs) + 2, q, dict(until=["\n\n", "print"], max_gen_toks=160))]
    return jobs


def test_a_small_model_uses_every_core_and_a_big_one_only_what_fits_in_memory():
    """Le grand modèle pèse 4 Go : quatre copies ne tiennent pas dans 15 Go de mémoire, et l'examen plantait avant de commencer."""
    assert official.crew(10e6, 4, 15 * GO) == (4, 1) and official.crew(10e6, 16, 60 * GO) == (4, 4)     # la version 1 : comme avant
    assert official.crew(3.96 * GO, 4, 15 * GO) == (1, 4)                                                # le grand modèle ici : une copie, tous les cœurs
    assert official.crew(3.96 * GO, 16, 60 * GO) == (4, 4) and official.crew(3.96 * GO, 12, 25 * GO) == (2, 6)
    assert official.crew(3.96 * GO, 8, 2 * GO) == (1, 8)                                                  # trop peu de mémoire : on essaie quand même, avec une seule
    assert official.crew(10e6, 2, None) == (2, 1) and official.crew(3.96 * GO, 8, None) == (1, 8)         # mémoire inconnue : prudent pour un gros modèle
    assert official.crew(10e6, None, None) == (1, 1)
    free = official.free_memory()
    assert free is None or free > 0


def test_answers_written_several_at_a_time_are_the_same_as_one_by_one(version_1, monkeypatch):
    """Sur une carte graphique, le modèle écrit plusieurs réponses à la fois : la note ne doit pas en dépendre."""
    jobs = written()
    one = [official.answer(job) for job in jobs]
    assert len({len(text) for text in one}) > 8               # les réponses s'arrêtent bien à des moments différents
    assert official.answers(jobs) == one
    sizes = []
    real = official.step
    monkeypatch.setattr(official, "step", lambda ids, *rest: sizes.append(len(ids)) or real(ids, *rest))
    assert official.answers(jobs) == one
    most = max(sizes)
    assert most > 8 and min(sizes) < most / 2                 # plusieurs à la fois, et celles qui ont fini ne sont plus calculées
    monkeypatch.setattr(official, "slots", lambda: 600)       # peu de mémoire : des paquets plus petits, mêmes réponses
    del sizes[:]
    assert official.answers(jobs) == one and max(sizes) < most


def test_a_drawn_answer_keeps_its_own_draw(version_1):
    """Certains tests tirent la réponse au sort : elle s'écrit seule, avec le même tirage qu'avant."""
    job = (3, "Bonjour", dict(until=[], max_gen_toks=60, do_sample=True, temperature=.8))
    plain = (4, "Bonjour", dict(until=[], max_gen_toks=60))
    assert official.answers([job, plain]) == [official.answer(job), official.answer(plain)]


def test_choices_scored_several_at_a_time_are_the_same_as_one_by_one(version_1):
    pairs = [(q, end) for q in QUESTIONS for end in (" oui", " non", "print(7)", "", "Salut ! Je suis Jaris.")]
    one, many = [official.likely(p) for p in pairs], official.likelies(pairs)
    assert max(abs(a[0] - b[0]) for a, b in zip(one, many)) < 1e-3
    assert [a[1] for a in one] == [b[1] for b in many]
    best = lambda marks: [max(range(5), key=lambda c: marks[i + c][0]) for i in range(0, len(marks), 5)]
    assert best(one) == best(many)                            # le choix retenu à chaque question est le même


def test_packs_take_what_fits_and_never_more_than_asked():
    todo = [[0] * n for n in (1, 2, 3, 10, 11, 50)]
    sizes = lambda groups: [[len(t) for t in g] for g in groups]
    assert sizes(official.packs(todo, lambda n, last: n * len(last) <= 20, 3)) == [[1, 2, 3], [10], [11], [50]]
    assert sizes(official.packs(todo, lambda n, last: n * len(last) <= 22, 8)) == [[1, 2, 3], [10, 11], [50]]
    assert list(official.packs([], lambda n, last: True, 8)) == []


def test_the_quick_exam_always_asks_the_same_questions_drawn_over_the_whole_test():
    assert official.spread(71, 100, "lecture") == list(range(71))            # un petit test passe en entier
    picked = official.spread(9338, 100, "hellaswag")
    assert len(set(picked)) == 100 and picked == sorted(picked) and max(picked) < 9338
    assert all(i * 9338 // 100 <= q < (i + 1) * 9338 // 100 for i, q in enumerate(picked))                # une question par tranche du test
    for n in (101, 119, 164, 178, 400):                                      # un test à peine plus grand : jamais deux fois la même question
        assert len(set(official.spread(n, 100, "petit"))) == 100 and max(official.spread(n, 100, "petit")) < n
    assert picked == official.spread(9338, 100, "hellaswag") != official.spread(9338, 100, "xnli")        # fixe, et propre à chaque test
    assert picked[:5] == [35, 146, 187, 301, 389]                            # le même tirage partout : sinon deux machines ne noteraient pas pareil
    thirds = [sum(q % 3 == r for q in official.spread(6000, 100, "nli")) for r in range(3)]
    assert min(thirds) > 20                                                  # un test rangé « une réponse sur trois » ne fausse pas le choix
    sizes = dict(affaires=58, lettres=102, medecine=36, autres=56, sciences=46, societe=102)             # les 6 parties de MMLU en français
    chosen = official.chosen(sizes, 100, "mmlu")
    assert sum(len(v) for v in chosen.values()) == 100 and list(chosen) == list(sizes)
    assert all(0 <= i < sizes[part] and len(set(v)) == len(v) for part, v in chosen.items() for i in v)
    assert all(abs(len(v) - sizes[part] / 4) <= 1 for part, v in chosen.items())                          # chacune selon sa taille
    assert official.chosen(dict(grande=1000, petite=1), 10)["petite"] == [0]                              # jamais vide : elle passerait en entier
    assert official.chosen(dict(seul=119), 100, "x") == dict(seul=official.spread(119, 100, "x"))


def test_a_quick_exam_never_lands_in_the_file_of_a_complete_one(tmp_path, monkeypatch):
    """Les deux examens n'ont pas le même nombre de questions : leurs résultats ne se mélangent pas."""
    if latest() is None:
        pytest.skip("aucune version enregistrée")
    out = tmp_path / "v.officiel.json"
    out.write_text(json.dumps(dict(tests=dict(humaneval=dict(principale="pass@1,create_test")))), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["official", "--rapide", "--sortie", str(out)])
    with pytest.raises(SystemExit, match="examen complet"):
        official.main()
    assert set(json.loads(out.read_text(encoding="utf-8"))["tests"]) == {"humaneval"}
