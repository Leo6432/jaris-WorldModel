"""L'examen officiel (jaris/official.py) : répartir le travail selon la machine, répondre à plusieurs questions à la fois, choisir les questions de l'examen rapide."""
import argparse
import json
import sys
import types
from pathlib import Path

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


def test_a_drawn_answer_keeps_its_own_draw(version_1, monkeypatch):
    """Certains tests tirent la réponse au sort, 10 fois par question : chacune garde son tirage, seule ou dans un paquet."""
    job = (3, "Bonjour", dict(until=[], max_gen_toks=60, do_sample=True, temperature=.8))
    plain = (4, "Bonjour", dict(until=[], max_gen_toks=60))
    assert official.answers([job, plain]) == [official.answer(job), official.answer(plain)]
    drawn = [(i, q, dict(until=["\n\n"], max_gen_toks=80, do_sample=True, temperature=.8)) for i, q in enumerate(QUESTIONS * 2)]     # 18 tirages : deux par question
    one = [official.answer(job) for job in drawn]
    assert len(set(one)) > 12 and one[:9] != one[9:]                              # ce sont bien des tirages : la même question ne donne pas deux fois la même réponse
    sizes, real = [], official.step
    monkeypatch.setattr(official, "step", lambda ids, *rest: sizes.append(len(ids)) or real(ids, *rest))
    assert official.answers(drawn) == one and max(sizes) > 8                      # écrites à plusieurs, elles sont les mêmes qu'une par une
    assert official.answers(list(reversed(drawn))) == list(reversed(one))         # … et ne dépendent pas de leurs voisines dans le paquet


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


def test_the_time_left_follows_the_work_already_done(tmp_path):
    """Le temps restant : le temps passé, rapporté à la part du travail faite. Avant d'en savoir assez, l'ordre de grandeur donné au départ."""
    now, path = [1000.], tmp_path / "suivi" / "examen.json"
    read = lambda: json.loads(path.read_text(encoding="utf-8"))
    eta = official.Eta(["french_bench_grammar", "french_bench_trivia"], True, path, guess=600, clock=lambda: now[0], mode="rapide", qui="Jaris")
    assert eta.total == .5 * 100 + 4 * 100 and eta.left() == 600                # rien de fait : ce qu'on attend au départ
    eta.begin("french_bench_grammar")
    assert read() == dict(mode="rapide", qui="Jaris", etat="en cours", test="french_bench_grammar", numero=1, sur=2, part=0, reste=600, debut=1000, maj=1000)
    now[0] += 30
    eta.end("french_bench_grammar")                                             # 50 faits sur 450 en 30 s : il reste 8 fois plus
    assert round(eta.left()) == 240 and read()["test"] is None
    eta.begin("french_bench_trivia")
    now[0] += 60
    eta.move(.5)                                                                # la moitié du second test : 250 sur 450 en 90 s
    assert round(eta.left()) == 72 and read() == dict(mode="rapide", qui="Jaris", etat="en cours", test="french_bench_trivia", numero=2, sur=2, part=.5556, reste=72, debut=1000, maj=1090)
    eta.move(.2)                                                                # il ne recule jamais
    assert round(eta.left()) == 72
    now[0] += 1
    eta.move(.9)
    assert read()["maj"] == 1090                                                # pendant un test, le fichier n'est pas réécrit à chaque question
    now[0] += 59
    eta.end("french_bench_trivia")
    eta.tell("fini", force=True)
    assert read()["etat"] == "fini" and read()["part"] == 1 and read()["reste"] == 0
    unknown = official.Eta(["french_bench_fquadv2"], False, None, clock=lambda: now[0])
    assert unknown.left() is None and unknown.total == 4 * 800                  # sans ordre de grandeur : il ne dit rien avant de savoir
    long = official.Eta(["cruxeval_output", "french_bench_trivia"], True, None, clock=lambda: now[0])
    assert long.work["cruxeval_output"] == 10 * long.work["french_bench_trivia"]     # ce test demande 10 réponses par question : il pèse dix fois plus (vu chez Léo : « reste moins d'une minute » pendant 6 minutes)
    unknown.tell(force=True)                                                    # et sans fichier, il n'écrit rien
    assert [official.lasts(s) for s in (20, 240, 3540, 7500)] == ["moins d'une minute", "4 min", "59 min", "2 h 05"]
    assert set(official.SIZE) == {t for c in official.EXAM for t in c["tests"]} | set(official.BONUS)     # chaque test a sa taille


def test_a_finished_exam_is_remembered_and_gives_the_next_duration(tmp_path):
    log = tmp_path / "commun.examens.json"
    result = dict(tests={"ifeval": dict(secondes=200), "mbpp": dict(secondes=100)}, modele=dict(jetons=5), machine="sur la carte graphique (RTX)",
                  capacites=[dict(nom="Coder", poids=20, points=4.0)], modele_seul=dict(points=21.5, sur=65, hasard=6.8))
    assert official.expected(log, "rapide", "sur la carte graphique (RTX)", True, True) == 600          # jamais passé ici : un ordre de grandeur, 10 minutes sur une carte
    assert official.expected(log, "complet", "sur le processeur", True, False) == 720 * 60 and official.expected(log, "rapide", "x", False, False) is None
    official.remember(log, result, "rapide")
    official.remember(log, result, "rapide")                                    # le même examen deux fois : une seule ligne
    past = json.loads(log.read_text(encoding="utf-8"))
    assert len(past) == 1 and past[0]["points"] == 21.5 and past[0]["secondes"] == 300 and past[0]["jetons"] == 5 and past[0]["capacites"] == {"Coder": 4.0}
    assert official.expected(log, "rapide", "sur la carte graphique (RTX)", True, True) == 300          # la durée mesurée la dernière fois, sur cette machine
    assert official.expected(log, "rapide", "sur le processeur", True, False) == 120 * 60                # une autre machine : pas comparable
    official.remember(log, dict(result, modele_seul=dict(points=3., sur=15, hasard=3.7)), "complet")      # un examen incomplet n'est pas une note
    official.remember(log, dict(result, modele=dict(jetons=9)), "rapide")
    assert [(e["mode"], e["jetons"]) for e in json.loads(log.read_text(encoding="utf-8"))] == [("rapide", 5), ("rapide", 9)]


def test_an_exam_resumes_where_it_stopped_and_starts_again_when_the_model_has_learned(tmp_path, monkeypatch, capsys):
    """Un examen coupé ne refait pas les tests déjà passés ; mais si le modèle a appris depuis, ses anciens résultats ne sont plus les siens."""
    model, who, asked = tmp_path / "commun.pt", dict(taille="milliard", jetons=5), []
    model.write_bytes(b"x")

    class Exam:
        """Un faux lm-evaluation-harness : il note tout à 50 %, et peut tomber en panne sur un test."""
        __version__, breaks = "0.4.13", None
        tasks = types.SimpleNamespace(TaskManager=lambda: None)

        def simple_evaluate(self, model, tasks, **more):
            asked.append(tasks[0])
            if tasks[0] == self.breaks:
                raise KeyboardInterrupt
            return dict(samples={tasks[0]: [dict(doc_id=i, arguments=[("question", " a"), ("question", " b")], resps=[["a"]]) for i in range(4)]},
                        results={tasks[0]: {"acc,none": .5, "acc_stderr,none": .1}}, configs={tasks[0]: dict(output_type="multiple_choice")})

    class Model:
        def __init__(self, *a, **k): pass
        where, close = (lambda self: "sur le processeur, 1 processus de 4 fil(s)"), (lambda self: None)

    monkeypatch.setattr(official, "JarisLM", Model)
    monkeypatch.setattr(official, "identity", lambda path: dict(who))
    exam = Exam()

    def sit(*tests, **more):
        del asked[:]
        a = argparse.Namespace(modele=str(model), grand=False, reference=None, rapide=False, tests=list(tests), limite=None, sortie=None, suivi=None, refaire=False,
                               processus=None, processeur=True, depot=None)
        vars(a).update(more)
        official.sit(a, exam)
        return list(asked)

    out, follow = tmp_path / "commun.officiel.json", tmp_path / "commun.examen.json"
    read = lambda path: json.loads(path.read_text(encoding="utf-8"))
    assert sit("french_bench_grammar", "french_bench_vocab") == ["french_bench_grammar", "french_bench_vocab"]
    assert set(read(out)["tests"]) == {"french_bench_grammar", "french_bench_vocab"} and read(out)["modele"] == who and read(out)["mode"] == "complet"
    assert read(out)["tests"]["french_bench_vocab"]["questions"] == 4 and read(out)["tests"]["french_bench_vocab"]["hasard"] == .5
    assert read(follow)["etat"] == "fini" and read(follow)["part"] == 1 and read(follow)["qui"] == "Jaris" and official.REPORT is None
    assert sit("french_bench_grammar", "french_bench_vocab") == [] and "déjà passé" in capsys.readouterr().out          # rien n'est refait
    assert sit("french_bench_grammar", "french_bench_vocab", "ifeval") == ["ifeval"]                                     # seulement ce qui manque
    assert sit("french_bench_grammar", "ifeval", refaire=True) == ["french_bench_grammar", "ifeval"]                    # sauf si on le demande
    exam.breaks = "mbpp"                                                         # coupé pendant un test : les tests d'avant sont gardés
    with pytest.raises(KeyboardInterrupt):
        sit("humaneval", "mbpp", "french_bench_xnli")
    assert "humaneval" in read(out)["tests"] and "mbpp" not in read(out)["tests"] and read(follow)["etat"] == "arrêté" and official.REPORT is None
    exam.breaks = None
    assert sit("humaneval", "mbpp", "french_bench_xnli") == ["mbpp", "french_bench_xnli"]                                # il reprend où il s'était arrêté
    who["jetons"] = 9                                                            # le modèle a appris depuis : tout est à refaire, rien d'ancien ne reste
    assert sit("french_bench_grammar") == ["french_bench_grammar"]
    assert set(read(out)["tests"]) == {"french_bench_grammar"} and read(out)["modele"]["jetons"] == 9
    quick = tmp_path / "commun.rapide.json"                                      # l'examen rapide a son propre fichier, à côté
    quick.write_text(json.dumps(dict(tests={"ifeval": dict(principale="x", notes=dict(x=1))}, mode="rapide", modele=who)), encoding="utf-8")
    assert set(read(out)["tests"]) == {"french_bench_grammar"}
    with pytest.raises(SystemExit, match="examen rapide"):
        sit("french_bench_grammar", sortie=str(quick))
    steps = []                                                                   # avec le relais : la dernière sauvegarde et les résultats en ligne d'abord, le résultat gardé en ligne à la fin
    monkeypatch.setattr(official, "bring", lambda depot, folder, follow: steps.append(("sauvegarde", depot, folder, follow)))
    monkeypatch.setattr(official, "collect", lambda depot, home: steps.append(("résultats", depot, home, set(read(out)["tests"]))))
    monkeypatch.setattr(official, "publish", lambda depot, path, log, who: steps.append(("garde", depot, path.name, log.name, who, set(read(path)["tests"]))))
    sit("french_bench_grammar", "ifeval", depot="moi/modele", suivi=str(tmp_path / "suivi.json"))
    assert steps == [("sauvegarde", "moi/modele", tmp_path, str(tmp_path / "suivi.json")), ("résultats", "moi/modele", tmp_path, {"french_bench_grammar"}),
                     ("garde", "moi/modele", "commun.officiel.json", "commun.examens.json", None, {"french_bench_grammar", "ifeval"})]
    del steps[:]
    exam.breaks = "mbpp"                                                         # arrêté en route : ce qui est passé est quand même gardé en ligne
    with pytest.raises(KeyboardInterrupt):
        sit("humaneval", "mbpp", depot="moi/modele")
    assert steps[-1][0] == "garde" and "humaneval" in steps[-1][-1] and "mbpp" not in steps[-1][-1]
    exam.breaks = None


def test_before_the_exam_the_latest_save_is_fetched_when_it_is_online(tmp_path, monkeypatch):
    """Un PC qui a passé le relais à une carte prêtée n'a qu'une vieille copie : l'examen va d'abord chercher la sauvegarde en ligne."""
    from jaris import relais
    home, follow, said, fetched = tmp_path / "JarisModele", tmp_path / "JarisModele" / "examen.suivi.json", [], []

    class Relay:
        online, problem, broken = dict(jetons=911, avancement=.046, machine="Colab"), None, False

        def __init__(self, depot, say=print):
            assert depot == "moi/modele"

        def missing(self):
            return self.problem

        def state(self):
            if self.broken:
                raise OSError("pas d'Internet")
            return self.online

        def fetch(self, local):
            fetched.append(json.loads(follow.read_text(encoding="utf-8"))["etat"])       # pendant le téléchargement, le tableau de bord sait quoi dire
            for name in relais.SAVE:
                (Path(local) / name).write_bytes(b"x")
            (Path(local) / "commun.suivi.json").write_text(json.dumps(dict(jetons=911)), encoding="utf-8")

    monkeypatch.setattr(relais, "Relay", Relay)
    home.mkdir()
    assert official.bring("moi/modele", home, follow, said.append) and fetched == ["copie"] and "4.60 %" in said[-1]     # machine neuve : tout est téléchargé
    assert official.bring("moi/modele", home, follow, said.append) is False and len(fetched) == 1                        # déjà à jour : rien à faire
    Relay.online = dict(jetons=5)
    assert official.bring("moi/modele", home, follow, said.append) is False and len(fetched) == 1                        # ici c'est plus avancé : jamais remplacé
    Relay.online, Relay.problem = dict(jetons=5000), "Pas connecté à Hugging Face."
    assert official.bring("moi/modele", home, follow, said.append) is False and len(fetched) == 1                        # pas connecté : l'examen se fait avec ce qu'il y a
    Relay.problem, Relay.broken = None, True
    assert official.bring("moi/modele", home, follow, said.append) is False and "OSError" in said[-1]                    # pas d'Internet : pareil, sans planter


def test_one_model_that_fails_to_load_does_not_stop_the_others(monkeypatch, capsys):
    seen = []

    def sit(a, lm_eval, who=None):
        seen.append(who)
        if who == "LFM2-700M":
            raise OSError("ce modèle demande une version plus récente de transformers")
    monkeypatch.setattr(official, "sit", sit)
    with pytest.raises(SystemExit, match="Pas mesuré : LFM2-700M"):
        official.main(["--rapide", "--reference", "toutes"])
    assert seen == ["LFM2-700M", "Qwen3.5-0.8B", "Mistral-7B"] and "impossible de le mesurer (OSError" in capsys.readouterr().out      # les suivants sont mesurés quand même
    with pytest.raises(OSError):                                                 # un seul modèle demandé : son erreur se voit en entier
        official.main(["--rapide", "--reference", "LFM2-700M"])
    official.main(["--rapide"])                                                  # et Jaris, comme avant
    assert seen[-1] is None


def test_the_result_is_kept_online_and_read_back_without_ever_blocking_the_exam(tmp_path, monkeypatch):
    from jaris import relais
    kept, said = [], []

    class Relay:
        problem, broken = None, False

        def __init__(self, depot, say=print):
            assert depot == "moi/modele"

        def missing(self):
            return self.problem

        def keep(self, path, name):
            if self.broken:
                raise ConnectionError("coupure")
            kept.append((Path(path).name, name))

        def exams(self, folder):
            if self.broken:
                raise ConnectionError("coupure")
            (Path(folder) / "references").mkdir(parents=True, exist_ok=True)
            (Path(folder) / "references" / "Qwen3-0.6B.rapide.json").write_text(json.dumps(dict(tests=dict(ifeval=dict(principale="x")), modele=dict(nom="Qwen3-0.6B"))), encoding="utf-8")
            return ["references/Qwen3-0.6B.rapide.json"]

    monkeypatch.setattr(relais, "Relay", Relay)
    monkeypatch.setattr(official, "gather", lambda relay, home: __import__("jaris.bareme", fromlist=["gather"]).gather(relay, home, tmp_path / "autres"))
    out, log = tmp_path / "commun.rapide.json", tmp_path / "commun.examens.json"
    out.write_text("{}", encoding="utf-8")
    assert official.publish("moi/modele", out, log, None, said.append) and kept == [("commun.rapide.json", "commun.rapide.json")]      # pas encore de liste d'examens : seulement le résultat
    log.write_text("[]", encoding="utf-8")
    ref = tmp_path / "LFM2-700M.rapide.json"
    ref.write_text("{}", encoding="utf-8")
    assert official.publish("moi/modele", out, log, None, said.append) and kept[-2:] == [("commun.rapide.json", "commun.rapide.json"), ("commun.examens.json", "commun.examens.json")]
    assert official.publish("moi/modele", ref, None, "LFM2-700M", said.append) and kept[-1] == ("LFM2-700M.rapide.json", "references/LFM2-700M.rapide.json")
    assert official.collect("moi/modele", tmp_path / "JarisModele", said.append) == ["references/Qwen3-0.6B.rapide.json"] and (tmp_path / "autres" / "Qwen3-0.6B.rapide.json").exists()
    Relay.broken = True                                                          # une coupure d'Internet : l'examen continue, et il le dit
    assert official.publish("moi/modele", out, log, None, said.append) is False and "il reste sur cette machine" in said[-1]
    assert official.collect("moi/modele", tmp_path / "JarisModele", said.append) == [] and "ConnectionError" in said[-1]
    Relay.broken, Relay.problem = False, "Pas connecté à Hugging Face."          # pas connecté : rien n'est envoyé, rien ne plante
    count = len(kept)
    assert official.publish("moi/modele", out, log, None, said.append) is False and official.collect("moi/modele", tmp_path, said.append) == [] and len(kept) == count


def test_jaris_retakes_the_exam_whenever_asked_but_another_model_is_measured_only_once(tmp_path, monkeypatch, capsys):
    """Léo : « les 3 modèles, on peut juste faire une seule fois rapide et complet et plus jamais, mais Jaris tout le temps quand on veut »."""
    model, asked = tmp_path / "commun.pt", []
    model.write_bytes(b"x")
    every, full = official.planned(True), official.planned(False)
    assert len(every) == 19 and len(full) == 20 and set(full) - set(every) == {"cruxeval_output"}      # l'examen rapide laisse de côté le test aux 10 réponses par question
    assert every[:18] == full[:18] == [t for c in official.EXAM for t in c["tests"]]                 # les 18 tests de la note sont les mêmes, dans le même ordre

    class Exam:
        __version__ = "0.4.13"
        tasks = types.SimpleNamespace(TaskManager=lambda: None)

        def simple_evaluate(self, model, tasks, **more):
            asked.append(tasks[0])
            return dict(samples={tasks[0]: [dict(doc_id=0, arguments=[("question", " a"), ("question", " b")], resps=[["a"]])]},
                        results={tasks[0]: {"acc,none": .5}}, configs={tasks[0]: dict(output_type="multiple_choice")})

    class Model:
        model = types.SimpleNamespace(parameters=lambda: [types.SimpleNamespace(numel=lambda: 700)])

        def __init__(self, *a, **k): pass
        where, close = (lambda self: "sur le processeur"), (lambda self: None)

    monkeypatch.setattr(official, "JarisLM", Model)
    monkeypatch.setattr(official, "other", lambda who, place: Model())
    monkeypatch.setattr(official, "identity", lambda path: dict(taille="milliard", jetons=5))
    monkeypatch.setattr(official, "parts", lambda test, manager: {test: 500})
    monkeypatch.setattr(official, "OTHERS", tmp_path / "references")

    def sit(who=None, **more):
        del asked[:]
        a = argparse.Namespace(modele=str(model), grand=False, reference=who, rapide=True, tests=None, limite=None, sortie=None, suivi=str(tmp_path / "suivi.json"), refaire=False,
                               processus=None, processeur=True, depot=None)
        vars(a).update(more)
        official.sit(a, Exam(), who)
        return list(asked)

    read = lambda name: json.loads((tmp_path / name).read_text(encoding="utf-8"))
    assert sit() == every and read("commun.rapide.json")["modele_seul"]["sur"] == 65
    assert len(read("commun.examens.json")) == 1 and read("commun.examens.json")[0]["points"] == 32.5
    assert sit() == every                                                        # la même sauvegarde, une deuxième fois : il repasse tout l'examen
    assert len(read("commun.examens.json")) == 1                                 # … et sa courbe garde un seul point pour cette sauvegarde
    assert sit("LFM2-700M") == every and read("references/LFM2-700M.rapide.json")["modele"] == dict(nom="LFM2-700M", depot="LiquidAI/LFM2-700M", parametres=700)
    capsys.readouterr()
    assert sit("LFM2-700M") == [] and "ne se mesure qu'une fois" in capsys.readouterr().out      # un modèle de comparaison : mesuré une fois, plus jamais
    assert sit("LFM2-700M", refaire=True) == []                                   # même en le demandant
    assert sit("LFM2-700M", rapide=False) == full                                # l'examen complet : une fois aussi, à part du rapide
    assert sit("LFM2-700M", rapide=False) == [] and sit("Qwen3.5-0.8B") == every   # et chaque modèle a son propre compte
    assert sit(rapide=False) == full and sit(rapide=False) == full               # Jaris, lui, repasse aussi le complet quand on veut
    assert official.merged([dict(mode="rapide", jetons=9, points=2, date="2026-12-27"), dict(mode="complet", jetons=5, points=1, date="2026-12-26")],
                           [dict(mode="rapide", jetons=9, points=3, date="2026-12-28"), dict(mode="rapide", jetons=5, points=4, date="2026-12-20")]) == [
        dict(mode="complet", jetons=5, points=1, date="2026-12-26"), dict(mode="rapide", jetons=5, points=4, date="2026-12-20"), dict(mode="rapide", jetons=9, points=3, date="2026-12-28")]


def test_on_windows_the_code_tests_check_the_programs_themselves(tmp_path, monkeypatch):
    """Vu sur le PC de Léo : « humaneval ERREUR NotImplementedError: This metric is currently not supported on Windows ». La vérification de
    Hugging Face refuse d'y tourner, donc la note « Coder » manquait. Programs fait le même travail, et donne les mêmes résultats sous Linux."""
    kept = tmp_path / "a_garder.txt"
    kept.write_text("x", encoding="utf-8")
    add = "assert add(2, 3) == 5"
    cases = [("def add(a, b):\n    return a + b", add, True), ("def add(a, b):\n    return a * b", add, False),                 # juste, faux
             ("def add(a, b)\n    return a + b", add, False), ("def add(a, b):\n    while True:\n        pass", add, False),      # mal écrit, sans fin
             (f"import os\ndef f():\n    os.remove({str(kept)!r})\n    return 1", "assert f() == 1", False),                      # veut effacer un fichier
             ("import subprocess\ndef f():\n    subprocess.run(['echo', 'x'])\n    return 1", "assert f() == 1", False),         # veut lancer un programme
             ("from typing import List\nimport math\ndef g(xs: List[int]) -> List[int]:\n    return sorted(xs)", "assert g([3, 1, 2]) == [1, 2, 3]", True)]
    marks, results = official.Programs().compute(references=[c[1] for c in cases], predictions=[[c[0]] for c in cases], k=[1], timeout=4.)
    assert [results[i][0][1]["passed"] for i in range(len(cases))] == [c[2] for c in cases] and marks == {"pass@1": pytest.approx(2 / 7)}
    assert kept.exists() and results[3][0][1]["result"] == "timed out" and "SyntaxError" in results[2][0][1]["result"]
    assert results[0][0] == (0, dict(task_id=0, passed=True, result="passed", completion_id=0))               # la même forme de réponse que « code_eval »
    two = official.Programs().compute(references=[add], predictions=[[cases[0][0], cases[1][0]]], k=[1, 2, 5], timeout=4.)[0]
    assert two == {"pass@1": .5, "pass@2": 1.}                                                               # deux réponses dont une juste ; pas de « pass@5 » avec deux réponses
    assert official.Programs().compute(references=[add], predictions=[[cases[0][0]]], k=1, timeout=4.)[0] == {"pass@1": 1.}

    import evaluate
    monkeypatch.setattr(evaluate, "load", lambda path, *args, **more: ("la vraie mesure", path))
    monkeypatch.delenv("JARIS_PROGRAMMES", raising=False)
    assert official.checker(force=False) is False and evaluate.load("code_eval") == ("la vraie mesure", "code_eval")     # ailleurs que sous Windows : rien ne change
    assert official.checker() is (official.os.name == "nt")
    monkeypatch.setattr(evaluate, "load", lambda path, *args, **more: ("la vraie mesure", path))
    assert official.checker(force=True) and isinstance(evaluate.load("code_eval"), official.Programs) and evaluate.load("rouge") == ("la vraie mesure", "rouge")
    assert official.checker(force=True) and isinstance(evaluate.load("code_eval"), official.Programs)            # demandé deux fois : pas deux couches
    monkeypatch.setattr(evaluate, "load", lambda path, *args, **more: ("la vraie mesure", path))
    monkeypatch.setenv("JARIS_PROGRAMMES", "1")
    assert official.checker() and isinstance(evaluate.load("code_eval"), official.Programs)


def test_each_question_keeps_its_own_mark():
    """Sur Reddit : « 5 bonnes réponses de plus sur 100, c'est peut-être 5 problèmes résolus, ou 20 résolus et 15 cassés »."""
    one = dict(samples={"belebele": [dict(doc_id=7, acc=1.0, filter="none"), dict(doc_id=9, acc=0.0, filter="none"), dict(doc_id=11, acc=True, filter="none")]})
    assert official.marks(one, "acc,none") == {"7": 1.0, "9": 0.0, "11": 1.0}
    two = dict(samples={"a": [dict(doc_id=0, exact_match=0.0, filter="flexible-extract"), dict(doc_id=0, exact_match=1.0, filter="strict-match")],
                        "b": [dict(doc_id=0, exact_match=1.0, filter="flexible-extract")]})
    assert official.marks(two, "exact_match,flexible-extract") == {"a:0": 0.0, "b:0": 1.0}      # la mesure principale seulement, partie par partie
    code = dict(samples={"humaneval": [{"doc_id": 0, "pass@1": [["def f"], ["assert f"]], "filter": "create_test"}, {"doc_id": 1, "filter": "create_test"}]})
    assert official.marks(code, "pass@1,create_test") == {} and official.marks(one, None) == {}   # des programmes notés en bloc : rien question par question


def test_two_quick_exams_tell_which_questions_flipped(tmp_path):
    log, said = tmp_path / "commun.examens.json", []
    def exam(tokens, points, good, soft=.5):
        return dict(tests={"belebele": dict(secondes=10, details={str(q): float(q in good) for q in range(10)}),
                           "resume": dict(secondes=10, details={"0": soft, "1": .8}), "mbpp": dict(secondes=5, details={})},
                    modele=dict(jetons=tokens), machine="ici", capacites=[dict(nom="Coder", poids=20, points=4.0)], modele_seul=dict(points=points, sur=65, hasard=6.8))
    official.remember(log, exam(100, 10.0, {0, 1, 2}), "rapide")
    assert official.told(log, said.append) is None and "il y en a 1 pour l'instant" in said[-1]
    official.remember(log, exam(150, 10.4, {0, 1, 5, 6, 7}), "rapide")           # deux de plus au total : trois gagnées, une perdue
    official.remember(log, exam(150, 30.0, set()), "complet")                    # un examen complet ne garde pas ses questions : des milliers
    lines = {(e["mode"], e["jetons"]): e for e in json.loads(log.read_text(encoding="utf-8"))}
    assert set(lines[("rapide", 150)]["questions"]) == {"belebele", "resume"} and "questions" not in lines[("complet", 150)]
    changed = official.told(log, said.append)
    assert changed == {"belebele": dict(questions=10, gagnees=["5", "6", "7"], perdues=["2"], reussies=5.0)}      # le résumé, noté entre 0 et 1, n'est pas compté
    assert "Entre l'examen à 100 jetons lus (10.0 points) et celui à 150 (10.4 points)" in said[-3] and "3 gagnées     1 perdues     5 réussies sur 10" in said[-2]
    assert said[-1] == "  En tout : 3 questions gagnées, 1 perdues, sur 10 notées en tout ou rien."
    assert official.flips(dict(questions={"x": {"0": 1.0}}), dict(questions={"y": {"0": 1.0}})) == {}      # pas les mêmes tests : rien à comparer
    official.remember(log, exam(200, 11.0, {0, 1, 5, 6, 7, 8}), "rapide")         # un troisième examen : depuis le précédent, puis depuis le tout premier
    del said[:]
    assert official.told(log, said.append) == {"belebele": dict(questions=10, gagnees=["8"], perdues=[], reussies=6.0)}
    assert said[0].startswith("Entre l'examen à 150 jetons lus") and said[2] == "  En tout : 1 questions gagnées, 0 perdues, sur 10 notées en tout ou rien."
    assert said[3] == "" and said[4].startswith("Entre l'examen à 100 jetons lus (10.0 points) et celui à 200 (11.0 points)")
    assert said[6] == "  En tout : 4 questions gagnées, 1 perdues, sur 10 notées en tout ou rien."


def test_the_answers_of_a_quick_exam_are_kept_with_what_was_expected(tmp_path):
    """Léo : « peut-être il a eu bon mais compté faux ». On garde la question, la réponse de Jaris et la réponse attendue."""
    choice = dict(samples={"arc": [dict(doc_id=4, acc=0.0, filter="none", target=2, resps=[[(-3.5, False)], [(-1.2, True)], [(-2.0, False)]],
                                        arguments=[("Quel gaz respire-t-on ?\nRéponse :", " azote"), ("Quel gaz respire-t-on ?\nRéponse :", " hélium"),
                                                   ("Quel gaz respire-t-on ?\nRéponse :", " oxygène")])]})
    assert official.replies(choice, "acc,none") == {"4": dict(question="Quel gaz respire-t-on ?\nRéponse :", reponse=" hélium", attendu=" oxygène", note=0.0)}
    written = dict(samples={"trivia": [
        dict(doc_id=0, exact=0.0, filter="none", target="Paris", resps=[["La capitale est Paris."]], filtered_resps=["La capitale est Paris."],
             arguments={"gen_args_0": {"arg_0": "x" * 500 + "Quelle est la capitale de la France ?", "arg_1": {"until": ["\n"]}}}),
        dict(doc_id=1, exact=1.0, filter="autre", target="Rome", resps=[["Rome"]], filtered_resps=["Rome"], arguments=[("?", {})]),
        dict(doc_id=2, exact=1.0, filter="none", target="Rome"),                   # une question d'une forme inattendue : laissée de côté, sans erreur
        dict(doc_id=3, exact=1.0, filter="none", target="Lyon", resps=[["Lyon"]], filtered_resps=["Lyon"], arguments=[("Où est la place Bellecour ?", {})])]})
    kept = official.replies(written, "exact,none")
    assert list(kept) == ["0", "3"] and kept["3"] == dict(question="Où est la place Bellecour ?", reponse="Lyon", attendu="Lyon", note=1.0) and kept["0"]["reponse"] == "La capitale est Paris." and kept["0"]["attendu"] == "Paris" and kept["0"]["note"] == 0.0
    assert kept["0"]["question"].endswith("Quelle est la capitale de la France ?") and len(kept["0"]["question"]) == 400      # la fin de la question : c'est là qu'elle est posée
    out, model = tmp_path / "commun.rapide.json", dict(jetons=150)
    official.noted(out, model, "trivia", kept)
    path = official.noted(out, model, "arc", official.replies(choice, "acc,none"))
    assert path == tmp_path / "commun.rapide.reponses.json" and set(json.loads(path.read_text(encoding="utf-8"))["tests"]) == {"trivia", "arc"}
    said = []
    missed = official.misses(tmp_path / "commun.pt", "trivia", said.append)
    assert list(missed) == ["0"] and said[0] == "trivia : 1 réussies sur 2. Les 1 premières ratées :" and len(said) == 2      # la question réussie n'est pas montrée
    assert "Jaris : La capitale est Paris." in said[1] and "Attendu : Paris" in said[1] and "capitale de la France ?" in said[1]
    assert official.misses(tmp_path / "commun.pt", "inconnu", said.append) is None and said[-1] == "Donne le nom d'un de ces tests : arc, trivia"
    filed = official.filed(out, dict(modele=model))                               # l'examen est fini : ses réponses sont rangées sous son nombre de jetons
    assert filed == tmp_path / "commun.rapide.reponses.150.json" and json.loads(filed.read_text(encoding="utf-8"))["modele"] == model
    official.noted(out, dict(jetons=200), "arc", {})                              # un modèle qui a appris depuis : on repart d'un fichier neuf…
    assert set(json.loads(path.read_text(encoding="utf-8"))["tests"]) == {"arc"} and filed.exists()      # … et l'ancien examen reste rangé
    assert official.filed(tmp_path / "autre.rapide.json", dict(modele=model)) is None and official.misses(tmp_path / "vide.pt", "arc", said.append) is None
    sent = []

    class Online:
        def __init__(self, depot, say=print):
            pass

        def missing(self):
            return None

        def post(self, name, data):
            sent.append((name, data["modele"]))
    import jaris.relais
    real, jaris.relais.Relay = jaris.relais.Relay, Online
    try:
        assert official.share("moi/modele", filed) and sent == [("reponses/commun.rapide.reponses.150.json", model)]      # … et gardées en ligne, à part
        assert not official.share("moi/modele", tmp_path / "absent.json") and not official.share("moi/modele", None) and len(sent) == 1
    finally:
        jaris.relais.Relay = real


def test_a_model_too_big_for_the_card_is_loaded_lighter_and_says_so(monkeypatch):
    """Mistral-7B pèse 13,5 Go : sur la carte de 8 Go de Léo, il ne tient qu'allégé en 4 bits. Les petits modèles ne changent pas."""
    there, absent = lambda name: object(), lambda name: None
    assert not official.lighter("LFM2-700M", 8, there) and not official.lighter("Qwen3.5-0.8B", 8, absent)
    assert not official.lighter("Mistral-7B", 40, absent) and not official.lighter("Mistral-7B", 24, absent)      # une grosse carte : tel quel
    assert official.lighter("Mistral-7B", 8, there) is True
    assert official.lighter("Mistral-7B", 16, there) is True                      # 16 Go : les poids tiennent, pas le travail
    with pytest.raises(RuntimeError, match="pip install bitsandbytes"):
        official.lighter("Mistral-7B", 8, absent)
    assert official.REFERENCES["Mistral-7B"] == "mistralai/Mistral-7B-Instruct-v0.1" and set(official.HEAVY) <= set(official.REFERENCES)

    # Vu chez Léo : « MistralForCausalLM.__init__() got an unexpected keyword argument 'load_in_4bit' ». L'allègement se demande
    # par une configuration à part, jamais par l'ancienne option.
    asked = official.four_bits(dict(pretrained="x", load_in_4bit=True, bnb_4bit_compute_dtype="float16", device_map=None))
    assert set(asked) == {"pretrained", "device_map", "quantization_config"} and asked["quantization_config"].load_in_4bit is True
    import lm_eval.models.huggingface as hub
    seen = {}

    class Fake:
        def __init__(self, **kwargs):
            seen["init"] = kwargs
            self._create_model(pretrained=kwargs["pretrained"], quantization_config=None)

        def _create_model(self, *args, **kwargs):
            seen["create"] = kwargs
    monkeypatch.setattr(hub, "HFLM", Fake)
    monkeypatch.setattr(official.torch.cuda, "mem_get_info", lambda: (0, 8 * 2 ** 30))
    monkeypatch.setattr(official.torch.cuda, "get_device_name", lambda index: "RTX 3070")
    monkeypatch.setattr(official, "lighter", lambda name, room, have=None: name == "Mistral-7B" and room < 17)
    heavy = official.other("Mistral-7B", "cuda")
    assert seen["init"]["batch_size"] == 4 and not any(k.startswith(("load_in_", "bnb_")) for k in seen["init"])      # des paquets plus petits, et pas l'ancienne option
    assert seen["create"]["quantization_config"].load_in_4bit is True and heavy.where() == "sur la carte graphique (RTX 3070), allégé en 4 bits"
    small = official.other("LFM2-700M", "cuda")
    assert seen["init"]["batch_size"] == 16 and seen["create"]["quantization_config"] is None and small.where() == "sur la carte graphique (RTX 3070)"
