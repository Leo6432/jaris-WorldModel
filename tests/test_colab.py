"""L'entraînement sur une carte prêtée (jaris/colab.py) : par tours, avec la sauvegarde recopiée dans un dossier sûr."""
import json
import sys

from jaris import colab


class Lent:
    """Une machine prêtée, avec un faux entraînement qui écrit sa sauvegarde et son suivi comme le vrai."""

    def __init__(self, tmp_path, rounds):
        self.local, self.safe = tmp_path / "local", tmp_path / "drive" / "JarisModele"
        self.safe.parent.mkdir(parents=True)
        self.rounds, self.commands, self.said, self.now, self.seen = list(rounds), [], [], 0., []

    def launch(self, command):
        self.commands.append(command)
        return Job(self, command)

    def run(self, *more, card="NVIDIA L4"):
        return colab.main(["--drive", str(self.safe), "--local", str(self.local), *more], launch=self.launch, card=lambda: card,
                          clock=lambda: self.now, say=self.said.append)

    def text(self):
        return "\n".join(self.said)


class Job:
    def __init__(self, lent, command):
        self.lent, self.command, self.interrupted = lent, command, False

    def wait(self):
        lent, local = self.lent, self.lent.local
        if "jaris.vitesse" in self.command:
            (local / "vitesse.json").write_text(json.dumps(dict(carte="NVIDIA L4", meilleur={})), encoding="utf-8")
            return 0
        what = lent.rounds[0]
        if what == "interrompu" and not self.interrupted:    # la personne arrête la case pendant le tour
            self.interrupted = True
            raise KeyboardInterrupt
        lent.rounds.pop(0)
        hours = float(self.command[self.command.index("--heures") + 1])
        before = colab.board(local).get("jetons", 0)
        lent.seen.append(dict(avant=before, stop=(local / "commun.stop").exists()))
        if what == "rien":                                   # arrêté avant sa première sauvegarde
            return 1
        tokens = before + round(hours * 1000)
        (local / "flux").mkdir(exist_ok=True)
        for name in ("commun.pt", "commun.suite.pt", "flux/flux.npz"):
            (local / name).write_text(f"{name} à {tokens} jetons", encoding="utf-8")
        (local / "commun.suivi.json").write_text(json.dumps(dict(jetons=tokens, avancement=tokens / 100_000, etat={"fini": "fini", "bouton": "arrêté"}.get(what, "pause"))),
                                                 encoding="utf-8")
        lent.now += hours * 3600
        return 1 if what == "erreur" else 0


def test_training_goes_round_by_round_and_each_save_reaches_the_safe_folder(tmp_path):
    lent = Lent(tmp_path, ["bien", "bien", "bien"])
    assert lent.run("--heures", "5", "--no-annonce") == 0
    assert [c[2] for c in lent.commands] == ["jaris.vitesse", "jaris.grand", "jaris.grand", "jaris.grand"]      # d'abord le réglage de cette carte
    assert lent.commands[1] == [sys.executable, "-m", "jaris.grand", "--methode", "auto", "--heures", "2", "--out", str(lent.local / "commun.pt"),
                                "--seance", "0,18000", "--no-annonce"]                         # la séance entière : 5 heures, quel que soit le tour
    assert {c[c.index("--seance") + 1] for c in lent.commands[1:]} == {"0,18000"}
    assert [c[c.index("--heures") + 1] for c in lent.commands[1:]] == ["2", "2", "1"]                # 5 heures en tout : le dernier tour est plus court
    assert "Pas encore de sauvegarde" in lent.text() and "La durée demandée est écoulée." in lent.text()
    for name in ("commun.pt", "commun.suite.pt", "flux/flux.npz"):
        assert (lent.safe / name).read_text(encoding="utf-8") == f"{name} à 5000 jetons"
    assert colab.board(lent.safe)["jetons"] == 5000
    assert (lent.safe / "vitesse.colab.json").exists() and not (lent.safe / "vitesse.json").exists()       # recopié sur le PC, il n'écrase pas son réglage
    assert not list(lent.safe.rglob("*.partiel"))                                                  # jamais un fichier à moitié copié à la bonne place


def test_each_round_first_takes_the_latest_lessons_kept_online(tmp_path):
    """Les leçons (jaris/lecons.py) s'envoient pendant que l'entraînement tourne ailleurs : chaque tour repart avec les dernières."""
    lent = Lent(tmp_path, ["bien", "bien", "bien", "bien"])

    class Store(colab.Folder):
        def __init__(self, path, broken=False):
            super().__init__(path)
            self.asked, self.broken = [], broken

        def lessons(self, local):
            self.asked.append(len(lent.commands))
            if self.broken:
                raise ConnectionError("plus d'Internet")
            (local / "lecons.jsonl").write_text(f"leçons du tour {len(self.asked)}", encoding="utf-8")

    run = lambda store: colab.main(["--local", str(lent.local), "--heures", "4", "--sans-mesure"], launch=lent.launch, card=lambda: "NVIDIA L4",
                                   clock=lambda: lent.now, say=lent.said.append, store=store)
    store = Store(lent.safe)
    assert run(store) == 0 and store.asked == [0, 1]                                              # avant chacun des deux tours, pas après
    assert (lent.local / "lecons.jsonl").read_text(encoding="utf-8") == "leçons du tour 2"
    broken = Store(lent.safe, broken=True)
    lent.now = 0.
    assert run(broken) == 0 and len(lent.commands) == 4 and len(broken.asked) == 2                # sans Internet pour les leçons : l'entraînement continue
    assert "Je n'ai pas pu aller chercher les leçons en ligne (ConnectionError)" in lent.text()


def test_each_round_follows_the_recipe_kept_online(tmp_path):
    """Le réglage choisi après l'essai (jaris/reglage.py) se range en ligne : la machine louée le prend au tour suivant, sans être relancée."""
    lent = Lent(tmp_path, ["bien"] * 6)

    class Store(colab.Folder):
        def __init__(self, path, notes):
            super().__init__(path)
            self.notes, self.asked = list(notes), []

        def note(self, name):
            self.asked.append(name)
            found = self.notes.pop(0)
            if isinstance(found, Exception):
                raise found
            return found

    run = lambda store: colab.main(["--local", str(lent.local), "--heures", "4", "--sans-mesure", "--journal", "9"], launch=lent.launch, card=lambda: "NVIDIA L4",
                                   clock=lambda: lent.now, say=lent.said.append, store=store)
    store = Store(lent.safe, [None, dict(grossir=8)])                                             # rien au premier tour ; au second, des corrections 8 fois plus grosses
    assert run(store) == 0 and store.asked == [colab.RECIPE] * 2 == ["reglage.json"] * 2
    first, second = lent.commands
    assert "--grossir" not in first and "--lr" not in first and first[-2:] == ["--journal", "9"]
    assert second[second.index("--grossir") + 1] == "8" and second[-2:] == ["--journal", "9"] and "--lr" not in second
    assert "Réglage gardé en ligne : des corrections 8 fois plus grosses." in lent.text()
    lent.now = 0.
    store = Store(lent.safe, [dict(grossir=4, lr=1e-4), ConnectionError("plus d'Internet")])
    assert run(store) == 0 and len(lent.commands) == 4                                            # sans Internet pour le réglage : l'entraînement garde le sien
    third, fourth = lent.commands[2:]
    assert third[third.index("--grossir") + 1] == "4" and third[third.index("--lr") + 1] == "0.0001" and "--grossir" not in fourth
    assert "Je n'ai pas pu lire le réglage en ligne (ConnectionError)" in lent.text()
    lent.now = 0.
    assert run(colab.Folder(lent.safe)) == 0 and "--grossir" not in lent.commands[-1]             # un dossier sûr (Google Drive) n'a pas de réglage : rien ne change


def test_a_new_machine_resumes_from_the_safe_folder(tmp_path):
    first = Lent(tmp_path, ["bien"])
    assert first.run("--heures", "2") == 0
    second = Lent(tmp_path / "autre", ["bien"])
    second.safe = first.safe                                                                       # une machine neuve, le même dossier sûr
    assert second.run("--heures", "2") == 0
    assert "Je reprends la sauvegarde gardée" in second.text() and second.seen[0]["avant"] == 2000  # l'entraînement repart de là, pas de zéro
    assert colab.board(first.safe)["jetons"] == 4000 and [c[2] for c in second.commands] == ["jaris.grand"]     # carte déjà mesurée : pas de nouveau test


def test_stopping_the_cell_lets_the_training_save_first(tmp_path):
    lent = Lent(tmp_path, ["bien", "interrompu", "jamais lancé"])
    assert lent.run() == 0                                                                          # sans durée : jusqu'à l'arrêt
    assert lent.commands[-1][lent.commands[-1].index("--seance") + 1] == "0,0"                      # séance libre : pas de fin
    assert lent.seen[1]["stop"] and "j'attends que l'entraînement se sauvegarde" in lent.text()     # le fichier d'arrêt est posé avant d'attendre
    assert colab.board(lent.safe)["jetons"] == 4000 and lent.rounds == ["jamais lancé"]             # copié, et aucun tour de plus


def test_a_problem_or_the_end_stops_the_rounds(tmp_path):
    lent = Lent(tmp_path, ["bien", "erreur", "jamais lancé"])
    assert lent.run() == 1 and "arrêté sur un problème (code 1)" in lent.text()
    assert colab.board(lent.safe)["jetons"] == 4000 and lent.rounds == ["jamais lancé"]             # la dernière sauvegarde est quand même gardée
    done = Lent(tmp_path / "fin", ["fini", "jamais lancé"])
    assert done.run() == 0 and "L'entraînement est terminé." in done.text() and done.rounds == ["jamais lancé"]
    button = Lent(tmp_path / "bouton", ["bien", "bouton", "jamais lancé"])                       # « Arrêter et sauvegarder » sur la page de pilotage
    assert button.run() == 0 and "Arrêt demandé" in button.text() and button.rounds == ["jamais lancé"] and colab.board(button.safe)["jetons"] == 4000
    between = Lent(tmp_path / "entre", ["bien", "jamais lancé"])                                  # le même bouton, pendant une copie : vu avant le tour suivant
    between.local.mkdir()
    real = between.launch

    def then_stop(command):
        job = real(command)
        wait = job.wait
        job.wait = lambda: (wait(), (between.local / "commun.stop").touch())[0]
        return job
    between.launch = then_stop
    assert between.run("--sans-mesure") == 0 and between.rounds == ["jamais lancé"] and not (between.local / "commun.stop").exists()
    early = Lent(tmp_path / "tot", ["rien"])
    assert early.run() == 1 and "avant sa première sauvegarde" in early.text() and not colab.saved(early.safe)


def test_it_says_what_is_missing(tmp_path):
    lent = Lent(tmp_path, [])
    assert lent.run(card=None) == 2 and "choisis un GPU" in lent.text() and lent.commands == []
    lent.safe = tmp_path / "pas monté" / "JarisModele"
    assert lent.run() == 2 and "drive.mount" in lent.text()
    assert colab.carry(tmp_path / "vide", tmp_path / "ailleurs") == 0 and colab.board(tmp_path / "vide") == {}


def test_a_very_short_request_still_runs_one_round(tmp_path):
    """Trouvé en essayant l'outil pour de vrai : une durée de deux minutes ne lançait aucun tour, et annonçait quand même « tout est dans Drive »."""
    lent = Lent(tmp_path, ["bien"])
    assert lent.run("--heures", "0.03", "--sans-mesure") == 0
    assert len(lent.commands) == 1 and lent.commands[0][lent.commands[0].index("--heures") + 1] == "0.03" and colab.saved(lent.safe)
    assert "Tout est dans" in lent.text()
    nothing = Lent(tmp_path / "rien", ["rien"])
    assert nothing.run("--heures", "0.03", "--sans-mesure") == 1 and "Tout est dans" not in nothing.text()
