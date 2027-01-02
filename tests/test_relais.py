"""Le relais (jaris/relais.py) : la sauvegarde gardée en ligne, que le PC et la carte prêtée se passent tout seuls."""
import hashlib
import json
import shutil
import time
import types
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub.utils import EntryNotFoundError

from jaris import colab, relais


class Hub:
    """Un faux Hugging Face : un dépôt privé, ses envois d'un seul paquet, ses gros fichiers gardés tant qu'on ne fait pas le ménage."""

    token = "jeton-d-essai"

    def __init__(self, tmp_path):
        self.root, self.files, self.heavy, self.light, self.commits, self.down, self.calls = tmp_path / "en-ligne", {}, {}, {}, 0, False, []

    def whoami(self):
        if self.down:
            raise ConnectionError("pas d'Internet")
        return dict(name="quelqu'un")

    def create_repo(self, repo, repo_type, private, exist_ok):
        assert private and repo_type == "model"

    def create_commit(self, repo, repo_type, commit_message, operations):
        if self.down:
            raise ConnectionError("pas d'Internet")
        new = dict(self.files)
        for op in operations:                               # tout ou rien : rien n'est visible avant la fin
            data = op.path_or_fileobj if isinstance(op.path_or_fileobj, bytes) else Path(op.path_or_fileobj).read_bytes()
            oid = hashlib.sha256(data).hexdigest()
            (self.light if op.path_in_repo == relais.BATON else self.heavy)[oid] = data      # le petit témoin n'est pas un « gros fichier »
            new[op.path_in_repo] = oid
        self.files, self.commits = new, self.commits + 1

    def super_squash_history(self, repo, repo_type):
        self.calls.append("squash")

    def list_repo_tree(self, repo, repo_type, recursive):
        return [types.SimpleNamespace(path=name, lfs=types.SimpleNamespace(sha256=oid) if name != relais.BATON else None) for name, oid in self.files.items()]

    def list_lfs_files(self, repo, repo_type):
        return [types.SimpleNamespace(file_oid=oid) for oid in self.heavy]

    def permanently_delete_lfs_files(self, repo, files, rewrite_history, repo_type):
        assert rewrite_history is False
        for f in files:
            del self.heavy[f.file_oid]

    def list_repo_files(self, repo, repo_type):
        return list(self.files)

    def repo_info(self, repo, repo_type):
        return types.SimpleNamespace(sha=f"envoi-{self.commits}")

    def download(self, repo, name, repo_type="model", revision=None, local_dir=None, token=None):
        assert token == self.token and repo_type == "model"
        if name not in self.files:
            raise EntryNotFoundError(f"{name} absent")
        target = Path(local_dir or self.root / "cache") / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes({**self.light, **self.heavy}[self.files[name]])
        return str(target)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    far = Hub(tmp_path)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", far.download)
    return far


def save(folder, tokens, mark, ahead=0):
    """Une sauvegarde comme en écrit l'entraînement : `tokens` jetons sauvegardés, le suivi `ahead` jetons plus loin."""
    (folder / "flux").mkdir(parents=True, exist_ok=True)
    for name in ("commun.pt", "commun.suite.pt", "flux/flux.npz", "flux/controle.npy"):
        (folder / name).write_text(f"{name} {mark}", encoding="utf-8")
    (folder / "commun.suivi.json").write_text(json.dumps(dict(sauve=tokens, jetons=tokens + ahead, prevu_jetons=10_000, methode="deporte", etat="pause",
                                                             avancement=(tokens + ahead) / 10_000)), encoding="utf-8")
    return folder


def test_a_save_goes_online_in_one_piece_and_comes_back_identical(tmp_path, hub):
    relay = relais.Relay("moi/modele", hub, say=lambda line: None)
    assert relay.missing() is None and relay.state() == {}                                    # rien en ligne pour l'instant
    pc = save(tmp_path / "pc", 1000, "du PC", ahead=50)
    sent = relay.send(pc, "PC")
    baton = relay.state()
    assert sent == sum((pc / n).stat().st_size for n in relais.FILES)
    assert (baton["jetons"], baton["avancement"], baton["machine"], baton["methode"]) == (1000, .1, "PC", "deporte")       # les jetons SAUVEGARDÉS, pas ceux du suivi
    assert set(baton["fichiers"]) == set(relais.FILES) and hub.commits == 1                    # tout dans le même envoi
    other = tmp_path / "colab"
    assert relay.fetch(other)["jetons"] == 1000
    assert all((other / n).read_bytes() == (pc / n).read_bytes() for n in relais.FILES) and not (other / ".relais").exists()
    assert relais.kept(other) == 1000 and relais.kept(tmp_path / "vide") == 0

    save(other, 3000, "de Colab")
    relay.send(other, "Colab")
    assert relay.state()["machine"] == "Colab" and hub.calls == ["squash", "squash"]
    assert len(hub.heavy) == len(relais.FILES)                                                 # le ménage : seule la dernière sauvegarde reste en ligne
    relay.fetch(pc)
    assert (pc / "commun.pt").read_text(encoding="utf-8") == "commun.pt de Colab"


def test_a_cut_during_a_download_leaves_the_old_save_in_place(tmp_path, hub, monkeypatch):
    relay = relais.Relay("moi/modele", hub, say=lambda line: None)
    relay.send(save(tmp_path / "colab", 3000, "de Colab"), "Colab")
    pc = save(tmp_path / "pc", 1000, "du PC")
    real = hub.download

    def cut(repo, name, **more):
        if name == "commun.suite.pt":
            raise ConnectionError("coupure")
        return real(repo, name, **more)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cut)
    with pytest.raises(ConnectionError):
        relay.fetch(pc)
    assert (pc / "commun.pt").read_text(encoding="utf-8") == "commun.pt du PC" and not (pc / ".relais").exists()      # ni mélange, ni restes


def test_the_public_news_say_whether_the_other_machine_is_training():
    now = 1_800_000_000
    live = dict(etat="en cours", machine="Colab", maj=now - 600)
    assert relais.busy("PC", live, now) == "Colab" and relais.busy("Colab", live, now) is None           # la même sorte de machine peut reprendre (machine coupée)
    assert relais.busy("PC", dict(live, maj=now - 3600), now) is None                                   # plus de nouvelles depuis une heure : elle a été coupée
    assert relais.busy("PC", dict(live, etat="arrêté"), now) is None and relais.busy("PC", dict(live, etat="pause"), now) is None
    assert relais.busy("PC", None, now) is None and relais.busy("PC", dict(etat="en cours"), now) is None and relais.busy("PC", dict(live, maj="hier"), now) is None
    assert relais.news("http://127.0.0.1:9/absent", wait=1) is None                                     # illisible : on ne sait pas, on ne bloque pas


class Lent:
    def __init__(self, tmp_path, hub, rounds, name):
        self.local, self.rounds, self.said, self.commands, self.now, self.relay = tmp_path / name, list(rounds), [], [], 0., relais.Relay("moi/modele", hub, say=lambda line: None)

    def launch(self, command):
        self.commands.append(command)
        return types.SimpleNamespace(wait=lambda: self.train(command))

    def train(self, command):
        what, tokens = self.rounds.pop(0), relais.kept(self.local) + 2000
        save(self.local, tokens, f"à {tokens}")
        if what == "arrêté":
            seen = relais.board(self.local)
            (self.local / "commun.suivi.json").write_text(json.dumps(dict(seen, etat="arrêté")), encoding="utf-8")
        self.now += 7200
        return 0

    def run(self, *more, news=lambda: None, machine="PC", monkeypatch=None):
        monkeypatch.setattr(colab, "machine", lambda: machine)
        return colab.main(["--depot", "moi/modele", "--local", str(self.local), "--sans-mesure", *more], launch=self.launch, card=lambda: "carte",
                          clock=lambda: self.now, say=self.said.append, store=self.relay, news=news)


def test_the_pc_and_the_lent_card_hand_the_training_to_each_other(tmp_path, hub, monkeypatch):
    """Léo : « je peux soit entraîner moi quand je peux pour économiser des crédits, ou regarder avancer Google Colab »."""
    pc = Lent(tmp_path, hub, ["arrêté"], "pc")
    assert pc.run("--tour", "100000", monkeypatch=monkeypatch) == 0                              # sur le PC : une séance, arrêtée au bouton, envoyée en ligne
    assert len(pc.commands) == 1 and pc.relay.state()["jetons"] == 2000 and pc.relay.state()["machine"] == "PC"
    assert "Une autre machine peut reprendre de là" in "\n".join(pc.said)
    lent = Lent(tmp_path, hub, ["bien", "bien"], "colab")
    assert lent.run("--heures", "4", machine="Colab", monkeypatch=monkeypatch) == 0              # la carte prêtée reprend là, deux tours
    assert "Je reprends la sauvegarde gardée dans le dépôt en ligne" in "\n".join(lent.said) and lent.relay.state()["jetons"] == 6000
    busy = lambda: dict(etat="en cours", machine="Colab", maj=time.time() - 120)
    pc.rounds = ["jamais lancé"]
    assert pc.run(news=busy, monkeypatch=monkeypatch) == 3 and "Colab entraîne en ce moment" in pc.said[-1] and pc.rounds == ["jamais lancé"]
    pc.rounds = ["arrêté"]
    assert pc.run(news=lambda: dict(etat="pause", machine="Colab", maj=time.time()), monkeypatch=monkeypatch) == 0      # Colab s'est arrêté : le PC reprend SA suite
    assert relais.kept(pc.local) == 8000 and pc.relay.state()["jetons"] == 8000 and pc.relay.state()["machine"] == "PC"


def test_without_internet_the_save_stays_on_the_machine_and_it_says_so(tmp_path, hub, monkeypatch):
    pc = Lent(tmp_path, hub, ["arrêté"], "pc")
    hub.down = True
    assert pc.run(monkeypatch=monkeypatch) == 2 and "n'est pas connectée à Hugging Face" in pc.said[-1] and pc.rounds == ["arrêté"]
    hub.down, real = False, hub.create_commit

    def cut(*a, **k):
        raise ConnectionError("coupure pendant l'envoi")
    hub.create_commit = cut
    assert pc.run(monkeypatch=monkeypatch) == 4                                                   # l'entraînement s'est fait, l'envoi non
    assert "La sauvegarde reste sur cette machine" in "\n".join(pc.said) and relais.kept(pc.local) == 2000 and pc.relay.state() == {}
    hub.create_commit, pc.rounds = real, ["arrêté"]
    assert pc.run(monkeypatch=monkeypatch) == 0 and pc.relay.state()["jetons"] == 4000            # la fois suivante, tout part


def test_one_command_puts_the_save_online_or_brings_it_back(tmp_path, hub):
    """Léo : « d'abord sur mon PC, pour que ça mette le modèle que j'ai entraîné dans Hugging Face »."""
    relay, said = relais.Relay("moi/modele", hub, say=lambda line: None), []
    run = lambda *more: relais.main(["--local", str(tmp_path / "pc"), *more], say=said.append, relay=relay)
    assert run() == 1 and "pas de sauvegarde à envoyer" in said[-1]                                # rien sur cette machine
    save(tmp_path / "pc", 1000, "du PC")
    assert run() == 0 and relay.state()["jetons"] == 1000 and "C'est en ligne" in said[-1]
    assert any("En ligne : rien pour l’instant. Sur cette machine : 10.000 %." in line for line in said)
    relay.send(save(tmp_path / "colab", 3000, "de Colab"), "Colab")
    assert run() == 3 and "plus avancée" in said[-1] and relay.state()["jetons"] == 3000           # on n'écrase pas un travail plus avancé
    assert run("--recevoir") == 0 and relais.kept(tmp_path / "pc") == 3000 and (tmp_path / "pc" / "commun.pt").read_text(encoding="utf-8") == "commun.pt de Colab"
    save(tmp_path / "pc", 5000, "du PC, plus loin")
    assert run("--recevoir") == 3 and relais.kept(tmp_path / "pc") == 5000                        # ni dans l'autre sens
    hub.down = True
    assert run() == 2 and "n'est pas connectée" in said[-1]


def test_one_command_says_whether_a_token_will_do_before_a_machine_is_rented(tmp_path, hub):
    """Le 2 janvier 2027, une machine Amazon difficile à obtenir s'est éteinte sans avoir pu démarrer, et rien ne disait pourquoi."""
    relay, said = relais.Relay("moi/modele", hub, say=lambda line: None), []
    run = lambda: relais.main(["--verifier"], say=said.append, relay=relay)
    hub.whoami = lambda: dict(name="quelqu'un", auth=dict(accessToken=dict(role="write")))
    assert run() == 0 and said[0] == "Jeton accepté : compte quelqu'un, type « write »."
    assert said[1] == "Ce jeton ne voit aucune sauvegarde dans moi/modele : l'entraînement commencerait un nouveau modèle."
    relay.send(save(tmp_path / "pc", 1504, "du PC"), "PC")
    del said[:]
    assert run() == 0 and said[1] == "Sauvegarde en ligne : 15.04 % de l'entraînement fait, envoyée par PC."
    hub.whoami = lambda: dict(name="quelqu'un", auth=dict(accessToken=dict(role="read")))       # un jeton qui ne sait que lire
    assert run() == 2 and "ne sait que lire" in said[-1]
    hub.down = True
    hub.whoami = type(hub).whoami.__get__(hub)
    assert run() == 2 and said[-1].startswith("Hugging Face refuse le jeton de cette machine (ConnectionError).")
    assert not any("jeton-d-essai" in line for line in said)                      # le jeton lui-même n'est jamais affiché
    # Essayer un jeton tapé : si rien n'est collé, il le dit, au lieu d'essayer à sa place le jeton déjà rangé sur la machine.
    hub.down, asked = False, []
    typed = lambda text: relais.main(["--verifier", "--jeton"], say=said.append, relay=relay, ask=lambda prompt: asked.append(prompt) or text)
    assert typed("  ") == 2 and said[-1].startswith("Rien n'a été collé") and "ne s'affiche pas" in asked[0]
    hub.whoami = lambda: dict(name="quelqu'un", auth=dict(accessToken=dict(role="write")))
    assert typed(" hf_un_jeton ") == 0 and said[-1].startswith("Sauvegarde en ligne : 15.04 %")


def test_lessons_are_kept_online_and_reach_the_other_machine(tmp_path, hub):
    """Les leçons se préparent sur le PC et se lisent là où l'entraînement tourne : elles voyagent par le dépôt privé, à part de la sauvegarde."""
    relay = relais.Relay("moi/modele", hub, say=lambda line: None)
    pc, colab = tmp_path / "pc", tmp_path / "colab"
    assert relay.lessons(colab) == [] and not colab.exists()                                  # rien en ligne : le dossier n'est pas touché
    assert relay.teach(tmp_path / "vide") == [] and hub.commits == 0                           # rien à envoyer : rien n'est envoyé
    pc.mkdir()
    (pc / "lecons.jsonl").write_text('{"type": "savoir", "question": "Q ?", "reponse": "R."}\n', encoding="utf-8")
    assert relay.teach(pc) == ["lecons.jsonl"]
    relay.send(save(pc, 911, "du PC"), "PC")                                                  # une sauvegarde envoyée ensuite ne les efface pas
    assert relay.lessons(colab) == ["lecons.jsonl"] and (colab / "lecons.jsonl").read_text(encoding="utf-8") == (pc / "lecons.jsonl").read_text(encoding="utf-8")
    (pc / "lecons.jsonl").write_text('{"type": "savoir", "question": "Q ?", "reponse": "R."}\n{"type": "savoir", "question": "Q2 ?", "reponse": "R2."}\n', encoding="utf-8")
    (pc / "lecons.a_relire.jsonl").write_text('{"type": "texte", "question": "T ?", "reponse": "Impossible de répondre avec ce texte."}\n', encoding="utf-8")
    (pc / "lecons.json").write_text('{"lecons": 2, "jetons": 20, "attente": 1}', encoding="utf-8")                # le résumé pour le tableau de bord voyage avec
    assert relay.teach(pc) == ["lecons.jsonl", "lecons.a_relire.jsonl", "lecons.json"]
    assert relay.lessons(colab) == ["lecons.jsonl", "lecons.a_relire.jsonl", "lecons.json"] and (colab / "lecons.jsonl").read_text(encoding="utf-8").count("\n") == 2
    assert not list(colab.glob("*.part")) and relay.state()["jetons"] == 911                  # et la sauvegarde est toujours là


def test_exam_results_are_kept_online_beside_the_save_and_found_on_another_machine(tmp_path, hub):
    """Léo : « pour les 3 modèles on fait juste une fois ». Mesuré sur une carte prêtée, le résultat doit se retrouver sur le PC."""
    from jaris import bareme
    relay = relais.Relay("moi/modele", hub, say=lambda line: None)
    assert relay.exams(tmp_path / "vide") == []                                               # rien en ligne pour l'instant
    result = lambda tokens, tests, **model: json.dumps(dict(tests={t: dict(principale="acc,none") for t in tests}, modele=dict(jetons=tokens, **model)))
    colab, pc, others = tmp_path / "colab", tmp_path / "pc", tmp_path / "pc-references"
    colab.mkdir()
    (colab / "commun.rapide.json").write_text(result(911, ["a", "b", "c"]), encoding="utf-8")
    (colab / "LFM2-700M.rapide.json").write_text(result(0, ["a", "b"], nom="LFM2-700M"), encoding="utf-8")
    (colab / "commun.examens.json").write_text(json.dumps([dict(mode="rapide", jetons=911, points=21.5)]), encoding="utf-8")
    relay.keep(colab / "commun.rapide.json", "commun.rapide.json")
    relay.keep(colab / "LFM2-700M.rapide.json", "references/LFM2-700M.rapide.json")
    relay.keep(colab / "commun.examens.json", "commun.examens.json")
    relay.send(save(colab, 911, "de Colab"), "Colab")                                         # une sauvegarde envoyée ensuite ne les efface pas
    assert relay.exams(tmp_path / "copie") == ["commun.examens.json", "commun.rapide.json", "references/LFM2-700M.rapide.json"]
    assert (tmp_path / "copie" / "references" / "LFM2-700M.rapide.json").read_text(encoding="utf-8") == (colab / "LFM2-700M.rapide.json").read_text(encoding="utf-8")

    assert bareme.gather(relay, pc, others) == ["commun.examens.json", "commun.rapide.json", "references/LFM2-700M.rapide.json"]      # le PC n'avait rien : il reprend tout
    assert bareme.passed(pc / "commun.rapide.json") == (911, 3) and bareme.passed(others / "LFM2-700M.rapide.json") == (0, 2) and bareme.passed(pc / "commun.examens.json") == (0, 1)
    assert bareme.gather(relay, pc, others) == []                                             # déjà à jour
    (pc / "commun.rapide.json").write_text(result(911, ["a", "b", "c", "d"]), encoding="utf-8")     # le PC a continué l'examen : plus de tests que la copie en ligne
    (others / "LFM2-700M.rapide.json").write_text(result(0, ["a"], nom="LFM2-700M"), encoding="utf-8")      # … et pour ce modèle, c'est la copie en ligne la plus complète
    assert bareme.gather(relay, pc, others) == ["references/LFM2-700M.rapide.json"] and bareme.passed(pc / "commun.rapide.json") == (911, 4)
    (pc / "commun.rapide.json").write_text(result(2000, ["a"]), encoding="utf-8")              # le modèle du PC a appris depuis : son résultat, même court, est le plus récent
    assert bareme.gather(relay, pc, others) == []
    (pc / "commun.rapide.json").write_text("{abîmé", encoding="utf-8")                         # un fichier abîmé est remplacé par la copie en ligne
    assert bareme.gather(relay, pc, others) == ["commun.rapide.json"] and bareme.passed(pc / "commun.rapide.json") == (911, 3)
    assert bareme.passed(tmp_path / "absent.json") is None


def test_small_notes_are_kept_online_next_to_the_save_and_survive_it(tmp_path, hub):
    """La demande d'essai, son résultat et le réglage à suivre (jaris/reglage.py) : de petits fichiers, que l'envoi d'une sauvegarde n'efface pas."""
    relay = relais.Relay("moi/modele", hub, say=lambda line: None)
    assert relay.note(relais.RECIPE) is None and relay.note("essais/demande.json") is None      # rien en ligne : pas d'erreur
    relay.post("essais/demande.json", dict(id="a", jetons=40_000_000))
    relay.post(relais.RECIPE, dict(grossir=8))
    assert relay.note("essais/demande.json") == dict(id="a", jetons=40_000_000) and relay.note(relais.RECIPE) == dict(grossir=8)
    relay.send(save(tmp_path / "pc", 1000, "du PC"), "PC")                                        # une sauvegarde part, avec son ménage
    assert relay.note(relais.RECIPE) == dict(grossir=8) and relay.note("essais/demande.json")["id"] == "a"
    relay.post(relais.RECIPE, dict(grossir=4, lr=1e-4))                                            # changé : c'est le dernier qui compte
    assert relais.recipe(relay.note(relais.RECIPE))[0] == ["--grossir", "4", "--lr", "0.0001"]
    hub.files["illisible.json"] = "x"
    hub.heavy["x"] = b"pas du json"
    assert relay.note("illisible.json") is None                                                    # un fichier abîmé ne casse rien
    assert relay.state()["jetons"] == 1000 and set(relay.state()["fichiers"]) == set(relais.FILES)       # … et la sauvegarde ne contient que ses fichiers

