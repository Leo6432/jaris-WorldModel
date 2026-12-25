"""L'annonce publique (jaris/annonce.py) : ce que l'application Jaris affichera du futur modèle. Des nombres, rien d'autre."""
import io
import json
import time

from jaris import annonce

BOARD = dict(etat="en cours", jetons=1_980_000_000, prevu_jetons=19_800_000_000, parametres=990_000_000, sortie="C:/Users/quelquun/JarisModele/commun.pt",
             appareil="NVIDIA GeForce RTX 3070", historique=[[1, 9.9]], controles=[dict(erreur=3.2, essai="Bonjour le")],
             examens=[dict(minutes=5, jetons=990_000_000, note=21.44, niveaux={"Français": 30, "Compréhension": 20.26, "Savoir et raisonner": 25, "Code": 10}),
                      dict(minutes=9, jetons=1_980_000_000, note=24, niveaux={"Code": 12, "Français": 34}), dict(note="illisible"), "pas un examen" and {}])


class FakeHub:
    def __init__(self, broken=False):
        self.sent, self.broken = [], broken

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, **k):
        if self.broken:
            raise ConnectionError("pas d'Internet")
        self.sent.append((repo_id, repo_type, path_in_repo, json.loads(path_or_fileobj.read().decode("utf-8"))))


def test_only_numbers_go_public():
    s = annonce.summary(BOARD, now=1_800_000_000)
    assert s == dict(modele="Jaris", parametres=990_000_000, avancement=.1, jetons=1_980_000_000, prevu_jetons=19_800_000_000, maj=1_800_000_000,
                     examens=[dict(avancement=.05, note=21.4, niveaux=[30.0, 20.3, 25.0, 10.0]), dict(avancement=.1, note=24.0, niveaux=[34.0, 0.0, 0.0, 12.0])],
                     etat="en cours", machine="", vitesse=None, erreur=None, reste=None)
    live = annonce.summary(dict(BOARD, machine="Colab", vitesse=4156, erreur=5.12345678, reste=float("inf")))
    assert (live["machine"], live["vitesse"], live["erreur"], live["reste"]) == ("Colab", 4156.0, 5.1235, None)       # qui entraîne, pour le relais
    text = json.dumps(s)
    assert "quelquun" not in text and "RTX" not in text and "Bonjour" not in text          # ni dossier, ni matériel, ni phrase du modèle
    assert annonce.summary({})["avancement"] == 0 and annonce.summary({})["examens"] == []  # avant tout entraînement
    assert annonce.summary(dict(jetons=5, prevu_jetons=2))["avancement"] == 1               # jamais plus de 100 sur 100
    many = dict(BOARD, examens=[dict(jetons=i, note=i / 100, niveaux={}) for i in range(5000)])
    kept = annonce.summary(many)["examens"]
    assert len(kept) == annonce.SHOWN and kept[0]["note"] == 0 and kept[-1]["note"] == 50.0


def test_the_public_file_is_sent_at_most_every_ten_minutes_and_never_blocks_training():
    far, said = FakeHub(), []
    a = annonce.Announcer(api=far, every=600, say=said.append)
    a.tell(BOARD).join(5)
    assert a.tell(BOARD) is None and a.tell(BOARD) is None                                  # trop tôt : rien
    assert len(far.sent) == 1 and far.sent[0][:3] == (annonce.REPO, "dataset", "suivi.json") and far.sent[0][3]["avancement"] == .1
    a.tell(dict(BOARD, jetons=19_800_000_000), force=True, wait=5)                          # la fin d'une séance part toujours
    assert len(far.sent) == 2 and far.sent[1][3]["avancement"] == 1
    a.last = time.time() - 601
    a.tell(BOARD).join(5)
    assert len(far.sent) == 3


def test_a_failed_announcement_never_stops_training():
    said = []
    a = annonce.Announcer(api=FakeHub(broken=True), say=said.append)
    assert a.send(BOARD) is False and a.send(BOARD) is False
    assert len(said) == 1 and "l'entraînement continue" in said[0]                           # dit une seule fois
    a.api = FakeHub()
    assert a.sent == 0
    assert a.send(BOARD) is True and a.failed is False
    assert time.time() - a.sent < 5                                                          # l'heure du dernier envoi réussi, pour la page de pilotage


def test_the_token_is_never_shown_but_stars_prove_the_paste_worked():
    """Léo, devant « Jeton : » sans rien voir s'écrire : « impossible de coller ni écrire ». Une étoile par caractère."""
    keys = iter(["h", "f", "_", "X", "\b", "A", "\xe0", "H", "\x16", "b", "c", " ", "\r", "jamais lu"])
    out = io.StringIO()
    assert annonce.secret(keys=lambda: next(keys), out=out) == "hf_Abc"          # effacer marche ; flèche et Ctrl+V n'écrivent rien
    shown = out.getvalue()
    assert shown.startswith("Jeton : ***") and shown.endswith("\n") and shown.count("*") == 8
    assert "hf_" not in shown and "A" not in shown.replace("Jeton", "")           # le jeton lui-même n'apparaît nulle part
    assert next(keys) == "jamais lu"                                              # s'arrête à Entrée
    empty = iter(["\b", "\r"])
    assert annonce.secret(keys=lambda: next(empty), out=io.StringIO()) == ""      # effacer dans le vide ne casse rien
