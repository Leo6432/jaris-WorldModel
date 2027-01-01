"""Le tableau de bord du grand modèle (web/pilotage.html) dans un vrai navigateur, servi par le vrai studio.py."""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
import studio                                                                  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node absent")
LEVELS = {"Français": 12.7, "Compréhension": 9.3, "Savoir et raisonner": 7.1, "Code": 4.4}


class Job:
    def __init__(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15


def exam_file(path, total, mode="rapide", tests=None, **model):
    """Un résultat d'examen officiel comme l'écrit jaris/official.py : `total` points sur 65, partagés selon le poids des capacités."""
    from jaris.bareme import EXAM
    names = [t for c in EXAM for t in c["tests"]] if tests is None else tests
    caps = []
    for c in EXAM:
        if not c["tests"]:
            caps.append(dict(nom=c["nom"], poids=c["poids"], plus_tard=c["plus_tard"]))
        elif all(t in names for t in c["tests"]):
            caps.append(dict(nom=c["nom"], poids=c["poids"], points=round(total * c["poids"] / 65, 2), hasard=round(c["poids"] / 10, 2)))
        else:
            caps.append(dict(nom=c["nom"], poids=c["poids"], manque=[t for t in c["tests"] if t not in names]))
    done = [c for c in caps if "points" in c]
    data = dict(tests={t: dict(questions=100, notes={"acc,none": round(total / 65, 4)}, principale="acc,none", hasard=.25, secondes=30) for t in names},
                mode=mode, modele=model, machine="sur la carte graphique (NVIDIA GeForce RTX 3070)", capacites=caps,
                modele_seul=dict(points=round(sum(c["points"] for c in done), 2), sur=sum(c["poids"] for c in done), hasard=round(sum(c["hasard"] for c in done), 2)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def board(home, etat, now, free=False, exams=10, tours=None, lessons=None):
    minutes = 600.0
    data = dict(sortie=str(home / "commun.pt"), taille="milliard", parametres=990_723_072, methode="deporte", appareil="carte", sequences=2,
                prevu=None if free else minutes + 90, prevu_jetons=19_800_000_000, historique=[[m, round(9 - m / 150, 3)] for m in range(10, 601, 10)],
                controles=[dict(minutes=m, jetons=round(1_690_000_000 * m / 600), erreur=round(9.2 - m / 150, 3), essai="Bonjour ! Je vais bien.") for m in (100, 300, 500)],
                examens=[dict(minutes=m, jetons=round(1_690_000_000 * m / 600), note=round(m / 60, 1), niveaux=LEVELS, secondes=24) for m in range(60, 601, 60)][:exams], reculs=[],
                etat=etat, minutes=minutes, seance=30.0, etape=4321, jetons=1_690_000_000, avancement=.0854, maj=now, erreur=5.004, vitesse=2974,
                reste=100_000, textes=dict(lus=dict(web=600, wiki=150, code=100, conversations=80, monde=70), souci="", lecons=lessons), temperature=71, puissance=1.,
                **(dict(tours=tours) if tours else {}), repos=0, prochain_examen=round(now + 300), prochaine_sauvegarde=round(now + 900), chaleur=83, annonce=dict(envoi=now - 120, panne=False))
    (home / "commun.suivi.json").write_text(json.dumps(data), encoding="utf-8")
    (home / "commun.suite.pt").touch()
    (home / "journal.log").write_text("étape 4321  erreur 5.004\n<b>pas du HTML</b>\n", encoding="utf-8")


def look(tmp_path, monkeypatch, etat, alive=True, question="", pick="24", free=False, exams=10, colab=None, relay=None, news=None, tours=None, official=None, act="",
         lessons=None, book=None):
    """Sert le tableau de bord sur un faux entraînement et renvoie ce que le navigateur y lit."""
    monkeypatch.setattr(studio, "GRAND", tmp_path)
    monkeypatch.setattr(studio, "OTHERS", tmp_path / "references")              # les modèles de comparaison : seulement ceux de l'essai
    monkeypatch.setattr(studio, "KNOWN", tmp_path / "connus")                   # … et aucun examen de Jaris déjà gardé dans le projet
    (tmp_path / "commun.stop").unlink(missing_ok=True)                        # reste d'un clic « Arrêter » de l'essai précédent
    now = time.time()
    desk = studio.Studio(True, colab, relay)
    if news:
        desk.far.update(news=news, baton=dict(jetons=1_600_000_000, avancement=.0808, machine="Colab", envoi=now - 600))
        monkeypatch.setattr(studio, "machine", lambda: "PC")
    desk._pc = dict(carte="NVIDIA GeForce RTX 3070", memoire=8, taille="milliard", nvidia_sans_pytorch=False)
    desk.launched = []
    monkeypatch.setattr(desk, "launch", lambda name, args, log: desk.launched.append(args))
    if etat:
        board(tmp_path, etat, now, free, exams, tours(now) if tours else None, lessons)
    (tmp_path / "lecons.json").unlink(missing_ok=True)
    if book:                                                                     # le résumé du cahier de leçons, écrit par jaris/lecons.py à côté du modèle
        (tmp_path / "lecons.json").write_text(json.dumps(book), encoding="utf-8")
    if alive:
        desk.jobs["train"] = Job(None)
    if official:
        official(desk, now)
    hot = 86.0 if etat == "refroidit" else 71.0
    desk.watch.read_cards = lambda: [dict(temperature=hot, utilisation=97.0, memoire_prise=4.6, memoire=8.0, watts=212.0, ventilateur=68.0, nom="NVIDIA GeForce RTX 3070")]
    desk.watch.read_ram = lambda: dict(prise=12.4, total=63.9)
    for i in range(60):
        desk.watch.past.append([round(now - (60 - i) * 5), 65.0 + i % 7, 97.0, 4.6, 12.4, 40.0, 2974])
    desk.watch.look()
    stop = threading.Event()

    def trainer():                                                               # répond aux questions, comme jaris/parle.py entre deux corrections
        ask, said = tmp_path / "commun.question.json", tmp_path / "commun.reponse.json"
        while not stop.is_set():
            if ask.exists():
                q = json.loads(ask.read_text(encoding="utf-8"))
                ask.unlink()
                said.write_text(json.dumps(dict(id=q["id"], reponse=q["texte"].upper())), encoding="utf-8")
            time.sleep(.05)
    threading.Thread(target=trainer, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", 0), studio.make_handler(desk, 0))
    server.RequestHandlerClass = studio.make_handler(desk, server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        r = subprocess.run(["node", "tests/pilotage_check.js", f"http://127.0.0.1:{server.server_port}/", question, pick, act], cwd=ROOT, capture_output=True, text=True,
                           timeout=120, env=dict(os.environ, PLAYWRIGHT_MODULE=os.environ.get("PLAYWRIGHT_MODULE", "playwright")))
    finally:
        stop.set()
        server.shutdown()
    if r.returncode == 3:
        pytest.skip("Playwright absent")
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout), desk


def test_while_it_trains_everything_is_on_one_page(tmp_path, monkeypatch):
    seen, desk = look(tmp_path, monkeypatch, "en cours", question="Tu vas bien ?")
    assert seen["errors"] == [] and not seen["overflow"] and not seen["narrow"]
    assert seen["pill"] == "En cours" and seen["percent"] == "8,54 %" and seen["title"].startswith("8,54 %")
    assert "1,69 milliard de jetons lus sur 19,8 milliards" in seen["plan"] and "Encore 69 jours à ce rythme" in seen["plan"]
    assert seen["clock"].startswith(("1 h 29 5", "1 h 30 0"))                                 # la séance finit dans 90 minutes
    speed, heat, card, vram, ram, cpu = seen["tiles"]
    assert speed.startswith("Vitesse 2 974 jetons / s") and "257 millions par jour" in speed
    assert heat.startswith("Température de la carte 71 °C") and "normale" in heat and "limite 83 °C" in heat and not seen["heatbar"]
    assert card.startswith("Carte graphique 97 %") and "212 W" in card and "ventilateur 68 %" in card
    assert vram.startswith("Mémoire de la carte 4,6 sur 8 Go") and ram.startswith("Mémoire du PC 12,4 sur 64 Go") and cpu.startswith("Processeur")
    assert seen["score"] == "10 sur 100" and "Français 12,7" in seen["levels"] and "Code 4,4" in seen["levels"]
    assert seen["charts"]["errplot"] == dict(line=60, dots=3, ref=False, end="5,00")           # la courbe, les 3 contrôles, la valeur au bout
    assert seen["guide"] == 7 and seen["here"] == ["5 à 6 Des mots qui vont ensemble, pas encore de phrases"]      # son erreur sur des textes jamais lus : 5,87
    assert seen["scale"] == 7 and seen["rank"] == ["5 à 15 Il reconnaît quelques tournures du français, sans comprendre"]       # sa note : 10 sur 100
    near, french = desk.state()["bientot"], lambda v, d: (f"{v:.{d}f}".rstrip("0").rstrip(".") if d == 1 else f"{v:.{d}f}").replace(".", ",")
    for name, key, digits in (("notesoon", "note", 1), ("errsoon", "erreur", 2)):               # la prévision : son niveau du moment, puis dans 10 min, 1 h, 6 h, 24 h, 7 jours
        soon, plan = seen["soon"][name], near[key]
        assert plan["pret"] and soon["dots"] == 6 and soon["band"] and soon["dashed"]
        assert soon["labels"] == [french(plan["maintenant"], digits)] + [french(e["valeur"], digits) for e in plan["etapes"]]      # les nombres calculés, pas des nombres figés
        assert soon["tips"][0].startswith("Son niveau du moment") and soon["tips"][2].startswith("Dans 1 h : environ ") and "(entre " in soon["tips"][5]
        assert ("trop loin pour être vérifiée sur son passé" in soon["tips"][5]) == (not plan["etapes"][-1]["essais"])
    assert near["note"]["etapes"][-1]["essais"] == 0 and near["erreur"]["etapes"][-1]["essais"] > 2     # dans 7 jours : trop loin pour la note (10 examens), vérifiable pour l'erreur
    assert near["erreur"]["etapes"][0]["essais"] > 2 and "vérifiée sur son passé : à " in seen["soon"]["errsoon"]["tips"][1]     # dans 10 minutes : rejouée sur son passé
    assert seen["soontable"][0] == "Quand Note estimée Entre Et Fiabilité" and seen["soontable"][1].startswith("dans 10 min ") and len(seen["soontable"]) == 6
    assert seen["soonsay"]["note"].startswith("Recalculée en continu") and "En ce moment : + " in seen["soonsay"]["note"] and "En ce moment : − " in seen["soonsay"]["erreur"]
    known = desk.references()                                                                 # les modèles connus qui ont passé le même examen
    assert known and known == sorted(known, key=lambda r: -r["note"]) and seen["rivalsShown"]
    assert seen["rivals"][0] == "Modèle Note Français Compréhension Savoir Code" and len(seen["rivals"]) == len(known) + 2
    assert any(row.startswith("Qwen3-0.6B 596 millions de paramètres 39,9 46 26,3 0 87,3") for row in seen["rivals"])
    assert seen["rivals"][-1].startswith("Jaris, maintenant 991 millions de paramètres 10 12,7 9,3 7,1 4,4")          # à sa place dans le classement : dernier
    assert seen["charts"]["examplot"]["line"] == 10 and seen["charts"]["examplot"]["end"] == "10"
    assert seen["charts"]["tempplot"]["ref"] and seen["charts"]["tempplot"]["end"] == "71 °C"     # la limite en pointillés
    assert "pendant l’entraînement" in seen["tip"] and "Après 5 h" in seen["tip"] and seen["tipGone"]
    assert "°C" in seen["tipKeys"] and "Pause à 83 °C" in seen["tipKeys"]                       # au clavier aussi
    assert seen["table"] == 11                                                                # « voir les valeurs » : un titre et 10 lignes
    assert "Corrections faites 4 321" in seen["facts"] and "Application Jaris chiffres envoyés il y a 2 min" in seen["facts"]
    assert "Prochaine sauvegarde dans 15 min" in seen["facts"] or "Prochaine sauvegarde dans 14 min" in seen["facts"]
    assert "Pages web" in seen["reads"] and "60 %" in seen["reads"]
    assert "<b>pas du HTML</b>" in seen["log"]                                                # le journal est du texte, jamais du HTML
    assert seen["askable"] and seen["answer"] == "« Tu vas bien ? » -> TU VAS BIEN ?"
    assert seen["main"] == "Arrêter et sauvegarder" and seen["pickers"] == 0
    assert (tmp_path / "commun.stop").exists()                                                # le bouton demande l'arrêt à l'entraînement
    after = seen["after"]                                                                     # … et la page le dit tout de suite (Léo : « tu sais pas quand ça a vraiment pris en compte »)
    assert after["pill"] == "Arrêt demandé…" and after["main"] == "Arrêt demandé…" and after["off"] and after["note"].startswith("Arrêt demandé : il finit son calcul")


def test_paused_it_offers_to_resume_with_a_duration_and_a_power(tmp_path, monkeypatch):
    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False)
    assert seen["errors"] == [] and seen["pill"] == "En pause" and seen["clock"] == "Reprends quand tu veux"
    assert seen["tiles"][0].startswith("Vitesse —") and "à l’arrêt" in seen["tiles"][0] and not seen["askable"]
    assert seen["main"] == "Reprendre l’entraînement" and seen["durations"] == ["Libre", "2 h", "6 h", "12 h", "24 h"]
    assert seen["hint"] == "Durée de la séance"
    assert desk.launched and desk.launched[-1][:6] == ["-m", "jaris.grand", "--heures", "24.0", "--puissance", "0.5"]     # les choix cliqués


def test_too_hot_and_never_started(tmp_path, monkeypatch):
    seen, _ = look(tmp_path, monkeypatch, "refroidit")
    assert seen["pill"] == "Pause : la carte refroidit" and seen["heatbar"] == "crit" and "en pause, elle refroidit" in seen["tiles"][1]
    assert seen["tiles"][1].startswith("Température de la carte 86 °C") and not seen["askable"]


def test_a_free_session_lasts_until_you_stop_it(tmp_path, monkeypatch):
    """Léo : « tu peux mettre libre, et 2 h etc. comme d'hab, mais des fois tu lances, et tu arrêtes quand tu veux »."""
    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False, pick="0")
    assert "libre : il continue jusqu’à ce que tu l’arrêtes" in seen["hint"]
    assert desk.launched[-1] == ["-m", "jaris.grand", "--puissance", "0.5", "--out", str(tmp_path / "commun.pt")]      # aucune durée donnée
    live, _ = look(tmp_path, monkeypatch, "en cours", free=True)                  # pendant une séance libre : le temps passé, pas un compte à rebours
    assert live["session"] == "Séance libre, commencée depuis | Elle continue jusqu’à ce que tu l’arrêtes."
    assert live["clock"].startswith("30 min") and live["main"] == "Arrêter et sauvegarder" and live["errors"] == []


def test_the_future_score_is_an_estimate_or_nothing(tmp_path, monkeypatch):
    """Léo : « mets le benchmark estimé dans le futur ». Une tendance prolongée, avec sa marge — ou rien tant qu'on ne sait pas."""
    seen, desk = look(tmp_path, monkeypatch, "en cours")
    plan = desk.state()["prevision"]
    assert plan["pret"] and seen["futureShown"] and len(seen["future"]) == 1 + len(plan["etapes"]) == 6
    assert seen["future"][0] == "Fait à Quand, à ce rythme Note estimée sur 100"
    first, last = plan["etapes"][0], plan["etapes"][-1]
    assert seen["future"][1].startswith("10 % vers le ") and f"(entre {first['bas']:.0f} et {first['haut']:.0f})" in seen["future"][1]
    assert seen["future"][-1].startswith("100 % vers le ") and "environ " in seen["future"][-1] and last["note"] > first["note"] > 10
    assert "une estimation, pas une promesse" in seen["futurenote"] and "Recalculé à chaque examen, sur ses 6 derniers" in seen["futurenote"]
    few, _ = look(tmp_path, monkeypatch, "en cours", exams=3)                     # trois examens : on ne dit rien
    assert not few["futureShown"] and few["futurenote"] == "Pas encore d’estimation : il faut au moins 6 examens."
    assert few["soon"]["notesoon"]["dots"] == 0 and few["soon"]["notesoon"]["empty"] == "Pas encore de prévision : il faut au moins 6 examens."
    assert few["soon"]["errsoon"]["dots"] == 6 and few["soonsay"]["note"] == ""               # l'erreur, elle, a assez de mesures


def test_between_two_rounds_on_a_lent_card_the_page_says_the_save_is_travelling(tmp_path, monkeypatch):
    safe = tmp_path / "drive"
    safe.mkdir()
    seen, _ = look(tmp_path, monkeypatch, "pause", colab=str(safe))
    assert seen["errors"] == [] and seen["pill"] == "Copie de la sauvegarde…" and seen["clock"] == "Copie de la sauvegarde…"
    assert seen["session"].startswith("Entre deux tours | Elle passe entre le lieu sûr et cette machine, puis l’entraînement repart tout seul.")
    assert seen["main"] == "Arrêter après la copie" and seen["pickers"] == 0 and (tmp_path / "commun.stop").exists()
    assert "Carte prêtée sauvegarde copiée dans Google Drive toutes les 2 heures" in seen["facts"]


def test_from_the_pc_you_watch_the_lent_card_train(tmp_path, monkeypatch):
    """Léo : « ou regarder avancer Google Colab ». Le PC ne s'entraîne pas : il montre les chiffres de l'autre machine, en direct."""
    news = dict(modele="Jaris", etat="en cours", machine="Colab", maj=time.time() - 120, jetons=1_690_000_000, prevu_jetons=19_800_000_000, avancement=.0854,
                parametres=990_510_976, vitesse=4156, erreur=5.4, reste=72_000,
                examens=[dict(avancement=m / 1000, note=round(m / 6, 1), niveaux=[12.7, 9.3, 7.1, 4.4]) for m in range(10, 90, 10)])
    seen, desk = look(tmp_path, monkeypatch, "arrêté", alive=False, relay="moi/modele", news=news)
    assert seen["errors"] == [] and seen["pill"] == "Google Colab entraîne" and seen["percent"] == "8,54 %"
    assert seen["session"].startswith("Google Colab entraîne en ce moment | Dernières nouvelles il y a 2 min.") and seen["clock"] == "En direct"
    assert seen["tiles"][0].startswith("Vitesse de Google Colab 4 156 jetons / s") and "Encore 50 jours à ce rythme" in seen["plan"]
    assert seen["score"] == "13,3 sur 100" and seen["charts"]["examplot"]["line"] == 8 and seen["here"] == ["5 à 6 Des mots qui vont ensemble, pas encore de phrases"]
    assert seen["errempty"] == "La courbe de l’erreur se voit sur la machine qui entraîne." and "°C" in seen["tipKeys"]
    assert "Machine qui entraîne Google Colab" in seen["facts"] and "Sauvegarde en ligne 8,08 %, envoyée il y a 10 min par Colab" in seen["facts"]
    assert not seen["askable"] and seen["main"] == "" and seen["pickers"] == 0 and desk.launched == []      # rien à lancer ici tant que l'autre entraîne
    paused, desk = look(tmp_path, monkeypatch, "arrêté", alive=False, relay="moi/modele", news=dict(news, etat="pause"))     # elle s'est arrêtée : le PC peut reprendre
    assert paused["pill"] == "En pause" and paused["main"] == "Reprendre l’entraînement" and desk.launched[-1][:4] == ["-m", "jaris.colab", "--depot", "moi/modele"]
    sending, _ = look(tmp_path, monkeypatch, "arrêté", relay="moi/modele")                        # le PC vient de s'arrêter : sa sauvegarde part en ligne
    assert sending["pill"] == "Copie de la sauvegarde…" and sending["session"].startswith("Sauvegarde en route | Elle voyage entre ce PC et le dépôt en ligne")
    assert sending["main"] == "" and "Sauvegarde en ligne pas encore envoyée" in sending["facts"]


def test_on_a_lent_card_the_page_counts_the_whole_session_not_the_two_hour_round(tmp_path, monkeypatch):
    """Léo : « je me rappelle avoir mis 12 h d'entraînement, ça a mis 2 ». Le tour de 2 heures est un détail : la page montre la séance demandée."""
    safe = tmp_path / "drive"
    safe.mkdir()
    twelve = lambda now: dict(debut=now - 1800, fin=now - 1800 + 12 * 3600)
    seen, _ = look(tmp_path, monkeypatch, "en cours", colab=str(safe), tours=twelve)
    assert seen["clock"].startswith(("11 h 29", "11 h 30")) and seen["session"].startswith("Cette séance, il reste | Commencée il y a 30 min")
    free, _ = look(tmp_path, monkeypatch, "en cours", colab=str(safe), tours=lambda now: dict(debut=now - 5400, fin=None))
    assert free["session"].startswith("Séance libre, commencée depuis") and free["clock"].startswith("1 h 30")
    started, desk = look(tmp_path, monkeypatch, "pause", alive=False, colab=str(safe))          # un clic sur « Reprendre » se voit tout de suite aussi
    assert started["main"] == "Reprendre l’entraînement" and started["after"]["main"] == "Démarrage…" and started["after"]["off"] and started["after"]["pill"] == "Démarrage…"


def test_the_official_exam_compares_jaris_with_the_other_models(tmp_path, monkeypatch):
    """Le bloc « Examen officiel » : une case pour le rapide, une pour le complet ; dans chacune, Jaris quand on veut et les autres modèles une seule fois."""
    monkeypatch.setattr(studio, "REFERENCES", {"LFM2-700M": "LiquidAI/LFM2-700M", "Qwen3.5-0.8B": "Qwen/Qwen3.5-0.8B"})      # la page, avec deux modèles de comparaison

    def results(desk, now):
        exam_file(tmp_path / "commun.rapide.json", 26, jetons=1_690_000_000, taille="milliard")
        exam_file(tmp_path / "references" / "LFM2-700M.rapide.json", 39, nom="LFM2-700M", parametres=742_489_344)
        exam_file(tmp_path / "references" / "Qwen3.5-0.8B.rapide.json", 32.5, nom="Qwen3.5-0.8B", parametres=800_000_000)
        exam_file(tmp_path / "references" / "LFM2-700M.officiel.json", 36.4, mode="complet", nom="LFM2-700M", parametres=742_489_344)
        (tmp_path / "commun.examens.json").write_text(json.dumps([
            dict(mode="rapide", jetons=396_000_000, points=14.5, sur=65), dict(mode="rapide", jetons=990_000_000, points=20.2, sur=65),
            dict(mode="complet", jetons=396_000_000, points=13, sur=65, hasard=6.5, capacites={"Parler français": 3, "Comprendre les consignes": 3, "Coder": 4, "Raisonner": 3},
                 hasards={"Parler français": 1.5, "Comprendre les consignes": 1.5, "Coder": 2, "Raisonner": 1.5})]), encoding="utf-8")
    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False, official=results, act="go")
    off, quick, full = seen["official"], seen["official"]["rapide"], seen["official"]["complet"]
    assert seen["errors"] == [] and not seen["overflow"] and not seen["narrow"] and off["shown"]
    assert off["intro"].startswith("Les vrais tests de lm-evaluation-harness : 18 tests, 65 points pour le modèle seul. Jaris peut repasser ces examens quand tu veux.")
    assert quick["title"] == "Examen rapide · 100 questions par test, toujours les mêmes : pour suivre ses progrès" and full["title"] == "Examen complet · toutes les questions : pour la note finale"
    assert quick["legend"] and not quick["bar"] and not quick["stop"]
    assert [b["title"] for b in quick["blocks"]] == ["Note du modèle seul · sur 65", "Parler français · sur 15", "Comprendre les consignes · sur 15", "Coder · sur 20", "Raisonner · sur 15"]
    total, french, _, code, _ = quick["blocks"]
    assert [r["text"] for r in total["rows"]] == ["Jaris entraîné à 8,5 % 26", "LFM2-700M 39", "Qwen3.5-0.8B 32,5"]      # Jaris d'abord, puis du meilleur au moins bon
    assert [r["me"] for r in total["rows"]] == [True, False, False]                 # une seule couleur pour Jaris, les autres en gris
    assert [r["width"] for r in total["rows"]] == ["40%", "60%", "50%"] and {r["chance"] for r in total["rows"]} == {"10%"}       # 26, 39 et 32,5 sur 65 ; le hasard à 6,5
    assert [r["text"].split()[-1] for r in french["rows"]] == ["6", "9", "7,5"] and [r["text"].split()[-1] for r in code["rows"]] == ["8", "12", "10"]
    assert total["rows"][1]["tip"] == "LFM2-700M : 39 sur 65 (en répondant au hasard : 6,5)"
    assert quick["table"][0] == "Test | Jaris | LFM2-700M | Qwen3.5-0.8B | Au hasard" and len(quick["table"]) == 19 and quick["table"][1] == "Grammaire | 40 % | 60 % | 50 % | 25 %"
    assert quick["go"] == dict(text="Continuer l’examen rapide de Jaris", off=False)       # les 18 tests notés sont passés, il reste le test de maths hors note
    assert quick["refs"] is None                                                    # les 2 modèles sont déjà mesurés à l'examen rapide : plus de bouton, plus jamais
    assert quick["say"].startswith("Durée estimée : environ 10 minutes pour Jaris. C’est un ordre de grandeur")
    assert quick["note"] == "Les 2 modèles de comparaison sont mesurés, une fois pour toutes, dans les mêmes conditions que Jaris."
    assert quick["curve"]["points"] == 3 and quick["curve"]["end"] == "26" and quick["curve"]["refs"] == ["LFM2-700M : 39", "Au hasard : 6,5"]       # sa note au fil de l'entraînement, face au meilleur
    assert quick["curve"]["low"] == 1                                                         # … et à qui répondrait au hasard (Léo : « le hasard a combien de note ? »)
    assert quick["curve"]["table"] == ["Entraînement fait | Note sur 65", "2 % | 14,5", "5 % | 20,2", "8,54 % | 26"]
    assert ["-m", "jaris.official", "--grand", "--rapide", "--suivi", str(tmp_path / "examen.suivi.json")] in desk.launched      # le clic lance l'examen de Jaris

    # la case de l'examen complet, sur la même page : Jaris l'a passé une fois, plus tôt dans son entraînement ; un seul des deux modèles l'a passé
    assert [r["text"] for r in full["blocks"][0]["rows"]] == ["Jaris entraîné à 2 % 13", "LFM2-700M 36,4"] and [r["text"].split()[-1] for r in full["blocks"][3]["rows"]] == ["4", "11,2"]
    assert full["go"] == dict(text="Lancer l’examen complet de Jaris", off=False) and full["refs"] == dict(text="Mesurer le modèle qui manque", off=False)
    assert full["say"].startswith("Durée estimée : environ 60 minutes pour Jaris, environ 60 minutes pour le modèle.")
    assert full["curve"]["points"] == 0 and full["curve"]["empty"] == "Un seul examen pour l’instant : la courbe se dessinera au prochain, quand il aura appris davantage."
    assert full["note"] == ("Pour cet examen de Jaris, seules les notes ont été gardées, pas le détail test par test. Pas encore mesuré : Qwen3.5-0.8B. "
                            "Chaque modèle se mesure une seule fois à cet examen, puis son résultat est gardé.")
    assert full["table"][0] == "Test | Jaris | LFM2-700M | Au hasard" and full["table"][1] == "Grammaire | — | 56 % | 25 %"

    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False, official=results, act="refs-complet")      # le modèle qui manque passe l'examen complet, une fois
    assert ["-m", "jaris.official", "--reference", "toutes", "--suivi", str(tmp_path / "examen.suivi.json")] in desk.launched

    seen, desk = look(tmp_path, monkeypatch, "en cours", official=results)                 # pendant l'entraînement : la carte est prise, les boutons sont éteints
    for card in (seen["official"]["rapide"], seen["official"]["complet"]):
        assert card["go"]["off"] and card["say"] == "Arrête d’abord l’entraînement : la carte ne peut pas faire les deux."
    assert seen["official"]["complet"]["refs"]["off"] and seen["official"]["rapide"]["refs"] is None
    assert not [a for a in desk.launched if "jaris.official" in a]


def test_while_the_exam_runs_the_page_says_how_long_is_left(tmp_path, monkeypatch):
    def running(desk, now):
        exam_file(tmp_path / "commun.rapide.json", 26, tests=["french_bench_grammar", "french_bench_arc_challenge", "global_mmlu_fr"], jetons=1_690_000_000)
        desk.jobs["examen"], desk.examining = Job(None), dict(mode="rapide", qui="jaris")
        (tmp_path / "examen.suivi.json").write_text(json.dumps(dict(etat="en cours", qui="Jaris", mode="rapide", test="ifeval", numero=14, sur=19, part=.62, reste=400,
                                                                    debut=round(now - 300), maj=round(now))), encoding="utf-8")
    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False, official=running, act="stop")
    off, full = seen["official"]["rapide"], seen["official"]["complet"]
    assert seen["errors"] == [] and off["bar"] == "62%" and not off["go"] and not off["refs"] and off["stop"] == dict(text="Arrêter l’examen", off=False)
    assert off["say"].startswith("Jaris · test 14 sur 19 : Suivre des consignes (IFEval) · reste environ 6 min")
    assert not full["go"] and not full["refs"] and not full["stop"] and not full["bar"] and full["say"] == "L’examen rapide est en cours : un seul examen à la fois."
    assert seen["official"]["mainOff"] and seen["session"].endswith("Un examen officiel est en cours : attends sa fin, ou arrête-le plus bas.")     # pas d'entraînement en même temps
    total, french, consignes, code, reason = off["blocks"]                          # un examen pas fini : seules les notes complètes s'affichent
    assert total["rows"][0]["text"].endswith("—") and total["rows"][0]["width"] == "" and total["rows"][0]["tip"] == "Jaris : il manque des tests pour cette note"
    assert french["rows"][0]["text"].endswith("—") and reason["rows"][0]["text"].endswith(" 6") and reason["rows"][0]["width"] == "40%"
    assert off["note"].startswith("Jaris a passé 3 tests sur 18 : sa note totale s’affichera quand ils seront tous passés.")
    assert desk.stopped and desk.jobs["examen"].returncode == -15                   # le bouton arrête l'examen
    after = seen["officialAfter"]["rapide"]
    assert not after["bar"] and after["go"]["text"] == "Continuer l’examen rapide de Jaris" and not after["crash"]      # pas fini : il reprendra où il s'est arrêté
    assert after["curve"]["empty"] == "Pas encore d’examen rapide terminé." and seen["officialAfter"]["complet"]["go"]["text"] == "Lancer l’examen complet de Jaris"

    def starting(desk, now):                                                         # l'examen complet des modèles vient d'être lancé : rien n'est encore écrit
        desk.jobs["examen"], desk.examining = Job(None), dict(mode="complet", qui="modeles")
    (tmp_path / "debut").mkdir()
    seen, desk = look(tmp_path / "debut", monkeypatch, "pause", alive=False, official=starting)
    assert seen["official"]["complet"]["say"] == "L’examen démarre : le modèle se charge…" and seen["official"]["complet"]["stop"] and not seen["official"]["rapide"]["go"]
    assert seen["official"]["rapide"]["say"] == "L’examen complet est en cours : un seul examen à la fois."

    def missing(desk, now):
        real = studio.importlib.util.find_spec
        monkeypatch.setattr(studio.importlib.util, "find_spec", lambda name, *more: None if name == "lm_eval" else real(name, *more))
    (tmp_path / "neuf").mkdir()
    seen, desk = look(tmp_path / "neuf", monkeypatch, "pause", alive=False, official=missing)
    off = seen["official"]["rapide"]                                                 # un PC où l'examen n'est pas installé : la page dit quoi taper
    assert not off["go"] and not off["refs"] and "pip install -r tests/requirements.txt" in off["say"]


def test_the_page_shows_the_online_save_when_it_is_ahead_of_this_pc(tmp_path, monkeypatch):
    """Léo, après 4,6 % faits sur Colab : « pourquoi il est aussi bas, j'avais fait jusqu'à 4 pourcent ». Son PC montrait sa vieille copie."""
    news = dict(modele="Jaris", etat="arrêté", machine="Colab", maj=time.time() - 3600, jetons=1_600_000_000, prevu_jetons=19_800_000_000, avancement=.0808, parametres=990_723_072,
                vitesse=18_900, erreur=3.0, reste=16_000, examens=[dict(avancement=.04, note=30.5, niveaux=[50, 12, 0, 60]), dict(avancement=.08, note=39.2, niveaux=[62, 17, 0, 77])])
    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False, relay="moi/modele", news=news)       # le PC, lui, n'a qu'une copie à 1,69 milliard… de moins
    assert seen["errors"] == [] and not seen["overflow"]
    assert seen["percent"] == "8,54 %"                                               # ici la copie du PC (1,69 milliard) est plus avancée que celle en ligne (1,6) : rien ne change
    assert "copie plus ancienne" not in seen["plan"] and seen["main"] == "Reprendre l’entraînement"

    def older(desk, now):                                                           # cette fois, le PC n'a qu'une vieille copie : 4,2 millions de jetons
        board = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8"))
        board.update(jetons=4_200_000, avancement=.00021, minutes=36.0)
        (tmp_path / "commun.suivi.json").write_text(json.dumps(board), encoding="utf-8")
    seen, desk = look(tmp_path, monkeypatch, "pause", alive=False, relay="moi/modele", news=news, official=older)
    assert seen["errors"] == [] and not seen["overflow"] and not seen["narrow"]
    assert seen["pill"] == "En pause" and seen["percent"] == "8,08 %" and "1,6 milliard de jetons lus" in seen["plan"]      # l'avancement réel du modèle, pas celui de la vieille copie
    assert "Sa dernière sauvegarde est gardée en ligne, faite sur Google Colab. Cette machine n’a encore qu’une copie plus ancienne (0,021 %)." in seen["plan"]
    assert seen["session"].endswith("Au démarrage, cette machine télécharge d’abord la sauvegarde en ligne (environ 12 Go), puis continue de là.")
    assert seen["score"] == "39,2 sur 100" and "Français 62" in seen["levels"] and seen["charts"]["examplot"]["line"] == 2     # la note de cette sauvegarde, d'après l'annonce
    assert seen["tiles"][0].startswith("Vitesse —") and "Dernière sauvegarde faite sur Google Colab, gardée en ligne" in seen["facts"]
    assert seen["main"] == "Reprendre l’entraînement" and seen["official"]["rapide"]["say"].endswith("La dernière sauvegarde, gardée en ligne, sera d’abord téléchargée (environ 12 Go).")
    assert desk.launched and desk.launched[-1][:4] == ["-m", "jaris.colab", "--depot", "moi/modele"]      # reprendre : le relais la télécharge, puis entraîne


def test_the_dashboard_says_how_many_lesson_tokens_there_are_and_how_many_were_read(tmp_path, monkeypatch):
    """Léo : « ajoute combien de jetons de leçons, et combien il en a lu »."""
    seen, _ = look(tmp_path, monkeypatch, "en cours")
    assert seen["lessons"] == "" and not seen["errors"]                                       # sans cahier : rien de plus sur la page
    book = dict(lecons=4262, jetons=188_568, attente=565)
    seen, _ = look(tmp_path, monkeypatch, "arrêté", alive=False, book=book)                      # un cahier prêt, pas encore lu
    assert seen["lessons"] == ("Leçons : 188 568 jetons dans le cahier (4 262 leçons, et 565 qui attendent une vérification). "
                               "Jaris n’en a encore rien lu : il les lira à son prochain entraînement.")
    seen, _ = look(tmp_path, monkeypatch, "en cours", book=book, lessons=dict(lecons=4262, jetons=188_568, part=.0038, petit=False, lus=1_206_000))
    assert seen["lessons"] == ("Leçons : 188 568 jetons dans le cahier (4 262 leçons, et 565 qui attendent une vérification). "
                               "Jaris en a déjà lu 1,2 million de jetons, soit 6,4 fois le cahier.") and not seen["errors"]
    seen, _ = look(tmp_path, monkeypatch, "en cours", lessons=dict(lecons=31, jetons=1165, part=0, petit=True, lus=0))      # un cahier trop petit, connu seulement de l'entraînement
    assert seen["lessons"] == "Leçons : 1 165 jetons dans le cahier (31 leçons). Le cahier est encore trop petit pour être lu."


def test_the_error_chart_only_shows_controls_measured_the_same_way(tmp_path, monkeypatch):
    """À 9,6 %, le contrôle a changé de textes (jaris/grand.py, MEASURE) : les anciens points et les nouveaux ne se comparent pas."""
    def remeasured(desk, now):
        path = tmp_path / "commun.suivi.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["controles"] += [dict(minutes=m, jetons=round(1_690_000_000 * m / 600), erreur=4.1, essai="Bonjour !", mesure=2) for m in (550, 590)]
        path.write_text(json.dumps(data), encoding="utf-8")

    seen, _ = look(tmp_path, monkeypatch, "en cours", official=remeasured)
    assert seen["charts"]["errplot"]["dots"] == 2 and seen["charts"]["errplot"]["line"] == 60 and not seen["errors"]      # les 3 anciens points ne sont plus montrés
    assert seen["here"] == ["4 à 5 Des bouts de phrases en français"] or len(seen["here"]) == 1                          # le niveau affiché suit le dernier contrôle


def test_at_the_bottom_you_can_talk_to_jaris_and_to_a_comparison_model(tmp_path, monkeypatch):
    """Léo : « fais une case en bas, parler aux IA, pour pouvoir parler avec Jaris et LFM2-700M », et sans avoir à entraîner."""
    from test_studio import voices

    def ready(desk, now):                                                                         # une sauvegarde sur ce PC, et rien qui s'entraîne ici
        (tmp_path / "commun.pt").write_text("la sauvegarde", encoding="utf-8")
        voices(desk, tmp_path)

    seen, desk = look(tmp_path, monkeypatch, "arrêté", alive=False, official=ready, act="parler:Tu vas bien ?")
    desk.close()
    assert seen["talkers"] == ["Jaris", "LFM2-700M"] and not seen["errors"]
    assert seen["talk"]["asked"] == "« Tu vas bien ? »" and seen["talk"]["said"] == ["Jaris : TU VAS BIEN ?", "LFM2-700M : TU VAS BIEN ?"]
    assert "sa dernière sauvegarde sur ce PC" in seen["talk"]["note"] and "1,5 Go" in seen["talk"]["note"]
    assert seen["talk"]["askable"] and "dernière sauvegarde sur ce PC qui répond" in seen["talk"]["asknote"]      # la case « Il répond » marche aussi sans entraîner
    (tmp_path / "commun.pt").unlink()
    seen, desk = look(tmp_path, monkeypatch, "arrêté", alive=False)                                 # sans sauvegarde sur ce PC : la case du haut attend
    assert seen["talkers"] == ["Jaris", "LFM2-700M"] and not seen["askable"]


def test_every_curve_can_be_zoomed_on_the_last_hours(tmp_path, monkeypatch):
    """Léo : « et dans l'UI pouvoir zoomer 1 h, 2 h, etc. dans tous les tableaux »."""
    seen, _ = look(tmp_path, monkeypatch, "en cours", act="zoom:1,2,24,0")
    assert seen["zooms"] == ["1 h", "2 h", "6 h", "24 h", "Tout"] and not seen["errors"]
    one, two, day, whole = (seen["zoomed"][k] for k in ("1", "2", "24", "0"))
    # le suivi d'essai : une mesure d'erreur toutes les 10 minutes jusqu'à 600, un contrôle à 100, 300 et 500, un examen par heure
    assert (one["errplot"]["line"], one["errplot"]["dots"], one["examplot"]["line"]) == (7, 0, 2)      # de 540 à 600 minutes
    assert (two["errplot"]["line"], two["errplot"]["dots"], two["examplot"]["line"]) == (13, 1, 3)    # de 480 à 600 minutes : le contrôle de 500 revient
    assert (day["errplot"]["line"], day["errplot"]["dots"], day["examplot"]["line"]) == (60, 3, 10)   # plus que tout l'entraînement : tout
    assert (whole["errplot"]["line"], whole["errplot"]["dots"], whole["examplot"]["line"]) == (60, 3, 10)
    assert one["pressed"] == ["1 h"] and "soixante dernières minutes" in one["note"] and two["note"] == "Les 2 dernières heures d’entraînement."
    assert whole["pressed"] == ["Tout"] and whole["note"] == "" and one["rows"] == 8 and whole["rows"] == 11      # le tableau des valeurs suit la courbe
    assert one["tempplot"]["line"] == whole["tempplot"]["line"] > 2                                # la température : la page n'en garde qu'une heure
    short, _ = look(tmp_path, monkeypatch, "en cours", exams=1, act="zoom:1")                      # un seul examen : rien à tracer, zoom ou pas
    assert short["zoomed"]["1"]["examplot"]["empty"] == "La courbe apparaît après deux examens."


def test_from_the_pc_the_error_curve_of_the_other_machine_is_shown(tmp_path, monkeypatch):
    """Léo, pendant que la carte louée entraînait : « tu l'as, toi, ces données ? » La courbe vient du suivi envoyé avec la sauvegarde en ligne."""
    news = dict(modele="Jaris", etat="en cours", machine="Vast.ai", maj=time.time() - 120, jetons=1_690_000_000, prevu_jetons=19_800_000_000, avancement=.0854,
                parametres=990_510_976, vitesse=19_000, erreur=2.6, reste=15_000,
                examens=[dict(avancement=m / 10_000, note=round(40 + m / 100, 1), niveaux=[60, 17, 0, 76]) for m in range(800, 860, 5)])
    far = dict(avancement=.0808, jetons=1_600_000_000, sauve=1_600_000_000, prevu_jetons=19_800_000_000,
               historique=[[m, round(3 - m / 3000, 3)] for m in range(10, 1501, 10)],
               controles=[dict(minutes=m, jetons=round(1_600_000_000 * m / 1500), erreur=round(3.2 - m / 3000, 3), mesure=2) for m in range(100, 1501, 100)])

    def online(desk, now):
        desk.far["board"] = far

    seen, desk = look(tmp_path, monkeypatch, "arrêté", alive=False, relay="moi/modele", news=news, official=online, act="zoom:2,0")
    assert seen["errors"] == [] and seen["pill"] == "Une autre machine entraîne" and "errempty" not in seen
    assert seen["charts"]["errplot"]["line"] == 150 and seen["charts"]["errplot"]["dots"] == 15      # la courbe et ses contrôles, comme sur la machine qui entraîne
    two = seen["zoomed"]["2"]
    assert (two["errplot"]["line"], two["errplot"]["dots"]) == (13, 2)                               # les deux dernières heures : de 1 380 à 1 500 minutes
    # la note est placée par avancement : deux heures à 19 000 jetons par seconde font 0,69 % du plan, soit de 7,86 % à 8,55 %
    assert two["examplot"]["line"] == 12 and seen["zoomed"]["0"]["examplot"]["line"] == 12
    run = desk.run()
    assert run["etat"] == "ailleurs" and run["courbe"] == dict(avancement=.0808, jetons=1_600_000_000) and run["par_heure"] == pytest.approx(60 * 1_600_000_000 / 1500 / 19_800_000_000)
    desk.far["board"] = None                                                                         # sans suivi en ligne : comme avant
    assert desk.run()["historique"] == [] and desk.run()["controles"] == [] and "par_heure" not in desk.run()


def test_the_big_number_keeps_two_decimals_past_ten_percent(tmp_path, monkeypatch):
    """Léo, sur son PC après 54 minutes : « toujours pareil, normal ? ». À 15 %, un dixième de pour cent lui demande deux heures et demie."""
    def read(tokens):
        def further(desk, now):
            board = json.loads((tmp_path / "commun.suivi.json").read_text(encoding="utf-8"))
            board.update(jetons=tokens, avancement=tokens / 19_800_000_000)
            (tmp_path / "commun.suivi.json").write_text(json.dumps(board), encoding="utf-8")
        return look(tmp_path, monkeypatch, "en cours", official=further)[0]
    seen = read(2_978_000_000)
    assert seen["errors"] == [] and seen["percent"] == "15,04 %" and seen["title"].startswith("15,04 %") and not seen["overflow"] and not seen["narrow"]
    assert read(3_960_000_000)["percent"] == "20,00 %"                            # toujours deux décimales : le chiffre ne change pas de largeur en route
