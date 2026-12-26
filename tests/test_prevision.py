"""L'estimation de la note future (jaris/prevision.py) : une tendance prolongée, avec sa marge, ou rien du tout."""
import math

from jaris.prevision import MARGIN, ahead, forecast, soon

PLAN = 19_800_000_000


def exams(scores, start=100_000_000, factor=1.5):
    return [dict(jetons=round(start * factor ** i), note=note) for i, note in enumerate(scores)]


def test_a_steady_trend_is_extended_to_the_next_steps():
    line = exams([2 + 3 * math.log2(1.5 ** i) for i in range(8)])               # exactement +3 points à chaque doublement
    seen = forecast(line, PLAN)
    assert seen["pret"] and seen["par_doublement"] == 3 and seen["examens"] == 5  # les examens récents, au moins 5
    assert [s["avancement"] for s in seen["etapes"]] == [.1, .25, .5, .75, 1.]    # 1,7 milliard lu : la prochaine étape est 10 % du plan
    later = forecast(line + exams([2 + 3 * math.log2(1.5 ** 8)], start=100_000_000 * 1.5 ** 8), PLAN)
    assert [s["avancement"] for s in later["etapes"]] == [.25, .5, .75, 1.]         # 2,6 milliards lus : 10 % est passé, on ne l'estime plus
    end = seen["etapes"][-1]
    assert end["jetons"] == PLAN and abs(end["note"] - (2 + 3 * math.log2(PLAN / 100_000_000))) < .06
    assert all(abs(s["haut"] - s["note"] - MARGIN) < .11 and abs(s["note"] - s["bas"] - MARGIN) < .11 for s in seen["etapes"])     # tendance parfaite : la marge minimale


def test_the_margin_grows_with_noise_and_with_distance():
    noisy = exams([5, 7.5, 7, 10, 9, 12.5, 12, 15])
    seen = forecast(noisy, PLAN)
    widths = [s["haut"] - s["bas"] for s in seen["etapes"]]
    assert seen["pret"] and widths == sorted(widths) and widths[-1] > widths[0] > 2 * MARGIN       # plus loin : plus large
    assert all(0 <= s["bas"] <= s["note"] <= s["haut"] <= 100 for s in seen["etapes"])
    steep = forecast(exams([10, 30, 50, 70, 90]), PLAN)
    assert steep["etapes"][-1]["note"] == 100 and steep["etapes"][-1]["haut"] == 100              # jamais plus de 100


def test_nothing_is_said_without_enough_evidence():
    assert forecast([], PLAN) == dict(pret=False, raison="il faut au moins 5 examens")
    assert not forecast(exams([1, 2, 3, 4]), PLAN)["pret"] and not forecast(exams([1, 2, 3, 4, 5]), 0)["pret"]
    assert "deux fois plus" in forecast(exams([1, 2, 3, 4, 5], factor=1.01), PLAN)["raison"]      # cinq examens au même endroit
    assert "ne monte pas" in forecast(exams([9, 8, 9, 8, 8.5]), PLAN)["raison"] and "ne monte pas" in forecast(exams([9, 8, 7, 6, 5]), PLAN)["raison"]
    assert "presque fini" in forecast(exams([1, 2, 3, 4, 5], start=PLAN / 5), PLAN)["raison"]
    broken = [dict(note=3), dict(jetons="beaucoup", note=1), dict(jetons=0, note=4), dict(jetons=5, note=float("nan")), None, "texte"]
    assert forecast(broken + exams([1, 2, 3]), PLAN) == dict(pret=False, raison="il faut au moins 5 examens")     # des examens abîmés ne comptent pas


def test_exams_at_regular_times_are_enough():
    """Un examen à intervalle régulier, comme pendant un vrai entraînement : la tendance se lit sur les deux derniers doublements."""
    regular = [dict(jetons=m * 60 * 2974, note=round(2 + 2 * math.log2(m / 60), 2)) for m in range(60, 9481, 240)]      # 40 examens en 6,6 jours
    seen = forecast(regular, PLAN)
    assert seen["pret"] and seen["examens"] == 30 and seen["par_doublement"] == 2                 # ceux lus depuis le quart du chemin
    assert abs(seen["etapes"][-1]["note"] - (2 + 2 * math.log2(PLAN / (60 * 60 * 2974)))) < .1    # la droite, prolongée jusqu'à la fin du plan


def test_the_next_minutes_and_hours_follow_the_same_trend_at_the_current_speed():
    """Léo : « fais un graphique de prévision : les 10 prochaines minutes, 1 h, etc. »"""
    speed, now = 18_840, 50_000_000
    board = dict(jetons=now, vitesse=speed,
                 examens=[dict(jetons=t, note=2 + 3 * math.log2(t / 1e6)) for t in (6e6, 9e6, 14e6, 20e6, 30e6, 40e6, 50e6)],      # +3 points par doublement
                 controles=[dict(jetons=t, erreur=8 - .5 * math.log2(t / 1e6)) for t in (6e6, 12e6, 24e6, 36e6, 48e6)] + [dict(jetons=1, erreur=None)])
    seen = soon(board)
    note, error = seen["note"], seen["erreur"]
    assert note["pret"] and [s["quand"] for s in note["etapes"]] == ["dans 10 min", "dans 1 h", "dans 6 h", "dans 24 h", "dans 7 jours"]
    for step in note["etapes"]:                                                   # la droite, au nombre de jetons qu'il aura lus à ce moment-là
        assert abs(step["valeur"] - (2 + 3 * math.log2((now + speed * step["dans"]) / 1e6))) < .06 and step["bas"] <= step["valeur"] <= step["haut"]
    assert [s["valeur"] for s in note["etapes"]] == sorted(s["valeur"] for s in note["etapes"]) and note["etapes"][0]["valeur"] - 18.9 < 1     # dans 10 min : presque pareil
    assert error["pret"] and error["etapes"][0]["valeur"] > error["etapes"][-1]["valeur"] > 0                                                # l'erreur, elle, descend
    assert abs(error["etapes"][1]["valeur"] - (8 - .5 * math.log2((now + speed * 3600) / 1e6))) < .01 and error["mesures"] == 5
    assert soon(dict(board, vitesse=None))["note"] == dict(pret=False, raison="il faut qu'il soit en train d'apprendre, pour connaître sa vitesse")
    assert soon(dict(jetons=now, vitesse=speed))["note"]["raison"] == "il faut au moins 5 mesures" and not soon({})["erreur"]["pret"]
    flat = ahead([(t, 150.) for t in (1e6, 2e6, 4e6, 8e6, 16e6)], 16e6, 1000, 0., 100., 1.5)       # jamais hors des bornes
    assert all(s["valeur"] == 100 and s["haut"] == 100 for s in flat["etapes"])
