"""La prévision de la note et de l'erreur (jaris/prevision.py) : calculée sur ses vraies mesures, entre deux scénarios, ou rien du tout."""
import math

from jaris import prevision
from jaris.prevision import CEILINGS, FLOORS, MARGIN, clock, forecast, outlook, soon

PLAN = 19_800_000_000


def exams(scores, start=100_000_000, factor=1.5):
    return [dict(jetons=round(start * factor ** i), note=note) for i, note in enumerate(scores)]


def training(minutes=600, speed=3000, gain=3., drop=.6):
    """Un entraînement régulier : un examen toutes les 30 minutes, l'erreur notée toutes les 2 minutes."""
    tokens = lambda m: m * 60 * speed
    return dict(jetons=tokens(minutes), vitesse=speed, minutes=minutes, prevu_jetons=PLAN,
                examens=[dict(minutes=m, jetons=tokens(m), note=gain * math.log2(tokens(m) / 1e6)) for m in range(30, minutes + 1, 30)],
                historique=[[m, 9 - drop * math.log2(tokens(m) / 1e6)] for m in range(2, minutes + 1, 2)])


def test_the_score_later_lies_between_keeping_its_pace_and_slowing_down():
    line = exams([2 + 3 * math.log2(1.5 ** i) for i in range(8)])               # exactement +3 points à chaque doublement
    seen = forecast(line, PLAN)
    assert seen["pret"] and seen["par_doublement"] == 3 and seen["examens"] == 6  # son rythme du moment, sur ses derniers examens
    assert [s["avancement"] for s in seen["etapes"]] == [.1, .25, .5, .75, 1.]    # 1,7 milliard lu : la prochaine étape est 10 % du plan
    later = forecast(line + exams([2 + 3 * math.log2(1.5 ** 8)], start=100_000_000 * 1.5 ** 8), PLAN)
    assert [s["avancement"] for s in later["etapes"]] == [.25, .5, .75, 1.]         # 2,6 milliards lus : 10 % est passé, on ne l'estime plus
    straight = [2 + 3 * math.log2(s["jetons"] / 100_000_000) for s in seen["etapes"]]      # s'il gardait exactement son rythme
    notes = [s["note"] for s in seen["etapes"]]
    assert abs(notes[0] - straight[0]) < .1 and notes == sorted(notes)            # tout près : les deux scénarios sont d'accord
    assert straight[-1] - 2 < notes[-1] < straight[-1] - .3                        # loin : un peu moins que la droite, parce qu'il ralentira
    for step, line_ in zip(seen["etapes"], straight):
        assert step["bas"] <= step["note"] <= step["haut"] and step["haut"] >= round(line_, 1) and step["bas"] <= step["note"] - MARGIN + .05
    widths = [s["haut"] - s["bas"] for s in seen["etapes"]]
    assert widths[-1] > widths[0] >= 2 * MARGIN - .11                              # plus on regarde loin, plus la marge est large


def test_no_forecast_goes_past_what_a_model_of_this_size_can_reach():
    """Sur le vrai entraînement de Léo, la droite prolongée sans limite annonçait 87 sur 100 en une semaine et une erreur à 0."""
    real = [(.1, .9), (2.9, 3.4), (4.5, 6.4), (10.2, 8.7), (14.2, 12.9), (18.4, 13.5), (22.6, 17.4), (26.8, 19.5), (30.8, 22.6), (33.8, 23.3), (35.8, 24.3), (37.9, 27.4),
            (40., 26.9), (42., 26.8), (44.1, 25.9), (46.2, 27.6), (48.7, 25.7), (55.2, 25.9), (60.1, 27.9), (65.7, 27.8), (71.4, 29.3), (77.1, 28.6)]     # ses vrais examens (millions de jetons, note)
    plan = forecast([dict(jetons=t * 1e6, note=n) for t, n in real], PLAN)
    assert plan["pret"] and all(30 < s["note"] <= CEILINGS[1] and s["haut"] <= CEILINGS[2] for s in plan["etapes"])     # les meilleurs modèles de cette taille obtiennent 44
    board = training(gain=4.2, drop=.9)                                            # un modèle qui apprend très vite : 108 millions de jetons lus
    week = soon(dict(board, vitesse=18_900))                                       # sur une carte six fois plus rapide
    assert week["erreur"]["etapes"][-1]["valeur"] >= FLOORS[1] and all(s["bas"] >= FLOORS[2] for s in week["erreur"]["etapes"])       # jamais sous le plancher
    assert week["note"]["etapes"][-1]["valeur"] <= CEILINGS[1] and all(s["haut"] <= CEILINGS[2] for s in week["note"]["etapes"])       # jamais au-dessus du plafond
    high = forecast(exams([10, 30, 50, 70, 90, 96]), PLAN)                         # déjà au-dessus des plafonds habituels : ils sont repoussés, jusqu'à 100
    assert all(90 < s["note"] <= s["haut"] <= 100 for s in high["etapes"])
    low = outlook([(t, .2) for t in (1e6, 2e6, 3e6, 4e6, 6e6, 8e6)], [1e9], FLOORS, False, 0., 99., .03, 2)
    assert low["etapes"][0]["valeur"] == .2 and low["etapes"][0]["bas"] >= 0       # déjà sous les planchers habituels : jamais sous zéro


def test_nothing_is_said_without_enough_evidence():
    assert forecast([], PLAN) == dict(pret=False, raison="il faut au moins 6 examens")
    assert not forecast(exams([1, 2, 3, 4, 5]), PLAN)["pret"] and forecast(exams([1, 2, 3, 4, 5, 6]), 0) == dict(pret=False, raison="il faut au moins 6 examens")
    assert "un peu plus de texte" in forecast(exams([1, 2, 3, 4, 5, 6], factor=1.01), PLAN)["raison"]      # six examens au même endroit
    assert "presque fini" in forecast(exams([1, 2, 3, 4, 5, 6], start=PLAN / 7), PLAN)["raison"]
    broken = [dict(note=3), dict(jetons="beaucoup", note=1), dict(jetons=0, note=4), dict(jetons=5, note=float("nan")), None, "texte"]
    assert forecast(broken + exams([1, 2, 3]), PLAN) == dict(pret=False, raison="il faut au moins 6 examens")     # des examens abîmés ne comptent pas


def test_a_score_that_no_longer_rises_is_forecast_flat():
    for scores in ([9, 8, 9, 8, 8.5, 8, 8.5], [9, 8.5, 8, 7.5, 7, 6.5, 6]):         # il stagne, ou il recule : on n'invente pas de progrès
        seen = forecast(exams(scores), PLAN)
        level = sum(scores[-3:]) / 3
        assert seen["pret"] and seen["par_doublement"] == 0
        assert all(s["note"] == round(level, 1) and s["bas"] < s["note"] < s["haut"] for s in seen["etapes"])


def test_the_next_minutes_and_hours_are_computed_from_its_real_measures():
    """Léo : « il faut que ça fasse de vraies prévisions du futur, calculées, pas figées »."""
    board = training()                                                             # 600 minutes à 3 000 jetons par seconde : 108 millions de jetons lus
    seen = soon(board)
    note, error = seen["note"], seen["erreur"]
    assert [s["quand"] for s in note["etapes"]] == [s["quand"] for s in error["etapes"]] == ["dans 10 min", "dans 1 h", "dans 6 h", "dans 24 h", "dans 7 jours"]
    assert abs(error["maintenant"] - (9 - .6 * math.log2(108))) < .01 and abs(note["maintenant"] - 3 * math.log2(108)) < .06 and error["par_doublement"] == -.6
    for step in error["etapes"]:                                                   # entre « il garde son rythme » et son niveau du moment
        tokens = board["jetons"] + board["vitesse"] * step["dans"]
        assert 9 - .6 * math.log2(tokens / 1e6) - .01 <= step["valeur"] <= error["maintenant"] and step["bas"] <= step["valeur"] <= step["haut"]
    values = [s["valeur"] for s in error["etapes"]]
    assert values == sorted(values, reverse=True) and values[0] > values[-1] > FLOORS[1]          # l'erreur descend, de moins en moins vite
    assert [s["valeur"] for s in note["etapes"]] == sorted(s["valeur"] for s in note["etapes"]) and note["etapes"][0]["valeur"] - note["maintenant"] < .5
    faster = soon(dict(board, vitesse=6 * board["vitesse"]))                       # la même chose sur une carte six fois plus rapide : il sera plus loin à la même heure
    assert all(a["valeur"] < b["valeur"] for a, b in zip(faster["erreur"]["etapes"], error["etapes"]))
    after = soon(training(minutes=1200))                                           # dix heures plus tard, tout est recalculé d'après son nouveau niveau
    assert after["erreur"]["maintenant"] < error["maintenant"] - .5 and after["erreur"]["etapes"][0]["valeur"] < values[0] - .5
    assert soon(dict(board, vitesse=None))["note"] == dict(pret=False, raison="il faut qu'il soit en train d'apprendre, pour connaître sa vitesse")
    empty = soon(dict(jetons=5e7, vitesse=3000))
    assert empty["note"] == dict(pret=False, raison="il faut au moins 6 examens") and empty["erreur"] == dict(pret=False, raison="il faut au moins 6 mesures")
    assert not soon({})["erreur"]["pret"]


def test_the_forecast_is_replayed_on_its_own_past():
    """Ce qu'elle aurait annoncé plus tôt, comparé à ce qui est arrivé : son écart moyen à chaque distance, ou « trop loin »."""
    board = training()
    error = soon(board)["erreur"]["etapes"]
    assert error[0]["essais"] >= 10 and error[0]["ecart"] < .02 and error[1]["essais"] >= 10 and error[1]["ecart"] < .02      # un entraînement régulier : elle tombait juste
    assert error[3]["essais"] == error[4]["essais"] == 0 and error[3]["ecart"] is None                                      # dans 24 heures : 3,4 fois plus de texte, jamais vécu
    assert all(s["essais"] == 0 for s in soon(board, since=200_000_000)["erreur"]["etapes"])                               # un passé qui ne ressemble pas à la suite ne prouve rien
    rough = training()
    rough["historique"] = [[m, e + (.3 if (m // 2) % 2 else -.3)] for m, e in rough["historique"]]                           # des mesures qui sautent de 0,6
    wide = soon(rough)["erreur"]["etapes"]
    assert wide[0]["ecart"] > 5 * error[0]["ecart"] and wide[0]["haut"] - wide[0]["bas"] > 2 * (error[0]["haut"] - error[0]["bas"])     # elle s'est trompée : sa marge s'élargit
    widths = [s["haut"] - s["valeur"] for s in wide]
    assert widths == sorted(widths)                                                # et ne se resserre plus quand on regarde plus loin


def test_minutes_are_turned_into_tokens_across_machines():
    """L'erreur est notée en minutes ; d'une machine à l'autre, une minute ne vaut pas le même nombre de jetons."""
    at = clock(dict(minutes=160, jetons=80e6, examens=[dict(minutes=100, jetons=18e6, note=1)], controles=[dict(minutes=50, jetons=9e6, erreur=5), dict(minutes=None, jetons=1)]))
    assert at(50) == 9e6 and at(75) == 13.5e6 and at(130) == 49e6 and at(160) == 80e6      # le PC jusqu'à 100 minutes, puis une carte bien plus rapide
    assert clock({}) is None and clock(dict(minutes=10)) is None


def test_the_warm_up_is_the_trainer_s():
    from jaris import grand
    assert prevision.WARM == grand.WARM
