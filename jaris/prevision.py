"""Où en seront la note et l'erreur du modèle plus tard : une estimation recalculée à chaque instant, jamais une promesse.

Tout part de ses vraies mesures : son niveau du moment et sa pente récente (sur le dernier doublement de ce qu'il a
lu). On les prolonge de deux façons, et la vérité a toutes les chances d'être entre les deux :

- « il garde son rythme » : la même pente, tout droit, jusqu'à une limite que personne ne dépasse à cette taille ;
- « il ralentit comme tous les modèles » : ce qui lui reste à gagner fond lentement, au rythme habituel des modèles
  de langue (SLOWING), ou au sien s'il est déjà plus lent.

L'estimation est le milieu des deux ; la marge va de l'une à l'autre. À dix minutes, les deux sont d'accord. À plusieurs
jours, elles s'écartent beaucoup, et la marge le dit honnêtement.

Essayé sur le vrai entraînement de Léo (décembre 2026) : prolonger tout droit sans limite annonçait une note de 87 sur
100 en une semaine et une erreur à 0 — absurde. Mais sur son passé, la droite tombait juste jusqu'à six fois plus de
texte, et une courbe qui ralentit tout de suite était trop pessimiste. D'où les deux scénarios.

La prévision se vérifie aussi elle-même : on la rejoue sur le passé (« qu'aurait-elle annoncé à ce moment-là, et
qu'est-il arrivé ? ») et on donne son écart moyen à chaque distance ; la marge s'élargit d'autant. Quand c'est trop loin
pour avoir été vécu, on le dit. Le tout début de l'entraînement ne compte pas dans cette vérification : sa vitesse
d'apprentissage y monte encore (grand.WARM), il n'apprend pas comme ensuite.
"""
import bisect
import math

STEPS = (.1, .25, .5, .75, 1.)                              # les étapes du plan pour lesquelles on estime la note
AHEAD = ((600, "dans 10 min"), (3600, "dans 1 h"), (6 * 3600, "dans 6 h"), (24 * 3600, "dans 24 h"), (7 * 86400, "dans 7 jours"))
NEED = 6                                                    # mesures qu'il faut au moins
MARGIN = 1.5                                                # points : une note bouge déjà d'autant au hasard des questions
CEILINGS = (35., 45., 55.)                                  # plafonds de la note (prudent, moyen, optimiste) : le moyen est ce qu'obtiennent les meilleurs modèles de cette taille, 44 (models/references.json)
FLOORS = (2.6, 2.3, 2.0)                                    # planchers de l'erreur (prudent, moyen, optimiste) pour un modèle de cette taille
ROOM = {True: (5., 10., 20.), False: (.3, .45, .6)}         # une limite déjà atteinte n'en est plus une : on la repousse d'autant au-delà de son niveau
WARM = 30_000_000                                           # même valeur que grand.WARM (un test le vérifie) : importer grand chargerait torch dans le tableau de bord
SLOWING = .28                                               # ce qui reste à gagner est multiplié par 0,82 à chaque doublement du texte lu : l'ordre de grandeur mesuré sur les modèles de langue (Hoffmann et al., 2022)


def clean(points):
    return sorted((float(t), float(v)) for t, v in points if isinstance(t, (int, float)) and isinstance(v, (int, float)) and t > 0 and math.isfinite(v))


def trend(points, up, need=NEED):
    """Son niveau du moment et sa pente récente, d'après des mesures triées (jetons lus, valeur). Ou une phrase qui dit ce qui manque.

    La pente est celle de la valeur selon le logarithme des jetons lus, sur le dernier doublement de lecture ; s'il n'y
    progresse pas, on regarde le dernier quadruplement ; s'il n'y progresse pas non plus, pente nulle : il stagne.
    Le niveau est la droite à sa dernière mesure, recalée sur ses trois dernières mesures (une seule serait du bruit).
    """
    if len(points) < need:
        return f"il faut au moins {need} mesures"
    seen, found = [(math.log(t), v) for t, v in points], None
    for window in (math.log(2), math.log(4)):
        recent = [p for p in seen if p[0] >= seen[-1][0] - window]
        part = recent if len(recent) >= need else seen[-need:]
        n, xs, ys = len(part), [p[0] for p in part], [p[1] for p in part]
        if xs[-1] - xs[0] < math.log(1.2):
            return "il doit avoir lu un peu plus de texte"
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        off = [y - my - slope * (x - mx) for x, y in zip(xs, ys)]
        found = dict(n=n, x=xs[-1], slope=slope, spread=math.sqrt(sum(o * o for o in off) / max(1, n - 2)),
                     level=my + slope * (xs[-1] - mx) + sum(off[-3:]) / len(off[-3:]))
        if (slope > 0) == up and slope != 0:
            return found
    return dict(found, slope=0., level=sum(v for _, v in seen[-3:]) / 3)


def limits(bounds, level, up, low, high):
    """Les trois limites (prudente, moyenne, optimiste), repoussées si son niveau les a déjà atteintes."""
    return [min(high, max(b, level + r)) if up else max(low, min(b, level - r)) for b, r in zip(bounds, ROOM[up])]


def reach(found, bounds, up, tokens):
    """(estimation, côté prudent, côté optimiste) quand il aura lu `tokens` jetons."""
    step, level, slope = max(0., math.log(tokens) - found["x"]), found["level"], found["slope"]
    straight = level + slope * step                          # il garde son rythme…
    cap = min if up else max                                 # …mais jamais au-delà de la limite

    def slowing(limit):                                      # il ralentit : ce qui reste à gagner fond, jamais plus vite que d'habitude ni que sa pente du moment
        gap = limit - level
        return limit - gap * math.exp(-min(SLOWING, slope / gap) * step) if abs(gap) > 1e-9 else level
    prudent, middle, hopeful = bounds
    value = (cap(straight, middle) + slowing(middle)) / 2
    return value, slowing(prudent), cap(straight, hopeful)


def proof(points, ratios, bounds, up, low, high, since=0, most=24):
    """La prévision rejouée sur son passé. Pour chaque distance (« `ratio` fois plus de texte ») : ses erreurs (vrai - annoncé), ou None."""
    misses = [[] for _ in ratios]
    first = max(NEED, bisect.bisect_left(points, (since,)))
    for cut in range(first, len(points), max(1, (len(points) - first) // most)):
        found = trend(points[:cut], up)
        if isinstance(found, str):
            continue
        tried = limits(bounds, found["level"], up, low, high)
        for k, ratio in enumerate(ratios):
            target = points[cut - 1][0] * ratio
            real = [v for t, v in points[cut:] if abs(t / target - 1) <= .05]      # ce qui est vraiment arrivé à cette distance
            if real:
                misses[k].append(sum(real) / len(real) - reach(found, tried, up, target)[0])
    return [sorted(m) if len(m) >= 3 else None for m in misses]


def outlook(points, targets, bounds, up, low, high, margin, digits=1, since=0):
    """Pour chaque nombre de jetons de `targets` : l'estimation, sa marge, et ce que valait la prévision à cette distance dans le passé."""
    points = clean(points)
    found = trend(points, up)
    if isinstance(found, str):
        return dict(raison=found)
    tried, now = limits(bounds, found["level"], up, low, high), math.exp(found["x"])
    checks = proof(points, [t / now for t in targets], bounds, up, low, high, since)
    under = over = max(margin, 2 * found["spread"] * math.sqrt(1 + 1 / found["n"]))      # le bruit de ses mesures
    clamp, steps = (lambda v: round(min(high, max(low, v)), digits)), []
    for tokens, check in zip(targets, checks):
        value, prudent, hopeful = reach(found, tried, up, tokens)
        if check:                                            # elle s'est déjà trompée d'autant à cette distance (9 fois sur 10 moins) : la marge en tient compte, et ne se resserre plus ensuite
            under, over = max(under, -check[len(check) // 10]), max(over, check[len(check) - 1 - len(check) // 10])
        bottom, top = min(prudent, hopeful, value) - under, max(prudent, hopeful, value) + over
        bottom, top = (bottom, min(top, tried[2])) if up else (max(bottom, tried[2]), top)      # jamais au-delà de la limite optimiste
        steps.append(dict(valeur=clamp(value), bas=clamp(min(bottom, value)), haut=clamp(max(top, value)),
                          ecart=round(sum(abs(c) for c in check) / len(check), digits + 1) if check else None, essais=len(check) if check else 0))
    return dict(etapes=steps, mesures=found["n"], niveau=clamp(found["level"]), par_doublement=round(found["slope"] * math.log(2), 2))


def marks(exams):
    return [(e["jetons"], e["note"]) for e in exams or [] if isinstance(e, dict) and isinstance(e.get("jetons"), (int, float)) and isinstance(e.get("note"), (int, float))]


def forecast(exams, planned):
    """La note aux prochaines étapes du plan. dict(pret=False, raison=…) tant qu'on ne peut rien dire."""
    points = clean(marks(exams))
    if not planned:
        return dict(pret=False, raison=f"il faut au moins {NEED} examens")
    shares = [s for s in STEPS if s * planned > (points[-1][0] if points else 0) * 1.05]
    if not shares:
        return dict(pret=False, raison="l'entraînement est presque fini")
    seen = outlook(points, [s * planned for s in shares], CEILINGS, True, 0., 100., MARGIN)
    if "raison" in seen:
        return dict(pret=False, raison=seen["raison"].replace("mesures", "examens"))
    return dict(pret=True, examens=seen["mesures"], par_doublement=seen["par_doublement"],
                etapes=[dict(avancement=s, jetons=round(s * planned), note=e["valeur"], bas=e["bas"], haut=e["haut"]) for s, e in zip(shares, seen["etapes"])])


def clock(board):
    """La fonction « minutes d'entraînement -> jetons lus », d'après les examens et les sauvegardes, qui notent les deux.

    Elle sert à placer la courbe de l'erreur (notée en minutes) sur l'axe des jetons : d'une machine à l'autre, une
    minute ne vaut pas le même nombre de jetons.
    """
    known = {(0., 0.)}
    for row in list(board.get("examens") or []) + list(board.get("controles") or []) + [board]:
        if isinstance(row, dict) and isinstance(row.get("minutes"), (int, float)) and isinstance(row.get("jetons"), (int, float)):
            known.add((float(row["minutes"]), float(row["jetons"])))
    minutes, tokens = [], []
    for m, t in sorted(known):
        if not tokens or t >= tokens[-1]:                    # après un retour à une sauvegarde plus ancienne, on ne remonte pas le temps
            minutes.append(m), tokens.append(t)

    def at(m):
        i = min(max(bisect.bisect_left(minutes, m), 1), len(minutes) - 1)
        span = minutes[i] - minutes[i - 1]
        return tokens[i - 1] + (m - minutes[i - 1]) * (tokens[i] - tokens[i - 1]) / span if span > 0 else tokens[i]
    return at if len(minutes) > 1 else None


def soon(board, since=None):
    """Sa note et son erreur dans 10 minutes, 1 heure, 6 heures, 24 heures, 7 jours, s'il garde sa vitesse du moment.

    `since` : le nombre de jetons à partir duquel son passé ressemble à la suite. Par défaut, la fin de la montée en
    vitesse du début, comme dans grand.rate.
    """
    if since is None:
        planned = board.get("prevu_jetons")
        since = min(WARM, .01 * planned) if isinstance(planned, (int, float)) and planned > 0 else 0
    tokens, speed, missing = board.get("jetons"), board.get("vitesse"), None
    if not isinstance(tokens, (int, float)) or not isinstance(speed, (int, float)) or tokens <= 0 or speed <= 0:
        missing = "il faut qu'il soit en train d'apprendre, pour connaître sa vitesse"
    at = clock(board)
    errors = [(at(m), e) for m, e in board.get("historique") or [] if isinstance(m, (int, float)) and isinstance(e, (int, float))] if at else []

    def ahead(points, bounds, up, low, high, margin, digits, name="mesures"):
        if missing:
            return dict(pret=False, raison=missing)
        seen = outlook(points, [tokens + speed * s for s, _ in AHEAD], bounds, up, low, high, margin, digits, since)
        if "raison" in seen:
            return dict(pret=False, raison=seen["raison"].replace("mesures", name))
        return dict(pret=True, mesures=seen["mesures"], maintenant=seen["niveau"], par_doublement=seen["par_doublement"],
                    etapes=[dict(e, quand=label, dans=s) for (s, label), e in zip(AHEAD, seen["etapes"])])
    return dict(note=ahead(marks(board.get("examens")), CEILINGS, True, 0., 100., MARGIN, 1, "examens"), erreur=ahead(errors, FLOORS, False, 0., 99., .03, 2))
