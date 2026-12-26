"""La note à l'examen plus tard, si la tendance des derniers examens continue. Une estimation, jamais une promesse.

L'idée : la note d'un modèle de langue monte à peu près d'autant de points chaque fois qu'il a lu deux fois plus de
texte. On trace donc la droite « note selon le logarithme des jetons lus » sur ses derniers examens, et on la prolonge
jusqu'aux prochaines étapes du plan. La marge donnée avec chaque estimation s'élargit quand on regarde plus loin.
Tant qu'il n'y a pas assez d'examens, ou que la note ne monte pas, on ne dit rien plutôt qu'un nombre au hasard.
"""
import math

STEPS = (.1, .25, .5, .75, 1.)                              # les étapes du plan pour lesquelles on estime la note
NEED = 5                                                    # examens qu'il faut au moins
MARGIN = 1.5                                                # points : une note bouge déjà d'autant au hasard des questions


def forecast(exams, planned):
    """Renvoie dict(pret=False, raison=…) tant qu'on ne peut rien dire, sinon dict(pret=True, etapes=[…], par_doublement=…)."""
    points = []
    for e in exams or []:
        try:
            tokens, note = float(e["jetons"]), float(e["note"])
        except (KeyError, TypeError, ValueError):
            continue
        if tokens > 0 and math.isfinite(note):
            points.append((math.log(tokens), note))
    recent = [p for p in points if p[0] >= points[-1][0] - math.log(4)] if points else []     # la tendance récente : depuis le quart de ce qu'il a lu
    points = recent if len(recent) >= NEED else points[-NEED:]
    if len(points) < NEED or not planned:
        return dict(pret=False, raison=f"il faut au moins {NEED} examens")
    n, xs, ys = len(points), [p[0] for p in points], [p[1] for p in points]
    if xs[-1] - xs[0] < math.log(2):                         # tous les examens au même endroit : aucune pente à prolonger
        return dict(pret=False, raison="il doit avoir lu au moins deux fois plus de texte qu'à ses premiers examens")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    if slope <= 0:
        return dict(pret=False, raison="sa note ne monte pas nettement pour l'instant")
    base = my - slope * mx
    spread = math.sqrt(sum((y - base - slope * x) ** 2 for x, y in zip(xs, ys)) / max(1, n - 2))
    steps, clamp = [], lambda v: round(min(100., max(0., v)), 1)
    for share in STEPS:
        if share * planned <= math.exp(xs[-1]) * 1.05:       # étape déjà passée
            continue
        x = math.log(share * planned)
        note = base + slope * x
        half = max(MARGIN, 2 * spread * math.sqrt(1 + 1 / n + (x - mx) ** 2 / sxx))     # plus on regarde loin, plus la marge est large
        steps.append(dict(avancement=share, jetons=round(share * planned), note=clamp(note), bas=clamp(note - half), haut=clamp(note + half)))
    if not steps:
        return dict(pret=False, raison="l'entraînement est presque fini")
    return dict(pret=True, etapes=steps, par_doublement=round(slope * math.log(2), 2), examens=n)


AHEAD = ((600, "dans 10 min"), (3600, "dans 1 h"), (6 * 3600, "dans 6 h"), (24 * 3600, "dans 24 h"), (7 * 86400, "dans 7 jours"))


def line(points, need=NEED):
    """La droite « valeur selon le logarithme des jetons lus » sur les points récents, ou la raison pour laquelle on ne peut pas la tracer."""
    points = sorted((math.log(t), v) for t, v in points if t > 0 and math.isfinite(v))
    recent = [p for p in points if p[0] >= points[-1][0] - math.log(4)] if points else []
    points = recent if len(recent) >= need else points[-need:]
    if len(points) < need:
        return f"il faut au moins {need} mesures"
    n, xs, ys = len(points), [p[0] for p in points], [p[1] for p in points]
    if xs[-1] - xs[0] < math.log(1.5):
        return "il doit avoir lu un peu plus de texte"
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    base = my - slope * mx
    spread = math.sqrt(sum((y - base - slope * x) ** 2 for x, y in zip(xs, ys)) / max(1, n - 2))
    return dict(n=n, mx=mx, sxx=sxx, slope=slope, base=base, spread=spread, last=ys[-1], at=xs[-1])


def ahead(points, tokens, speed, low, high, margin, digits=1, horizons=AHEAD):
    """La même droite, prolongée de quelques minutes à quelques jours à la vitesse actuelle : [dict(quand, dans, valeur, bas, haut)]."""
    fit = line(points)
    if isinstance(fit, str):
        return dict(pret=False, raison=fit)
    if not tokens or not speed or speed <= 0:
        return dict(pret=False, raison="il faut qu'il soit en train d'apprendre, pour connaître sa vitesse")
    clamp, steps = (lambda v: round(min(high, max(low, v)), digits)), []
    for seconds, label in horizons:
        x = math.log(tokens + speed * seconds)
        value = fit["last"] + fit["slope"] * (x - fit["at"])     # on part de sa dernière mesure, avec la pente récente : pas de saut au départ
        half = max(margin, 2 * fit["spread"] * math.sqrt(1 + 1 / fit["n"] + (x - fit["mx"]) ** 2 / fit["sxx"]))
        steps.append(dict(quand=label, dans=seconds, valeur=clamp(value), bas=clamp(value - half), haut=clamp(value + half)))
    return dict(pret=True, etapes=steps, mesures=fit["n"])


def soon(board):
    """Où en seront sa note et son erreur dans 10 minutes, 1 heure, 6 heures… si rien ne change (ni sa vitesse, ni sa tendance)."""
    tokens, speed = board.get("jetons"), board.get("vitesse")
    exams = [(e.get("jetons") or 0, e.get("note")) for e in board.get("examens") or [] if isinstance(e, dict) and isinstance(e.get("note"), (int, float))]
    checks = [(c.get("jetons") or 0, c.get("erreur")) for c in board.get("controles") or [] if isinstance(c, dict) and isinstance(c.get("erreur"), (int, float))]
    return dict(note=ahead(exams, tokens, speed, 0., 100., MARGIN), erreur=ahead(checks, tokens, speed, 0., 99., .05, digits=2))
