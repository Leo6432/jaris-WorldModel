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
