"""Petits programmes pour mesurer si le modèle sait prédire ce que fait du code.

Ils sont fabriqués au hasard (graine fixe) : le modèle n'a pas pu les apprendre par coeur.
"""
import random


def make(n, seed=0):
    r = random.Random(seed)
    k = lambda a=2, b=9: r.randint(a, b)
    words = ["chat", "lune", "robot", "pixel", "tigre", "nuage", "piano", "fusée"]
    kinds = [
        lambda: f"x = {k()}\nfor i in range({k(3, 5)}):\n    x = x * {k(2, 3)} - i\nprint(x)",
        lambda: f"t = {[k(1, 20) for _ in range(6)]}\nprint(sorted(t)[{k(0, 3)}])\nprint(sum(v for v in t if v % 2 == 0))",
        lambda: f"s = '{r.choice(words)}'\nprint(s[::-1].upper())\nprint(len(s) * {k()})",
        lambda: f"def f(n):\n    return n + {k(0, 4)} if n < 2 else f(n - 1) + f(n - 2)\nprint([f(i) for i in range({k(5, 8)})])",
        lambda: f"d = {{}}\nfor c in '{r.choice(words) + r.choice(words)}':\n    d[c] = d.get(c, 0) + 1\nprint(max(d.values()), len(d))",
        lambda: f"n = {k(10, 60)}\nwhile n % {k(3, 7)} != 0:\n    print(n)\n    n += 1\nprint('fin', n)",
        lambda: f"a, b = {k(10, 90)}, {k(10, 90)}\nwhile b:\n    a, b = b, a % b\nprint(a)",
        lambda: f"class Compte:\n    def __init__(self):\n        self.solde = {k(10, 50)}\n    def retirer(self, m):\n        if m > self.solde:\n            return 'refusé'\n        self.solde -= m\n        return self.solde\nc = Compte()\nfor m in {[k(5, 30) for _ in range(3)]}:\n    print(c.retirer(m))",
        lambda: f"for i in range(1, {k(4, 6)}):\n    print('*' * i + '.' * ({k(4, 6)} - i))",
        lambda: f"t = {[k(1, 9) for _ in range(5)]}\nfor i in range(len(t) - 1):\n    if t[i] > t[i + 1]:\n        t[i], t[i + 1] = t[i + 1], t[i]\nprint(t)",
    ]
    out = []
    while len(out) < n:                      # sans doublon, et autant de chaque sorte
        code = kinds[len(out) % len(kinds)]()
        if code not in out:
            out.append(code)
    return out
