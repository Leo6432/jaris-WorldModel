"""Le monde de Jaris : un mini-Python.

    trace(code)       exécute un programme pas à pas et note ce qui se passe à chaque ligne
    make_program(r)   invente un petit programme au hasard

C'est la « réalité » que le modèle doit apprendre à imaginer. Chaque calcul est fait par le
vrai Python, et les tests vérifient que la sortie est la même que celle d'une vraie exécution.

Mini-Python : entiers, textes, listes, + - * // %, comparaisons, in, len, =, +=, print,
for (range, liste, texte), while, if / elif / else, liste.append.
"""
import ast
import operator

BIN = {ast.Add: ("+", operator.add, 2), ast.Sub: ("-", operator.sub, 2), ast.Mult: ("*", operator.mul, 3),
       ast.FloorDiv: ("//", operator.floordiv, 3), ast.Mod: ("%", operator.mod, 3)}
CMP = {ast.Lt: ("<", operator.lt), ast.Gt: (">", operator.gt), ast.LtE: ("<=", operator.le), ast.GtE: (">=", operator.ge),
       ast.Eq: ("==", operator.eq), ast.NotEq: ("!=", operator.ne), ast.In: (" in ", lambda a, b: a in b)}
MAX_LINES = 80          # un programme plus long que ça n'est pas simulé
BIG_NUMBER, BIG_TEXT = 10 ** 15, 2000


class Unknown(Exception):
    """Le programme sort du mini-Python, ou il plante."""


class TooHard(Exception):
    """Mode strict (entraînement) : nombres trop grands ou programme trop long."""


def canon(code):
    """Réécrit le code dans une forme unique (espaces, guillemets), comme le modèle l'a toujours vu."""
    try:
        return ast.unparse(ast.parse(code))
    except (SyntaxError, ValueError, RecursionError):
        raise Unknown("ce n'est pas du Python valide") from None


# --- expressions : un petit arbre où les variables sont déjà remplacées par leur valeur ---
#   ("val", v)   ("ref", nom, liste)   ("op", signe, fonction, priorité, gauche, droite)   ("idx", base, i)   ("len", x)

def build(node, env):
    if isinstance(node, ast.Constant) and type(node.value) in (int, str):
        return ("val", node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) \
            and type(node.operand.value) is int:
        return ("val", -node.operand.value)
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise Unknown(f"la variable {node.id} n'existe pas")
        v = env[node.id]
        return ("ref", node.id, v) if isinstance(v, list) else ("val", v)     # une liste garde son nom
    if isinstance(node, ast.List):
        items = [build(e, env) for e in node.elts]
        if all(i[0] == "val" and type(i[1]) in (int, str) for i in items):
            return ("val", [i[1] for i in items])
    if isinstance(node, ast.BinOp) and type(node.op) in BIN:
        sign, fn, prio = BIN[type(node.op)]
        return ("op", sign, fn, prio, build(node.left, env), build(node.right, env))
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in CMP:
        sign, fn = CMP[type(node.ops[0])]
        return ("op", sign, fn, 1, build(node.left, env), build(node.comparators[0], env))
    if isinstance(node, ast.Subscript):
        return ("idx", build(node.value, env), build(node.slice, env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" \
            and len(node.args) == 1 and not node.keywords:
        return ("len", build(node.args[0], env))
    raise Unknown(f"je ne connais pas encore : {ast.unparse(node)}")


def leaf(t):
    return t[0] in ("val", "ref")


def show(t, outer=0, right=False):
    kind = t[0]
    if kind == "val":
        s = repr(t[1])
        return f"({s})" if outer and type(t[1]) is int and t[1] < 0 else s
    if kind == "ref":
        return t[1]
    if kind == "idx":
        return f"{show(t[1], 9)}[{show(t[2])}]"
    if kind == "len":
        return f"len({show(t[1])})"
    _, sign, _, prio, a, b = t
    s = show(a, prio) + sign + show(b, prio, True)
    return f"({s})" if prio < outer or (prio == outer and right) else s


def step(t, strict):
    """Fait un seul calcul : le plus à gauche parmi ceux qui sont prêts."""
    kind = t[0]
    if kind == "len":
        if not leaf(t[1]):
            return ("len", step(t[1], strict))
        if type(t[1][-1]) not in (str, list):
            raise Unknown("len sur un nombre")
        return ("val", len(t[1][-1]))
    if kind == "idx":
        if not leaf(t[2]):
            return ("idx", t[1], step(t[2], strict))
        if not leaf(t[1]):
            return ("idx", step(t[1], strict), t[2])
        base, i = t[1][-1], t[2][-1]
        if type(base) not in (str, list) or type(i) is not int or not -len(base) <= i < len(base):
            raise Unknown("case qui n'existe pas")
        return ("val", base[i])
    _, sign, fn, prio, a, b = t
    if not leaf(a):
        return ("op", sign, fn, prio, step(a, strict), b)
    if not leaf(b):
        return ("op", sign, fn, prio, a, step(b, strict))
    x, y = a[-1], b[-1]
    kinds = (type(x), type(y))
    if not ((kinds == (int, int) and sign != " in ") or (kinds == (str, str) and sign in ("+", "==", "!=", " in "))
            or (kinds == (str, int) and sign == "*") or (kinds[1] is list and sign == " in ")):
        raise Unknown(f"je ne connais pas encore : {show(t)}")
    if sign in ("//", "%") and y == 0:
        raise Unknown("division par zéro")
    if kinds == (str, int) and len(x) * y > BIG_TEXT:
        raise Unknown("ce texte est trop long pour moi")
    v = fn(x, y)
    if (type(v) is int and abs(v) > BIG_NUMBER) or (type(v) is str and len(v) > BIG_TEXT):
        raise Unknown("c'est trop grand pour moi")
    if strict:
        if kinds == (int, int) and (not (0 <= x <= 999 and 0 <= y <= 999) or (type(v) is int and not 0 <= v <= 999)
                                    or (sign == "*" and min(x, y) > 12) or (sign in ("//", "%") and y > 12)):
            raise TooHard
        if type(v) is str and len(v) > 14:
            raise TooHard
    return ("val", v)


def chain(t, strict, final=repr):
    """Écrit tous les calculs d'une expression : « 8*2-0 → 16-0 → 16 ». Renvoie (texte, valeur)."""
    if t[0] == "ref":
        t = ("val", t[2])
    parts = []
    while t[0] != "val":
        parts.append(show(t))
        t = step(t, strict)
    return " → ".join(parts + [final(t[1])]), t[1]


class Run:
    def __init__(self, strict):
        self.env, self.lines, self.out, self.strict = {}, [], [], strict

    def note(self, st, text):
        self.lines.append(f"{st.lineno} {text}")
        if len(self.lines) > (44 if self.strict else MAX_LINES):
            raise TooHard if self.strict else Unknown("le programme est trop long pour moi")

    def test(self, st):
        text, v = chain(build(st.test, self.env), self.strict)
        if type(v) is not bool:
            raise Unknown("une condition doit être une comparaison")
        self.note(st, text)
        return v

    def block(self, body):
        for st in body:
            self.stmt(st)

    def stmt(self, st):
        env = self.env
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            text, v = chain(build(st.value, env), self.strict)
            if type(v) is bool:
                raise Unknown("je ne range pas encore True ou False dans une variable")
            env[st.targets[0].id] = v
            self.note(st, f"{st.targets[0].id} = {text}")
        elif isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name) and type(st.op) in BIN:
            name = st.target.id
            if type(env.get(name)) not in (int, str):
                raise Unknown(f"je ne connais pas encore : {ast.unparse(st)}")
            sign, fn, prio = BIN[type(st.op)]
            text, v = chain(("op", sign, fn, prio, ("val", env[name]), build(st.value, env)), self.strict)
            env[name] = v
            self.note(st, f"{name} = {text}")
        elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and not st.value.keywords:
            call, f = st.value, st.value.func
            if isinstance(f, ast.Name) and f.id == "print":
                if len(call.args) == 1:
                    text, v = chain(build(call.args[0], env), self.strict, str)
                    line = str(v)
                else:
                    args = [build(a, env) for a in call.args]
                    if not all(leaf(a) for a in args):
                        raise Unknown("print avec plusieurs calculs")
                    text = line = " ".join(str(a[-1]) for a in args)
                self.out.append(line)
                self.note(st, "> " + text if text else ">")
            elif isinstance(f, ast.Attribute) and f.attr == "append" and isinstance(f.value, ast.Name) \
                    and len(call.args) == 1:
                target, arg = env.get(f.value.id), build(call.args[0], env)
                if not isinstance(target, list) or arg[0] != "val" or type(arg[1]) not in (int, str):
                    raise Unknown(f"je ne connais pas encore : {ast.unparse(st)}")
                target.append(arg[1])
                if self.strict and len(target) > 8:
                    raise TooHard
                self.note(st, f"{f.value.id} = {target!r}")
            else:
                raise Unknown(f"je ne connais pas encore : {ast.unparse(st)}")
        elif isinstance(st, ast.For) and isinstance(st.target, ast.Name) and not st.orelse:
            it = st.iter
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" \
                    and 1 <= len(it.args) <= 3 and not it.keywords:
                args = [chain(build(a, env), self.strict)[1] for a in it.args]
                if not all(type(a) is int for a in args) or (len(args) == 3 and args[2] == 0):
                    raise Unknown("range avec autre chose que des nombres")
                values = range(*args)
            else:
                t = build(it, env)
                if not leaf(t) or type(t[-1]) not in (str, list):
                    raise Unknown(f"je ne connais pas encore : for … in {ast.unparse(it)}")
                values = t[-1]
            for v in values:
                env[st.target.id] = v
                self.note(st, f"{st.target.id} = {v!r}")
                self.block(st.body)
            self.note(st, "fin")
        elif isinstance(st, ast.While) and not st.orelse:
            while self.test(st):
                self.block(st.body)
        elif isinstance(st, ast.If):
            self.block(st.body if self.test(st) else st.orelse)
        else:
            raise Unknown(f"je ne connais pas encore : {ast.unparse(st).splitlines()[0]}")


def trace(code, strict=False):
    """Exécute `code` (déjà passé par canon). Renvoie (lignes de trace, texte affiché)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        raise Unknown("ce n'est pas du Python valide") from None
    run = Run(strict)
    run.block(tree.body)
    return run.lines, "\n".join(run.out)


# --- inventer des programmes au hasard ---

WORDS = ("chat lune robot pixel tigre nuage piano soleil pomme livre train fleur rouge bleu ami mer feu jeu code "
         "python souris clavier carte porte arbre neige pluie vent sable banane kiwi papa maman loup oiseau").split()
LETTERS = "abcdefghijklmnopqrstuvwxyz"
INTS, LOOPS = "a b n x y z p q total compte".split(), "i j k".split()
LISTS, ITEMS, STRS, CHARS = "t liste nombres".split(), "v e".split(), "mot s texte r".split(), "c lettre".split()


def word(r):
    return r.choice(WORDS) if r.random() < .5 else "".join(r.choice(LETTERS) for _ in range(r.randint(1, 6)))


class Maker:
    def __init__(self, r):
        self.r, self.ints, self.lists, self.strs, self.locked = r, [], [], [], set()

    def lit(self):
        k = self.r.random()
        return self.r.randint(0, 9) if k < .6 else self.r.randint(10, 30) if k < .9 else self.r.randint(31, 99)

    def atom(self):
        return self.r.choice(self.ints) if self.ints and self.r.random() < .65 else str(self.lit())

    def expr(self):
        r, s = self.r, self.atom()
        for _ in range(r.choices([0, 1, 2], [20, 60, 20])[0]):
            op = r.choices(["+", "-", "*", "//", "%"], [35, 25, 20, 8, 12])[0]
            s += f" {op} " + (str(r.randint(1, 9)) if op in "*//%" and r.random() < .7 else self.atom())
        return s

    def cond(self):
        r, a = self.r, self.r.choice(self.ints)
        k = r.random()
        if k < .5:
            return f"{a} {r.choice(['<', '>', '<=', '>=', '==', '!='])} {self.atom()}"
        if k < .8:
            m = r.randint(2, 5)
            return f"{a} % {m} {r.choice(['==', '!='])} {r.randint(0, m - 1)}"
        return f"{a} {r.choice('+-')} {self.atom()} {r.choice(['<', '>'])} {self.lit()}"

    def target(self, pool, known, top):
        """Une variable à remplir : nouvelle seulement tout en haut du programme."""
        free = [n for n in known if n not in self.locked]
        if free and (not top or self.r.random() < .5):
            return self.r.choice(free)
        new = [n for n in pool if n not in known and n not in self.locked]
        if not top or not new:
            return self.r.choice(free) if free else None
        return self.r.choice(new)

    def body(self, depth, n):
        return ["    " + l for _ in range(n) for l in self.stmt(depth)]

    def stmt(self, depth):
        r, top = self.r, depth == 0
        kinds = {"assign": 30, "print": 10}
        if self.ints:
            kinds |= {"aug": 12, "if": 12 if depth < 2 else 0}
        if depth < 2:
            kinds |= {"for": 12, "while": 6, "forlist": 5, "forstr": 5}
        if top:
            kinds |= {"list": 8, "str": 5}
        if self.lists:
            kinds |= {"append": 9, "listop": 10}
        if self.strs:
            kinds |= {"strop": 6}
        kind = r.choices(list(kinds), list(kinds.values()))[0]
        return getattr(self, "s_" + kind)(depth) or self.s_print(depth)

    def s_assign(self, depth):
        e, name = self.expr(), self.target(INTS, self.ints, depth == 0)
        if name is None:
            return None
        if name not in self.ints:
            self.ints.append(name)
        return [f"{name} = {e}"]

    def s_aug(self, depth):
        free = [n for n in self.ints if n not in self.locked]
        if not free:
            return None
        op = self.r.choices(["+=", "-=", "*="], [50, 25, 25])[0]
        return [f"{self.r.choice(free)} {op} {self.r.randint(2, 4) if op == '*=' else self.atom()}"]

    def s_print(self, depth):
        r, names = self.r, self.ints + self.strs + self.lists
        k = r.random()
        if names and k < .5:
            return [f"print({r.choice(names)})"]
        if names and k < .7:
            return [f"print({r.choice(WORDS)!r}, {r.choice(names)})"]
        return [f"print({self.expr()})"] if k < .93 else [f"print({r.choice(WORDS)!r})"]

    def loop(self, head, name, depth, as_str=False):
        self.locked.add(name)
        pool = self.strs if as_str else self.ints
        added = name not in pool
        if added:
            pool.append(name)
        lines = [head] + (self.char_body(name, depth) if as_str else self.body(depth + 1, self.r.randint(1, 3)))
        self.locked.discard(name)
        if added:
            pool.remove(name)
        return lines

    def s_for(self, depth):
        r, name = self.r, LOOPS[depth]
        k, a = r.random(), r.randint(0, 9)
        rng = f"{r.randint(1, 6)}" if k < .6 else f"{a}, {a + r.randint(1, 6)}" if k < .85 else \
            f"{a}, {a + r.randint(2, 12)}, {r.randint(2, 4)}"
        return self.loop(f"for {name} in range({rng}):", name, depth)

    def s_forlist(self, depth):
        r = self.r
        src = r.choice(self.lists) if self.lists and r.random() < .7 else repr([self.lit() for _ in range(r.randint(1, 5))])
        return self.loop(f"for {ITEMS[depth]} in {src}:", ITEMS[depth], depth)

    def s_forstr(self, depth):
        r = self.r
        src = r.choice(self.strs) if self.strs and r.random() < .7 else repr(word(r))
        return self.loop(f"for {CHARS[depth]} in {src}:", CHARS[depth], depth, True)

    def char_body(self, c, depth):
        r, out = self.r, []
        for _ in range(r.randint(1, 2)):
            texts = [s for s in self.strs if s not in self.locked]
            nums = [n for n in self.ints if n not in self.locked]
            k = r.random()
            if texts and k < .4:
                s = r.choice(texts)
                out.append(f"{s} = {c} + {s}" if r.random() < .5 else f"{s} = {s} + {c}")
            elif nums and k < .75:
                test = f"{c} in {r.choice(['aeiouy', 'aeiou', word(r)])!r}" if r.random() < .7 else f"{c} == {r.choice(LETTERS)!r}"
                out += [f"if {test}:", f"    {r.choice(nums)} += {r.randint(1, 3)}"]
            else:
                out.append(f"print({c})")
        return ["    " + l for l in out]

    def s_while(self, depth):
        r, free = self.r, [n for n in self.ints if n not in self.locked]
        if not free:
            return None
        x = r.choice(free)
        self.locked.add(x)
        k = r.random()
        if k < .55:
            head, move = f"while {x} < {r.randint(3, 40)}:", f"{x} += {r.randint(1, 6)}"
        elif k < .7:
            head, move = f"while {x} < {r.randint(8, 99)}:", f"{x} = {x} * {r.randint(2, 3)} + {r.randint(1, 3)}"
        elif k < .85:
            head, move = f"while {x} > {r.randint(0, 3)}:", f"{x} //= {r.randint(2, 3)}"
        else:
            head, move = f"while {x} >= {r.randint(3, 9)}:", f"{x} -= {r.randint(1, 3)}"
        lines = [head] + self.body(depth + 1, r.randint(0, 2)) + ["    " + move]
        self.locked.discard(x)
        return lines

    def s_if(self, depth):
        r = self.r
        lines = [f"if {self.cond()}:"] + self.body(depth + 1, r.randint(1, 2))
        if r.random() < .2:
            lines += [f"elif {self.cond()}:"] + self.body(depth + 1, 1)
        if r.random() < .45:
            lines += ["else:"] + self.body(depth + 1, r.randint(1, 2))
        return lines

    def s_list(self, depth):
        name = self.target(LISTS, self.lists, True)
        if name not in self.lists:
            self.lists.append(name)
        return [f"{name} = {[self.lit() for _ in range(self.r.randint(0, 6))]!r}"]

    def s_append(self, depth):
        return [f"{self.r.choice(self.lists)}.append({self.atom()})"]

    def s_listop(self, depth):
        r, t, name = self.r, self.r.choice(self.lists), self.target(INTS, self.ints, depth == 0)
        if name is None:
            return None
        i = r.choice(self.ints) if self.ints and r.random() < .3 else r.randint(0, 3)
        line = f"{name} = len({t})" if r.random() < .3 else f"{name} = {t}[{i}]"
        if name not in self.ints:
            self.ints.append(name)
        return [line]

    def s_str(self, depth):
        name = self.target(STRS, self.strs, True)
        if name not in self.strs:
            self.strs.append(name)
        return [f"{name} = {(word(self.r) if self.r.random() < .85 else '')!r}"]

    def s_strop(self, depth):
        r, s, k = self.r, self.r.choice(self.strs), self.r.random()
        if k < .3:
            name = self.target(INTS, self.ints, depth == 0)
            if name is None:
                return None
            if name not in self.ints:
                self.ints.append(name)
            return [f"{name} = len({s})"]
        name = self.target(STRS, self.strs, depth == 0)
        if name is None:
            return None
        other = r.choice(self.strs) if r.random() < .5 else repr(word(r))
        line = f"{name} = {s} + {other}" if k < .6 else f"{name} = {s} * {r.randint(0, 3)}" if k < .8 else \
            f"{name} = {s}[{r.randint(0, 3)}]"
        if name not in self.strs:
            self.strs.append(name)
        return [line]


def accept(code, limit=420):
    """Garde un programme s'il reste dans ce que le modèle peut apprendre. Renvoie (trace, sortie) ou None."""
    try:
        lines, out = trace(code, strict=True)
    except (Unknown, TooHard):
        return None
    if not out.strip() or len(out) > 120 or len(code) + sum(map(len, lines)) + len(lines) > limit:
        return None
    return lines, out


def make_program(r):
    """Un programme au hasard, sa trace et sa sortie."""
    while True:
        m = Maker(r)
        lines = [l for _ in range(r.randint(0, 2)) for l in m.s_assign(0)]
        lines += [l for _ in range(r.randint(1, 5)) for l in m.stmt(0)]
        names = m.ints + m.strs + m.lists
        if names and not lines[-1].startswith("print"):
            lines.append(f"print({r.choice(names)})")
        code = canon("\n".join(lines))
        if len(lines) <= 14 and (ok := accept(code)):
            return code, *ok
