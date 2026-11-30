"""
Advanced solver layer for MATHEMATICA AI (v4.3).

University-style questions mix prose with inline LaTeX, e.g.
    "Find the radius of curvature of the cycloid $x = a(\\theta - \\sin\\theta)$, ... at $\\theta = \\pi$."
The core router in app.py expects one bare expression per message, so these questions used to be
rejected.  This module

  1. reads the prose + LaTeX (latex_to_text / parse),
  2. recognises the task from its wording (radius of curvature, asymptotes, envelope, directional
     derivative, Wronskian, Cholesky factor, number of solutions, ...),
  3. solves it with SymPy / mpmath, and
  4. checks the answer independently (numerically, by substitution, or by a second method) before
     it is returned.

Everything here is general-purpose: each handler reads its inputs (curves, matrices, points,
parameters, intervals) from the question and never looks answers up.

app.chat_solve() calls try_solve(message, subject) first; a handler that does not recognise the
question returns None and the original router runs unchanged.
"""

import math
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Callable, Dict, List, Optional, Tuple

import mpmath as mp
import sympy as sp
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                        standard_transformations)

import verifier as V

TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
_POOL = ThreadPoolExecutor(max_workers=4)


class Skip(Exception):
    """The handler recognised the wording but cannot finish: fall back to the core router."""


def limited(fn: Callable, *args, timeout: float = 8.0, default=None):
    """Run fn(*args) with a wall-clock limit (SymPy calls can hang on hard inputs)."""
    import threading
    box = {}

    def run():
        try:
            box["v"] = fn(*args)
        except Exception:
            box["v"] = default
    th = threading.Thread(target=run, daemon=True)   # a stuck SymPy call cannot block later requests
    th.start()
    th.join(timeout)
    return box.get("v", default) if not th.is_alive() else default


# ---------------------------------------------------------------------------------------
# LaTeX -> SymPy text
# ---------------------------------------------------------------------------------------

GREEK = ["alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta", "theta", "vartheta", "iota", "kappa",
         "lambda", "mu", "nu", "xi", "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega"]
GREEK_MAP = {g: g for g in GREEK}
GREEK_MAP.update({"varepsilon": "epsilon", "vartheta": "theta", "varphi": "phi", "lambda": "lam"})
FUNCS = {"sin": "sin", "cos": "cos", "tan": "tan", "sec": "sec", "csc": "csc", "cot": "cot", "sinh": "sinh",
         "cosh": "cosh", "tanh": "tanh", "coth": "coth", "arcsin": "asin", "arccos": "acos", "arctan": "atan",
         "arccot": "acot", "arcsec": "asec", "arccsc": "acsc", "ln": "log", "log": "log", "exp": "exp",
         "erfc": "erfc", "erf": "erf"}
SPACERS = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)(?![a-zA-Z])|\\[,;:! ]|\\q?quad\b|\\displaystyle\b|\\textstyle\b")


def _group(s: str, i: int) -> Tuple[str, int]:
    """s[i] == '{' (or '[' / '('): return the inside and the index after the closing bracket."""
    open_ch = s[i]
    close_ch = {"{": "}", "[": "]", "(": ")"}[open_ch]
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_ch:
            depth += 1
        elif s[j] == close_ch:
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise Skip("unbalanced brackets")


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] == " ":
        i += 1
    return i


def _read_arg(s: str, i: int) -> Tuple[str, int]:
    """One argument after ^, _ or a command: {group}, \\command or a single character."""
    i = _skip_ws(s, i)
    if i >= len(s):
        return "", i
    if s[i] == "{":
        return _group(s, i)
    if s[i] == "\\":
        m = re.match(r"\\([a-zA-Z]+)", s[i:])
        if m:
            return "\\" + m.group(1), i + m.end()
        return s[i:i + 2], i + 2
    if s[i] == "-" and i + 1 < len(s):
        a, j = _read_arg(s, i + 1)
        return "-" + a, j
    return s[i], i + 1


def _func_argument(s: str, i: int) -> Tuple[str, int]:
    """Argument of \\sin, \\ln, ... : (..), {..}, or an unbracketed term such as 3\\theta, x, 2x, \\theta/2."""
    i = _skip_ws(s, i)
    if i < len(s) and s[i] in "({[":
        inner, j = _group(s, i)
        return inner, j
    m = re.match(r"(-?\d*\.?\d*\s*(?:\\(?:alpha|beta|gamma|delta|theta|phi|varphi|psi|omega|pi|lambda|mu|xi|tau)(?![a-zA-Z])|[a-zA-Z](?![a-zA-Z(])|[a-zA-Z])"
                 r"(?:\s*\^\s*(?:\{[^{}]*\}|\w))?(?:\s*/\s*\d+)?(?:\*\(pi/180\))?)|(-?\d+(?:\.\d+)?\*\(pi/180\))", s[i:])
    if m and m.group(2):
        return m.group(2), i + m.end()
    if m and m.group(1) and m.group(1).strip():
        return m.group(1), i + m.end()
    return "", i


def latex_to_text(s: str) -> str:
    """Convert a LaTeX math fragment to a SymPy-parsable string (implicit multiplication allowed)."""
    s = SPACERS.sub(" ", s)
    s = s.replace("\\mathrm{d}", "d").replace("\\,", " ")
    s = re.sub(r"\^\s*\{?\s*\\circ\s*\}?", "*(pi/180)", s)
    s = re.sub(r"°", "*(pi/180)", s)
    s = re.sub(r"\\operatorname\{([a-zA-Z]+)\}", r"\\\1", s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|boldsymbol|vec|hat|mathit)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:cdots|ldots|dots)", "...", s)
    return _conv(s)


def _conv(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            m = re.match(r"\\([a-zA-Z]+)", s[i:])
            if not m:
                i += 2
                continue
            cmd, i = m.group(1), i + m.end()
            if cmd in ("frac", "dfrac", "tfrac"):
                a, i = _read_arg(s, i)
                b, i = _read_arg(s, i)
                out.append(f" (({_conv(a)})/({_conv(b)}))")
            elif cmd == "sqrt":
                i = _skip_ws(s, i)
                if i < len(s) and s[i] == "[":
                    n, i = _group(s, i)
                    a, i = _read_arg(s, i)
                    out.append(f"(({_conv(a)})**(1/({_conv(n)})))")
                else:
                    a, i = _read_arg(s, i)
                    out.append(f" sqrt({_conv(a)})")
            elif cmd in FUNCS or cmd == "log":
                name = FUNCS.get(cmd, cmd)
                base = None
                power = None
                j = _skip_ws(s, i)
                if cmd == "log" and j < len(s) and s[j] == "_":
                    base, j = _read_arg(s, j + 1)
                j = _skip_ws(s, j)
                if j < len(s) and s[j] == "^":
                    power, j = _read_arg(s, j + 1)
                arg, j = _func_argument(s, j)
                if not arg:
                    out.append(f" {name} ")
                    i = j
                    continue
                inner = _conv(arg)
                if power is not None and _conv(power).replace(" ", "") in ("-1", "(-1)"):
                    inv = {"sin": "asin", "cos": "acos", "tan": "atan", "cot": "acot", "sec": "asec", "csc": "acsc",
                           "sinh": "asinh", "cosh": "acosh", "tanh": "atanh"}
                    out.append(f" {inv.get(name, name)}({inner})")
                elif base is not None:
                    out.append(f" log({inner}, {_conv(base)})")
                elif power is not None:
                    out.append(f" ({name}({inner}))**({_conv(power)})")
                else:
                    out.append(f" {name}({inner})")
                i = j
            elif cmd in GREEK_MAP:
                out.append(f" {GREEK_MAP[cmd]} ")
            elif cmd == "pi":
                out.append(" pi ")
            elif cmd == "infty":
                out.append(" oo ")
            elif cmd in ("cdot", "times", "ast"):
                out.append("*")
            elif cmd in ("le", "leq"):
                out.append("<=")
            elif cmd in ("ge", "geq"):
                out.append(">=")
            elif cmd in ("ne", "neq"):
                out.append("!=")
            elif cmd in ("to", "rightarrow"):
                out.append("->")
            elif cmd in ("pm",):
                out.append("±")
            elif cmd == "mathbb":
                a, i = _read_arg(s, i)
                out.append(a)
            elif cmd in ("max", "min"):
                out.append(" Max" if cmd == "max" else " Min")
            elif cmd in ("nabla", "partial", "int", "iint", "iiint", "oint", "sum", "prod", "lim", "in", "det",
                         "langle", "rangle", "mid", "cup", "setminus", "equiv", "pmod", "approx"):
                out.append(f" \\{cmd} ")
            else:
                out.append(f" {cmd} ")
        elif ch == "{":
            a, i = _group(s, i)
            out.append(f"({_conv(a)})")
        elif ch == "}":
            i += 1
        elif ch == "^":
            a, i = _read_arg(s, i + 1)
            out.append(f"**({_conv(a)})")
        elif ch == "|":
            j = s.find("|", i + 1)
            if j > i:
                out.append(f"Abs({_conv(s[i + 1:j])})")
                i = j + 1
            else:
                i += 1
        else:
            out.append(ch)
            i += 1
    text = "".join(out)
    text = re.sub(r"\s+", " ", text).strip()
    return text


SYMBOLS: Dict[str, sp.Symbol] = {}


def S(name: str, **assume) -> sp.Symbol:
    return sp.Symbol(name, **assume)


def local_dict(extra: Optional[dict] = None) -> dict:
    d = {"pi": sp.pi, "E": sp.E, "e": sp.E, "I": sp.I, "i": sp.I, "oo": sp.oo, "sqrt": sp.sqrt, "log": sp.log,
         "ln": sp.log, "exp": sp.exp, "Abs": sp.Abs, "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot,
         "asec": sp.asec, "acsc": sp.acsc, "asinh": sp.asinh, "acosh": sp.acosh, "atanh": sp.atanh, "sin": sp.sin,
         "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot, "sinh": sp.sinh, "cosh": sp.cosh,
         "tanh": sp.tanh, "coth": sp.coth, "erf": sp.erf, "erfc": sp.erfc, "Gamma": sp.gamma, "factorial": sp.factorial, "Max": sp.Max, "Min": sp.Min}
    for ch in "abcdfghjklmnopqrstuvwxyzABCDFGHJKLMNOPQRSTUVWXYZ":
        d[ch] = sp.Symbol(ch)
    for g in set(GREEK_MAP.values()):
        d[g] = sp.Symbol(g)
    d["gamma"] = sp.Symbol("gamma")
    d["beta"] = sp.Symbol("beta")
    d["lam"] = sp.Symbol("lambda")
    if extra:
        d.update(extra)
    return d


def parse(text: str, extra: Optional[dict] = None, latex: bool = True) -> sp.Expr:
    t = latex_to_text(text) if latex else text
    t = t.replace("^", "**").replace("±", "+").replace("[", "(").replace("]", ")")
    t = re.sub(r"(\d)\s*\(", r"\1*(", t)
    try:
        e = parse_expr(t, local_dict=local_dict(extra), transformations=TRANSFORMS)
    except Exception as exc:
        raise Skip(f"cannot parse {t!r}: {exc}")
    if not isinstance(e, sp.Basic):
        raise Skip("not an expression")
    return e


def parse_eq(text: str, extra: Optional[dict] = None) -> sp.Expr:
    """'lhs = rhs' -> lhs - rhs."""
    parts = re.split(r"(?<![<>!])=(?!=)", text)
    if len(parts) != 2:
        raise Skip("not an equation")
    return parse(parts[0], extra) - parse(parts[1], extra)


# ---------------------------------------------------------------------------------------
# Question anatomy
# ---------------------------------------------------------------------------------------

class Q:
    """A question split into prose and its $...$ math segments."""

    def __init__(self, raw: str, subject: str):
        self.raw = raw.strip()
        self.subject = subject
        self.math = [m.strip() for m in re.findall(r"\$([^$]+)\$", self.raw)]
        self.prose = re.sub(r"\$[^$]+\$", " ⟨M⟩ ", self.raw)
        self.low = self.prose.lower()
        self.assume = parse_assumptions(self.raw)

    def has(self, *patterns: str) -> bool:
        return any(re.search(p, self.low) for p in patterns)


def parse_assumptions(raw: str) -> Dict[str, dict]:
    """'(a > 0)', '($0 < p < 1$)', '$a, b > 0$', '$n \\in \\mathbb{Z}^+$' -> sympy assumptions per symbol name."""
    out: Dict[str, dict] = {}
    for m in re.finditer(r"\$([^$]*)\$", raw):
        seg = m.group(1)
        mm = re.fullmatch(r"\s*([a-zA-Z](?:\s*,\s*[a-zA-Z])*|\\[a-z]+(?:\s*,\s*\\[a-z]+)*)\s*(>|\\ge|\\geq)\s*0\s*", seg)
        if mm:
            for name in re.split(r"\s*,\s*", mm.group(1)):
                out.setdefault(GREEK_MAP.get(name.strip("\\"), name.strip("\\")), {})["positive"] = True
        mm = re.fullmatch(r"\s*0\s*<\s*([a-zA-Z])\s*<\s*1\s*", seg)
        if mm:
            out.setdefault(mm.group(1), {})["positive"] = True
        mm = re.fullmatch(r"\s*([a-zA-Z])\s*\\in\s*\\mathbb\{Z\}\^?\+?\s*", seg)
        if mm:
            out.setdefault(mm.group(1), {}).update({"integer": True, "positive": True})
        mm = re.fullmatch(r"\s*([a-zA-Z])\s*>\s*-1\s*", seg)
        if mm:
            out.setdefault(mm.group(1), {})["real"] = True
    for m in re.finditer(r"\(\s*([a-z](?:\s*,\s*[a-z])*)\s*>\s*0\s*\)", raw):
        for name in re.split(r"\s*,\s*", m.group(1)):
            out.setdefault(name, {})["positive"] = True
    for m in re.finditer(r"\(\s*c\s+is\s+a\s+constant\s*\)|constant\s+\$?c\s*>\s*0", raw):
        out.setdefault("c", {})["positive"] = True
    return out


def with_assumptions(e: sp.Expr, assume: Dict[str, dict]) -> Tuple[sp.Expr, dict]:
    """Replace plain symbols by assumed ones; returns (expr, back-substitution map)."""
    rep, back = {}, {}
    for s in e.free_symbols:
        if s.name in assume:
            t = sp.Symbol(s.name, **assume[s.name])
            rep[s], back[t] = t, s
    return e.xreplace(rep), back


# ---------------------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------------------

def pt(e) -> str:
    s = str(e).replace("**", "^")
    s = s.replace("lambda", "λ")
    return s


def nice(e):
    """A readable exact form (simplify with a time limit)."""
    if not isinstance(e, sp.Basic):
        return e
    r = limited(sp.simplify, e, timeout=6.0, default=None)
    if r is None:
        return e
    # keep the shorter of simplify / radsimp / factor forms
    cands = [r]
    for f in (sp.radsimp, sp.factor, sp.nsimplify):
        try:
            c = limited(f, r, timeout=2.0, default=None)
            if c is not None and (not c.free_symbols or c.free_symbols == r.free_symbols):
                if f is sp.nsimplify and not c.is_number:
                    continue
                if f is sp.nsimplify and abs(complex(sp.N(c - r))) > 1e-12:
                    continue
                cands.append(c)
        except Exception:
            pass
    return min(cands, key=lambda c: (sp.count_ops(c), len(str(c))))


class Answer:
    def __init__(self, text: str, latex: str = "", label: str = "", steps: Optional[List[Tuple[str, str, str]]] = None,
                 check: Optional[dict] = None, value=None, kind: str = "advanced"):
        self.text = text
        self.latex = latex or text
        self.label = label
        self.steps = steps or []
        self.check = check
        self.value = value
        self.kind = kind


def card(ans: Answer, q: Q) -> dict:
    steps = []
    for n, (title, text, ltx) in enumerate(ans.steps, 1):
        steps.append({"number": n, "title": title, "text": text, "latex": ltx, "badge": "Step"})
    steps.append({"number": len(steps) + 1, "title": "Final result", "text": ans.text, "latex": ans.latex, "badge": "Result"})
    verification = ans.check or V.result(False, "none", "No independent check is available for this kind of answer.")
    return {
        "ok": True,
        "kind": ans.kind,
        "kind_label": ans.label or "Advanced",
        "title": ans.label,
        "interpretation": {"label": ans.label, "latex": "", "input_latex": ""},
        "alternate_forms": [],
        "steps": steps,
        "answer": {"text": ans.text, "latex": ans.latex},
        "general_latex": None,
        "graph": None,
        "properties": [],
        "value": str(ans.value) if ans.value is not None else None,
        "solutions": None,
        "verification": verification,
    }


def numeric_check(label: str, exact, numeric_fn: Callable[[], complex], tol: float = 1e-8) -> dict:
    """Compare an exact answer with an independent numerical computation."""
    try:
        with mp.workdps(30):
            ref = numeric_fn()
        val = complex(sp.N(exact, 30))
        err = abs(val - complex(ref)) / max(1.0, abs(complex(ref)))
    except Exception as exc:
        return V.result(False, label, f"Independent numerical check failed to run ({type(exc).__name__}).")
    ok = err < tol
    return V.result(ok, label, (f"Verified: an independent numerical computation gives {complex(ref).real:.12g}"
                                f"{'' if abs(complex(ref).imag) < 1e-12 else f' + {complex(ref).imag:.6g}i'} "
                                f"(relative difference {err:.1e}).") if ok else
                    f"The exact value and an independent numerical computation differ (relative difference {err:.1e}).", err)


def sample_points(syms, n=3, seed=7):
    import random
    rng = random.Random(seed)
    return [{s: sp.Rational(rng.randint(120, 260), 100) for s in syms} for _ in range(n)]


# ---------------------------------------------------------------------------------------
# Exact identification of numbers
# ---------------------------------------------------------------------------------------

def exact_constant(e: sp.Expr) -> Optional[sp.Expr]:
    """Exact closed form of a constant expression: simplify, minimal polynomial (degree <= 4), or q*pi."""
    if e.free_symbols:
        return None
    r = limited(sp.nsimplify, e, timeout=3.0)
    s = limited(sp.simplify, e, timeout=6.0)
    awkward = (sp.cos, sp.sin, sp.tan, sp.cot, sp.sec, sp.csc, sp.Sum, sp.Product, sp.atan, sp.asin, sp.acos, sp.acot,
               sp.tanh, sp.sinh, sp.cosh, sp.re, sp.im, sp.exp_polar)
    for c in (s, r):
        neg_root = c is not None and any(isinstance(a, sp.Pow) and a.base == -1 and not a.exp.is_Integer for a in sp.preorder_traversal(c))
        if c is not None and c.is_number and not neg_root and (c.is_Rational or (sp.count_ops(c) < 12 and not c.has(*awkward))):
            try:
                if abs(complex(sp.N(c - e, 40))) < 1e-25:
                    return c
            except Exception:
                pass
    try:
        vv = sp.N(e, 60)
        v = complex(vv)
    except Exception:
        return None
    if abs(v.imag) < 1e-40:
        x = sp.Symbol("x")
        mpoly = limited(lambda: sp.minimal_polynomial(e, x), timeout=6.0)
        if mpoly is not None and sp.degree(mpoly, x) <= 4:
            for root in sp.Poly(mpoly, x).all_roots():
                if abs(complex(sp.N(root, 40)) - v) < 1e-12:
                    rr = sp.nsimplify(root) if sp.degree(mpoly, x) <= 2 else root
                    rr = sp.radsimp(rr) if not isinstance(rr, sp.CRootOf) else rr
                    if not isinstance(rr, sp.CRootOf):
                        return rr
        q = identify_real(sp.re(vv))
        if q is not None:
            return q
    return None


IDENT_BASIS = ("pi", "pi**2", "log(2)", "pi*log(2)", "pi*log(pi)", "sqrt(2)", "sqrt(3)", "sqrt(5)", "pi*sqrt(2)", "pi*sqrt(3)",
               "E", "exp(-2)", "log(3)", "sin(1)", "cos(1)", "sqrt(pi)", "pi**3")


def identify_real(v, basis=IDENT_BASIS, digits: int = 30) -> Optional[sp.Expr]:
    """PSLQ identification of a high-precision real v as q0 + q1*b for ONE basis constant b (small integers,
    agreement to `digits` digits).  v must carry at least digits + 10 correct digits (an mpf or a sympy Float)."""
    with mp.workdps(digits + 20):
        x = mp.mpf(str(v)) if not isinstance(v, mp.mpf) else v
        tol = mp.mpf(10) ** (-digits)
        if abs(x) < tol:
            return sp.Integer(0)
        rel = mp.pslq([x, 1], maxcoeff=10**6, maxsteps=10000, tol=tol)
        if rel and rel[0] != 0:
            return sp.Rational(-rel[1], rel[0])
        for b in basis:
            be = sp.sympify(b)
            bv = mp.mpf(str(sp.N(be, digits + 20)))
            rel = mp.pslq([x, 1, bv], maxcoeff=5000, maxsteps=20000, tol=tol)
            if rel and rel[0] != 0 and rel[2] != 0:
                expr = -(sp.Integer(rel[1]) + sp.Integer(rel[2]) * be) / sp.Integer(rel[0])
                if abs(mp.mpf(str(sp.N(expr, digits + 15))) - x) < tol * max(1, abs(x)):
                    return expr
        if digits >= 18:
            pairs = [("pi", "sqrt(3)"), ("pi", "sqrt(2)"), ("pi", "log(2)"), ("sqrt(2)", "sqrt(3)"), ("pi", "pi**2"), ("pi", "E")]
            for b1, b2 in pairs:
                e1, e2 = sp.sympify(b1), sp.sympify(b2)
                v1, v2 = mp.mpf(str(sp.N(e1, digits + 20))), mp.mpf(str(sp.N(e2, digits + 20)))
                rel = mp.pslq([x, 1, v1, v2], maxcoeff=1000, maxsteps=20000, tol=tol)
                if rel and rel[0] != 0 and rel[2] != 0 and rel[3] != 0:
                    expr = -(sp.Integer(rel[1]) + sp.Integer(rel[2]) * e1 + sp.Integer(rel[3]) * e2) / sp.Integer(rel[0])
                    if abs(mp.mpf(str(sp.N(expr, digits + 15))) - x) < tol * max(1, abs(x)):
                        return expr
    return None


# ---------------------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------------------

def _handlers():
    import solvers_calculus as C
    handlers = [C.handle_series_coefficient, C.handle_curvature, C.handle_arc_length, C.handle_surface_revolution]
    try:
        import solvers_more as M
        handlers = M.FIRST + handlers + M.HANDLERS
    except ImportError:
        pass
    handlers += [C.handle_limit, _generic_integral]
    return handlers


def _generic_integral(q: Q) -> Optional[Answer]:
    import solvers_calculus as C
    segs = [m for m in q.math if re.search(r"\\int(?![a-z])", m) and not re.search(r"\\(?:iint|iiint|oint)", m)]
    if len(segs) != 1:
        return None
    return C.solve_integral(q, segs[0])


TRIGGER = re.compile(r"\$|\\(?:sum|prod|int|lim|frac|sqrt|begin|partial|nabla)")


def try_solve(message: str, subject: str) -> Optional[dict]:
    """Solve a worded / LaTeX question, or return None so the core router handles it."""
    raw = (message or "").strip()
    if not raw or not TRIGGER.search(raw) or len(raw) > 1500:
        return None
    q = Q(raw, subject)
    for h in _handlers():
        try:
            ans = h(q)
        except Skip:
            ans = None
        except Exception:
            ans = None
        if ans is not None:
            return card(ans, q)
    return None
