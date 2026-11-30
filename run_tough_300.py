"""
Tough-300 benchmark runner for MATHEMATICA AI.

    python run_tough_300.py                 # run all 300, print the scoreboard
    python run_tough_300.py --label before  # also save tough_300_results_before.json
    python run_tough_300.py --only CALC-13  # one item (prints the raw answer)
    python run_tough_300.py --module calculus

Each question is sent exactly the way the web UI sends it from inside a module box:
POST /api/chat with {"message": <question>, "subject": <module>}  (see api_chat in app.py and
`api("/api/chat", { message: text, subject: subject })` in templates/index.html).
The app runs in-process through fastapi.testclient.TestClient. GEMINI_API_KEY is removed before
app.py is imported, so only the local deterministic engine answers (no LLM translation step).

Grading (no access to app.py internals, no answer key sent to the app):
  * symbolic equality  sympy.simplify(pred - exp) == 0, with a numerical fallback that compares
    both sides at several random parameter values (relative tolerance 1e-5);
  * set / root matching for several solutions, tuple matching for systems, matrix comparison,
    interval endpoints + closedness, curve equations up to a non-zero constant factor,
    general solutions modulo the period;
  * differential equations: the predicted y must satisfy the stated ODE (and initial conditions)
    and carry exactly as many arbitrary constants as the order, so equivalent forms of a general
    solution are accepted and wrong ones are not;
  * worded answers (classifications) must contain the specific keywords from the key.
An answer that is only an unevaluated Integral/Limit/Sum, or that lists extra wrong values, fails.
"""

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.pop("GEMINI_API_KEY", None)

import mpmath as mp  # noqa: E402
import sympy as sp  # noqa: E402
from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,  # noqa: E402
                                        standard_transformations)

ROOT = Path(__file__).resolve().parent
MODULES = ["calculus", "trigonometry", "linear_algebra", "graphs", "algebra", "differential_equations"]
NAMES = {"calculus": "Calculus", "trigonometry": "Trigonometry", "linear_algebra": "Linear Algebra",
         "graphs": "Graphs & Curves", "algebra": "Algebra & Equations", "differential_equations": "Differential Equations"}
TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)
REQUEST_TIMEOUT = 90.0

# ---------------------------------------------------------------------------------------
# Parsing answer text into SymPy
# ---------------------------------------------------------------------------------------

GREEK = {"α": "alpha", "β": "beta", "γ": "gamma_", "δ": "delta", "θ": "theta", "φ": "phi", "ϕ": "phi", "ψ": "psi",
         "λ": "lambda_", "μ": "mu", "σ": "sigma", "ω": "omega", "ξ": "xi", "ρ": "rho", "κ": "kappa", "ε": "epsilon",
         "τ": "tau", "ζ": "zeta", "η": "eta", "ν": "nu"}
UNICODE = [("−", "-"), ("–", "-"), ("·", "*"), ("×", "*"), ("÷", "/"), ("√", "sqrt"), ("π", "pi"), ("∞", "oo"),
           ("²", "^2"), ("³", "^3"), ("⁴", "^4"), ("⁻¹", "^(-1)"), ("ℯ", "E"), ("′", "'"), ("≤", "<="), ("≥", ">="),
           (" ", " ")]


def _local(spec_mode: bool = False) -> dict:
    d = {"E": sp.E, "e": sp.E, "pi": sp.pi, "I": sp.I, "i": sp.I, "oo": sp.oo, "ln": sp.log, "log": sp.log,
         "sqrt": sp.sqrt, "exp": sp.exp, "Abs": sp.Abs, "abs": sp.Abs, "arcsin": sp.asin, "arccos": sp.acos,
         "arctan": sp.atan, "arccot": sp.acot, "acot": sp.acot, "Min": sp.Min, "Max": sp.Max, "Piecewise": sp.Piecewise,
         "erfc": sp.erfc, "erf": sp.erf, "besselj": sp.besselj, "factorial": sp.factorial, "Rational": sp.Rational,
         "Gamma": sp.gamma, "gamma": sp.gamma, "beta": sp.Symbol("beta"), "lambda_": sp.Symbol("lambda_"),
         "gamma_": sp.Symbol("gamma_"), "binomial": sp.binomial, "cbrt": sp.cbrt, "sign": sp.sign}
    for ch in "abcdfghjklmnopqrstuvwxyzABCDFGHJKLMNOPQRSTUVWXYZ":
        d.setdefault(ch, sp.Symbol(ch))
    for name in ("alpha", "delta", "theta", "phi", "psi", "mu", "sigma", "omega", "xi", "rho", "kappa", "tau", "nu"):
        d[name] = sp.Symbol(name)
    for name in ("C1", "C2", "C3", "C4", "C5", "T_0", "t_s", "r1", "r2", "r_1", "r_2"):
        d[name] = sp.Symbol(name)
    return d


SPEC_LOCAL = _local(True)
PRED_LOCAL = _local(False)
UNEVALUATED = (sp.Integral, sp.Limit, sp.Sum, sp.Product, sp.Derivative)


def parse_spec(text: str) -> sp.Expr:
    return parse_expr(text, local_dict=dict(SPEC_LOCAL), transformations=standard_transformations)


def norm_text(s: str) -> str:
    s = s or ""
    for a, b in UNICODE:
        s = s.replace(a, b)
    for a, b in GREEK.items():
        s = s.replace(a, b)
    s = re.sub(r"\((?:with\s+)?(?:algebraic\s+)?(?:multiplicity|mult\.?)[^()]*\)", "", s)
    s = re.sub(r"\+\s*C\b(?!\d)", "", s) if "y" not in s and "=" not in s else s
    s = re.sub(r"\(\s*mod\s*\d+\s*\)", "", s)
    s = re.sub(r"\bgamma\s*\(", "Gamma(", s)
    s = re.sub(r"\bgamma\b(?!_)", "gamma_", s)
    s = re.sub(r"\blambda\b", "lambda_", s)
    s = s.replace("^", "**")
    return s.strip()


def parse_pred(text: str):
    t = text.strip()
    if not t:
        return None
    t = re.sub(r"\s+in\s+[\[(].*$", "", t)                 # "5*pi/6 in [0, 2pi)"
    t = re.sub(r"\s*\((?:for|where)\b[^)]*\)\s*$|\s*\((?:n|k)\s*(?:∈|in\b|is\b|integer)[^)]*\)\s*$", "", t)  # trailing "(n integer)"
    t = re.sub(r",?\s*(?:n|k)\s*(?:∈|in)\s*Z\b.*$", "", t)
    t = t.strip().rstrip(".")
    if not t:
        return None
    try:
        v = parse_expr(t, local_dict=dict(PRED_LOCAL), transformations=TRANSFORMS)
    except Exception:
        return None
    if isinstance(v, (tuple, list)) or not isinstance(v, sp.Basic):
        return v if isinstance(v, (tuple, list)) else None
    return v


def split_top(s: str, seps=",;") -> list:
    parts, depth, cur = [], 0, ""
    for ch in s:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch in seps and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def answer_pieces(text: str) -> list:
    """[(lhs or None, rhs_text)] from 'x = 1, x = 2; y = 3' style answers (decimal '≈' parts dropped when an exact part exists)."""
    out = []
    s = norm_text(text)
    s = re.sub(r"\b[A-Za-z_]\w*\s*(?:∈|\bin\b)\s*\{([^{}]*)\}", r"\1", s)     # 'x in {a, b}' -> 'a, b'
    s = re.sub(r"^\s*\{([^{}]*)\}\s*$", r"\1", s)
    for chunk in split_top(s, ";"):
        for part in re.split(r"\s+(?:or|and)\s+", chunk):
            for piece in split_top(part, ","):
                if "≈" in piece:
                    exact, approx = piece.split("≈", 1)
                    exact = exact.strip()
                    if exact.endswith("="):
                        exact = exact[:-1].strip()
                    lhs_exact = exact.split("=")[-1].strip() if "=" in exact else exact
                    if lhs_exact and parse_pred(lhs_exact) is not None and not re.fullmatch(r"[A-Za-z_]\w*(\(\w+\))?", lhs_exact):
                        piece = exact
                    else:
                        lhs = exact.split("=")[0].strip() if "=" in exact else None
                        out.append((lhs, approx.strip()))
                        continue
                if re.search(r"(?<![<>!=])=(?!=)", piece):
                    segs = re.split(r"(?<![<>!=])=(?!=)", piece)
                    out.append((segs[0].strip(), segs[-1].strip()))
                else:
                    out.append((None, piece.strip()))
    return out


def expand_pm(rhs: str) -> list:
    """'±a' / 'b ± c' -> both signs."""
    if "±" not in rhs:
        return [rhs]
    out = [""]
    for i, part in enumerate(rhs.split("±")):
        if i == 0:
            out = [part]
        else:
            out = [o + "+" + part for o in out] + [o + "-" + part for o in out]
    return out


def values_of(text: str) -> list:
    vals = []
    for lhs, rhs in answer_pieces(text):
        for r in expand_pm(rhs):
            v = parse_pred(r)
            if isinstance(v, sp.Expr):
                vals.append(v)
    return vals


def has_unevaluated(e) -> bool:
    try:
        return any(e.has(cls) for cls in UNEVALUATED)
    except Exception:
        return False


# ---------------------------------------------------------------------------------------
# Equality
# ---------------------------------------------------------------------------------------

RNG = random.Random(20261130)


def _num(e, subs):
    try:
        v = complex(sp.N(e.subs(subs), 30))
    except Exception:
        return None
    if v != v or abs(v) == float("inf"):
        return None
    return v


def close(a: complex, b: complex, tol=1e-5) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b)) + 1e-12


def run_with_timeout(fn, timeout, default):
    box = {"v": default}

    def target():
        try:
            box["v"] = fn()
        except Exception:
            box["v"] = default
    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout)
    return box["v"]


def same(pred, exp) -> bool:
    """Symbolic equality first (simplify(pred - exp) == 0), then random-point numerical equality."""
    if pred is None or exp is None or not isinstance(pred, sp.Basic) or not isinstance(exp, sp.Basic):
        return False
    if has_unevaluated(pred) or pred.has(sp.zoo, sp.nan):
        return False
    try:
        if pred == exp or sp.expand(pred - exp) == 0:
            return True
    except Exception:
        pass
    syms = sorted(pred.free_symbols | exp.free_symbols, key=lambda s: s.name)
    if not syms:
        a, b = _num(pred, {}), _num(exp, {})
        return a is not None and b is not None and close(a, b)
    if pred.free_symbols - exp.free_symbols:
        extra = pred.free_symbols - exp.free_symbols
        # A different parameter name for the same quantity is not accepted; only harmless dummy names are.
        if any(s.name not in ("n", "k") for s in extra):
            return False
    good = 0
    for _ in range(6):
        subs = {s: sp.Rational(RNG.randint(30, 170), 100) for s in syms}
        if any(s.name in ("n", "k") for s in syms):
            for s in syms:
                if s.name in ("n", "k"):
                    subs[s] = RNG.randint(2, 6)
        a, b = _num(pred, subs), _num(exp, subs)
        if a is None or b is None:
            continue
        if not close(a, b):
            return False
        good += 1
    if good >= 3:
        return True
    return bool(run_with_timeout(lambda: sp.simplify(pred - exp) == 0, 8, False))


# ---------------------------------------------------------------------------------------
# Spec graders
# ---------------------------------------------------------------------------------------

def distinct(vals):
    out = []
    for v in vals:
        if not any(same(v, w) for w in out):
            out.append(v)
    return out


def g_value(spec, ans):
    exp = parse_spec(spec["expr"])
    vals = distinct(values_of(ans))
    return len(vals) == 1 and same(vals[0], exp)


def g_set(spec, ans):
    exps = [parse_spec(e) for e in spec["exprs"]]
    vals = distinct(values_of(ans))
    return (len(vals) == len(exps) and all(any(same(v, e) for v in vals) for e in exps)
            and all(any(same(v, e) for e in exps) for v in vals))


def g_multiset(spec, ans):
    exps = sorted(spec["exprs"])
    vals = values_of(ans)
    try:
        got = sorted(str(sp.nsimplify(v)) for v in vals)
    except Exception:
        return False
    return got == exps


def g_contains(spec, ans):
    vals = values_of(ans)
    return all(any(same(v, parse_spec(e)) for v in vals) for e in spec["exprs"])


def _key(name: str) -> str:
    return re.sub(r"[\s_{}()]", "", name or "").lower()


def g_assign(spec, ans):
    pieces = answer_pieces(ans)
    for var, val in spec["values"].items():
        exp = parse_spec(val)
        hit = False
        for lhs, rhs in pieces:
            if lhs is not None and _key(lhs) == _key(var) and same(parse_pred(rhs), exp):
                hit = True
                break
        if not hit:
            return False
    return True


def _eq_exprs(ans):
    out = []
    s = norm_text(ans)
    for chunk in split_top(s, ";"):
        for piece in re.split(r"\s+(?:and|or)\s+|,\s*(?=[^,]*=)", chunk):
            piece = piece.strip().rstrip(".")
            piece = re.sub(r"\s*\((?:as|for)\b[^)]*\)\s*$", "", piece)
            piece = re.sub(r"\s+\((?=[^()]*[A-Za-z]{3,} [A-Za-z])[^()=]*\)\s*$", "", piece)
            piece = re.sub(r"^[A-Za-z ]{3,}:\s*", "", piece)
            if piece.count("=") == 1 and not re.search(r"[<>!]=", piece):
                l_, r_ = piece.split("=")
                L, R = parse_pred(l_), parse_pred(r_)
                if isinstance(L, sp.Basic) and isinstance(R, sp.Basic):
                    out.append(L - R)
    return out


CURVE_VARS = {"x", "y", "z", "r", "theta", "p", "t", "s", "psi"}


def proportional(a, b) -> bool:
    """a = 0 and b = 0 describe the same curve: for fixed parameter values, a/b is a non-zero constant
    (independent of the curve variables x, y, r, theta, ...), checked at random points."""
    syms = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    if a.free_symbols - b.free_symbols:
        return False
    cvars = [s for s in syms if s.name in CURVE_VARS]
    params = [s for s in syms if s.name not in CURVE_VARS]
    for _ in range(3):
        psub = {s: sp.Rational(RNG.randint(110, 290), 100) for s in params}
        ratios = []
        for _ in range(8):
            subs = dict(psub)
            subs.update({s: sp.Rational(RNG.randint(110, 290), 100) for s in cvars})
            va, vb = _num(a, subs), _num(b, subs)
            if va is None or vb is None or abs(vb) < 1e-9:
                continue
            ratios.append(va / vb)
        if len(ratios) < 3 or abs(ratios[0]) < 1e-12:
            return False
        if not all(close(r, ratios[0], 1e-6) for r in ratios):
            return False
    return True


def g_equations(spec, ans):
    preds = _eq_exprs(ans)
    if not preds:
        return False
    for eq in spec["eqs"]:
        l_, r_ = eq.split("=")
        e = parse_spec(l_) - parse_spec(r_)
        if not any(proportional(p, e) for p in preds):
            return False
    return len(preds) <= len(spec["eqs"]) + 1


def _tuples(ans):
    s = norm_text(ans)
    tuples = []
    groups = re.findall(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)", s)
    for g in groups:
        parts = split_top(g, ",")
        if len(parts) >= 2:
            vals = []
            for p in parts:
                p = p.split("=")[-1]
                v = parse_pred(p)
                if not isinstance(v, sp.Basic):
                    vals = None
                    break
                vals.append(v)
            if vals and not all(isinstance(v, sp.Symbol) for v in vals):   # '(x, y) = (3, 2)': skip the name tuple
                tuples.append(vals)
    if not tuples:
        pieces = [(l_, parse_pred(r_)) for l_, r_ in answer_pieces(ans) if l_]
        cur, seen = [], set()
        for l_, v in pieces:
            if _key(l_) in seen:
                tuples.append(cur)
                cur, seen = [], set()
            cur.append(v)
            seen.add(_key(l_))
        if cur:
            tuples.append(cur)
    return tuples


def g_tuples(spec, ans):
    exps = [[parse_spec(v) for v in t] for t in spec["tuples"]]
    got = _tuples(ans)
    uniq = []
    for t in got:
        if not any(len(t) == len(u) and all(same(a, b) for a, b in zip(t, u)) for u in uniq):
            uniq.append(t)

    def match(t, e):
        return len(t) == len(e) and all(same(a, b) for a, b in zip(t, e))
    return len(uniq) == len(exps) and all(any(match(t, e) for t in uniq) for e in exps)


def _matrix(ans):
    s = norm_text(ans)
    m = re.search(r"\[\s*\[.*\]\s*\]", s)
    if m:
        try:
            v = parse_expr(m.group(0), local_dict=dict(PRED_LOCAL), transformations=TRANSFORMS)
            M = sp.Matrix(v)
            # 'e^(2t) [[...]]' : a scalar factor in front of the matrix
            pre = s[:m.start()].split("=")[-1].strip()
            if pre:
                f = parse_pred(pre.rstrip("*").strip())
                if isinstance(f, sp.Basic):
                    M = M * f
            return M
        except Exception:
            return None
    return None


def g_matrix(spec, ans):
    M = _matrix(ans)
    E = sp.Matrix([[parse_spec(c) for c in row] for row in spec["rows"]])
    if M is None or M.shape != E.shape:
        return False
    return all(same(M[i, j], E[i, j]) for i in range(E.rows) for j in range(E.cols))


def g_interval(spec, ans):
    s = norm_text(ans)
    lo, hi = parse_spec(spec["lo"]), parse_spec(spec["hi"])
    cands = []
    for m in re.finditer(r"Interval(\.open|\.Lopen|\.Ropen)?\(([^,]+),\s*([^)]+?)(?:,\s*(True|False))?(?:,\s*(True|False))?\)", s):
        kind = m.group(1) or ""
        lc = not (kind in (".open", ".Lopen") or m.group(4) == "True")
        rc = not (kind in (".open", ".Ropen") or m.group(5) == "True")
        cands.append((m.group(2), m.group(3), lc, rc))
    for m in re.finditer(r"([\[(])\s*([^,\[\]()]+(?:\([^)]*\))?[^,\[\]()]*)\s*,\s*([^,\[\]()]+(?:\([^)]*\))?[^,\[\]()]*)\s*([\])])", s):
        cands.append((m.group(2), m.group(3), m.group(1) == "[", m.group(4) == "]"))
    for m in re.finditer(r"([^<>=,;]+?)\s*(<=|<)\s*[A-Za-z_]\w*\s*(<=|<)\s*([^<>=,;]+)", s):
        cands.append((m.group(1), m.group(4), m.group(2) == "<=", m.group(3) == "<="))
    for a, b, lc, rc in cands:
        if same(parse_pred(a), lo) and same(parse_pred(b), hi) and lc == spec["lc"] and rc == spec["rc"]:
            return True
    return False


def g_count(spec, ans):
    n = spec["n"]
    s = norm_text(ans)
    m = re.search(r"(\d+)\s+(?:distinct\s+)?(?:real\s+)?(?:local\s+)?(?:solutions?|roots?|points?|zeros?|extrema|intersections?)", s, re.I)
    if m:
        return int(m.group(1)) == n
    if n == 0 and re.search(r"(?i)no (?:real )?(?:solutions?|roots?|points?|intersections?)|EmptySet|∅", s):
        return True
    vals = distinct([v for v in values_of(ans) if not v.free_symbols])
    if len(vals) == 1 and re.fullmatch(r"\s*\d+\s*", ans or ""):
        return same(vals[0], sp.Integer(n))
    return n > 0 and len(vals) == n and not re.search(r"(?i)general|n\s*π|n\*pi|\bk\b", s)


def g_text(spec, ans):
    return all(re.search(p, ans or "") for p in spec["patterns"])


def g_general(spec, ans):
    period = parse_spec(spec["period"])
    bases = [parse_spec(b) for b in spec["base"]]
    vals = values_of(ans)
    if not vals:
        return False
    nsym = [sp.Symbol(c) for c in ("n", "k", "m")]
    got = []
    for v in vals:
        ints = [s for s in v.free_symbols if s in nsym]
        if len(ints) != 1:
            return False
        s = ints[0]
        b0, b1 = v.subs(s, 0), v.subs(s, 1)
        if not (same(b1 - b0, period) or same(b0 - b1, period)):
            return False
        got.append(b0)

    def eq_mod(a, b):
        q = _num((a - b) / period, {})
        return q is not None and abs(q.imag) < 1e-9 and abs(q.real - round(q.real)) < 1e-7
    return all(any(eq_mod(g, b) for g in got) for b in bases) and all(any(eq_mod(g, b) for b in bases) for g in got)


def g_matpoly(spec, ans):
    A, Id = sp.Symbol("A"), sp.Symbol("Id")
    exp = parse_expr(spec["expr"], local_dict={"A": A, "I": Id}, transformations=standard_transformations)
    for lhs, rhs in answer_pieces(ans):
        try:
            v = parse_expr(rhs.replace("I_3", "I").replace("I3", "I"), local_dict={"A": A, "I": Id}, transformations=TRANSFORMS)
        except Exception:
            continue
        if isinstance(v, sp.Basic) and same(v, exp):
            return True
    return False


# --- differential equations -------------------------------------------------------------

CONST = re.compile(r"^(?:C\d*|c\d+|K\d*)$")


def _ode_residual(spec, yexpr, x):
    order_syms = {"y": yexpr, "y1": sp.diff(yexpr, x), "y2": sp.diff(yexpr, x, 2), "y3": sp.diff(yexpr, x, 3), "y4": sp.diff(yexpr, x, 4)}
    loc = dict(SPEC_LOCAL)
    loc.update({"x": x})
    if spec["order"] == 1 and not re.search(r"\by[1-4]\b", spec["ode"]):
        f = parse_expr(spec["ode"], local_dict=loc, transformations=standard_transformations)
        return order_syms["y1"] - f.subs(sp.Symbol("y"), yexpr)
    e = parse_expr(spec["ode"], local_dict={**loc, **{k: sp.Symbol(k) for k in order_syms}}, transformations=standard_transformations)
    return e.subs({sp.Symbol(k): v for k, v in order_syms.items()})


def _near_zero(expr, syms, positive=True, tries=8, need=3):
    ok = 0
    for _ in range(tries):
        subs = {s: sp.Rational(RNG.randint(20, 90), 100) if positive else sp.Rational(RNG.randint(-90, 90), 100) for s in syms}
        v = _num(expr, subs)
        if v is None:
            continue
        if abs(v) > 1e-6:
            return False
        ok += 1
    return ok >= need


def g_ode(spec, ans):
    x = sp.Symbol(spec.get("var", "x"))
    sols = []
    for lhs, rhs in answer_pieces(ans):
        if lhs is not None and re.fullmatch(r"y\s*(\(\s*x\s*\))?", lhs.strip()):
            v = parse_pred(rhs)
            if isinstance(v, sp.Basic):
                sols.append(v)
    consts_needed = 0 if spec.get("ics") else spec["order"]
    if sols:
        for yexpr in sols:
            if has_unevaluated(yexpr):
                return False
            consts = {s for s in yexpr.free_symbols if CONST.match(s.name)}
            if len(consts) != consts_needed or yexpr.free_symbols - consts - {x}:
                return False
            res = _ode_residual(spec, yexpr, x)
            if not _near_zero(res, sorted(consts | {x}, key=lambda s: s.name)):
                return False
            for x0, y0 in spec.get("ics", {}).items():
                if not same(yexpr.subs(x, parse_spec(x0)), parse_spec(y0)):
                    return False
        return True
    # implicit first-order answer: G(x, y, C) = 0
    if spec["order"] != 1:
        return False
    yy = sp.Symbol("y")
    for G in _eq_exprs(ans):
        consts = [s for s in G.free_symbols if CONST.match(s.name)]
        if len(consts) != 1 or G.free_symbols - {x, yy, consts[0]}:
            continue
        try:
            H = sp.solve(G, consts[0])
        except Exception:
            continue
        if len(H) != 1:
            continue
        H = H[0]
        loc = dict(SPEC_LOCAL)
        f = parse_expr(spec["ode"], local_dict=loc, transformations=standard_transformations)
        if not _near_zero(sp.diff(H, x) + sp.diff(H, yy) * f, [x, yy]):
            continue
        return True
    return False


def g_odesys(spec, ans):
    t = sp.Symbol(spec.get("var", "t"))
    funcs = spec["funcs"]
    found = {}
    for lhs, rhs in answer_pieces(ans):
        if lhs is None:
            continue
        m = re.fullmatch(r"\s*([a-z])\s*(?:\(\s*t\s*\))?\s*", lhs)
        if m and m.group(1) in funcs:
            v = parse_pred(rhs)
            if isinstance(v, sp.Basic):
                found[m.group(1)] = v
    if set(found) != set(funcs):
        return False
    consts = set()
    for v in found.values():
        if has_unevaluated(v):
            return False
        consts |= {s for s in v.free_symbols if CONST.match(s.name)}
        if v.free_symbols - {t} - {s for s in v.free_symbols if CONST.match(s.name)}:
            return False
    if len(consts) != spec["order"]:
        return False
    sub = {}
    for f_ in funcs:
        sub[sp.Symbol(f_)] = found[f_]
        sub[sp.Symbol(f_ + "1")] = sp.diff(found[f_], t)
    for eq in spec["eqs"]:
        e = parse_expr(eq, local_dict={**{k.name: k for k in sub}, "t": t, "exp": sp.exp}, transformations=standard_transformations)
        if not _near_zero(e.subs(sub), sorted(consts | {t}, key=lambda s: s.name)):
            return False
    for f_, v0 in spec.get("ics", {}).items():
        if not same(found[f_].subs(t, 0), parse_spec(v0)):
            return False
    return True


GRADERS = {"value": g_value, "set": g_set, "contains": g_contains, "assign": g_assign, "equations": g_equations,
           "tuples": g_tuples, "text": g_text, "matrix": g_matrix, "interval": g_interval, "count": g_count,
           "general": g_general, "matpoly": g_matpoly, "multiset": g_multiset, "ode": g_ode, "odesys": g_odesys}


def grade(spec, ans: str) -> bool:
    if not ans:
        return False
    t = spec["type"]
    if t == "all":
        return all(grade(s, ans) for s in spec["specs"])
    if t == "any":
        return any(grade(s, ans) for s in spec["specs"])
    try:
        return bool(run_with_timeout(lambda: GRADERS[t](spec, ans), 40, False))
    except Exception:
        return False


# ---------------------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------------------

def ask(client, item):
    box = {}

    def call():
        try:
            r = client.post("/api/chat", json={"message": item["question"], "subject": item["module"]})
            box["status"], box["json"] = r.status_code, r.json()
        except Exception as exc:   # the app crashing is a failed answer, not a crashed benchmark
            box["status"], box["json"] = 599, {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    th = threading.Thread(target=call, daemon=True)
    t0 = time.time()
    th.start()
    th.join(REQUEST_TIMEOUT)
    if th.is_alive():
        return 598, {"ok": False, "error": "client timeout"}, time.time() - t0
    return box["status"], box["json"], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--module", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--regrade", default="", help="re-grade tough_300_results_<label>.json without re-running the app")
    ap.add_argument("--app-dir", default="", help="folder holding the app.py to test (default: this folder)")
    ap.add_argument("--isolate", action="store_true",
                    help="run each module box (50 questions) in its own fresh process, six in parallel, then merge")
    ap.add_argument("--out", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.isolate:
        import subprocess
        procs = []
        for m in MODULES:
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--module", m, "--out", f"_part_{args.label or 'run'}_{m}.json"]
            if args.app_dir:
                cmd += ["--app-dir", args.app_dir]
            if args.verbose:
                cmd.append("--verbose")
            log = open(ROOT / f"_part_{args.label or 'run'}_{m}.log", "w", encoding="utf-8")
            procs.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "GEMINI_API_KEY": ""}), log, m))
        results = []
        for pr, log, m in procs:
            pr.wait()
            log.close()
            part = ROOT / f"_part_{args.label or 'run'}_{m}.json"
            results += json.loads(part.read_text(encoding="utf-8"))
            part.unlink()
        order = {it["id"]: i for i, it in enumerate(json.loads((ROOT / "tough_300_benchmark.json").read_text(encoding="utf-8")))}
        results.sort(key=lambda r: order[r["id"]])
        print_scoreboard(results)
        if args.label:
            out = ROOT / f"tough_300_results_{args.label}.json"
            out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"Saved {out.name}")
        return

    items = json.loads((ROOT / "tough_300_benchmark.json").read_text(encoding="utf-8"))
    assert len(items) == 300
    if args.regrade:
        # Re-grade saved answers (same app output) against the current dataset and grader.
        path = ROOT / f"tough_300_results_{args.regrade}.json"
        saved = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
        for it in items:
            r = saved[it["id"]]
            ans = r["answer_text"]
            r["passed"] = grade(it["grading"], ans) if ans else False
            r["passed_vs_pdf_key"] = grade(it["grading_pdf_key"], ans) if ans and "grading_pdf_key" in it else r["passed"]
            r["key_status"] = it.get("key_audit", {}).get("status", "ok")
        results = [saved[it["id"]] for it in items]
        print_scoreboard(results)
        path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Re-graded {path.name}")
        return
    if args.only:
        wanted = set(args.only.split(","))
        items = [it for it in items if it["id"] in wanted]
    if args.module:
        items = [it for it in items if it["module"] == args.module]

    app_dir = Path(args.app_dir).resolve() if args.app_dir else ROOT
    sys.path.insert(0, str(app_dir))
    os.chdir(app_dir)
    from fastapi.testclient import TestClient
    import app as app_module
    client = TestClient(app_module.app)

    results = []
    for it in items:
        status, data, secs = ask(client, it)
        ans = (data.get("answer_text") or "") if status == 200 else ""
        ok = grade(it["grading"], ans) if ans else False
        pdf_ok = grade(it["grading_pdf_key"], ans) if ans and "grading_pdf_key" in it else ok
        results.append({"id": it["id"], "module": it["module"], "passed": ok, "passed_vs_pdf_key": pdf_ok,
                        "status": status, "answer_text": ans, "error": data.get("error"), "kind": data.get("kind"),
                        "seconds": round(secs, 2), "key_status": it.get("key_audit", {}).get("status", "ok")})
        if args.verbose or args.only:
            mark = "PASS" if ok else "fail"
            print(f"{mark} {it['id']:10s} [{status}] {ans[:150]!r} {('ERR: ' + str(data.get('error'))[:120]) if status != 200 else ''}")
        sys.stdout.flush()

    if args.out:
        (ROOT / args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    print_scoreboard(results)
    if args.label:
        out = ROOT / f"tough_300_results_{args.label}.json"
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Saved {out.name}")


def print_scoreboard(results):
    print()
    print("=" * 86)
    print(f"{'Module box':26s}{'Passed':>10s}{'Accuracy':>11s}{'vs raw PDF key':>17s}{'Answered':>11s}{'Errors':>9s}")
    print("-" * 86)
    tot = totp = totk = toterr = 0
    for m in MODULES:
        rs = [r for r in results if r["module"] == m]
        if not rs:
            continue
        p = sum(r["passed"] for r in rs)
        k = sum(r["passed_vs_pdf_key"] for r in rs)
        a = sum(r["status"] == 200 for r in rs)
        e = len(rs) - a
        tot += len(rs)
        totp += p
        totk += k
        toterr += e
        print(f"{NAMES[m]:26s}{p:>6d}/{len(rs):<3d}{100 * p / len(rs):>10.1f}%{k:>12d}/{len(rs):<4d}{a:>8d}{e:>9d}")
    print("-" * 86)
    if tot:
        print(f"{'TOTAL':26s}{totp:>6d}/{tot:<3d}{100 * totp / tot:>10.1f}%{totk:>12d}/{tot:<4d}{tot - toterr:>8d}{toterr:>9d}")
    print("=" * 86)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)   # SymPy worker threads that hit a time limit must not keep the process alive
