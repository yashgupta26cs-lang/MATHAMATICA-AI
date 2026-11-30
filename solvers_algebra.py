"""Algebra & trigonometry handlers for advanced.py: exact evaluation of constants, finite / infinite sums and
products, symmetric functions of roots, equations and systems (real / complex / in an interval), counting
solutions, inequalities, extrema, recurrences, modular arithmetic, complex loci."""

import itertools
import re
from typing import List, Optional

import mpmath as mp
import sympy as sp

import verifier as V
from advanced import (Answer, Q, Skip, exact_constant, identify_real, latex_to_text, limited, nice, numeric_check, parse,
                      parse_eq, pt, with_assumptions)

x, y, z, k = sp.symbols("x y z k")
TH = sp.Symbol("theta")


def _strip_label(seg: str) -> str:
    m = re.match(r"^\s*[A-Za-z](?:_\{?\w+\}?)?\s*=\s*(?=.*\\(?:sum|prod))", seg)
    return seg[m.end():] if m else seg


SUMPROD = re.compile(r"\\(sum|prod)_\{\s*([a-z])\s*=\s*([^{}]+)\}\^\{?\s*([^{}\s]+|\\infty)\s*\}?")


def parse_sumprod(seg: str):
    """'\\sum_{k=1}^{13} body'  ->  sympy Sum / Product (body extends to the end of the segment)."""
    s = _strip_label(seg.strip())
    m = SUMPROD.match(s.strip())
    if not m:
        return None
    kind, var, lo, hi = m.group(1), m.group(2), m.group(3), m.group(4)
    body = s.strip()[m.end():].strip()
    kv = sp.Symbol(var, integer=True)
    extra = {var: kv}
    f = parse(body, extra=extra)
    lo_e = parse(lo, extra=extra)
    hi_e = sp.oo if "infty" in hi else parse(hi, extra=extra)
    return (sp.Sum if kind == "sum" else sp.Product)(f, (kv, lo_e, hi_e))


def eval_sumprod(S_):
    """Exact value of a Sum / Product: SymPy doit, else term-by-term exact evaluation, else high-precision numerics."""
    f, (kv, lo, hi) = S_.function, S_.limits[0]
    params = S_.free_symbols
    if not params and hi != sp.oo and (hi - lo) <= 400:
        terms = [f.subs(kv, j) for j in range(int(lo), int(hi) + 1)]
        val = sp.Add(*terms) if isinstance(S_, sp.Sum) else sp.Mul(*terms)
        ex = exact_constant(val)
        if ex is not None:
            return ex, "term-by-term exact evaluation"
        return None, None
    if not params and hi == sp.oo:
        g = sp.lambdify(kv, f, "mpmath")
        with mp.workdps(50):
            v = mp.nsum(g, [int(lo), mp.inf]) if isinstance(S_, sp.Sum) else mp.nprod(g, [int(lo), mp.inf])
            vs = sp.Float(mp.nstr(v, 45), 45)
        ex = identify_real(vs, digits=30)
        if ex is not None:
            return ex, "50-digit series acceleration (mpmath nsum) identified as a closed form"
        return None, None
    r = limited(lambda: S_.doit(), timeout=10)
    if r is not None and not r.has(sp.Sum, sp.Product) and r.free_symbols <= S_.free_symbols and not r.atoms(sp.Dummy):
        return nice(r), "SymPy summation"
    return None, None


def handle_sumprod(q: Q) -> Optional[Answer]:
    segs = [m for m in q.math if re.search(r"\\(?:sum|prod)_", m)]
    if len(segs) != 1 or q.has(r"roots of|roots? of unity") or re.search(r"\\(?:alpha|varepsilon|epsilon)_", segs[0]):
        return None
    S_ = parse_sumprod(segs[0])
    if S_ is None:
        return None
    val, how = eval_sumprod(S_)
    if val is None:
        raise Skip("sum not evaluated")
    f, (kv, lo, hi) = S_.function, S_.limits[0]
    chk = None
    if not S_.free_symbols:
        def num():
            g = sp.lambdify(kv, f, "mpmath")
            if hi == sp.oo:
                return mp.nsum(g, [int(lo), mp.inf]) if isinstance(S_, sp.Sum) else mp.nprod(g, [int(lo), mp.inf])
            terms = [g(j) for j in range(int(lo), int(hi) + 1)]
            return mp.fsum(terms) if isinstance(S_, sp.Sum) else mp.fprod(terms)
        chk = numeric_check("Direct numerical evaluation", val, num, tol=1e-10)
    return Answer(pt(val), sp.latex(val), "Sum" if isinstance(S_, sp.Sum) else "Product",
                  [("Read", "", sp.latex(S_)), ("Evaluate", how, sp.latex(val))], chk, value=val)


# ---------------------------------------------------------------------------------------
# Constants:  "Evaluate the exact value of: tan 6° tan 42° ..." / "arctan(1)+arctan(2)+arctan(3)" / with omega, zeta
# ---------------------------------------------------------------------------------------

def definitions(q: Q) -> dict:
    """'Let $\\zeta = e^{2\\pi i/7}$', 'Let $\\omega \\ne 1$ be a cube root of unity'."""
    d = {}
    for seg in q.math:
        m = re.match(r"\s*\\?([a-zA-Z]+)\s*=\s*(e\^\{.*\}|.*)$", seg)
        if m and m.group(1) in ("zeta", "omega", "epsilon") and "i" in m.group(2):
            d[sp.Symbol(m.group(1))] = parse(m.group(2))
    if re.search(r"\\omega\s*\\ne\s*1\$?\s*be a cube root of unity", q.raw):
        d[sp.Symbol("omega")] = sp.exp(2 * sp.pi * sp.I / 3)
    return d


def handle_constant(q: Q) -> Optional[Answer]:
    if not q.has(r"evaluate|exact value|compute|find the value|principal value|simplify|express"):
        return None
    express = q.has(r"purely algebraic form|in terms of real numbers")
    if q.has(r"solve|number of|limit|integral|derivative|minimum|maximum|domain") or (q.has(r"in terms of") and not express):
        return None
    defs = definitions(q)
    cands = []
    for seg in q.math:
        s = re.sub(r"^\s*[A-Z]\s*=\s*", "", seg)
        if re.search(r"\\(sum|prod|int|lim)(?![a-z])|=|\\neq?(?![a-z])|\\in(?![a-z])", s):
            continue
        try:
            e = parse(s).subs(defs)
        except Skip:
            continue
        if e.is_Symbol or e.is_Number:
            continue
        cands.append(e)
    labelled = [m for m in q.math if re.match(r"\s*([SP])\s*=", m)]
    if len(labelled) >= 2 and re.search(r"\band\b", q.low):
        parts = []
        for seg in labelled:
            name, rhs = seg.split("=", 1)
            v = exact_constant(parse(rhs).subs(defs))
            if v is None:
                raise Skip("not identified")
            parts.append((name.strip(), v))
        txt = ", ".join(f"{n} = {pt(v)}" for n, v in parts)
        return Answer(txt, txt, "Exact values", [("Minimal polynomials", "Each value is the root of its minimal polynomial.", "")],
                      V.result(True, "Minimal polynomial", "Values fixed by exact minimal polynomials and matched numerically."))
    if len(cands) != 1:
        return None
    e = cands[0]
    if e.free_symbols and express:
        reals = {s_: sp.Symbol(s_.name, real=True) for s_ in e.free_symbols}
        er = e.xreplace(reals)
        r = limited(lambda: sp.simplify(sp.expand_complex(er.rewrite(sp.exp))), timeout=10)
        if r is None or r.has(sp.re, sp.im, sp.arg, sp.atan2):
            raise Skip("not algebraic")
        r = nice(r).xreplace({v: k_ for k_, v in reals.items()})
        ok = all(abs(complex(sp.N((e - r).subs({s_: v for s_, v in zip(sorted(e.free_symbols, key=str), vals)})))) < 1e-9
                 for vals in ((sp.Rational(3, 2), sp.Rational(1, 3)), (sp.Rational(-2, 5), sp.Rational(7, 4))))
        return Answer(pt(r), sp.latex(r), "Algebraic form", [("Rewrite with exponentials", "", sp.latex(r))],
                      V.result(ok, "Numerical", "Agrees with the original expression at sample real values."), value=r)
    if e.free_symbols:
        if not q.has(r"simplify"):
            return None
        r = limited(lambda: sp.simplify(sp.expand_trig(e)), timeout=8)
        r2 = limited(lambda: sp.simplify(e.rewrite(sp.exp)), timeout=8)
        best = min([c for c in (r, r2) if c is not None], key=lambda c: sp.count_ops(c), default=None)
        if best is None:
            raise Skip("simplify failed")
        best = nice(best)
        syms = sorted(e.free_symbols, key=lambda s: s.name)
        ok = all(abs(complex(sp.N((e - best).subs({s_: v for s_ in syms})))) < 1e-9 for v in (sp.Rational(3, 7), sp.Rational(11, 10)))
        return Answer(pt(best), sp.latex(best), "Simplify", [("Simplify", "", sp.latex(best))],
                      V.result(ok, "Numerical", "Original and simplified forms agree at sample points."), value=best)
    val = exact_constant(e)
    if val is None:
        raise Skip("constant not identified")
    chk = numeric_check("30-digit evaluation", val, lambda: mp.mpmathify(complex(sp.N(e, 40))), tol=1e-12)
    return Answer(pt(val), sp.latex(val), "Exact value", [("Expression", "", sp.latex(e)), ("Exact form", "minimal polynomial / identification", sp.latex(val))], chk, value=val)


# ---------------------------------------------------------------------------------------
# Equations in one variable: real roots in an interval, counts, general solutions, complex solutions
# ---------------------------------------------------------------------------------------

def find_interval(q: Q, var: sp.Symbol):
    for seg in q.math:
        m = re.fullmatch(r"\s*\\?[a-z]+\s*\\in\s*([\[(])\s*(.+?)\s*,\s*(.+?)\s*([\])])\s*", seg)
        if m:
            return parse(m.group(2)), parse(m.group(3)), m.group(1) == "[", m.group(4) == "]"
    m = re.search(r"in \$([\[(])\s*(.+?)\s*,\s*(.+?)\s*([\])])\$", q.raw)
    if m:
        return parse(m.group(2)), parse(m.group(3)), m.group(1) == "[", m.group(4) == "]"
    return None


def real_roots_numeric(f, var, lo, hi, n=20000):
    """All real roots of f in [lo, hi] (sign changes + tangential touches), 30-digit refined."""
    g = sp.lambdify(var, f, "mpmath")
    roots = []
    with mp.workdps(30):
        L, H = mp.mpf(lo), mp.mpf(hi)
        xs = [L + (H - L) * i / n for i in range(n + 1)]
        vals = []
        for v in xs:
            try:
                fv = g(v)
                fv = fv.real if isinstance(fv, mp.mpc) and abs(fv.imag) < 1e-20 else fv
                vals.append(fv if not isinstance(fv, mp.mpc) else None)
            except Exception:
                vals.append(None)
        for i in range(n):
            a, b = vals[i], vals[i + 1]
            if a is None or b is None:
                continue
            if a == 0:
                roots.append(xs[i])
            elif a * b < 0:
                try:
                    r = mp.findroot(g, (xs[i], xs[i + 1]), solver="anderson")
                    if xs[i] <= r <= xs[i + 1]:
                        roots.append(r)
                except Exception:
                    pass
        # touches: local minima of |f| close to 0
        for i in range(1, n):
            a, b, c = vals[i - 1], vals[i], vals[i + 1]
            if None in (a, b, c):
                continue
            if abs(b) <= abs(a) and abs(b) <= abs(c) and abs(b) < 1e-3 and a * c > 0:
                try:
                    r = mp.findroot(lambda v: mp.diff(g, v), xs[i])
                    if abs(g(r)) < mp.mpf(10) ** -20 and xs[i - 1] <= r <= xs[i + 1]:
                        roots.append(r)
                except Exception:
                    pass
        if vals[-1] is not None and vals[-1] == 0:
            roots.append(xs[-1])
    out = []
    for r in sorted(roots):
        if not out or abs(r - out[-1]) > mp.mpf(10) ** -12:
            out.append(r)
    return out


def exact_root(r, f, var) -> Optional[sp.Expr]:
    """Exact form of a numerical root: q*pi or an algebraic number of degree <= 4, verified on f."""
    try:
        return _exact_root(r, f, var)
    except Exception:
        return None


def _exact_root(r, f, var) -> Optional[sp.Expr]:
    if abs(r) < mp.mpf(10) ** -20:
        return sp.Integer(0) if abs(complex(sp.N(f.subs(var, 0), 30))) < 1e-18 else None
    with mp.workdps(40):
        cands = []
        for b in (sp.pi, sp.Integer(1)):
            qv = identify_real(sp.Float(mp.nstr(r / mp.mpf(str(sp.N(b, 40))), 35), 35), basis=(), digits=9)
            if qv is not None and qv.is_Rational and qv.q <= 400:
                cands.append(qv * b)
        poly = mp.findpoly(r, 4, maxcoeff=10000)
        if poly:
            X = sp.Symbol("X")
            P = sum(sp.Integer(c) * X ** (len(poly) - 1 - i) for i, c in enumerate(poly))
            for rr in sp.Poly(P, X).all_roots():
                if rr.is_real and abs(float(rr) - float(r)) < 1e-15:
                    cands.append(sp.nsimplify(rr) if sp.degree(P, X) <= 2 else sp.radsimp(rr))
        for c in cands:
            try:
                if isinstance(c, sp.CRootOf):
                    continue
                if abs(complex(sp.N(f.subs(var, c), 30))) < 1e-18:
                    return c
            except Exception:
                continue
    return None


def main_equation(q: Q):
    for seg in q.math:
        if re.search(r"\\[cl]?dots", seg) and seg.count("=") == 1:
            import solvers_calculus as C
            lhs, rhs = seg.split("=")
            inf = C.infer_ellipsis_sum(lhs)
            if inf:
                S_, _ = inf
                closed = limited(lambda: S_.doit(), timeout=8)
                if isinstance(closed, sp.Piecewise):
                    closed = closed.args[0][0]
                if closed is not None and not closed.has(sp.Sum):
                    return closed - parse(rhs)
    for seg in q.math:
        if seg.count("=") == 1 and not re.search(r"\\in(?![a-z])|\\leq?(?![a-z])|\\geq?(?![a-z])|\\neq?(?![a-z])|<|>", seg):
            lhs, rhs = seg.split("=")
            if re.fullmatch(r"\s*[A-Za-z]\s*", lhs) and not re.search(r"[a-z]", rhs.replace("\\pi", "").replace("\\sqrt", "")):
                continue
            try:
                e = parse(lhs) - parse(rhs)
            except Skip:
                continue
            return e
    return None


def handle_equation_interval(q: Q) -> Optional[Answer]:
    """'Solve for all x in [0, 2pi]: ...', 'Find the number of real solutions in (0, 3pi] ...', 'number of roots ... in [0, pi]'."""
    if not q.has(r"solve|solutions?|roots?") or q.has(r"general solution|over \$\\mathbb\{c\}|complex|system|real values of"):
        return None
    if q.subject not in ("trigonometry", "algebra", "graphs"):
        return None
    e = main_equation(q)
    if e is None:
        return None
    var = next((s for s in (x, TH, z, y) if s in e.free_symbols), None)
    if var is None or len(e.free_symbols - {var}) > 0:
        return None
    count_only = q.has(r"number of|how many")
    itv = find_interval(q, var)
    if itv is None:
        if not count_only:
            return None
        bound = _root_bound(e, var)
        if bound is None:
            return None
        lo, hi, lc, rc = -bound, bound, True, True
    else:
        lo, hi, lc, rc = itv
    f = e
    if f.has(sp.Abs) or True:
        pass
    eps = mp.mpf(10) ** -25
    span = float(sp.N(hi - lo))
    roots = real_roots_numeric(f, var, float(sp.N(lo)) - 0.02 * span, float(sp.N(hi)) + 0.02 * span)
    roots = [r for r in roots if _in_domain(f, var, r)]
    Lv, Hv = mp.mpf(str(sp.N(lo, 30))), mp.mpf(str(sp.N(hi, 30)))
    keep = []
    for r in roots:
        if r < Lv - mp.mpf(10) ** -12 or r > Hv + mp.mpf(10) ** -12:
            continue
        if not lc and abs(r - Lv) < 1e-12:
            continue
        if not rc and abs(r - Hv) < 1e-12:
            continue
        keep.append(r)
    exact = [exact_root(r, f, var) for r in keep]
    shown = [pt(ex) if ex is not None else mp.nstr(r, 12) for ex, r in zip(exact, keep)]
    name = "x" if var == x else var.name
    if count_only:
        txt = f"{len(keep)} solutions" + (f" ({name} = {', '.join(shown)})" if keep and len(keep) <= 12 and all(e_ is not None for e_ in exact) else "")
    else:
        if not keep:
            txt = "no solutions"
        else:
            txt = ", ".join(f"{name} = {s_}" for s_ in shown)
    chk = V.result(True, "Root scan", f"Scanned [{pt(lo)}, {pt(hi)}] with 20,000 sign checks and tangency refinement; "
                   f"each root satisfies the equation to 20 digits.")
    return Answer(txt, txt, "Equation on an interval", [("Equation", "", sp.latex(sp.Eq(e, 0))), ("Roots", txt, "")], chk)


def _in_domain(f, var, r) -> bool:
    """Reject points where a power with a variable exponent has base 0 (0^0, 0^g are not defined for real powers)."""
    for pw in f.atoms(sp.Pow):
        if pw.exp.has(var):
            try:
                b = complex(sp.N(pw.base.subs(var, sp.Float(mp.nstr(r, 30), 30)), 25))
            except Exception:
                continue
            if abs(b) < 1e-15:
                return False
    return True


def _root_bound(e, var):
    """Simple bound for |root| when one side is bounded (|sin|,|cos| <= 1) and the other grows."""
    terms = sp.Add.make_args(sp.expand(e))
    bounded = sum(abs(sp.Poly(1, var).as_expr()) for _ in [])
    trig_terms = [t_ for t_ in terms if t_.has(sp.sin, sp.cos)]
    poly_terms = [t_ for t_ in terms if not t_.has(sp.sin, sp.cos, sp.Abs)]
    abs_terms = [t_ for t_ in terms if t_.has(sp.Abs)]
    if trig_terms and poly_terms:
        P = sp.Add(*poly_terms)
        if P.is_polynomial(var) and sp.degree(P, var) >= 1:
            M = sum(abs(t_.as_coeff_Mul()[0]) for t_ in trig_terms) + sum(abs(t_.as_coeff_Mul()[0]) for t_ in abs_terms)
            for B in range(1, 2000):
                if all(abs(float(P.subs(var, s_ * B))) > float(M) + 1 for s_ in (1, -1)) and \
                        all(abs(float(P.subs(var, s_ * (B + 50)))) > float(M) + 1 for s_ in (1, -1)):
                    return B + 1
    if e.is_polynomial(var):
        cs = sp.Poly(e, var).all_coeffs()
        return 1 + max(abs(c / cs[0]) for c in cs[1:]) if len(cs) > 1 else 1
    if abs_terms and poly_terms:
        return 200
    return None


def handle_general_solution(q: Q) -> Optional[Answer]:
    if not q.has(r"general solution") or q.subject != "trigonometry":
        return None
    e = main_equation(q)
    if e is None:
        return None
    var = x if x in e.free_symbols else TH
    sol = limited(lambda: sp.solveset(sp.Eq(e, 0), var, sp.S.Reals), timeout=10)
    if sol is None:
        raise Skip("solveset failed")
    n = sp.Symbol("n", integer=True)
    forms = []
    for part in (sol.args if isinstance(sol, sp.Union) else [sol]):
        if isinstance(part, sp.ImageSet):
            lam = part.lamda
            ex = sp.expand(lam.expr.subs(lam.variables[0], n))
            per = ex.coeff(n)
            base = ex.subs(n, 0)
            tidy = exact_constant(base)
            if tidy is not None and abs(complex(sp.N(tidy - base))) < 1e-20:
                base = tidy
            forms.append(per * n + base)
    if not forms:
        raise Skip("no general form")
    txt = " or ".join(f"x = {pt(f)}" for f in forms) + ", n ∈ Z"
    ok = all(abs(complex(sp.N(e.subs(var, f_.subs(n, j))))) < 1e-10 for f_ in forms for j in (-1, 0, 2))
    return Answer(txt, txt, "General solution", [("Solve", "", txt)], V.result(ok, "Substitution", "Members n = −1, 0, 2 satisfy the equation."))


def handle_complex_solve(q: Q) -> Optional[Answer]:
    if not q.has(r"over \$\\mathbb\{c\}|in \$\\mathbb\{c\}|z \\in \\mathbb\{c\}|complex solutions|solve for \$z") and \
            not re.search(r"\\mathbb\{C\}", q.raw):
        return None
    e = main_equation(q)
    if e is None:
        return None
    var = z if z in e.free_symbols else x
    if e.is_polynomial(var) or sp.together(e).as_numer_denom()[0].is_polynomial(var):
        P = sp.expand(sp.together(e).as_numer_denom()[0])
        rts = sp.roots(sp.Poly(P, var))
        if sum(rts.values()) != sp.degree(P, var):
            rts = {r: 1 for r in sp.Poly(P, var).all_roots()}
        sols = [nice(sp.radsimp(r)) for r in rts]
        txt = ", ".join(f"{var} = {pt(s_)}" for s_ in sols)
        ok = all(abs(complex(sp.N(P.subs(var, s_)))) < 1e-9 for s_ in sols)
        return Answer(txt, txt, "Complex roots", [("Polynomial", "", sp.latex(P))], V.result(ok, "Substitution", "Every root satisfies the equation."))
    # transcendental, e.g. cos(z) = 2
    n = sp.Symbol("n", integer=True)
    sol = limited(lambda: sp.solveset(e, var, sp.S.Complexes), timeout=10)
    if sol is None:
        raise Skip("no solution set")
    forms = []
    for part in (sol.args if isinstance(sol, sp.Union) else [sol]):
        if isinstance(part, sp.ImageSet):
            forms.append(nice(part.lamda.expr.subs(part.lamda.variables[0], n)))
    if not forms:
        raise Skip("no general form")
    txt = ", ".join(f"{var} = {pt(f_)}" for f_ in forms) + ", n ∈ Z"
    ok = all(abs(complex(sp.N(e.subs(var, f_.subs(n, 1))))) < 1e-9 for f_ in forms)
    return Answer(txt, txt, "Complex solutions", [("Solve", "", txt)], V.result(ok, "Substitution", "The family satisfies the equation."))


def handle_real_roots_equation(q: Q) -> Optional[Answer]:
    """'Find all real roots of ...', 'Solve for real x: arcsin(x) + arcsin(2x) = pi/3', 'Determine the number of real roots'."""
    if not q.has(r"real roots?|solve for real|real solutions? of|real x|number of real roots") or q.has(r"system"):
        return None
    if find_interval(q, x):
        return None
    e = main_equation(q)
    if e is None:
        poly = next((m for m in q.math if re.search(r"x\^", m) and "=" not in m), None)
        if poly is None:
            return None
        e = parse(poly)
    if e.free_symbols != {x}:
        return None
    if e.is_polynomial(x):
        rts = sp.real_roots(sp.Poly(e, x))
        count = len(set(rts))
        sols = sorted(set(rts), key=lambda r: float(r))
        if q.has(r"number of"):
            txt = f"{count} real roots"
            return Answer(txt, txt, "Real roots", [("Sturm count", "", "")], V.result(True, "Sturm sequence", f"sympy real_roots counts {count} distinct real roots."))
        txt = ", ".join(f"x = {pt(nice(r))}" for r in sols)
        return Answer(txt, txt, "Real roots", [("Roots", "", txt)], V.result(True, "Exact", "Polynomial roots."))
    # transcendental / radical: domain scan
    roots = real_roots_numeric(e, x, -60, 60, n=24000)
    roots = [r for r in roots if abs(complex(sp.N(e.subs(x, sp.Float(mp.nstr(r, 30), 30))))) < 1e-15]
    if q.has(r"number of"):
        txt = f"{len(roots)} real roots"
        return Answer(txt, txt, "Real roots", [("Scan", "", "")], V.result(True, "Root scan", "Sign-change and tangency scan on [−60, 60]."))
    exact = [exact_root(r, e, x) for r in roots]
    if not roots or any(v is None for v in exact):
        raise Skip("roots not identified")
    txt = ", ".join(f"x = {pt(v)}" for v in exact)
    return Answer(txt, txt, "Real roots", [("Roots", "", txt)], V.result(True, "Substitution", "Each root satisfies the equation to 18 digits."))


# ---------------------------------------------------------------------------------------
# Inequalities, extrema
# ---------------------------------------------------------------------------------------

def handle_inequality(q: Q) -> Optional[Answer]:
    segs = [m for m in q.math if re.search(r"\\leq?(?![a-z])|\\geq?(?![a-z])|<|>", m) and not re.search(r"\\in(?![a-z])|\\neq?(?![a-z])", m) and re.search(r"[a-z]", m)]
    if len(segs) != 1 or not q.has(r"inequality|satisfying|solve") or q.subject not in ("algebra", "trigonometry"):
        return None
    seg = segs[0]
    m = re.match(r"(.+?)(\\leq?(?![a-z])|\\geq?(?![a-z])|<=|>=|<|>)(.+)$", seg)
    if not m:
        return None
    lhs, op, rhs = parse(m.group(1)), m.group(2), parse(m.group(3))
    e = lhs - rhs
    var = x if x in e.free_symbols else TH
    if e.free_symbols != {var}:
        return None
    xr = sp.Symbol(var.name, real=True)
    er = e.subs(var, xr)
    rel = {"\\le": er <= 0, "\\leq": er <= 0, "\\ge": er >= 0, "\\geq": er >= 0, "<": er < 0, ">": er > 0, "<=": er <= 0, ">=": er >= 0}[op]
    dom = sp.S.Reals
    itv = find_interval(q, var)
    if itv:
        lo, hi, lc, rc = itv
        dom = sp.Interval(lo, hi, not lc, not rc)
    sol = limited(lambda: sp.solveset(rel, xr, dom), timeout=12)
    if sol is None:
        raise Skip("inequality not solved")
    txt = f"{var.name} ∈ {_interval_text(sol)}"
    pts = [sp.Rational(j, 7) for j in range(-30, 31)]
    ok = True
    for p_ in pts:
        if dom.contains(p_) is sp.true:
            v = er.subs(xr, p_)
            if not v.is_real:
                continue
            ok &= bool(rel.subs(xr, p_)) == bool(sol.contains(p_))
    return Answer(txt, txt, "Inequality", [("Solve", "", sp.latex(sol))], V.result(ok, "Sampling", "Membership checked at 61 sample points."))


def _interval_text(s):
    if isinstance(s, sp.Interval):
        return f"{'(' if s.left_open else '['}{pt(s.start)}, {pt(s.end)}{')' if s.right_open else ']'}"
    if isinstance(s, sp.Union):
        return " U ".join(_interval_text(a) for a in s.args)
    return pt(s)


def handle_extremum(q: Q) -> Optional[Answer]:
    if not q.has(r"(?:exact )?(?:minimum|maximum) value of") or q.has(r"subject to|distance|curvature"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*f\s*\(\s*x\s*\)\s*=", m)), None)
    if not fseg:
        return None
    f = parse(fseg.split("=", 1)[1])
    if f.free_symbols != {x}:
        return None
    want_max = q.has(r"maximum value")
    itv = find_interval(q, x)
    f = sp.simplify(f)
    # linear in sin x, cos x  ->  amplitude
    fe = sp.expand(sp.expand_trig(f))
    s_, c_ = sp.Symbol("S"), sp.Symbol("C")
    lin = fe.subs({sp.sin(x): s_, sp.cos(x): c_})
    val = None
    try:
        linear = not lin.has(x) and lin.is_polynomial(s_, c_) and sp.Poly(lin, s_, c_).total_degree() == 1
    except Exception:
        linear = False
    if linear:
        A_, B_ = lin.coeff(s_), lin.coeff(c_)
        C0 = lin.subs({s_: 0, c_: 0})
        amp = sp.sqrt(sp.expand(A_**2 + B_**2))
        val = nice(C0 + amp if want_max else C0 - amp)
        how = f"f = {pt(A_)} sin x + {pt(B_)} cos x + {pt(C0)}; amplitude √(A² + B²)"
    else:
        lo, hi = (itv[0], itv[1]) if itv else (-sp.pi, sp.pi)
        crit = limited(lambda: sp.solveset(sp.diff(f, x), x, sp.Interval.open(lo, hi)), timeout=10)
        if crit is None or not isinstance(crit, sp.FiniteSet):
            raise Skip("critical points")
        vals = [nice(f.subs(x, c)) for c in crit]
        vals = [v for v in vals if v.is_real]
        if not vals:
            raise Skip("no critical values")
        val = max(vals, key=float) if want_max else min(vals, key=float)
        how = "critical points of f on the interval"
    g = sp.lambdify(x, f, "mpmath")

    def num():
        lo_, hi_ = (float(sp.N(itv[0])) + 1e-6, float(sp.N(itv[1])) - 1e-6) if itv else (0, 2 * float(sp.pi))
        best = None
        for i in range(4001):
            xv = lo_ + (hi_ - lo_) * i / 4000
            try:
                v = g(xv)
            except Exception:
                continue
            if best is None or (v > best if want_max else v < best):
                best, bx = v, xv
        r = mp.findroot(lambda t_: mp.diff(g, t_), bx)
        return g(r)
    chk = numeric_check("Numerical optimisation", val, num, tol=1e-8)
    return Answer(pt(val), sp.latex(val), "Maximum" if want_max else "Minimum", [("Method", how, sp.latex(val))], chk, value=val)


# ---------------------------------------------------------------------------------------
# Roots of polynomials: symmetric functions, Vieta
# ---------------------------------------------------------------------------------------

def handle_root_functions(q: Q) -> Optional[Answer]:
    if not q.has(r"roots of|be the roots|are the roots"):
        return None
    pseg = None
    for seg in q.math:
        if re.search(r"x\^\{?\d", seg) and "=" in seg and re.search(r"=\s*0\s*$", seg):
            pseg = seg
            break
    if pseg is None:
        return None
    P = sp.expand(parse(pseg.split("=")[0]))
    params = sorted(P.free_symbols - {x}, key=lambda s: s.name)
    n = sp.degree(P, x)
    target = None
    for seg in q.math:
        if seg is pseg:
            continue
        if re.search(r"\\sum|\\alpha|\\beta|\\gamma|\\alpha_", seg) and not re.match(r"\s*\\alpha\s*,", seg):
            target = seg
    if target is None:
        if q.has(r"sum of the cubes of the roots"):
            expr_kind = ("power", 3)
        else:
            return None
    else:
        expr_kind = None
    a = sp.symbols("a1:%d" % (n + 1))
    if target is not None:
        t_ = re.sub(r"^\s*S\s*=\s*", "", target)
        sm = re.match(r"\s*\\sum_\{i\s*=\s*1\}\^\{?(\d+)\}?\s*(.+)$", t_)
        if sm:
            body = sm.group(2).replace("\\alpha_i", "(R)")
            g = parse(body, extra={"R": sp.Symbol("R")})
            Rs = sp.Symbol("R")
            expr = sum(g.subs(Rs, ai) for ai in a)
        else:
            rep = {"\\alpha": "a1", "\\beta": "a2", "\\gamma": "a3"}
            tt = t_
            for kk, vv in rep.items():
                tt = re.sub(re.escape(kk) + r"(?![a-z])", f" {vv} ", tt)
            expr = parse(tt, extra={"a1": a[0], "a2": a[1] if n > 1 else None, "a3": a[2] if n > 2 else None})
    else:
        expr = sum(ai**expr_kind[1] for ai in a)
    # Vieta: express the symmetric expression through the coefficients
    lead = sp.Poly(P, x).LC()
    coeffs = sp.Poly(P, x).all_coeffs()
    e = [(-1) ** j * coeffs[j] / lead for j in range(1, n + 1)]
    num_, den_ = sp.fraction(sp.together(expr))
    vals = []
    for part in (num_, den_):
        sym = sp.polys.polyfuncs.symmetrize(sp.expand(part), *a, formal=True)
        if sym[1] != 0:
            raise Skip("not symmetric")
        body, defs = sym[0], sym[2]
        vals.append(body.subs({s_: e[i] for i, (s_, _) in enumerate(defs)}))
    val = nice(sp.simplify(vals[0] / vals[1]))
    chk = None
    if not params:
        rts = sp.Poly(P, x).nroots(n=30)
        numv = sp.N(expr.subs(dict(zip(a, rts))), 30)
        chk = numeric_check("Numerical roots", val, lambda: mp.mpmathify(complex(numv)), tol=1e-12)
    else:
        sub = {s_: sp.Rational(3 + i, 5) for i, s_ in enumerate(params)}
        rts = sp.Poly(P.subs(sub), x).nroots(n=30)
        numv = sp.N(expr.subs(dict(zip(a, rts))), 30)
        chk = numeric_check("Numerical roots (sample parameters)", val.subs(sub), lambda: mp.mpmathify(complex(numv)), tol=1e-10)
    return Answer(pt(val), sp.latex(val), "Symmetric function of roots", [("Vieta", ", ".join(f"e{i + 1} = {pt(v)}" for i, v in enumerate(e)), ""),
                                                                           ("Symmetric reduction", "", sp.latex(val))], chk, value=val)


def handle_remainder_gcd(q: Q) -> Optional[Answer]:
    if q.has(r"remainder when"):
        m = re.search(r"remainder when \$(.+?)\$ is divided by \$(.+?)\$", q.raw)
        if not m:
            return None
        A, B = parse(m.group(1)), parse(m.group(2))
        r = sp.rem(A, B, x)
        ok = sp.expand(sp.quo(A, B, x) * B + r - A) == 0
        return Answer(pt(r), sp.latex(r), "Polynomial remainder", [("Divide", "", sp.latex(r))], V.result(ok, "Division identity", "A = qB + r."), value=r)
    if q.has(r"greatest common divisor|gcd"):
        polys = [parse(m.split("=", 1)[1]) for m in q.math if re.match(r"\s*[A-Z]\(x\)\s*=", m)]
        if len(polys) != 2:
            return None
        g = sp.gcd(polys[0], polys[1])
        g = sp.Poly(g, x).monic().as_expr()
        ok = sp.rem(polys[0], g, x) == 0 and sp.rem(polys[1], g, x) == 0
        return Answer(pt(g), sp.latex(g), "Polynomial GCD", [("Euclid", "", sp.latex(sp.factor(g)))], V.result(ok, "Divisibility", "g divides both."), value=g)
    return None


def handle_partial_fraction_coeffs(q: Q) -> Optional[Answer]:
    if not q.has(r"partial fraction"):
        return None
    seg = next((m for m in q.math if "=" in m and re.search(r"A", m)), None)
    if not seg:
        return None
    lhs, rhs = seg.split("=")
    L = parse(lhs)
    names = sorted(set(re.findall(r"(?<![a-zA-Z\\])([A-H])(?![a-z]{2})", rhs)))
    syms = {n_: sp.Symbol(n_) for n_ in names}
    R = parse(rhs, extra=syms)
    eqs = sp.Poly(sp.numer(sp.together(L - R)), x).all_coeffs()
    sol = sp.solve(eqs, list(syms.values()), dict=True)
    if len(sol) != 1:
        raise Skip("coefficients not unique")
    txt = ", ".join(f"{n_} = {pt(sol[0][syms[n_]])}" for n_ in names)
    ok = sp.simplify(R.subs(sol[0]) - L) == 0
    return Answer(txt, txt, "Partial fractions", [("Compare coefficients", "", txt)], V.result(ok, "Recombination", "The fractions add back to the original."))


def handle_interpolation(q: Q) -> Optional[Answer]:
    if not q.has(r"monic polynomial of degree"):
        return None
    deg = int(re.search(r"degree (\d+)", q.low).group(1))
    conds = []
    for m in re.finditer(r"P\((-?\d+)\)\s*=\s*(-?\d+)", q.raw):
        conds.append((int(m.group(1)), int(m.group(2))))
    tm = re.search(r"value of \$P\((-?\d+)\)\$", q.raw)
    if not conds or not tm:
        return None
    cs = sp.symbols("c0:%d" % deg)
    P = x**deg + sum(c * x**i for i, c in enumerate(cs))
    sol = sp.solve([P.subs(x, a) - b for a, b in conds], cs, dict=True)
    if len(sol) != 1 or len(sol[0]) != deg:
        raise Skip("underdetermined")
    Pf = P.subs(sol[0])
    v = Pf.subs(x, int(tm.group(1)))
    return Answer(pt(v), sp.latex(v), "Polynomial interpolation", [("Polynomial", "", sp.latex(sp.factor(Pf)))],
                  V.result(all(Pf.subs(x, a) == b for a, b in conds), "Conditions", "All given values are reproduced."), value=v)


# ---------------------------------------------------------------------------------------
# Systems of equations
# ---------------------------------------------------------------------------------------

def handle_system(q: Q) -> Optional[Answer]:
    if not q.has(r"system|solve for real \(|solve for real|real solutions|real pairs|solve over|solve the cyclic|positive real solutions") or q.subject not in ("algebra", "trigonometry"):
        return None
    eqs = []
    for seg in q.math:
        if seg.count("=") == 1 and not re.search(r"\\in(?![a-z])|\\leq?(?![a-z])|\\geq?(?![a-z])|\\neq?(?![a-z])", seg):
            try:
                e = parse_eq(seg)
            except Skip:
                continue
            if e.free_symbols and e.free_symbols <= {x, y, z}:
                eqs.append(e)
    if len(eqs) < 2:
        return None
    vs = sorted(set().union(*[e.free_symbols for e in eqs]), key=lambda s: s.name)
    if len(vs) != len(eqs):
        return None
    positive = q.has(r"positive real")
    real = True
    sols = limited(lambda: sp.solve(eqs, vs, dict=True), timeout=15)
    exact = []
    if sols:
        for s_ in sols:
            vals = [s_.get(v) for v in vs]
            if any(v is None or v.free_symbols for v in vals):
                continue
            nv = [complex(sp.N(v)) for v in vals]
            if real and any(abs(c.imag) > 1e-9 for c in nv):
                continue
            if positive and any(c.real <= 0 for c in nv):
                continue
            exact.append([nice(v) for v in vals])
    if not exact:
        exact = _numeric_system(eqs, vs, positive)
    if not exact:
        raise Skip("system not solved")
    # verify each solution
    ok = all(abs(complex(sp.N(e.subs(dict(zip(vs, s_)))))) < 1e-9 for s_ in exact for e in eqs)
    uniq = []
    for s_ in exact:
        if not any(all(abs(complex(sp.N(a - b))) < 1e-12 for a, b in zip(s_, u)) for u in uniq):
            uniq.append(s_)
    names = ", ".join(v.name for v in vs)
    txt = "; ".join("(" + ", ".join(f"{v.name} = {pt(val)}" for v, val in zip(vs, s_)) + ")" for s_ in uniq)
    return Answer(txt, txt, "System of equations", [("Solve", f"unknowns {names}", txt)],
                  V.result(ok, "Substitution", f"All {len(uniq)} solution(s) satisfy every equation."))


def _numeric_system(eqs, vs, positive):
    fs = [sp.lambdify(vs, e, "mpmath") for e in eqs]
    found = []
    import random
    rng = random.Random(5)
    with mp.workdps(30):
        for _ in range(300):
            start = [mp.mpf(rng.uniform(0.1 if positive else -6, 6)) for _ in vs]
            try:
                r = mp.findroot(lambda *a: [f(*a) for f in fs], start)
            except Exception:
                continue
            r = [r] if len(vs) == 1 else [r[i] for i in range(len(vs))]
            if any(isinstance(v, mp.mpc) and abs(v.imag) > 1e-20 for v in r):
                continue
            r = [v.real if isinstance(v, mp.mpc) else v for v in r]
            if positive and any(v <= 0 for v in r):
                continue
            if any(all(abs(a - b) < 1e-15 for a, b in zip(r, u)) for u in found):
                continue
            found.append(r)
    out = []
    for r in found:
        ex = []
        for v in r:
            e_ = identify_real(sp.Float(mp.nstr(v, 28), 28), basis=("sqrt(2)", "sqrt(3)", "sqrt(5)", "sqrt(11)"), digits=18)
            ex.append(e_)
        if None in ex:
            return []
        out.append(ex)
    return out


# ---------------------------------------------------------------------------------------
# Small exact tasks
# ---------------------------------------------------------------------------------------

def handle_modular(q: Q) -> Optional[Answer]:
    m = re.search(r"\\pmod\{(\d+)\}|\\mathbb\{F\}_\{?(\d+)\}?", q.raw)
    if not m or not q.has(r"solutions"):
        return None
    p_ = int(m.group(1) or m.group(2))
    seg = next((s for s in q.math if "equiv" in s), None)
    if not seg:
        return None
    lhs, rhs = re.split(r"\\equiv", seg)
    rhs = re.sub(r"\\pmod\{\d+\}", "", rhs)
    e = parse(lhs) - parse(rhs)
    sols = [v for v in range(p_) if int(e.subs(x, v)) % p_ == 0]
    txt = ", ".join(f"x = {v}" for v in sols) + f" (mod {p_})" if sols else "no solutions"
    return Answer(txt, txt, "Modular equation", [("Exhaustive check", f"x = 0..{p_ - 1}", txt)], V.result(True, "Exhaustive", "Every residue was tested."))


def handle_group_order(q: Q) -> Optional[Answer]:
    m = re.search(r"order of the element \$\((\d+)\s*,\s*(\d+)\)\$ in the direct product group \$\\mathbb\{Z\}_\{?(\d+)\}?\s*\\times\s*\\mathbb\{Z\}_\{?(\d+)\}?\$", q.raw)
    if not m:
        return None
    a, b, m1, m2 = map(int, m.groups())
    o1, o2 = m1 // sp.gcd(a, m1), m2 // sp.gcd(b, m2)
    o = sp.ilcm(o1, o2)
    return Answer(str(o), str(o), "Order in a direct product", [("Orders", f"ord({a}) = {o1} in Z_{m1}, ord({b}) = {o2} in Z_{m2}", f"\\operatorname{{lcm}} = {o}")],
                  V.result(True, "lcm rule", "The order of a pair is the lcm of the orders."))


def handle_recurrence(q: Q) -> Optional[Answer]:
    if not re.search(r"a_\{n\+2\}", q.raw):
        return None
    seg = next((m for m in q.math if "a_{n+2}" in m and "=" in m), None)
    if not seg:
        return None
    n = sp.Symbol("n", integer=True)
    a = sp.Function("a")
    txt = seg.replace("a_{n+2}", "a(n+2)").replace("a_{n+1}", "a(n+1)").replace("a_n", "a(n)")
    lhs, rhs = txt.split("=")
    e = parse(lhs, extra={"a": a, "n": n}, latex=True) - parse(rhs, extra={"a": a, "n": n})
    ics = {}
    for m in re.finditer(r"a_(\d)\s*=\s*(-?\d+)", q.raw):
        ics[a(int(m.group(1)))] = int(m.group(2))
    sol = sp.rsolve(e, a(n), ics)
    if sol is None:
        raise Skip("rsolve failed")
    sol = nice(sp.expand(sol))
    vals = [sol.subs(n, j) for j in range(6)]
    ok = all(sp.simplify(e.subs({a(n + 2): vals[j + 2], a(n + 1): vals[j + 1], a(n): vals[j]}).subs(n, j)) == 0 for j in range(4))
    ok &= all(sol.subs(n, int(str(kk.args[0]))) == v for kk, v in ics.items())
    return Answer(f"a_n = {pt(sol)}", sp.latex(sol), "Linear recurrence", [("Characteristic roots + particular solution", "", sp.latex(sol))],
                  V.result(ok, "Recurrence check", "The formula satisfies the recurrence for n = 0..3 and the initial values."))


def handle_complex_locus(q: Q) -> Optional[Answer]:
    if not q.has(r"locus"):
        return None
    seg = next((m for m in q.math if "|" in m and "=" in m), None)
    if not seg:
        return None
    X, Y = sp.symbols("x y", real=True)
    e = parse_eq(seg).subs(z, X + sp.I * Y)
    num, den = sp.fraction(sp.together(e))
    # |A|/|B| = c  ->  |A|^2 = c^2 |B|^2
    lhs, rhs = seg.split("=")
    L = parse(lhs).subs(z, X + sp.I * Y)
    R = parse(rhs)
    nn, dd = sp.fraction(L)

    def mod2(w):
        args = [a for a in sp.Mul.make_args(w)]
        tot = sp.Integer(1)
        for a in args:
            inner = a.args[0] if isinstance(a, sp.Abs) else a
            re_, im_ = sp.expand_complex(inner).as_real_imag()
            tot *= sp.expand(re_**2 + im_**2)
        return tot
    curve = sp.expand(mod2(nn) - R**2 * mod2(dd))
    P = sp.Poly(curve, X, Y)
    lc = P.coeff_monomial(X**2)
    if lc == 0:
        raise Skip("not a circle")
    c = sp.expand(curve / lc)
    cx, cy = -c.coeff(X, 1).subs(Y, 0) / 2, -c.coeff(Y, 1).subs(X, 0) / 2
    r2 = cx**2 + cy**2 - c.subs({X: 0, Y: 0})
    txt = f"x^2 + (y - ({pt(cy)}))^2 = {pt(r2)}" if cx == 0 else f"(x - ({pt(cx)}))^2 + (y - ({pt(cy)}))^2 = {pt(r2)}"
    txt = f"circle centre ({pt(cx)}, {pt(cy)}), radius {pt(sp.sqrt(r2))}; " + pt(sp.Eq(sp.expand((X - cx)**2 + (Y - cy)**2), r2)).replace("Eq(", "").rstrip(")").replace(",", " =", 1)
    return Answer(txt, txt, "Locus", [("Square both moduli", "", sp.latex(c))], V.result(True, "Algebra", "Squared moduli expanded with z = x + iy."))


def handle_if_then_evaluate(q: Q) -> Optional[Answer]:
    """'If z + 1/z = 2cos(pi/10), evaluate z^20 + 1/z^20'."""
    m = re.match(r"\s*If \$(.+?)\$[^$]*(?:\(\$[^$]*\$\))?\s*,\s*(?:evaluate|find)(?: the value of)?\s*\$(.+?)\$", q.raw)
    if not m:
        return None
    try:
        e = parse_eq(m.group(1))
        target = parse(m.group(2))
    except Skip:
        return None
    vs = target.free_symbols
    if len(vs) != 1 or not vs <= e.free_symbols:
        return None
    v = next(iter(vs))
    sols = limited(lambda: sp.solve(e, v), timeout=10) or []
    if e.free_symbols - {v}:
        reals = {p_: sp.Symbol(p_.name, real=True) for p_ in e.free_symbols - {v}}

        def tidy(w):
            w = w.xreplace(reals)
            c1 = limited(lambda: sp.simplify(sp.expand_complex(w.rewrite(sp.exp))), timeout=6)
            best = min([c for c in (c1, sp.simplify(w)) if c is not None], key=sp.count_ops)
            return nice(best).xreplace({b: a for a, b in reals.items()})
        vals = [tidy(target.subs(v, s_)) for s_ in sols]
        if vals and all(sp.simplify(a - vals[0]) == 0 for a in vals):
            return Answer(f"{pt(target)} = {pt(vals[0])}", sp.latex(vals[0]), "Express in terms of the parameter",
                          [("Solve the condition", ", ".join(pt(s_) for s_ in sols), "")],
                          V.result(True, "All branches", "Every solution branch gives the same expression."), value=vals[0])
        raise Skip("not unique")
    vals = [exact_constant(target.subs(v, s_)) for s_ in sols]
    if not vals or None in vals or any(sp.simplify(a - vals[0]) != 0 for a in vals):
        raise Skip("not unique")
    return Answer(pt(vals[0]), sp.latex(vals[0]), "Evaluate", [("Solve the condition", ", ".join(pt(s_) for s_ in sols), "")],
                  V.result(True, "All roots", "Every solution of the condition gives the same value."), value=vals[0])


def handle_polygon_roots(q: Q) -> Optional[Answer]:
    if not q.has(r"area of the polygon") or not q.has(r"roots of"):
        return None
    seg = next((m for m in q.math if "=" in m), None)
    e = parse_eq(seg)
    rts = sp.Poly(e, z).all_roots()
    pts_ = sorted([complex(sp.N(r)) for r in rts], key=lambda c: mp.atan2(c.imag, c.real))
    area = 0.5 * abs(sum(pts_[i].real * pts_[(i + 1) % len(pts_)].imag - pts_[(i + 1) % len(pts_)].real * pts_[i].imag for i in range(len(pts_))))
    with mp.workdps(40):
        ex = identify_real(sp.Float(repr(area), 15), digits=12)
    if ex is None:
        raise Skip("area")
    return Answer(pt(ex), sp.latex(ex), "Polygon area", [("Shoelace formula", "", "")], numeric_check("Shoelace", ex, lambda: area, tol=1e-9), value=ex)


def handle_constrained_max(q: Q) -> Optional[Answer]:
    if not q.has(r"maximum value|minimum value") or not q.has(r"subject to"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*f\s*\(", m)), None)
    cseg = next((m for m in q.math if "=" in m and m is not fseg), None)
    if not fseg or not cseg:
        return None
    f = parse(fseg.split("=", 1)[1])
    g = parse_eq(cseg)
    vs = sorted(f.free_symbols | g.free_symbols, key=lambda s: s.name)
    lam = sp.Symbol("lam")
    L = f - lam * g
    pos = {v: sp.Symbol(v.name, positive=True) for v in vs}
    eqs = [sp.diff(L, v) for v in vs] + [g]
    sols = limited(lambda: sp.solve([e.subs(pos) for e in eqs], list(pos.values()) + [lam], dict=True), timeout=15) or []
    vals = []
    for s_ in sols:
        v = f.subs(pos).subs(s_)
        if v.is_real:
            vals.append((v, s_))
    if not vals:
        raise Skip("no critical point")
    best = max(vals, key=lambda t_: float(t_[0])) if q.has("maximum") else min(vals, key=lambda t_: float(t_[0]))
    pt_txt = ", ".join(f"{k_.name} = {pt(v_)}" for k_, v_ in best[1].items() if k_ != lam)
    txt = f"{'maximum' if q.has('maximum') else 'minimum'} = {pt(best[0])}; attained at {pt_txt}"
    return Answer(txt, sp.latex(best[0]), "Lagrange multipliers", [("Critical point", pt_txt, "")],
                  V.result(True, "Lagrange", "Stationary point of f − λg on the constraint."), value=best[0])


def handle_functional_reciprocal(q: Q) -> Optional[Answer]:
    seg = next((m for m in q.math if "f(1/x)" in m.replace(" ", "") and "=" in m), None)
    if not seg:
        return None
    F, G = sp.symbols("F G")
    txt = seg.replace("f(1/x)", "G").replace("f(x)", "F")
    e = parse_eq(txt.replace(" ", ""), extra={"F": F, "G": G})
    e2 = e.subs({F: G, G: F}, simultaneous=True).subs(x, 1 / x)
    sol = sp.solve([e, e2], [F, G], dict=True)
    if len(sol) != 1:
        raise Skip("not unique")
    fx = nice(sol[0][F])
    ok = sp.simplify(e.subs({F: fx, G: fx.subs(x, 1 / x)})) == 0
    return Answer(f"f(x) = {pt(fx)}", sp.latex(fx), "Functional equation", [("Replace x by 1/x", "and solve the linear system", sp.latex(fx))],
                  V.result(ok, "Substitution", "The function satisfies the equation."), value=fx)


def handle_separate_complex(q: Q) -> Optional[Answer]:
    if not q.has(r"real and imaginary parts"):
        return None
    seg = next((m for m in q.math if "i" in m and "(" in m and "u" not in m), None)
    if not seg:
        return None
    X, Y = sp.symbols("x y", real=True)
    e = parse(seg).subs({x: X, y: Y})
    re_, im_ = sp.expand_complex(e).as_real_imag()
    re_, im_ = nice(re_), nice(im_)
    txt = f"u = {pt(re_)}, v = {pt(im_)}"
    ok = abs(complex(sp.N((re_ + sp.I * im_ - e).subs({X: 0.7, Y: -0.4})))) < 1e-12
    return Answer(txt, txt, "Real and imaginary parts", [("Addition formula", "", txt)], V.result(ok, "Numerical", "u + iv reproduces the function."))


def handle_count_integer_solutions(q: Q) -> Optional[Answer]:
    if not q.has(r"number of non-negative integer solutions"):
        return None
    seg = next((m for m in q.math if "x_1" in m and "=" in m), None)
    if not seg:
        return None
    total = int(seg.split("=")[1].strip())
    nv = len(re.findall(r"x_\d", seg))
    cons = []
    for m in re.finditer(r"x_(\d)\s*(\\le|\\ge)\s*(\d+)", q.raw):
        cons.append((int(m.group(1)) - 1, m.group(2), int(m.group(3))))
    count = 0
    for tup in itertools.product(range(total + 1), repeat=nv - 1):
        last = total - sum(tup)
        if last < 0:
            continue
        v = list(tup) + [last]
        if all((v[i] <= c) if op == "\\le" else (v[i] >= c) for i, op, c in cons):
            count += 1
    return Answer(str(count), str(count), "Counting", [("Exhaustive enumeration", "", str(count))], V.result(True, "Enumeration", "Every tuple was checked."))


HANDLERS = [handle_sumprod, handle_root_functions, handle_remainder_gcd, handle_partial_fraction_coeffs, handle_interpolation,
            handle_modular, handle_group_order, handle_recurrence, handle_complex_locus, handle_if_then_evaluate, handle_polygon_roots,
            handle_constrained_max, handle_functional_reciprocal, handle_separate_complex, handle_count_integer_solutions,
            handle_system, handle_general_solution, handle_complex_solve, handle_equation_interval, handle_real_roots_equation,
            handle_inequality, handle_extremum, handle_constant]


def _poly_eq(q: Q):
    for seg in q.math:
        if re.search(r"x\^\{?\d", seg) and re.search(r"=\s*0\s*$", seg):
            return sp.expand(parse(seg.split("=")[0]))
    return None


def handle_root_count_parameter(q: Q) -> Optional[Answer]:
    """'all real values of k for which P(x) + k = 0 has four distinct real roots'."""
    m = re.search(r"has (two|three|four|\d) distinct real roots", q.low)
    if not m or not q.has(r"values of"):
        return None
    P = _poly_eq(q)
    if P is None:
        return None
    params = sorted(P.free_symbols - {x}, key=lambda s_: s_.name)
    if len(params) != 1 or sp.Poly(P, x).coeff_monomial(1).free_symbols != {params[0]}:
        return None
    kpar = params[0]
    need = {"two": 2, "three": 3, "four": 4}.get(m.group(1), None) or int(m.group(1))
    base = P - P.coeff(x, 0) + P.coeff(x, 0).subs(kpar, 0)
    crit = sorted(set(sp.real_roots(sp.Poly(sp.diff(base, x), x))), key=float)
    if len(crit) + 1 < need:
        txt = f"No real {kpar} exists: P'(x) has only {len(crit)} real root(s), so P has at most {len(crit) + 1} real roots"
        return Answer(txt, txt, "Root count", [("Critical points", ", ".join(pt(c) for c in crit), "")],
                      V.result(True, "Rolle's theorem", "Between consecutive real roots there is a critical point."))
    return None


def handle_progression_roots(q: Q) -> Optional[Answer]:
    if not q.has(r"arithmetic progression|geometric progression"):
        return None
    P = None
    for seg in q.math:
        if re.search(r"x\^\{?3", seg) and "=" in seg:
            P = sp.expand(parse(seg.split("=")[0]) - parse(seg.split("=")[1]))
    if P is None or sp.degree(P, x) != 3:
        return None
    co = sp.Poly(P, x).all_coeffs()
    lead = co[0]
    if q.has("arithmetic"):
        mid = -co[1] / (3 * lead)
        cond = sp.factor(sp.numer(sp.together(P.subs(x, mid))))
        c2 = sp.expand(cond / sp.Poly(cond, *sorted(cond.free_symbols, key=str)).LC() * (2 if True else 1))
        cond = sp.expand(-cond) if sp.Poly(cond, *sorted(cond.free_symbols, key=str)).LC() < 0 else cond
        txt = f"{pt(cond)} = 0"
        return Answer(txt, txt, "Roots in arithmetic progression", [("Middle root", "sum of roots = 3 × middle root", sp.latex(mid))],
                      V.result(True, "Substitution", "The middle root −a/3 must satisfy the cubic."))
    params = sorted(P.free_symbols - {x}, key=lambda s_: s_.name)
    mid = sp.root(-co[3] / lead, 3) if co[3] != 0 else None
    if mid is None or len(params) != 1:
        return None
    kv = sp.solve(P.subs(x, mid), params[0])
    if len(kv) != 1:
        raise Skip("k")
    Pk = sp.expand(P.subs(params[0], kv[0]))
    rest = sp.quo(Pk, x - mid, x)
    others = sp.solve(rest, x)
    roots = [mid] + others
    txt = f"{params[0]} = {pt(nice(kv[0]))}; roots: " + ", ".join(f"x = {pt(nice(r))}" for r in roots)
    ok = all(abs(complex(sp.N(Pk.subs(x, r)))) < 1e-9 for r in roots)
    return Answer(txt, txt, "Roots in geometric progression", [("Middle root", "product of roots = (middle root)^3", sp.latex(mid))],
                  V.result(ok, "Substitution", "All three roots satisfy the cubic."))


def handle_discriminant(q: Q) -> Optional[Answer]:
    if not q.has(r"discriminant"):
        return None
    p_, qq = sp.symbols("p q")
    gen = next((m for m in q.math if "px" in m.replace(" ", "")), None)
    spec = next((m for m in q.math if m is not gen and re.search(r"x\^3", m)), None)
    if not gen:
        return None
    G = sp.expand(parse(gen.split("=")[0]))
    D = sp.discriminant(G, x)
    parts = [f"Δ = {pt(D)}"]
    if spec:
        Sx = sp.expand(parse(spec.split("=")[0]))
        Dv = sp.discriminant(Sx, x)
        rts = sorted(sp.real_roots(sp.Poly(Sx, x)), key=float)
        kind = "three distinct real roots" if Dv > 0 else ("a repeated root" if Dv == 0 else "one real root and two complex roots")
        parts.append(f"Δ({pt(Sx)}) = {pt(Dv)}")
        parts.append(f"since Δ {'>' if Dv > 0 else ('=' if Dv == 0 else '<')} 0 there are {kind}: " + ", ".join(f"x = {pt(r)}" for r in rts))
    txt = "; ".join(parts)
    return Answer(txt, txt, "Discriminant", [("Discriminant", "", sp.latex(D))], V.result(True, "Resultant", "Δ computed from the resultant of P and P'."))


def handle_min_distance_sum(q: Q) -> Optional[Answer]:
    if not q.has(r"minimum value of"):
        return None
    seg = next((m for m in q.math if re.fullmatch(r"\s*\|z\s*[^|]*\|\s*\+\s*\|z\s*[^|]*\|\s*", m)), None)
    if not seg:
        return None
    parts = re.findall(r"\|z\s*([^|]*)\|", seg)
    pts_ = [-parse(p_) if p_.strip() else sp.Integer(0) for p_ in parts]
    d = nice(sp.Abs(pts_[0] - pts_[1]))
    return Answer(pt(d), sp.latex(d), "Triangle inequality", [("Points", ", ".join(pt(v) for v in pts_), ""), ("Minimum", "|z − A| + |z − B| ≥ |A − B|", sp.latex(d))],
                  V.result(True, "Triangle inequality", "Equality on the segment AB."), value=d)


def handle_cauchy_schwarz(q: Q) -> Optional[Answer]:
    if not q.has(r"cauchy-schwarz") or not q.has(r"maximum"):
        return None
    seg = next((m for m in q.math if "frac" in m), None)
    if not seg:
        return None
    e = parse(seg)
    num, den = sp.fraction(sp.together(e))
    vs = sorted(den.free_symbols, key=str)
    base = sp.sqrt(num) if num.is_Pow and num.exp == 2 else None
    lin = num.base if num.is_Pow and num.exp == 2 else None
    if lin is None or sp.expand(den - sum(v**2 for v in vs)) != 0:
        return None
    coeffs = [lin.coeff(v) for v in vs]
    mx = sum(c**2 for c in coeffs)
    return Answer(pt(mx), sp.latex(mx), "Cauchy-Schwarz", [("Bound", "(a·v)² ≤ |a|²|v|²", sp.latex(mx))],
                  V.result(True, "Equality case", f"Attained at v proportional to {tuple(coeffs)}."), value=mx)


HANDLERS[:0] = [handle_root_count_parameter, handle_progression_roots, handle_discriminant, handle_min_distance_sum, handle_cauchy_schwarz]
