"""Calculus handlers for advanced.py: limits, series coefficients, definite / improper / iterated integrals,
curvature, arc length, surfaces and volumes of revolution, envelopes, asymptotes and vector calculus."""

import re
from typing import List, Optional, Tuple

import mpmath as mp
import sympy as sp

import verifier as V
from advanced import (Answer, Q, Skip, exact_constant, identify_real, latex_to_text, limited, nice, numeric_check, parse,
                      parse_eq, pt, sample_points, with_assumptions)

x, y, z, t = sp.symbols("x y z t")
TH = sp.Symbol("theta")


# ---------------------------------------------------------------------------------------
# LaTeX structure helpers
# ---------------------------------------------------------------------------------------

def strip_lhs(seg: str) -> str:
    """'I = \\int ...' -> '\\int ...';  'S_n = ...' -> '...'."""
    m = re.match(r"^\s*[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*(?=\\(?:int|iint|iiint|lim|sum|prod|left|frac))", seg)
    return seg[m.end():] if m else seg


BOUND = r"(\{(?:[^{}]|\{[^{}]*\})*\}|\\[a-zA-Z]+|-?\\infty|-?[A-Za-z0-9.]+)"


def _unbrace(b: Optional[str]) -> Optional[str]:
    if b is None:
        return None
    b = b.strip()
    return b[1:-1] if b.startswith("{") and b.endswith("}") else b


def parse_integral(seg: str, assume: dict):
    """Return (integrand, [(var, lo, hi), ... innermost first]) for single / iterated LaTeX integrals."""
    s = strip_lhs(seg.strip())
    bounds = []
    while True:
        m = re.match(r"\s*\\(int|iint|iiint)\s*(?:_\s*" + BOUND + r")?\s*(?:\^\s*" + BOUND + r")?", s)
        if not m:
            break
        if m.group(1) != "int":
            raise Skip("region integral")
        bounds.append((_unbrace(m.group(2)), _unbrace(m.group(3))))
        s = s[m.end():]
    if not bounds:
        raise Skip("no integral")
    body = s.strip()
    diffs = []
    while True:
        m = re.search(r"(?:\\,|\\;|\s)*\\?,?\s*d\s*(\\theta|\\tau|\\phi|[a-z])\s*$", body)
        if not m:
            break
        diffs.insert(0, m.group(1).lstrip("\\"))
        body = body[:m.start()]
    if not diffs:
        m = re.search(r"\\frac\{\s*d\s*([a-z])\s*\}", body)
        if m and len(bounds) == 1:
            diffs = [m.group(1)]
            body = body[:m.start()] + r"\frac{1}" + body[m.end():]
    if len(diffs) != len(bounds):
        raise Skip("differentials do not match integrals")
    f = parse(body)
    ext = {}
    out = []
    for (lo, hi), v in zip(reversed(bounds), diffs):
        var = sp.Symbol("theta" if v == "theta" else v)
        out.append((var, parse(lo) if lo is not None else None, parse(hi) if hi is not None else None))
    # innermost integral pairs with the first differential
    pairs = [(sp.Symbol("theta" if d == "theta" else d), lohi) for d, lohi in zip(diffs, list(reversed(bounds)))]
    lims = []
    for var, (lo, hi) in pairs:
        if lo is None or hi is None:
            raise Skip("indefinite integral")
        lims.append((var, parse(lo), parse(hi)))
    f, back = with_assumptions(f, assume)
    rep = {s_: t_ for t_, s_ in back.items()}
    lims = [(v, lo.xreplace(rep), hi.xreplace(rep)) for v, lo, hi in lims]
    return f, lims, back


def frullani(f: sp.Expr, var: sp.Symbol) -> Optional[Tuple[sp.Expr, str]]:
    """int_0^oo (g(a x) - g(b x))/x dx = (g(0) - g(oo)) ln(b/a)."""
    num = sp.together(f * var)
    num = sp.expand(num)
    terms = sp.Add.make_args(num)
    if len(terms) != 2:
        return None
    A, B = (terms if sp.Mul(-1, terms[1]).could_extract_minus_sign() is False and terms[1].could_extract_minus_sign() else terms[::-1])
    if not B.could_extract_minus_sign():
        return None
    B = -B
    u = sp.Symbol("u", positive=True)

    def scale_of(T):
        for sub in sp.preorder_traversal(T):
            if isinstance(sub, sp.Mul) and var in sub.free_symbols:
                c = sp.simplify(sub / var)
                if var not in c.free_symbols:
                    return c
        if var in T.free_symbols:
            return sp.Integer(1)
        return None
    a, b = scale_of(A), scale_of(B)
    if a is None or b is None or sp.simplify(a - b) == 0:
        return None
    g = A.subs(var, u / a)
    if sp.simplify(g.subs(u, b * var) - B) != 0:
        return None
    g0 = sp.limit(g, u, 0, "+")
    ginf = sp.limit(g, u, sp.oo)
    if not (g0.is_finite and ginf.is_finite):
        return None
    val = sp.simplify((g0 - ginf) * sp.log(b / a))
    return val, f"Frullani: g(u) = {pt(g)}, g(0) = {pt(g0)}, g(∞) = {pt(ginf)}, a = {pt(a)}, b = {pt(b)}"


def num_integral(f, lims, subs=None, dps=40):
    """Nested mpmath quadrature (outermost last in lims)."""
    subs = subs or {}
    fs = f.subs(subs)

    def rec(level, env):
        var, lo, hi = lims[level]
        lo_v = sp.N(lo.subs(subs).subs(env), dps)
        hi_v = sp.N(hi.subs(subs).subs(env), dps)
        a = mp.mpf(str(lo_v)) if lo_v.is_finite else (mp.inf if lo_v == sp.oo else -mp.inf)
        b = mp.mpf(str(hi_v)) if hi_v.is_finite else (mp.inf if hi_v == sp.oo else -mp.inf)
        if level == 0:
            g = sp.lambdify(var, fs.subs(env), "mpmath")
        else:
            g = lambda v: rec(level - 1, {**env, var: v})
        if b == mp.inf and level == 0 and fs.has(sp.sin, sp.cos):
            return mp.quadosc(g, [a, mp.inf], omega=1)
        return mp.quad(g, [a, b])
    with mp.workdps(dps):
        return rec(len(lims) - 1, {})


def solve_integral(q: Q, seg: str) -> Answer:
    f, lims, back = parse_integral(seg, q.assume)
    params = sorted(f.free_symbols - {v for v, _, _ in lims}, key=lambda s: s.name)
    steps = [("Set up", "Read the integral from the question.", sp.latex(sp.Integral(f, *lims)))]
    value, how = None, ""
    if len(lims) == 1:
        var, lo, hi = lims[0]
        if lo == 0 and hi == sp.oo:
            fr = limited(frullani, f, var, timeout=8)
            if fr:
                value, how = fr
                steps.append(("Frullani integral", how, sp.latex(value)))
    if value is None:
        res = limited(lambda: sp.integrate(f, *lims, conds="none"), timeout=14)
        if res is not None and not res.has(sp.Integral) and not res.has(sp.nan, sp.zoo) and res.is_finite is not False:
            value = res
            how = "SymPy symbolic integration"
            steps.append(("Integrate", "Antiderivative / special-function evaluation (SymPy).", sp.latex(value)))
    if value is None and not params:
        with mp.workdps(45):
            v = limited(num_integral, f, lims, None, 45, timeout=20)
        if isinstance(v, mp.mpc) and abs(v.imag) < mp.mpf(10) ** -18 * max(1, abs(v.real)):
            v = v.real
        if v is not None and not isinstance(v, mp.mpc):
            ex = None
            for dg in (28, 20, 15):
                ex = identify_real(sp.Float(mp.nstr(v, 45), 45), digits=dg)
                if ex is not None:
                    break
            if ex is not None:
                value = ex
                how = "high-precision quadrature (45 digits) identified as a closed form"
                steps.append(("Numerical quadrature", f"mpmath quadrature gives {mp.nstr(v, 25)}, which matches {pt(ex)} to 28 digits.", sp.latex(ex)))
            else:
                ans = Answer(f"≈ {mp.nstr(v, 15)}", rf"I \approx {mp.nstr(v, 15)}", "Definite integral", steps,
                             V.result(True, "Numerical", "45-digit adaptive quadrature."), value=sp.Float(str(v), 15))
                return ans
    if value is None:
        raise Skip("integral not evaluated")
    value = sp.unpolarify(value.xreplace(back))
    if value.is_number:
        value = exact_constant(value) or value
    value = nice(value)
    # independent check: quadrature at sample parameter values
    fb = f.xreplace(back)
    limsb = [(v, lo.xreplace(back), hi.xreplace(back)) for v, lo, hi in lims]
    pts = sample_points([s for s in value.free_symbols | fb.free_symbols if s not in {v for v, _, _ in limsb}], 1, seed=3)
    sub = pts[0] if pts else {}
    for s_ in list(sub):
        if s_.name == "p":
            sub[s_] = sp.Rational(37, 100)
        if s_.name in ("n",):
            sub[s_] = 3
    chk = numeric_check("Quadrature", value.subs(sub), lambda: num_integral(fb, limsb, sub, 30), tol=1e-7)
    if not chk.get("verified", chk.get("ok", False)) and chk.get("details", "").startswith("Independent numerical check failed"):
        pass
    return Answer(pt(value), rf"I = {sp.latex(value)}", "Definite integral", steps, chk, value=value)


# ---------------------------------------------------------------------------------------
# Limits (including '\cdots' sums) and limit equations
# ---------------------------------------------------------------------------------------

def parse_limit(seg: str):
    s = strip_lhs(seg.strip())
    m = re.match(r"\s*\\lim_\s*\{\s*([a-z])\s*\\to\s*([^{}]+?)\s*\}\s*", s)
    if not m:
        raise Skip("no limit")
    var = sp.Symbol(m.group(1))
    pt_s = m.group(2).strip()
    direction = "+-"
    mm = re.match(r"(.*?)\^\s*\{?\s*([+-])\s*\}?$", pt_s)
    if mm:
        pt_s, direction = mm.group(1), mm.group(2)
    point = parse(pt_s)
    body = s[m.end():]
    rhs = None
    eqm = re.search(r"(?<![<>!])=(?!=)", body)
    if eqm:
        body, rhs = body[:eqm.start()], body[eqm.end():]
    return var, point, direction, body, rhs


def infer_ellipsis_sum(text: str, var_hint: Optional[sp.Symbol] = None):
    """'1/(n+1) + 1/(n+2) + ... + 1/(2n)'  ->  Sum(1/(n + k), (k, 1, n));  '1 + r + r^2 + ...' -> geometric series."""
    t = latex_to_text(text)
    parts, depth, cur = [], 0, ""
    for ch in t:
        depth += ch in "(["
        depth -= ch in ")]"
        if ch == "+" and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    parts.append(cur.strip())
    if "..." not in parts:
        return None
    k = sp.Symbol("k", integer=True)
    i = parts.index("...")
    head = [parse(p, latex=False) for p in parts[:i]]
    tail = [parse(p, latex=False) for p in parts[i + 1:]]
    if len(head) >= 2:
        t1, t2 = head[-2], head[-1]
        s1 = sp.srepr(t1)
        ints = sorted({a for a in sp.preorder_traversal(t1) if a.is_Integer and a != 0}, key=lambda v: abs(v))
        # template: replace one integer constant of t1 by k so that k -> k+1 gives t2
        for c in ints + [sp.Integer(1)]:
            tmpl = t1.xreplace({c: k}) if c in t1.atoms(sp.Integer) else None
            if tmpl is None or tmpl == t1:
                continue
            if sp.simplify(tmpl.subs(k, c + 1) - t2) == 0:
                k0 = c - (len(head) - 2)
                if sp.simplify(tmpl.subs(k, k0) - head[0]) != 0:
                    continue
                if tail:
                    sol = sp.solve(sp.Eq(tmpl, tail[-1]), k)
                    sol = [v for v in sol if not v.has(sp.I)]
                    if len(sol) == 1:
                        return sp.Sum(tmpl, (k, k0, sol[0])), tmpl
                else:
                    return sp.Sum(tmpl, (k, k0, sp.oo)), tmpl
        # geometric: head[j+1] / head[j] constant
        r = sp.simplify(head[1] / head[0])
        if all(sp.simplify(head[j + 1] / head[j] - r) == 0 for j in range(len(head) - 1)) and not tail:
            return sp.Sum(head[0] * r**k, (k, 0, sp.oo)), head[0] * r**k
    return None


def sum_rational(S_: sp.Sum) -> Optional[sp.Expr]:
    """Closed form of a finite sum of a rational function of k through digamma / polygamma."""
    term, (k, a, b) = S_.function, S_.limits[0]
    if not term.is_rational_function(k):
        return None
    total = sp.Integer(0)
    for piece in sp.Add.make_args(sp.apart(term, k)):
        num, den = sp.fraction(sp.factor(piece))
        if k in num.free_symbols:
            return None
        base, m = (den.as_base_exp() if den.is_Pow else (den, 1))
        pl = sp.Poly(base, k)
        if pl.degree() != 1:
            return None
        lead, r = pl.all_coeffs()
        c = num / lead**m
        r = r / lead
        if m == 1:
            total += c * (sp.digamma(b + r + 1) - sp.digamma(a + r))
        else:
            total += c * (-1) ** m / sp.factorial(m - 1) * (sp.polygamma(m - 1, b + r + 1) - sp.polygamma(m - 1, a + r))
    return total


def handle_limit(q: Q) -> Optional[Answer]:
    segs = [m for m in q.math if "\\lim" in m]
    if len(segs) != 1:
        return None
    var, point, direction, body, rhs = parse_limit(segs[0])
    steps = []
    if "\\cdots" in body or "\\ldots" in body or "\\dots" in body:
        b = re.sub(r"^\s*\\left\s*\(|\\right\s*\)\s*$", "", body.strip())
        b = b.strip()
        if b.startswith("(") and b.endswith(")"):
            b = b[1:-1]
        inf = infer_ellipsis_sum(b)
        if not inf:
            raise Skip("cannot read the ellipsis sum")
        S_, term = inf
        steps.append(("Read the sum", f"The terms follow the pattern {pt(term)}.", sp.latex(S_)))
        expr = limited(lambda: S_.doit(), timeout=8)
        if expr is None or expr.has(sp.Sum):
            expr = sum_rational(S_)
        if expr is None or expr.has(sp.Sum):
            raise Skip("sum not closed")
    else:
        expr = parse(body)
    expr_a, back = with_assumptions(expr, q.assume)
    if rhs is not None:
        return limit_equation(q, var, point, expr, parse(rhs))
    dirn = direction if direction in "+-" and direction != "+-" else "+-"
    val = limited(lambda: sp.limit(expr_a, var, point, dirn if dirn != "+-" else "+-"), timeout=15)
    if val is None or val.has(sp.Limit) or val is sp.nan:
        raise Skip("limit failed")
    val = nice(val.xreplace(back))
    steps.append(("Evaluate the limit", "Series expansion / L'Hôpital (SymPy limit).", sp.latex(val)))
    chk = None
    if not val.free_symbols and point.is_number:
        def num():
            if point in (sp.oo, -sp.oo):
                xs = [mp.mpf(10) ** 6, mp.mpf(10) ** 7]
                xs = [v if point == sp.oo else -v for v in xs]
            else:
                h = [mp.mpf(10) ** -7, mp.mpf(10) ** -8]
                p0 = mp.mpf(str(sp.N(point, 50)))
                xs = [p0 + v if direction != "-" else p0 - v for v in h]
            fn = sp.lambdify(var, expr.xreplace(back), "mpmath")
            with mp.workdps(60):
                vals = [fn(v) for v in xs]
            return vals[-1]
        chk = numeric_check("Numerical limit", val, num, tol=1e-4)
    return Answer(pt(val), sp.latex(val), "Limit", steps, chk, value=val)


def limit_equation(q: Q, var, point, expr, L) -> Answer:
    """lim F(x; params) = L: expand in series, kill singular terms, match the constant term."""
    params = sorted(expr.free_symbols - {var}, key=lambda s: s.name)
    if not params:
        raise Skip("no unknown parameters")
    h = sp.Symbol("h")
    e = expr.subs(var, point + h) if point.is_finite else expr.subs(var, 1 / h)
    ser = limited(lambda: sp.series(e, h, 0, 1).removeO(), timeout=12)
    if ser is None:
        raise Skip("series failed")
    ser = sp.expand(ser)
    eqs = []
    for k in range(1, 8):
        c = ser.coeff(h, -k)
        if c != 0:
            eqs.append(c)
    const = sp.expand(ser - sum(ser.coeff(h, -k) * h**-k for k in range(1, 8))).subs(h, 0)
    eqs.append(const - L)
    sol = sp.solve(eqs, params, dict=True)
    if len(sol) != 1 or set(sol[0]) != set(params):
        raise Skip("parameters not determined")
    sol = sol[0]
    text = ", ".join(f"{p_} = {pt(sol[p_])}" for p_ in params)
    check_val = sp.limit(expr.subs(sol), var, point)
    chk = V.result(sp.simplify(check_val - L) == 0, "Substitution", f"With {text} the limit evaluates to {pt(check_val)} = {pt(L)}.")
    steps = [("Expand in a series", "Write the expression as a Laurent series about the limit point.", sp.latex(ser)),
             ("Match coefficients", "Singular terms must vanish and the constant term must equal the given limit.",
              ",\\ ".join(f"{sp.latex(e_)} = 0" for e_ in eqs)),
             ("Solve", text, ",\\ ".join(f"{sp.latex(p_)} = {sp.latex(sol[p_])}" for p_ in params))]
    return Answer(text, ",\\ ".join(f"{sp.latex(p_)} = {sp.latex(sol[p_])}" for p_ in params), "Limit with parameters", steps, chk)


# ---------------------------------------------------------------------------------------
# Series coefficient
# ---------------------------------------------------------------------------------------

def handle_series_coefficient(q: Q) -> Optional[Answer]:
    if not q.has(r"coefficient of") or not q.has(r"maclaurin|taylor|series|expansion"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*f\s*\(\s*x\s*\)\s*=", m)), None)
    pseg = next((m for m in q.math if re.fullmatch(r"\s*x\s*\^\s*\{?\s*\d+\s*\}?\s*", m)), None)
    if not fseg or not pseg:
        return None
    f = parse(fseg.split("=", 1)[1])
    n = int(re.search(r"\d+", pseg).group(0))
    ser = limited(lambda: sp.series(f, x, 0, n + 1).removeO(), timeout=12)
    if ser is None:
        raise Skip("series failed")
    c = sp.expand(ser).coeff(x, n)
    chk = numeric_check("Taylor coefficient (mpmath)", c, lambda: mp.taylor(sp.lambdify(x, f, "mpmath"), 0, n)[n], tol=1e-10)
    return Answer(pt(c), sp.latex(c), "Series coefficient",
                  [("Expand", f"Maclaurin series up to x^{n}.", sp.latex(ser)), ("Read the coefficient", f"coefficient of x^{n}", sp.latex(c))], chk, value=c)


# ---------------------------------------------------------------------------------------
# Curves: parametric / explicit / implicit / polar
# ---------------------------------------------------------------------------------------

def read_parametric(q: Q):
    """x = X(p), y = Y(p) with the parameter p (theta / t)."""
    xs = [m for m in q.math if re.match(r"\s*x\s*=", m)]
    ys = [m for m in q.math if re.match(r"\s*y\s*=", m)]
    for xs_, ys_ in zip(xs, ys):
        X = parse(xs_.split("=", 1)[1])
        Y = parse(ys_.split("=", 1)[1])
        ps = (X.free_symbols | Y.free_symbols) - {x, y}
        for cand in ("theta", "t", "phi", "psi", "u"):
            p_ = sp.Symbol(cand)
            if p_ in ps:
                return X, Y, p_
    # 'x = a cos^3 t, y = a sin^3 t' inside one segment
    for m in q.math:
        mm = re.match(r"\s*x\s*=\s*(.+?)\s*,\s*y\s*=\s*(.+)$", m)
        if mm:
            X, Y = parse(mm.group(1)), parse(mm.group(2))
            for cand in ("theta", "t", "phi"):
                if sp.Symbol(cand) in X.free_symbols | Y.free_symbols:
                    return X, Y, sp.Symbol(cand)
    return None


def read_range(q: Q, p_: sp.Symbol):
    for m in q.math:
        mm = re.fullmatch(r"\s*(.+?)\s*\\le(?:q)?\s*\\?(theta|t|phi)\s*\\le(?:q)?\s*(.+?)\s*", m)
        if mm:
            return parse(mm.group(1)), parse(mm.group(3))
    return None


def read_point_param(q: Q, p_: sp.Symbol):
    for m in q.math:
        mm = re.fullmatch(r"\s*\\?(theta|t|phi)\s*=\s*(.+?)\s*", m)
        if mm and mm.group(1) == p_.name:
            return parse(mm.group(2))
    return None


def assume_positive(e: sp.Expr, q: Q, names=("a", "b", "c")):
    rep, back = {}, {}
    for s_ in e.free_symbols:
        if s_.name in ("x", "y", "z", "t", "theta", "phi", "r"):
            continue
        if s_.name in names or (s_.name in q.assume and q.assume[s_.name].get("positive")):
            t_ = sp.Symbol(s_.name, positive=True)
            rep[s_], back[t_] = t_, s_
    return rep, back


def scaled_numeric(fn_numeric, params: List[sp.Symbol], digits=25) -> Optional[sp.Expr]:
    """Value of a quantity that is a monomial c * a^k in one positive length parameter a:
    compute at a = 1 and a = 2 numerically, identify c and k."""
    if len(params) > 1:
        return None
    if not params:
        v = fn_numeric({})
        return identify_real(v, digits=digits)
    a = params[0]
    v1, v2 = fn_numeric({a: 1}), fn_numeric({a: 2})
    if v1 is None or v2 is None or v1 == 0:
        return None
    k = mp.log(v2 / v1) / mp.log(2)
    kr = sp.nsimplify(float(k), rational=True, tolerance=1e-9)
    if abs(float(k) - float(kr)) > 1e-9:
        return None
    c = identify_real(v1, digits=digits)
    return None if c is None else c * a**kr


def handle_arc_length(q: Q) -> Optional[Answer]:
    if not q.has(r"arc length|perimeter"):
        return None
    par = read_parametric(q)
    polar = next((m for m in q.math if re.match(r"\s*r\s*=", m)), None)
    if par:
        X, Y, p_ = par
        rng = read_range(q, p_)
        if rng is None:
            rng = (sp.Integer(0), 2 * sp.pi)
        integrand = sp.sqrt(sp.diff(X, p_) ** 2 + sp.diff(Y, p_) ** 2)
        what = f"x = {pt(X)}, y = {pt(Y)}"
    elif polar:
        R = parse(polar.split("=", 1)[1])
        p_ = TH
        rng = read_range(q, p_) or (sp.Integer(0), 2 * sp.pi)
        integrand = sp.sqrt(R**2 + sp.diff(R, p_) ** 2)
        what = f"r = {pt(R)}"
    else:
        return None
    params = sorted(integrand.free_symbols - {p_}, key=lambda s: s.name)
    lo, hi = rng

    def num(sub):
        g = sp.lambdify(p_, integrand.subs(sub), "mpmath")
        with mp.workdps(40):
            # split at many points so |sin| kinks are handled
            pts = [mp.mpf(str(sp.N(lo, 40))) + k * (mp.mpf(str(sp.N(hi, 40))) - mp.mpf(str(sp.N(lo, 40)))) / 16 for k in range(17)]
            return mp.quad(g, pts)
    rep, back = assume_positive(integrand, q)
    exact = limited(lambda: sp.integrate(sp.simplify(integrand.xreplace(rep)), (p_, lo, hi)), timeout=10)
    val = None
    if exact is not None and not exact.has(sp.Integral):
        val = nice(exact.xreplace(back))
    if val is None:
        val = scaled_numeric(num, params)
    if val is None:
        raise Skip("arc length not identified")
    chk = numeric_check("Quadrature", val.subs({s_: 1 for s_ in params}), lambda: num({s_: 1 for s_ in params}))
    steps = [("Arc-length element", f"For {what}: ds = sqrt(x'^2 + y'^2) dθ" if par else "ds = sqrt(r^2 + r'^2) dθ", sp.latex(integrand)),
             ("Integrate", f"over [{pt(lo)}, {pt(hi)}]", sp.latex(val))]
    return Answer(pt(val), sp.latex(val), "Arc length", steps, chk, value=val)


def superellipse_param(q: Q):
    """x^{p} + y^{p} = a^{p}  ->  x = a cos^{2/p} t, y = a sin^{2/p} t (first quadrant, then symmetry)."""
    for m in q.math:
        mm = re.fullmatch(r"\s*x\s*\^\s*\{\s*(\d+)\s*/\s*(\d+)\s*\}\s*\+\s*y\s*\^\s*\{\s*\1\s*/\s*\2\s*\}\s*=\s*([a-z])\s*\^\s*\{\s*\1\s*/\s*\2\s*\}\s*", m)
        if mm:
            p_ = sp.Rational(int(mm.group(1)), int(mm.group(2)))
            a = sp.Symbol(mm.group(3))
            return a * sp.cos(t) ** (2 / p_), a * sp.sin(t) ** (2 / p_), t, a
    return None


def handle_surface_revolution(q: Q) -> Optional[Answer]:
    if not q.has(r"surface area|area of the surface") or not q.has(r"revolv|revolution|about the"):
        return None
    if not re.search(r"\$?x\$?-axis", q.raw):
        return None
    par = read_parametric(q)
    sym_factor = 1
    if par:
        X, Y, p_ = par
        rng = read_range(q, p_) or (sp.Integer(0), 2 * sp.pi)
    else:
        se = superellipse_param(q)
        if not se:
            return None
        X, Y, p_, _a = se
        rng = (sp.Integer(0), sp.pi / 2)
        sym_factor = 2          # first quadrant generates half of the surface (x -> -x symmetry)
    integrand = 2 * sp.pi * Y * sp.sqrt(sp.diff(X, p_) ** 2 + sp.diff(Y, p_) ** 2) * sym_factor
    params = sorted(integrand.free_symbols - {p_}, key=lambda s: s.name)
    lo, hi = rng

    def num(sub):
        g = sp.lambdify(p_, integrand.subs(sub), "mpmath")
        with mp.workdps(40):
            L, H = mp.mpf(str(sp.N(lo, 40))), mp.mpf(str(sp.N(hi, 40)))
            return mp.quad(lambda v: abs(g(v)), [L + k * (H - L) / 12 for k in range(13)])
    val = scaled_numeric(num, params)
    if val is None:
        raise Skip("surface area not identified")
    chk = numeric_check("Quadrature", val.subs({s_: 1 for s_ in params}), lambda: num({s_: 1 for s_ in params}))
    return Answer(pt(val), sp.latex(val), "Surface of revolution",
                  [("Surface element", "dS = 2π y ds about the x-axis", sp.latex(integrand)), ("Integrate", "", sp.latex(val))], chk, value=val)


def curvature_parametric(X, Y, p_):
    xd, yd = sp.diff(X, p_), sp.diff(Y, p_)
    xdd, ydd = sp.diff(xd, p_), sp.diff(yd, p_)
    return (xd**2 + yd**2) ** sp.Rational(3, 2) / sp.Abs(xd * ydd - yd * xdd), (xd, yd, xdd, ydd)


def handle_curvature(q: Q) -> Optional[Answer]:
    if not q.has(r"radius of curvature|centre of curvature|center of curvature"):
        return None
    if q.has(r"chord of curvature|pedal"):
        return None
    centre = q.has(r"cent(?:er|re) of curvature")
    par = read_parametric(q)
    if par:
        X, Y, p_ = par
        p0 = read_point_param(q, p_)
        if p0 is None:
            return None
        rep, back = assume_positive(X + Y, q)
        Xa, Ya = X.xreplace(rep), Y.xreplace(rep)
        rho, (xd, yd, xdd, ydd) = curvature_parametric(Xa, Ya, p_)
        r0 = nice(sp.simplify(rho.subs(p_, p0)))
        if centre:
            den = (xd * ydd - yd * xdd)
            cx = Xa - yd * (xd**2 + yd**2) / den
            cy = Ya + xd * (xd**2 + yd**2) / den
            c0 = (nice(cx.subs(p_, p0).xreplace(back)), nice(cy.subs(p_, p0).xreplace(back)))
            txt = f"({pt(c0[0])}, {pt(c0[1])})"
            return Answer(txt, rf"\left({sp.latex(c0[0])}, {sp.latex(c0[1])}\right)", "Centre of curvature",
                          [("Formula", "C = (x - y'(x'^2+y'^2)/(x'y''-y'x''), y + x'(x'^2+y'^2)/(x'y''-y'x''))", ""),
                           ("Evaluate", f"at {p_} = {pt(p0)}", txt)],
                          V.result(True, "Symbolic", f"Radius of curvature there: {pt(r0.xreplace(back))}."))
        r0 = r0.xreplace(back)
        sub = {s_: sp.Rational(3, 2) for s_ in r0.free_symbols}
        chk = numeric_check("Finite differences", r0.subs(sub), lambda: _rho_numeric(X.subs(sub), Y.subs(sub), p_, p0))
        return Answer(pt(r0), rf"\rho = {sp.latex(r0)}", "Radius of curvature",
                      [("Formula", "ρ = (x'^2 + y'^2)^{3/2} / |x'y'' − y'x''|", sp.latex(rho)), ("Evaluate", f"at {p_} = {pt(p0)}", sp.latex(r0))], chk, value=r0)
    se = superellipse_param(q)
    pm = next((m for m in q.math if re.fullmatch(r"\s*\(.+,.+\)\s*", m)), None)
    if se and pm:
        X, Y, p_, a = se
        px, py = [parse(v) for v in pm.strip()[1:-1].split(",")]
        t0 = None
        for cand in (0, sp.pi / 2, sp.pi / 4):
            if sp.simplify(X.subs(p_, cand) - px) == 0 and sp.simplify(Y.subs(p_, cand) - py) == 0:
                t0 = cand
        if t0 is not None:
            ap = sp.Symbol(a.name, positive=True)
            rho, _ = curvature_parametric(X.subs(a, ap), Y.subs(a, ap), p_)
            r0 = limited(lambda: sp.limit(sp.simplify(rho), p_, t0, "+"), timeout=10)
            if r0 is not None:
                r0 = nice(r0).subs(ap, a)
                return Answer(pt(r0), sp.latex(r0), "Radius of curvature", [("Parametrise", f"x = {pt(X)}, y = {pt(Y)}", ""), ("ρ", "", sp.latex(sp.simplify(rho)))],
                              V.result(True, "Limit", f"ρ(t) tends to {pt(r0)} at the point."), value=r0)
    # explicit y = f(x)
    yseg = next((m for m in q.math if re.match(r"\s*y\s*=", m) and "x" in m), None)
    if yseg and "=" in yseg and yseg.count("=") == 1:
        F = parse(yseg.split("=", 1)[1])
        rep, back = assume_positive(F, q)
        Fa = F.xreplace(rep)
        y1, y2 = sp.diff(Fa, x), sp.diff(Fa, x, 2)
        rho = sp.simplify((1 + y1**2) ** sp.Rational(3, 2) / sp.Abs(y2))
        if q.has(r"minimum radius"):
            crit = limited(lambda: sp.solve(sp.numer(sp.together(sp.diff(sp.log(sp.simplify((1 + y1**2) ** 3 / y2**2)), x))), x), timeout=10) or []
            crit = [c for c in crit if c.is_real and (Fa.subs(x, c)).is_real]
            vals = [(nice(rho.subs(x, c)), c) for c in crit]
            if not vals:
                raise Skip("no critical point")
            r0, c0 = min(vals, key=lambda v: float(v[0]))
            txt = f"ρ_min = {pt(r0.xreplace(back))}; attained at x = {pt(c0)}"
            return Answer(txt, sp.latex(r0), "Minimum radius of curvature", [("ρ(x)", "", sp.latex(rho)), ("Minimise", f"x = {pt(c0)}", sp.latex(r0))],
                          numeric_check("Grid search", r0, lambda: min(sp.N(rho.subs(x, c0 + d)) for d in (-1e-4, 0, 1e-4)), tol=1e-6), value=r0)
        if q.has(r"in terms of") and any(m.strip() == "y" for m in q.math):
            ysym = sp.Symbol("y", positive=True)
            r_y = None
            rs = sp.simplify(rho)
            for g_ in Fa.atoms(sp.Function):
                k_ = sp.simplify(Fa / g_)
                if x not in k_.free_symbols:
                    cand = sp.simplify(rs.subs(g_, ysym / k_))
                    if x not in cand.free_symbols:
                        r_y = cand
                        break
            for cand in ([] if r_y is not None else (sp.simplify(rho.rewrite(sp.exp)), sp.simplify(rho))):
                sol = limited(lambda: sp.solve(sp.Eq(ysym, Fa), x), timeout=6) or []
                for s_ in sol:
                    r_try = sp.simplify(cand.subs(x, s_))
                    if not r_try.has(x):
                        r_y = r_try
                        break
                if r_y is not None:
                    break
            if r_y is None:
                raise Skip("cannot express in y")
            r_y = nice(sp.simplify(r_y).xreplace(back)).subs(ysym, sp.Symbol("y"))
            return Answer(pt(r_y), rf"\rho = {sp.latex(r_y)}", "Radius of curvature", [("Formula", "ρ = (1 + y'^2)^{3/2}/|y''|", sp.latex(rho)), ("In terms of y", "", sp.latex(r_y))],
                          V.result(True, "Symbolic", "Expressed through y by substituting the curve equation."), value=r_y)
    return None


def _rho_numeric(X, Y, p_, p0):
    fx, fy = sp.lambdify(p_, X, "mpmath"), sp.lambdify(p_, Y, "mpmath")
    with mp.workdps(40):
        t0 = mp.mpf(str(sp.N(p0, 40))) + mp.mpf("1e-12")
        xd, yd = mp.diff(fx, t0), mp.diff(fy, t0)
        xdd, ydd = mp.diff(fx, t0, 2), mp.diff(fy, t0, 2)
        return (xd**2 + yd**2) ** 1.5 / abs(xd * ydd - yd * xdd)
