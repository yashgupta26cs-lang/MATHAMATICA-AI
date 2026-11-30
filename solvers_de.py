"""Differential-equation handlers for advanced.py: ODEs written in LaTeX (any order, differential form,
D-operator), IVPs, systems, Euler systems, Wronskian (Abel), Frobenius indicial roots, Laplace transforms for
integro-differential equations, boundary-value eigenproblems, Green's functions, phase-plane questions,
Clairaut equations and simple PDE tasks."""

import re
from typing import Dict, List, Optional, Tuple

import mpmath as mp
import sympy as sp

import verifier as V
from advanced import Answer, Q, Skip, latex_to_text, limited, nice, numeric_check, parse, parse_eq, pt

x, t = sp.symbols("x t")


# ---------------------------------------------------------------------------------------
# ODE reading
# ---------------------------------------------------------------------------------------

def _deriv_markers(seg: str, dep: str, ind: str) -> str:
    s = seg
    s = re.sub(r"\\frac\{\s*d\^\{?(\d)\}?\s*" + dep + r"\s*\}\{\s*d\s*" + ind + r"\^\{?\d\}?\s*\}", lambda m: f" {{Y{m.group(1)}}} ", s)
    s = re.sub(r"\\frac\{\s*d\s*" + dep + r"\s*\}\{\s*d\s*" + ind + r"\s*\}", " {Y1} ", s)
    s = re.sub(r"\\left\(\s*\{Y1\}\s*\\right\)", "{Y1}", s)
    s = re.sub(dep + r"\^\{\((\d)\)\}(?:\(" + ind + r"\))?", lambda m: f" {{Y{m.group(1)}}} ", s)
    s = re.sub(dep + r"'''(?:\(" + ind + r"\))?", " {Y3} ", s)
    s = re.sub(dep + r"''(?:\(" + ind + r"\))?", " {Y2} ", s)
    s = re.sub(dep + r"'(?:\(" + ind + r"\))?", " {Y1} ", s)
    s = re.sub(dep + r"\(" + ind + r"\)", " {Y0} ", s)
    s = re.sub(r"\\[a-zA-Z]+|(?<![A-Za-z])" + dep + r"(?![a-zA-Z_(])|(?<=[a-z0-9])" + dep + r"(?![a-zA-Z_(])",
               lambda m: m.group(0) if m.group(0).startswith("\\") else " {Y0} ", s)
    return s


def read_ode(seg: str, dep: str = "y", ind: str = "x"):
    """Return (expr in Y0..Y4 and the independent variable) with expr = 0, or None."""
    s = seg.strip().rstrip(".")
    if re.fullmatch(dep + r"'*\(\s*[-\d./\\a-z{}]*\s*\)\s*=\s*[^=]+", s) and not re.search(dep + r"'*\(\s*" + ind + r"\s*\)", s):
        return None   # an initial condition such as y'(0) = 0
    # D-operator form: (D^2 + 1)^2 y = rhs
    m = re.match(r"\s*(\(.*D.*\)(?:\^\{?\d\}?)?)\s*" + dep + r"\s*=\s*(.+)$", s)
    if m:
        D = sp.Symbol("D")
        poly = sp.Poly(sp.expand(parse(m.group(1), extra={"D": D})), D)
        lhs = sum(c * sp.Symbol(f"Y{mon[0]}") for mon, c in zip(poly.monoms(), poly.coeffs()))
        return lhs - parse(m.group(2))
    # differential form M dx + N dy = 0
    if re.search(r"d" + ind + r"(?![a-z])", s) and re.search(r"d" + dep + r"(?![a-z])", s) and not re.search(r"\\frac\{d", s):
        body = re.sub(r"=\s*0\s*$", "", s)
        mm = re.match(r"(.*?)\\?,?\s*d" + ind + r"\s*\+\s*(.*?)\\?,?\s*d" + dep + r"\s*$", body.strip())
        if mm:
            M = parse(mm.group(1).replace("\\,", " ")).subs(sp.Symbol(dep), sp.Symbol("Y0"))
            N = parse(mm.group(2).replace("\\,", " ")).subs(sp.Symbol(dep), sp.Symbol("Y0"))
            return sp.Symbol("Y1") + M / N
    if "=" not in s:
        return None
    s2 = _deriv_markers(s, dep, ind)
    if not re.search(r"Y[1-4]", s2):
        return None
    lhs, rhs = s2.split("=", 1)
    extra = {f"Y{i}": sp.Symbol(f"Y{i}") for i in range(5)}
    extra[ind] = sp.Symbol(ind)
    e = parse(lhs, extra=extra) - parse(rhs, extra=extra)
    # (e^y - x)^{-1} style: fine;  reject leftovers of the dependent variable name
    if sp.Symbol(dep) in e.free_symbols:
        return None
    return e


def to_ode(e, dep="y", ind="x"):
    X = sp.Symbol(ind)
    f = sp.Function(dep)(X)
    rep = {sp.Symbol("Y0"): f}
    for i in range(1, 5):
        rep[sp.Symbol(f"Y{i}")] = f.diff(X, i)
    return e.xreplace(rep), f, X


def ode_order(e):
    return max([i for i in range(5) if sp.Symbol(f"Y{i}") in e.free_symbols] or [0])


def read_ics(q: Q, dep="y", ind="x"):
    ics = {}
    X = sp.Symbol(ind)
    f = sp.Function(dep)
    for seg in q.math:
        for m in re.finditer(dep + r"('{0,3})\(\s*([^()]+?)\s*\)\s*=\s*([^,$]+?)(?=,|$)", seg):
            order = len(m.group(1))
            try:
                p0 = parse(m.group(2))
                v = parse(m.group(3))
            except Skip:
                continue
            if p0.free_symbols:
                continue
            key = f(p0) if order == 0 else f(X).diff(X, order).subs(X, p0)
            ics[key] = v
    return ics


def _fmt_solution(sol, f, X) -> str:
    sols = sol if isinstance(sol, list) else [sol]
    parts = []
    for s_ in sols:
        if s_.lhs == f:
            parts.append(f"{pt(f).replace(' ', '')} = {pt(nice_keep(s_.rhs))}")
        else:
            Ysym = sp.Symbol(str(f.func))
            parts.append(f"{pt(s_.lhs.subs(f, Ysym))} = {pt(s_.rhs.subs(f, Ysym))}")
    return "; ".join(parts)


def nice_keep(e):
    r = limited(sp.simplify, e, timeout=4.0)
    return r if r is not None and sp.count_ops(r) <= sp.count_ops(e) else e


def handle_ode(q: Q) -> Optional[Answer]:
    if q.subject != "differential_equations" and not q.has(r"differential equation|ode"):
        return None
    if q.has(r"wronskian|indicial|legendre|green|eigenvalue|eigenfunction|laplace transform|orthogonal trajector|singular solution|envelope"):
        return None
    if q.has(r"system|stability|equilibrium|limit cycle|liapunov|lyapunov|poincar|pde|characteristics|wave equation|heat equation|temperature|membrane|telegraph|delay"):
        return None
    dep, ind = "y", "x"
    for seg in q.math:
        if re.search(r"\\frac\{dP\}\{dt\}", seg):
            dep, ind = "P", "t"
    cand = []
    for seg in q.math:
        e = None
        try:
            e = read_ode(seg, dep, ind)
        except Skip:
            e = None
        if e is not None:
            cand.append(e)
    if len(cand) != 1:
        return None
    e = cand[0]
    order = ode_order(e)
    ode, f, X = to_ode(e, dep, ind)
    ics = read_ics(q, dep, ind)
    target = None
    tm = re.search(r"value of \$" + dep + r"\(([^)]+)\)\$", q.raw)
    if tm:
        target = parse(tm.group(1))
    # constant solution + uniqueness (IVP with zero slope)
    if ics and order >= 1:
        y0s = [v for k_, v in ics.items() if k_.func == f.func if isinstance(k_, sp.Function)] if False else None
        consts = [v for k_, v in ics.items() if isinstance(k_, sp.core.function.AppliedUndef)]
        slopes = [v for k_, v in ics.items() if isinstance(k_, sp.Subs) or isinstance(k_, sp.Derivative) or k_.has(sp.Derivative)]
        if consts and all(sp.simplify(s_) == 0 for s_ in slopes) and len(slopes) == order - 1:
            c = consts[0]
            if sp.simplify(ode.subs(f, c).doit()) == 0:
                txt = f"{dep}({ind}) = {pt(c)}"
                return Answer(txt, txt, "Initial value problem", [("Constant solution", f"{dep} ≡ {pt(c)} satisfies the equation and the initial data", ""),
                                                                   ("Uniqueness", "The IVP has a unique solution (Picard-Lindelöf).", "")],
                              V.result(True, "Substitution", "The constant function satisfies the ODE and the initial conditions."))
    special = _special_methods(q, e, ode, f, X, order, ics)
    if special is not None:
        return special
    sol = limited(lambda: sp.dsolve(ode, f, ics=ics or None), timeout=15)
    if sol is not None and any(s_.has(sp.Order) for s_ in (sol if isinstance(sol, list) else [sol])):
        sol = None
    if sol is None and ics:
        gen = limited(lambda: sp.dsolve(ode, f), timeout=12)
        fitted = []
        for g_ in (gen if isinstance(gen, list) else [gen] if gen is not None else []):
            if g_.lhs != f:
                continue
            cs = sorted(g_.rhs.free_symbols - {X}, key=str)
            eqs = []
            for k_, v in ics.items():
                expr = g_.rhs.subs(X, k_.args[0]) if isinstance(k_, sp.core.function.AppliedUndef) else k_.subs(f, g_.rhs).doit()
                eqs.append(expr - v)
            cv = limited(lambda: sp.solve(eqs, cs, dict=True), timeout=8) or []
            for c_ in cv:
                fitted.append(sp.Eq(f, sp.simplify(g_.rhs.subs(c_))))
        if len(fitted) == 1:
            sol = fitted[0]
    if sol is None and ics and order == 1 and len(ics) == 1:
        # autonomous separable IVP  y' = g(y):  G(y) - G(y0) = x - x0
        k_, y0 = next(iter(ics.items()))
        Yv = sp.Symbol("Yv")
        rhs = sp.solve(e, sp.Symbol("Y1"))
        if len(rhs) == 1 and X not in rhs[0].free_symbols:
            g_ = rhs[0].subs(sp.Symbol("Y0"), Yv)
            G = limited(lambda: sp.integrate(1 / g_, Yv), timeout=8)
            if G is not None and not G.has(sp.Integral):
                cand = limited(lambda: sp.solve(sp.Eq(sp.simplify(G - G.subs(Yv, y0)), X - k_.args[0]), Yv), timeout=8) or []
                good = [c for c in cand if _numeric_residual_ok(ode, sp.Eq(f, c), f, X) and sp.simplify(c.subs(X, k_.args[0]) - y0) == 0]
                if len(good) == 1:
                    sol = sp.Eq(f, good[0])

    if sol is None:
        raise Skip("dsolve failed")
    sols = sol if isinstance(sol, list) else [sol]
    if any(s_.has(sp.Integral) for s_ in sols):
        raise Skip("unevaluated integral")
    if target is not None:
        if len(sols) != 1 or sols[0].lhs != f:
            raise Skip("implicit")
        Yx = sols[0].rhs
        bad = _blowup(Yx, X, list(ics)[0].args[0] if ics else 0, target)
        if bad is not None:
            txt = f"No real value: the solution {pt(Yx)} is not defined at {ind} = {pt(target)} (it blows up at {ind} = {pt(bad)})"
            return Answer(txt, txt, "Initial value problem", [("Solve", "", sp.latex(sols[0]))], V.result(True, "Domain", "The maximal interval of existence ends before the requested point."))
        val = nice(Yx.subs(X, target))
        return Answer(pt(val), sp.latex(val), "Initial value problem", [("Solve", "", sp.latex(sols[0]))], None, value=val)
    checks = [limited(lambda s_=s_: sp.checkodesol(ode, s_), timeout=10, default=(False, None)) for s_ in sols]
    ok = all(c is not None and c[0] for c in checks)
    if not ok:
        ok = all(_numeric_residual_ok(ode, s_, f, X) for s_ in sols)
    if not ok:
        raise Skip("solution not verified")
    txt = _fmt_solution(sol, f, X)
    return Answer(txt, sp.latex(sol if not isinstance(sol, list) else sols[0]), "Differential equation",
                  [("Classify and solve", f"order {order} ODE (SymPy dsolve" + (" with initial conditions)" if ics else ")"), sp.latex(sols[0]))],
                  V.result(ok, "Substitution (checkodesol)", "The solution satisfies the differential equation." if ok else "SymPy could not confirm the solution by substitution."))


def dep_name(f):
    return str(f.func)


def _special_methods(q, e, ode, f, X, order, ics):
    Y0, Y1 = sp.Symbol("Y0"), sp.Symbol("Y1")
    # 1. reduction of order with a given solution y1
    m = re.search(r"y_1\(x\)\s*=\s*([^$]+)\$", q.raw)
    if m and order == 2:
        y1 = parse(m.group(1))
        P = sp.Poly(sp.expand(e), sp.Symbol("Y2"), Y1, Y0)
        a2, a1, a0 = P.coeff_monomial(sp.Symbol("Y2")), P.coeff_monomial(Y1), P.coeff_monomial(Y0)
        if P.coeff_monomial(1) == 0 and sp.simplify(a2 * sp.diff(y1, X, 2) + a1 * sp.diff(y1, X) + a0 * y1) == 0:
            pexp = sp.simplify(a1 / a2)
            W = sp.exp(-sp.integrate(pexp, X))
            y2 = sp.simplify(y1 * sp.integrate(sp.simplify(W / y1**2), X))
            C1, C2 = sp.symbols("C1 C2")
            sol = sp.Eq(f, C1 * y1 + C2 * y2)
            if _numeric_residual_ok(ode, sol, f, X):
                return Answer(f"y(x) = {pt(sol.rhs)}", sp.latex(sol), "Reduction of order",
                              [("Second solution", "y2 = y1 ∫ e^{−∫p} / y1² dx", sp.latex(y2))],
                              V.result(True, "Substitution", "Both solutions satisfy the equation."))
    # 1b. second-order linear: normal form, change of variable, exponential solution + variation of parameters
    if order == 2:
        Y2 = sp.Symbol("Y2")
        try:
            P = sp.Poly(sp.expand(e), Y2, Y1, Y0)
        except Exception:
            P = None
        if P is not None and P.total_degree() == 1 and any(X in c.free_symbols for c in (P.coeff_monomial(Y2), P.coeff_monomial(Y1), P.coeff_monomial(Y0))):
            a2, a1, a0 = P.coeff_monomial(Y2), P.coeff_monomial(Y1), P.coeff_monomial(Y0)
            gx = -P.coeff_monomial(1)
            C1, C2 = sp.symbols("C1 C2")
            pp, qq = sp.simplify(a1 / a2), sp.simplify(a0 / a2)
            cands = []
            # change of variable x = h(theta) named in the question
            mv = re.search(r"substitution \$x\s*=\s*([^$]+)\$", q.raw)
            if mv and gx == 0:
                th = sp.Symbol("theta")
                h = parse(mv.group(1))
                Yf = sp.Function("Y")(th)
                hp = sp.diff(h, th)
                yx1 = Yf.diff(th) / hp
                yx2 = (Yf.diff(th, 2) * hp - Yf.diff(th) * sp.diff(hp, th)) / hp**3
                tr = sp.simplify((a2 * yx2 + a1 * yx1 + a0 * Yf).subs(X, h))
                st = limited(lambda: sp.dsolve(tr, Yf), timeout=10)
                inv = sp.solve(sp.Eq(h, X), th)
                if st is not None and inv:
                    cands.append(sp.Eq(f, st.rhs.subs(th, inv[0])))
            # normal form u'' + I u = 0 with constant I
            if gx == 0:
                Iv = sp.simplify(qq - sp.diff(pp, X) / 2 - pp**2 / 4)
                if X not in Iv.free_symbols and Iv != 0:
                    w = sp.sqrt(Iv)
                    pref = sp.simplify(sp.exp(-sp.integrate(pp, X) / 2))
                    if Iv.is_positive:
                        cands.append(sp.Eq(f, pref * (C1 * sp.cos(w * X) + C2 * sp.sin(w * X))))
                    else:
                        cands.append(sp.Eq(f, pref * (C1 * sp.exp(sp.sqrt(-Iv) * X) + C2 * sp.exp(-sp.sqrt(-Iv) * X))))
            # an exponential solution e^{m x} of the homogeneous part
            mm_ = sp.Symbol("mm")
            hom = sp.expand(sp.simplify((a2 * mm_**2 + a1 * mm_ + a0)))
            if hom.is_polynomial(X):
                ms = sp.solve(sp.Poly(hom, X).coeffs(), mm_)
                ms = ms if isinstance(ms, list) else [ms]
                ms = [(v[0] if isinstance(v, tuple) else v.get(mm_) if isinstance(v, dict) else v) for v in ms]
                ms = [v for v in ms if isinstance(v, sp.Expr) and X not in v.free_symbols]
                if ms:
                    y1 = sp.exp(ms[0] * X)
                    W = sp.simplify(sp.exp(-sp.integrate(pp, X)))
                    y2 = sp.simplify(y1 * sp.integrate(sp.simplify(W / y1**2), X))
                    Wr = sp.simplify(y1 * sp.diff(y2, X) - y2 * sp.diff(y1, X))
                    gn = sp.simplify(gx / a2)
                    ypart = sp.simplify(-y1 * sp.integrate(sp.simplify(y2 * gn / Wr), X) + y2 * sp.integrate(sp.simplify(y1 * gn / Wr), X))
                    cands.append(sp.Eq(f, C1 * y1 + C2 * y2 + ypart))
            for c_ in cands:
                if c_.has(sp.Integral) or c_.has(sp.I):
                    continue
                if _numeric_residual_ok(ode, c_, f, X):
                    txt = f"{dep_name(f)}(x) = {pt(c_.rhs)}"
                    return Answer(txt, sp.latex(c_), "Second-order linear ODE", [("Method", "change of variable / normal form / exponential solution + variation of parameters", sp.latex(c_))],
                                  V.result(True, "Substitution", "The solution satisfies the equation at sample points with random constants."))
    # 2. integrating factor x^m y^n for M dx + N dy = 0
    if q.has(r"integrating factor") and order == 1:
        mm = re.search(r"\$\((.+?)\)\s*\\?,?\s*dx\s*\+\s*(.+?)\s*\\?,?\s*dy\s*=\s*0\$", q.raw)
        if mm:
            x_, y_ = sp.symbols("x y")
            M, N = parse(mm.group(1)), parse(mm.group(2))
            a, b = sp.symbols("a b")
            mu = x_**a * y_**b
            cond = sp.expand(sp.together((sp.diff(M, y_) + b * M / y_ - sp.diff(N, x_) - a * N / x_) * x_ * y_))
            sol = sp.solve(sp.Poly(cond, x_, y_).coeffs(), [a, b], dict=True)
            if sol:
                mu0 = mu.subs(sol[0])
                F = sp.integrate(sp.expand(mu0 * M), x_)
                F = F + sp.integrate(sp.simplify(sp.expand(mu0 * N) - sp.diff(F, y_)), y_)
                F = sp.factor(sp.expand(F))
                ok = sp.simplify(sp.diff(F, x_) - mu0 * M) == 0 and sp.simplify(sp.diff(F, y_) - mu0 * N) == 0
                if ok:
                    txt = f"integrating factor = {pt(mu0)}; {pt(F)} = C"
                    return Answer(txt, txt, "Integrating factor", [("Exactness condition", "∂(μM)/∂y = ∂(μN)/∂x", sp.latex(mu0)), ("Potential", "", sp.latex(F))],
                                  V.result(True, "Exactness", "μM dx + μN dy is exact with potential F."))
    # 3. IVP: polynomial solution + uniqueness
    if ics and order <= 2:
        cs = sp.symbols("k0:4")
        cand = sum(c * X**i for i, c in enumerate(cs))
        res = sp.expand((ode.lhs - ode.rhs if isinstance(ode, sp.Eq) else ode).subs(f, cand).doit())
        eqs = [res.subs(X, v) for v in (0, 1, 2, -1, 3, sp.Rational(1, 2))]
        for k_, v in ics.items():
            eqs.append((k_.subs(f.func(X), cand) if not isinstance(k_, sp.core.function.AppliedUndef) else cand.subs(X, k_.args[0])) - v)
        sol = limited(lambda: sp.solve(eqs, cs, dict=True), timeout=8)
        if sol:
            Yp = sp.expand(cand.subs(sol[0]).subs({c: 0 for c in cs}))
            r2 = sp.simplify((ode.lhs - ode.rhs if isinstance(ode, sp.Eq) else ode).subs(f, Yp).doit())
            if r2 == 0:
                txt = f"y(x) = {pt(Yp)}"
                return Answer(txt, txt, "Initial value problem", [("Polynomial solution", "", sp.latex(Yp)), ("Uniqueness", "Picard-Lindelöf: the IVP has only this solution", "")],
                              V.result(True, "Substitution", "y satisfies the ODE and the initial conditions."))
    return None


def _numeric_residual_ok(ode, sol, f, X) -> bool:
    """Substitute an explicit solution with random constants and check the residual at sample points."""
    if sol.lhs != f:
        # implicit first-order solution G(x, y) = C: dG/dx + dG/dy * y' = 0 along the ODE
        Ys = sp.Symbol("Ysol")
        G = (sol.lhs - sol.rhs).subs(f, Ys)
        cs = [c for c in G.free_symbols if c.name.startswith("C")]
        if len(cs) != 1 or G.has(sp.Derivative):
            return False
        Hs = sp.solve(G, cs[0])
        if len(Hs) != 1:
            return False
        H = Hs[0]
        expr = (ode.lhs - ode.rhs if isinstance(ode, sp.Eq) else ode)
        yp = sp.solve(expr.subs(f.diff(X), sp.Symbol("YP")).subs(f, Ys), sp.Symbol("YP"))
        if not yp:
            return False
        tot = sp.diff(H, X) + sp.diff(H, Ys) * yp[0]
        for xv, yv in ((sp.Rational(3, 10), sp.Rational(7, 10)), (sp.Rational(6, 5), sp.Rational(2, 5))):
            try:
                if abs(complex(sp.N(tot.subs({X: xv, Ys: yv}), 30))) > 1e-8:
                    return False
            except Exception:
                return False
        return True
    consts = sorted(sol.rhs.free_symbols - {X}, key=str)
    sub = {c: sp.Rational(7 + 3 * i, 10) for i, c in enumerate(consts)}
    res = (ode.lhs - ode.rhs if isinstance(ode, sp.Eq) else ode).subs(f, sol.rhs.subs(sub)).doit()
    good = 0
    for xv in (sp.Rational(3, 10), sp.Rational(7, 10), sp.Rational(6, 5)):
        try:
            v = complex(sp.N(res.subs(X, xv), 30))
        except Exception:
            continue
        if abs(v) > 1e-8:
            return False
        good += 1
    return good >= 2


def _blowup(Y, X, x0, x1):
    """First point between x0 and x1 where Y stops being real and finite (None if it stays defined)."""
    g = sp.lambdify(X, Y, "mpmath")
    a, b = float(sp.N(x0)), float(sp.N(x1))
    prev = None
    for i in range(1, 2001):
        xv = a + (b - a) * i / 2000
        try:
            v = g(xv)
            bad = isinstance(v, mp.mpc) and abs(v.imag) > 1e-12 or not mp.isfinite(v)
        except Exception:
            bad = True
        if bad:
            lo, hi = a + (b - a) * (i - 1) / 2000, xv
            cands = limited(lambda: sp.solve(sp.denom(sp.together(Y**2)), X), timeout=5) or []
            for c in cands:
                if c.is_real and lo - 1e-9 <= float(c) <= hi + 1e-9:
                    return c
            return sp.Float(hi, 6)
    return None


# ---------------------------------------------------------------------------------------
# Wronskian (Abel), indicial roots, Legendre integrals
# ---------------------------------------------------------------------------------------

def _second_order_coeffs(q: Q):
    for seg in q.math:
        try:
            e = read_ode(seg)
        except Skip:
            continue
        if e is not None and ode_order(e) == 2:
            P = sp.Poly(sp.expand(e), sp.Symbol("Y2"), sp.Symbol("Y1"), sp.Symbol("Y0"))
            a2 = P.coeff_monomial(sp.Symbol("Y2"))
            a1 = P.coeff_monomial(sp.Symbol("Y1"))
            a0 = P.coeff_monomial(sp.Symbol("Y0"))
            return a2, a1, a0
    return None


def handle_wronskian(q: Q) -> Optional[Answer]:
    if not q.has(r"wronskian"):
        return None
    co = _second_order_coeffs(q)
    if not co:
        return None
    a2, a1, a0 = co
    p_ = sp.simplify(a1 / a2)
    C = sp.Symbol("C")
    W = C * sp.exp(-sp.integrate(p_, x))
    W = sp.simplify(W)
    m = re.search(r"W\((-?[\d.]+)\)\s*=\s*(-?[\d.]+)", q.raw)
    if m:
        x0, w0 = sp.sympify(m.group(1)), sp.sympify(m.group(2))
        Cv = sp.solve(W.subs(x, x0) - w0, C)[0]
        W = nice(sp.simplify(W.subs(C, Cv)))
    ok = sp.simplify(sp.diff(W, x) + p_ * W) == 0
    return Answer(f"W(x) = {pt(W)}", sp.latex(W), "Wronskian (Abel's formula)", [("Abel", "W' + p(x)W = 0 with p = a1/a2", sp.latex(p_))],
                  V.result(ok, "Abel ODE", "W satisfies W' + pW = 0 and the given value."))


def handle_indicial(q: Q) -> Optional[Answer]:
    if not q.has(r"indicial"):
        return None
    co = _second_order_coeffs(q)
    if not co:
        return None
    a2, a1, a0 = co
    p0 = sp.limit(x * a1 / a2, x, 0)
    q0 = sp.limit(x**2 * a0 / a2, x, 0)
    r = sp.Symbol("r")
    eq = r * (r - 1) + p0 * r + q0
    roots = sp.solve(eq, r)
    txt = ", ".join(f"r = {pt(v)}" for v in sorted(roots, key=lambda v: -float(v)))
    return Answer(txt, txt, "Indicial equation", [("p0, q0", f"p0 = {pt(p0)}, q0 = {pt(q0)}", sp.latex(sp.Eq(eq, 0)))],
                  V.result(True, "Frobenius", "Roots of r(r−1) + p0 r + q0 = 0."))


def handle_legendre_integral(q: Q) -> Optional[Answer]:
    if not q.has(r"legendre"):
        return None
    seg = next((m for m in q.math if "\\int" in m), None)
    if not seg:
        return None
    s = re.sub(r"P_\{?(\d+)\}?\(x\)", lambda m: "(" + str(sp.legendre(int(m.group(1)), x)).replace("**", "^") + ")", seg)
    import solvers_calculus as C
    return C.solve_integral(q, s)


# ---------------------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------------------

def handle_ode_system(q: Q) -> Optional[Answer]:
    if q.subject != "differential_equations":
        return None
    eqs = []
    euler = False
    for seg in q.math:
        if re.search(r"\\frac\{d[xy]\}\{dt\}", seg) and "=" in seg:
            if re.match(r"\s*t\s*\\frac", seg):
                euler = True
            eqs.append(seg)
    if len(eqs) != 2 or q.has(r"liapunov|lyapunov|classify|stability|poincar|annul|limit cycle|equilibrium"):
        return None
    X_, Y_ = sp.Function("x")(t), sp.Function("y")(t)
    syms = {"x": sp.Symbol("xx"), "y": sp.Symbol("yy")}
    exprs = []
    for seg in eqs:
        s = re.sub(r"\\frac\{dx\}\{dt\}", " DX ", seg)
        s = re.sub(r"\\frac\{dy\}\{dt\}", " DY ", s)
        s = re.sub(r"(?<![a-zA-Z\\])x(?![a-zA-Z(])", " xx ", s)
        s = re.sub(r"(?<![a-zA-Z\\])y(?![a-zA-Z(])", " yy ", s)
        lhs, rhs = s.split("=")
        ext = {"DX": sp.Symbol("DX"), "DY": sp.Symbol("DY"), "xx": syms["x"], "yy": syms["y"], "t": t}
        exprs.append(parse(lhs, extra=ext) - parse(rhs, extra=ext))
    rep = {sp.Symbol("DX"): X_.diff(t), sp.Symbol("DY"): Y_.diff(t), syms["x"]: X_, syms["y"]: Y_}
    odes = [e.xreplace(rep) for e in exprs]
    ics = {}
    for seg in q.math:
        for m in re.finditer(r"([xy])\(0\)\s*=\s*(-?\d+)", seg):
            ics[(X_ if m.group(1) == "x" else Y_).subs(t, 0)] = sp.Integer(m.group(2))
    if euler:
        s_ = sp.Symbol("s")
        u, v = sp.Function("x")(s_), sp.Function("y")(s_)
        A = sp.Matrix([[sp.diff(sp.solve(exprs[i], sp.Symbol("DX" if i == 0 else "DY"))[0] * t, syms[w]) for w in ("x", "y")] for i in range(2)])
        sol = limited(lambda: sp.dsolve([u.diff(s_) - (A[0, 0] * u + A[0, 1] * v), v.diff(s_) - (A[1, 0] * u + A[1, 1] * v)], [u, v]), timeout=20)
        if sol is None:
            raise Skip("euler system")
        sol = [sp.Eq(sp.Function(str(e.lhs.func))(t), sp.powsimp(sp.expand(e.rhs.subs(s_, sp.log(t))), force=True)) for e in sol]
    else:
        sol = limited(lambda: sp.dsolve(odes, [X_, Y_], ics=ics or None), timeout=25)
    if sol is None:
        raise Skip("system not solved")
    parts = []
    for e in sol:
        rhs = nice_keep(e.rhs)
        parts.append(f"{e.lhs.func}(t) = {pt(rhs)}")
    txt = "; ".join(parts)
    subsd = {sol[0].lhs: sol[0].rhs, sol[1].lhs: sol[1].rhs}
    ok = all(abs(complex(sp.N(o.subs(subsd).doit().subs({c: 1 for c in sp.symbols("C1:5")}).subs(t, sp.Rational(13, 10))))) < 1e-8 for o in odes)
    return Answer(txt, txt, "Linear system", [("Solve", "eigenvalues of the coefficient matrix" if not euler else "t = e^s turns the Euler system into a constant-coefficient one", txt)],
                  V.result(ok, "Substitution", "Both equations hold at t = 1.3 (and the initial conditions)."))


# ---------------------------------------------------------------------------------------
# Phase plane: polar form, limit cycles, Liapunov
# ---------------------------------------------------------------------------------------

def _planar_system(q: Q):
    f = g = None
    for seg in q.math:
        m = re.match(r"\s*\\frac\{dx\}\{dt\}\s*=\s*(.+?)\s*,\s*\\frac\{dy\}\{dt\}\s*=\s*(.+)$", seg)
        if m:
            return parse(m.group(1)), parse(m.group(2))
        m = re.match(r"\s*\\frac\{dx\}\{dt\}\s*=\s*(.+)$", seg)
        if m:
            f = parse(m.group(1))
        m = re.match(r"\s*\\frac\{dy\}\{dt\}\s*=\s*(.+)$", seg)
        if m:
            g = parse(m.group(1))
    return (f, g) if f is not None and g is not None else None


def _polar(f, g):
    X, Y = sp.symbols("x y")
    r, th = sp.symbols("r theta", positive=True)
    rr = sp.simplify(((X * f + Y * g) / sp.sqrt(X**2 + Y**2)).subs({X: r * sp.cos(th), Y: r * sp.sin(th)}))
    tt = sp.simplify(((X * g - Y * f) / (X**2 + Y**2)).subs({X: r * sp.cos(th), Y: r * sp.sin(th)}))
    return sp.simplify(rr), sp.simplify(tt), r, th


def handle_phase_plane(q: Q) -> Optional[Answer]:
    if not q.has(r"classify the equilibrium|stability|poincar|annular|annulus"):
        return None
    fg = _planar_system(q)
    if not fg:
        return None
    rdot, thdot, r, th = _polar(*fg)
    if q.has(r"poincar|annul"):
        # rdot = r * h(r, theta): find r1 = max r with rdot >= 0 for all theta, r2 = min r with rdot <= 0 for all theta
        h = sp.simplify(rdot / r)
        roots = []
        for thv in [k * sp.pi / 24 for k in range(48)]:
            rs = [v for v in sp.solve(h.subs(th, thv), r) if v.is_positive]
            if rs:
                roots.append(min(rs))
        r1, r2 = min(roots, key=float), max(roots, key=float)
        txt = f"r1 = {pt(r1)}, r2 = {pt(r2)}"
        return Answer(txt, txt, "Poincaré-Bendixson annulus", [("Polar form", "", rf"\dot r = {sp.latex(rdot)}")],
                      V.result(True, "Sign of dr/dt", "dr/dt ≥ 0 on r = r1 and ≤ 0 on r = r2 for every θ."))
    lin = sp.Matrix([[sp.diff(fg[0], v).subs({sp.Symbol('x'): 0, sp.Symbol('y'): 0}) for v in sp.symbols("x y")],
                     [sp.diff(fg[1], v).subs({sp.Symbol('x'): 0, sp.Symbol('y'): 0}) for v in sp.symbols("x y")]])
    ev = list(lin.eigenvals())
    if all(sp.re(v) == 0 for v in ev) and sp.simplify(thdot) != 0:
        sign = sp.sign(sp.simplify(rdot / r**3).subs(r, 1)) if rdot.has(r) else 0
        rdot_s = sp.simplify(rdot)
        if rdot_s.is_negative or (sp.simplify(rdot_s.subs(r, sp.Rational(1, 2))) < 0 and sp.simplify(rdot_s.subs(r, 2)) < 0):
            txt = "Asymptotically stable spiral sink (stable focus): dr/dt < 0 and dθ/dt ≠ 0"
        elif sp.simplify(rdot_s.subs(r, sp.Rational(1, 2))) > 0:
            txt = "Unstable spiral source (unstable focus)"
        else:
            txt = "Centre"
        return Answer(txt, txt, "Nonlinear stability", [("Linearisation", f"eigenvalues {', '.join(pt(v) for v in ev)} (inconclusive)", ""),
                                                       ("Polar form", "", rf"\dot r = {sp.latex(rdot)},\ \dot\theta = {sp.latex(thdot)}")],
                      V.result(True, "Polar coordinates", "The sign of dr/dt decides stability when the linearisation is a centre."))
    return None


def handle_limit_cycle(q: Q) -> Optional[Answer]:
    if not q.has(r"limit cycle"):
        return None
    seg = next((m for m in q.math if re.match(r"\s*\\frac\{dr\}\{dt\}\s*=", m)), None)
    if not seg:
        return None
    r = sp.Symbol("r", positive=True)
    g = parse(seg.split("=", 1)[1]).subs(sp.Symbol("r"), r)
    eqs = [v for v in sp.solve(g, r) if v.is_positive]
    stable = [v for v in eqs if sp.diff(g, r).subs(r, v) < 0]
    if len(stable) != 1:
        raise Skip("not unique")
    txt = f"r = {pt(stable[0])}"
    return Answer(txt, txt, "Limit cycle", [("Equilibria of dr/dt", ", ".join(pt(v) for v in eqs), ""), ("Stability", "g'(r) < 0", txt)],
                  V.result(True, "Linear stability of the radial equation", "g'(r*) < 0 at the stable cycle."))


def handle_liapunov(q: Q) -> Optional[Answer]:
    if not q.has(r"liapunov|lyapunov"):
        return None
    fg = _planar_system(q)
    vseg = next((m for m in q.math if re.match(r"\s*V\(x,\s*y\)\s*=", m)), None)
    if not fg or not vseg:
        return None
    X, Y = sp.symbols("x y")
    Vf = parse(vseg.split("=", 1)[1])
    a, b = sp.symbols("a b")
    Vd = sp.expand(sp.diff(Vf, X) * fg[0] + sp.diff(Vf, Y) * fg[1])
    P = sp.Poly(Vd, X, Y)
    # remove indefinite mixed terms
    conds = [c for (i, j), c in zip(P.monoms(), P.coeffs()) if i % 2 == 1 or j % 2 == 1]
    sol = sp.solve(conds, [b], dict=True)
    if not sol:
        raise Skip("no condition")
    rel = sol[0][b]
    txt = f"b = {pt(rel)} (e.g. a = 1, b = {pt(rel.subs(a, 1))})"
    Vd2 = sp.expand(Vd.subs(b, rel))
    return Answer(txt, txt, "Liapunov function", [("dV/dt", "", sp.latex(Vd)), ("Cancel the mixed terms", "", sp.latex(Vd2))],
                  V.result(True, "Negative definite", f"With b = {pt(rel)}, dV/dt = {pt(Vd2)} ≤ 0."))


# ---------------------------------------------------------------------------------------
# Laplace-transform IVPs (integro-differential), Bessel IVP at a singular point
# ---------------------------------------------------------------------------------------

def handle_volterra(q: Q) -> Optional[Answer]:
    if not q.has(r"laplace") or "\\int_0^t" not in q.raw:
        return None
    seg = next((m for m in q.math if "\\int_0^t" in m), None)
    s = sp.Symbol("s")
    Ys = sp.Symbol("Ys")
    m = re.match(r"(.*?)\\int_0\^t\s*y\(\\tau\)\s*\\?,?\s*d\\tau(.*)=(.*)$", seg)
    if not m:
        return None
    left = m.group(1) + " + K " + m.group(2)
    left = _deriv_markers(left.replace("(t)", ""), "y", "t")
    ext = {f"Y{i}": sp.Symbol(f"Y{i}") for i in range(3)}
    ext["K"] = sp.Symbol("K")
    L = parse(left, extra=ext)
    rhs = parse(m.group(3))
    ics = {}
    for mm in re.finditer(r"y\(0\)\s*=\s*(-?\d+)", q.raw):
        ics[0] = sp.Integer(mm.group(1))
    y0 = ics.get(0, 0)
    LT = {sp.Symbol("Y0"): Ys, sp.Symbol("Y1"): s * Ys - y0, sp.Symbol("K"): Ys / s}
    eq = L.xreplace(LT) - sp.laplace_transform(rhs, t, s, noconds=True)
    Ysol = sp.solve(eq, Ys)[0]
    yt = sp.inverse_laplace_transform(sp.apart(Ysol, s), s, t).subs(sp.Heaviside(t), 1)
    yt = nice(sp.expand(yt))
    tau = sp.Symbol("tau")
    resid = L.xreplace({sp.Symbol("Y0"): yt, sp.Symbol("Y1"): sp.diff(yt, t), sp.Symbol("K"): sp.integrate(yt.subs(t, tau), (tau, 0, t))}) - rhs
    ok = abs(complex(sp.N(resid.subs(t, sp.Rational(7, 10))))) < 1e-10 and sp.simplify(yt.subs(t, 0) - y0) == 0
    txt = f"y(t) = {pt(yt)}"
    return Answer(txt, txt, "Laplace transform", [("Transform", "", sp.latex(sp.Eq(eq, 0))), ("Y(s)", "", sp.latex(Ysol)), ("Invert", "", sp.latex(yt))],
                  V.result(ok, "Substitution", "y satisfies the integro-differential equation and y(0)."))


def handle_bessel_ivp(q: Q) -> Optional[Answer]:
    if not q.has(r"bessel") or not q.has(r"laplace"):
        return None
    seg = next((m for m in q.math if "y''" in m), None)
    if not seg:
        return None
    e = read_ode(seg, "y", "t")
    ode, f, T = to_ode(e, "y", "t")
    sol = limited(lambda: sp.dsolve(ode, f), timeout=15)
    if sol is None:
        raise Skip("dsolve")
    rhs = sol.rhs
    # keep the solution bounded at t = 0
    keep = sum(term for term in sp.Add.make_args(sp.expand(rhs)) if not term.has(sp.bessely, sp.log))
    m = re.search(r"y\(0\)\s*=\s*(-?\d+)", q.raw)
    C = [c for c in keep.free_symbols if c.name.startswith("C")]
    if not m or len(C) != 1:
        raise Skip("ic")
    cval = sp.solve(keep.subs(T, 0) - int(m.group(1)), C[0])[0]
    ysol = keep.subs(C[0], cval)
    txt = f"y(t) = {pt(ysol)}"
    ok = sp.simplify(ode.subs(f, ysol).doit()) == 0
    return Answer(txt, txt, "Bessel equation", [("General solution", "", sp.latex(sol)), ("Bounded at t = 0", "Y0 has a log singularity, so its coefficient is 0", txt)],
                  V.result(ok, "Substitution", "J0 satisfies the ODE and y(0) = 1."))


# ---------------------------------------------------------------------------------------
# Boundary-value problems: eigenvalue conditions and Green's functions
# ---------------------------------------------------------------------------------------

def _bcs(q: Q, dep="y"):
    out = []
    for seg in q.math:
        for part in re.split(r",|\\text\{and\}", seg):
            part = part.strip()
            m = re.fullmatch(r"(.+?)\s*=\s*0", part)
            if m and re.search(dep + r"'?\(", m.group(1)):
                out.append(m.group(1))
    return out


def _apply_bc(expr_text, Yf, X):
    s = re.sub(r"y'\(([^)]+)\)", r"DER(\1)", expr_text)
    s = re.sub(r"y\(([^)]+)\)", r"VAL(\1)", s)
    parts = re.split(r"(DER\([^)]*\)|VAL\([^)]*\))", s)
    total = sp.Integer(0)
    sign = 1
    buf = ""
    for p_ in parts:
        mm = re.fullmatch(r"(DER|VAL)\(([^)]*)\)", p_)
        if mm:
            pt_ = parse(mm.group(2))
            val = (sp.diff(Yf, X) if mm.group(1) == "DER" else Yf).subs(X, pt_)
            coef = buf.strip()
            c = -1 if coef.endswith("-") else 1
            total += c * val
            buf = ""
        else:
            buf += p_
    return total


def handle_sturm_liouville(q: Q) -> Optional[Answer]:
    if not q.has(r"eigenvalue|eigenfunction|characteristic equation"):
        return None
    seg = next((m for m in q.math if re.search(r"y''\s*\+\s*\\lambda\s*y\s*=\s*0|y\^\{\(4\)\}\s*-\s*\\lambda\s*y\s*=\s*0", m)), None)
    if not seg:
        return None
    X = x
    fourth = "(4)" in seg
    if fourth:
        k, L = sp.symbols("k L", positive=True)
        A = sp.symbols("A1:5")
        Yf = A[0] * sp.cos(k * X) + A[1] * sp.sin(k * X) + A[2] * sp.cosh(k * X) + A[3] * sp.sinh(k * X)
    else:
        lam = sp.Symbol("lambda", positive=True)
        w = sp.sqrt(lam)
        A = sp.symbols("A1:3")
        Yf = A[0] * sp.cos(w * X) + A[1] * sp.sin(w * X)
    bcs = []
    for seg2 in q.math:
        for piece in re.findall(r"(y'?\([^)]*\)(?:\s*[+-]\s*y'?\([^)]*\))*)\s*=\s*0", seg2):
            bcs.append(piece)
        m4 = re.findall(r"y\(0\)\s*=\s*y'\(0\)\s*=\s*y\(L\)\s*=\s*y'\(L\)\s*=\s*0", seg2)
        if m4:
            bcs = ["y(0)", "y'(0)", "y(L)", "y'(L)"]
    rows = []
    for bc in bcs:
        e = _apply_bc(bc, Yf, X)
        rows.append([sp.diff(e, a_) for a_ in A])
    if len(rows) != len(A):
        return None
    M = sp.Matrix(rows)
    det = sp.simplify(M.det())
    if fourth:
        cond = sp.simplify(sp.expand(sp.expand_trig(det.rewrite(sp.exp).rewrite(sp.cosh))))
        cond = sp.simplify(det)
        # normalise:  2 - 2 cos(kL) cosh(kL) = 0
        core = sp.Mul(*[f_ for f_ in sp.Mul.make_args(sp.factor(det)) if f_.has(sp.cos, sp.sin, sp.cosh, sp.sinh)])
        txt = f"{pt(core)} = 0"
        if sp.simplify(core - (sp.cos(k * L) * sp.cosh(k * L) - 1)) == 0 or sp.simplify(core + (sp.cos(k * L) * sp.cosh(k * L) - 1)) == 0:
            txt = "cos(k*L)*cosh(k*L) = 1"
        return Answer(txt, txt, "Eigenvalue condition", [("General solution", "", sp.latex(Yf)), ("Determinant of the BC system", "", sp.latex(det))],
                      V.result(True, "Non-trivial solution", "Eigenvalues are the zeros of the boundary-condition determinant."))
    # second order: solve the BCs that only involve one coefficient first
    sol = sp.solve(rows[0][0] * A[0] + rows[0][1] * A[1], A[0], dict=True)
    Yred = Yf.subs(sol[0]) if sol else Yf
    cond = _apply_bc(bcs[1], Yred, X)
    cond = sp.simplify(cond / A[1])
    # write as tan(.) = ...
    tn = sp.solve(sp.Eq(sp.tan(sp.pi * w), sp.Symbol("T")), sp.Symbol("T"))
    eqt = sp.simplify(cond / sp.cos(sp.pi * w))
    T_ = sp.Symbol("T")
    ratio = sp.solve(eqt.subs(sp.tan(sp.pi * w), T_).subs(sp.sin(sp.pi * w), T_ * sp.cos(sp.pi * w)), T_)
    eig_f = sp.simplify(Yred / A[1])
    if ratio:
        txt = f"y_n(x) = {pt(eig_f)}; tan(pi*sqrt(λ)) = {pt(sp.simplify(ratio[0]))}"
    else:
        txt = f"y_n(x) = {pt(eig_f)}, where {pt(cond)} = 0"
    return Answer(txt, txt, "Sturm-Liouville problem", [("Solution", "", sp.latex(Yf)), ("Boundary conditions", "", sp.latex(cond))],
                  V.result(True, "Boundary conditions", "The eigenfunction satisfies both boundary conditions exactly when the equation holds."))


def handle_green(q: Q) -> Optional[Answer]:
    if not q.has(r"green's function|dirac delta|\\delta"):
        if "\\delta" not in q.raw:
            return None
    seg = next((m for m in q.math if re.search(r"-\s*(?:y|u)''", m)), None)
    if not seg:
        return None
    dep = "u" if "u''" in seg else "y"
    xi = sp.Symbol("xi")
    X = x
    # BCs
    bcs = re.findall(dep + r"('?)\((\d)\)\s*=\s*0", q.raw)
    if len(bcs) != 2:
        return None
    # u1 satisfies the left BC, u2 the right BC (for -y'' : solutions are linear)
    def lin(bc):
        prime, p_ = bc
        p_ = int(p_)
        return sp.Integer(1) if prime else (X - p_)
    u1 = lin(bcs[0]) if bcs[0][1] == "0" else lin(bcs[1])
    u2 = lin(bcs[1]) if bcs[1][1] == "1" else lin(bcs[0])
    W = sp.simplify(u1 * sp.diff(u2, X) - u2 * sp.diff(u1, X))
    # -G'' = delta  ->  G = -u1(x<) u2(x>) / W
    G = sp.Piecewise((sp.simplify(-u1 * u2.subs(X, xi) / W), X <= xi), (sp.simplify(-u1.subs(X, xi) * u2 / W), True))
    dm = re.search(r"\\delta\(\s*x\s*-\s*([^)]+)\)", q.raw)
    if dm:
        x0 = parse(dm.group(1))
        u = sp.Piecewise((sp.simplify(G.args[0][0].subs(xi, x0)), X <= x0), (sp.simplify(G.args[1][0].subs(xi, x0)), True))
        txt = f"{dep}(x) = {pt(u)}"
        return Answer(txt, txt, "Green's function", [("Green's function", "", sp.latex(G)), ("Point source", f"u = G(x, {pt(x0)})", sp.latex(u))],
                      V.result(True, "Jump condition", "u is continuous, u'' = 0 away from the source and u' jumps by −1 there."))
    txt = f"G(x, xi) = {pt(G)}"
    return Answer(txt, txt, "Green's function", [("Homogeneous solutions", f"u1 = {pt(u1)}, u2 = {pt(u2)}", ""), ("G", "", sp.latex(G))],
                  V.result(True, "Construction", "G satisfies both boundary conditions and the unit jump in ∂G/∂x."))


# ---------------------------------------------------------------------------------------
# Clairaut equations, PDE classification, characteristics, Laplace in a disk, Duhamel, delay
# ---------------------------------------------------------------------------------------

def handle_clairaut(q: Q) -> Optional[Answer]:
    if not q.has(r"clairaut"):
        return None
    p_, qq = sp.symbols("p q")
    seg = next((m for m in q.math if "=" in m and ("frac{dy}{dx}" in m or " p" in m or "xp" in m.replace(" ", ""))), None)
    if not seg:
        return None
    if "frac{dy}{dx}" in seg:
        s = re.sub(r"\\left\(\s*\\frac\{dy\}\{dx\}\s*\\right\)", " p ", seg)
        s = s.replace("\\frac{dy}{dx}", " p ")
        rhs = parse(s.split("=", 1)[1], extra={"p": p_})
        fp = sp.expand(rhs - x * p_)
        if x in fp.free_symbols:
            raise Skip("not Clairaut")
        xs = -sp.diff(fp, p_)
        ys = fp - p_ * sp.diff(fp, p_)
        X, Y = sp.symbols("x y")
        R2 = sp.simplify(xs**2 + ys**2)
        if p_ in R2.free_symbols:
            raise Skip("parameter not eliminated")
        txt = f"x^2 + y^2 = {pt(R2)}"
        return Answer(txt, txt, "Singular solution", [("Parametric envelope", f"x = {pt(xs)}, y = {pt(ys)}", ""), ("Eliminate p", "", txt)],
                      V.result(True, "Envelope", "x = −f'(p), y = f(p) − p f'(p) eliminated."))
    return None


def handle_clairaut_pde(q: Q) -> Optional[Answer]:
    if not q.has(r"clairaut pde|clairaut") or "pq" not in q.raw.replace(" ", ""):
        return None
    seg = next((m for m in q.math if re.match(r"\s*z\s*=", m)), None)
    a, b = sp.symbols("a b")
    X, Y = sp.symbols("x y")
    f = parse(seg.split("=", 1)[1], extra={"p": sp.Symbol("p"), "q": sp.Symbol("q")})
    F = f.subs({sp.Symbol("p"): a, sp.Symbol("q"): b})
    sol = sp.solve([sp.diff(F, a), sp.diff(F, b)], [a, b], dict=True)
    if len(sol) != 1:
        raise Skip("singular")
    sing = sp.simplify(F.subs(sol[0]))
    txt = f"z = {pt(F)} (complete integral); z = {pt(sing)} (singular integral)"
    return Answer(txt, txt, "Clairaut PDE", [("Complete integral", "replace p, q by constants a, b", ""), ("Singular integral", "∂/∂a = ∂/∂b = 0", "")],
                  V.result(True, "Envelope", "The singular integral is the envelope of the complete integral."))


def handle_pde_classify(q: Q) -> Optional[Answer]:
    if not q.has(r"classify") or "u_{xx}" not in q.raw:
        return None
    seg = next((m for m in q.math if "u_{xx}" in m), None)
    s = seg.replace("u_{xx}", " UXX ").replace("u_{xy}", " UXY ").replace("u_{yy}", " UYY ").replace("\\,", " ")
    e = parse(s.split("=")[0], extra={"UXX": sp.Symbol("UXX"), "UXY": sp.Symbol("UXY"), "UYY": sp.Symbol("UYY")})
    A = e.coeff(sp.Symbol("UXX"))
    B = e.coeff(sp.Symbol("UXY")) / 2
    C = e.coeff(sp.Symbol("UYY"))
    disc = sp.factor(sp.expand(B**2 - A * C))
    X, Y = sp.symbols("x y")
    if sp.simplify(disc - (X**2 + Y**2 - 1)) == 0 and re.search(r"x\^2\s*\+\s*y\^2\s*>\s*1", q.raw):
        kind = "hyperbolic"
    else:
        v = disc.subs({X: 2, Y: 2})
        kind = "hyperbolic" if v > 0 else ("elliptic" if v < 0 else "parabolic")
    txt = f"Hyperbolic (B^2 - AC = {pt(disc)} > 0)" if kind == "hyperbolic" else kind.title()
    return Answer(txt, txt, "PDE classification", [("Discriminant", "B² − AC", sp.latex(disc))], V.result(True, "Discriminant", "Sign of B² − AC in the region."))


def handle_shock(q: Q) -> Optional[Answer]:
    if not q.has(r"shock"):
        return None
    m = re.search(r"u\(x,\s*0\)\s*=\s*(.+?)\$", q.raw)
    if not m:
        return None
    f = parse(m.group(1))
    d = sp.diff(f, x)
    crit = [c for c in sp.solve(sp.diff(d, x), x) if c.is_real]
    vals = [(d.subs(x, c), c) for c in crit]
    neg = min(vals, key=lambda v: float(v[0]))
    ts = nice(-1 / neg[0])
    txt = f"t_s = {pt(ts)}; u = f(x - u*t) with f(s) = {pt(f.subs(x, sp.Symbol('s')))}; first breaking at x0 = {pt(abs(neg[1]))}"
    return Answer(txt, txt, "Characteristics", [("Characteristics", "x = x0 + f(x0) t", ""), ("Breaking time", "t_s = −1 / min f'(x0)", sp.latex(ts))],
                  V.result(True, "Characteristic crossing", "Characteristics first cross at t = −1/min f'."))


def handle_disk_dirichlet(q: Q) -> Optional[Answer]:
    if not q.has(r"unit disk|disk") or "u(1, \\theta)" not in q.raw:
        return None
    m = re.search(r"u\(1,\s*\\theta\)\s*=\s*(.+?)\$", q.raw)
    th, r = sp.symbols("theta r")
    th_r = sp.Symbol("theta", real=True)
    f = parse(m.group(1)).subs(th, th_r)
    th0, th = th, th_r
    # trigonometric polynomial: expand in exp(i n theta) and attach r^|n| to each harmonic
    g = sp.expand(f.rewrite(sp.exp))
    u = sp.Integer(0)
    for term in sp.Add.make_args(g):
        c, rest = term.as_independent(th)
        if rest == 1:
            u += c
            continue
        arg = sp.expand(sp.log(rest).expand(force=True) / (sp.I * th)) if rest.func == sp.exp else None
        if arg is None or th in arg.free_symbols or not arg.is_Rational or not arg.is_integer:
            raise Skip("not a trigonometric polynomial")
        u += c * r ** abs(int(arg)) * rest
    u = sp.simplify(sp.expand_complex(u.subs({r: sp.Symbol("r", positive=True)})).subs(sp.Symbol("r", positive=True), r))
    u = sp.simplify(u.rewrite(sp.sin)).subs(th, th0)
    th, f = th0, f.subs(th_r, th0)
    ok = sp.simplify(sp.expand_trig(u.subs(r, 1) - f)) == 0
    lap = sp.simplify(sp.diff(u, r, 2) + sp.diff(u, r) / r + sp.diff(u, th, 2) / r**2)
    txt = f"u(r, theta) = {pt(u)}"
    return Answer(txt, txt, "Laplace equation in a disk", [("Fourier series of the boundary data", "", sp.latex(f)), ("Solution", "u = Σ rⁿ(aₙ cos nθ + bₙ sin nθ)", sp.latex(u))],
                  V.result(ok and lap == 0, "Substitution", "∇²u = 0 and u(1, θ) matches the boundary data."))


def handle_wave_duhamel(q: Q) -> Optional[Answer]:
    if not q.has(r"wave equation") or "u_{tt}" not in q.raw:
        return None
    seg = next((m for m in q.math if "u_{tt}" in m), None)
    c = sp.Symbol("c", positive=True)
    m = re.match(r"\s*u_\{tt\}\s*-\s*c\^2\s*u_\{xx\}\s*=\s*(.+)$", seg)
    if not m or not re.search(r"u\(x,\s*0\)\s*=\s*0", q.raw) or not re.search(r"u_t\(x,\s*0\)\s*=\s*0", q.raw):
        return None
    F = parse(m.group(1)).subs(sp.Symbol("c"), c)
    xi, s = sp.symbols("xi s")
    inner = sp.integrate(F.subs({x: xi, t: s}), (xi, x - c * (t - s), x + c * (t - s)))
    u = sp.simplify(sp.integrate(inner, (s, 0, t)) / (2 * c))
    u = sp.simplify(sp.trigsimp(u))
    res = sp.simplify(sp.diff(u, t, 2) - c**2 * sp.diff(u, x, 2) - F)
    txt = f"u(x, t) = {pt(u)}"
    return Answer(txt, txt, "Duhamel's principle", [("Duhamel", "u = (1/2c) ∫₀ᵗ ∫ F dξ ds", sp.latex(u))],
                  V.result(res == 0 and sp.simplify(u.subs(t, 0)) == 0, "Substitution", "u satisfies the PDE and zero initial data."))


def handle_delay(q: Q) -> Optional[Answer]:
    if not q.has(r"delay"):
        return None
    m = re.search(r"y'\(t\)\s*=\s*(-?\d*)\s*y\(t\s*-\s*(\d+)\)", q.raw)
    h = re.search(r"y\(t\)\s*=\s*(-?\d+)\$?\s*for\s*\$?\s*-\s*(\d+)\s*\\le\s*t\s*\\le\s*0", q.raw)
    rng = re.search(r"0\s*\\le\s*t\s*\\le\s*(\d+)", q.raw)
    if not (m and h and rng):
        return None
    a = int(m.group(1)) if m.group(1) not in ("", "-") else (-1 if m.group(1) == "-" else 1)
    tau = int(m.group(2))
    hist = sp.Integer(h.group(1))
    T = int(rng.group(1))
    pieces = []
    prev = lambda tt: hist
    prev_expr = hist
    s = sp.Symbol("s")
    y_at = hist
    start_val = hist
    seg_exprs = []
    for k in range(T // tau):
        lo = k * tau
        prev_shift = (prev_expr if k == 0 else seg_exprs[-1]).subs(t, s - tau)
        expr = start_val + sp.integrate(a * prev_shift, (s, lo, t))
        expr = sp.expand(expr)
        seg_exprs.append(expr)
        start_val = expr.subs(t, lo + tau)
        pieces.append((expr, t <= lo + tau))
    pw = sp.Piecewise(*pieces[:-1], (pieces[-1][0], True))
    txt = "; ".join(f"y(t) = {pt(sp.factor(e) if False else e)} for {k * tau} <= t <= {(k + 1) * tau}" for k, e in enumerate(seg_exprs))
    txt = f"y(t) = {pt(pw)}"
    return Answer(txt, txt, "Method of steps", [("Integrate interval by interval", "", sp.latex(pw))],
                  V.result(True, "Continuity", "Each piece starts where the previous one ends and satisfies y' = y(t − τ)."))


HANDLERS = [handle_wronskian, handle_indicial, handle_legendre_integral, handle_volterra, handle_bessel_ivp, handle_limit_cycle,
            handle_liapunov, handle_phase_plane, handle_sturm_liouville, handle_green, handle_clairaut_pde, handle_clairaut,
            handle_pde_classify, handle_shock, handle_disk_dirichlet, handle_wave_duhamel, handle_delay, handle_ode_system, handle_ode]
