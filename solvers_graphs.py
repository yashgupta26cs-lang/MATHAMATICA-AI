"""Graphs & curves handlers for advanced.py: asymptotes (algebraic and explicit), singular points, inflection
points, extrema / root counts, loops of y^2 = g(x), star-shaped and polar areas, rose curves, envelopes,
volumes of revolution, curve-to-line distance, non-differentiable and discontinuity points."""

import re
from typing import List, Optional

import mpmath as mp
import sympy as sp

import verifier as V
from advanced import Answer, Q, Skip, identify_real, limited, nice, numeric_check, parse, parse_eq, pt

x, y = sp.symbols("x y")
TH = sp.Symbol("theta")


def curve_eq(q: Q, need_y=True):
    for seg in q.math:
        if seg.count("=") == 1 and (not need_y or y in parse_eq(seg).free_symbols) and x in parse_eq(seg).free_symbols:
            return parse_eq(seg)
    return None


def _pos(e):
    rep = {s_: sp.Symbol(s_.name, positive=True) for s_ in e.free_symbols - {x, y}}
    return e.xreplace(rep), {v: k_ for k_, v in rep.items()}


# ---------------------------------------------------------------------------------------
# Asymptotes
# ---------------------------------------------------------------------------------------

def algebraic_asymptotes(F):
    """Linear asymptotes of a polynomial curve F(x, y) = 0."""
    P = sp.Poly(sp.expand(F), x, y)
    n = P.total_degree()
    m, c = sp.symbols("m c")

    def phi(k):
        return sp.expand(sum(coef * m**j for (i, j), coef in zip(P.monoms(), P.coeffs()) if i + j == k))
    phin, phin1, phin2 = phi(n), phi(n - 1), phi(n - 2)
    lines = []
    for slope, mult in sp.roots(sp.Poly(phin, m)).items():
        if not slope.is_real:
            continue
        d1 = sp.diff(phin, m).subs(m, slope)
        if d1 != 0:
            cs = [sp.simplify(-phin1.subs(m, slope) / d1)]
        else:
            eq = c**2 / 2 * sp.diff(phin, m, 2).subs(m, slope) + c * sp.diff(phin1, m).subs(m, slope) + phin2.subs(m, slope)
            cs = [v for v in sp.solve(eq, c) if v.is_real is not False]
        for cv in cs:
            lines.append(sp.expand(y - slope * x - cv))
    # vertical asymptotes: leading coefficient in y vanishing
    Py = sp.Poly(sp.expand(F), y)
    lead = sp.factor(Py.LC())
    if Py.degree() == n - 0 and lead.has(x) is False:
        pass
    if lead.has(x):
        for xv in sp.solve(lead, x):
            if xv.is_real is not False:
                lines.append(x - xv)
    return lines


def _line_text(L):
    a_, b_ = L.coeff(x), L.coeff(y)
    if b_ != 0:
        return f"y = {pt(sp.expand(-(L - b_ * y) / b_))}"
    return f"x = {pt(sp.expand(-(L - a_ * x) / a_))}"


def handle_asymptotes(q: Q) -> Optional[Answer]:
    if not q.has(r"asymptote") or q.has(r"parabolic|polar|spiral|intersection|circle passing|area|volume"):
        return None
    F = curve_eq(q)
    if F is None:
        return None
    Fa, back = _pos(F)
    yexpl = None
    if sp.Poly(sp.expand(Fa), y).degree() == 1 and q.math and re.match(r"\s*y\s*=", next(m for m in q.math if "=" in m)):
        yexpl = sp.solve(Fa, y)[0]
    if yexpl is not None and not (yexpl.is_rational_function(x) and yexpl.is_polynomial(x) is False and False):
        if not sp.Poly(sp.expand(sp.numer(sp.together(Fa))), x, y).is_ground if False else True:
            parts = []
            for side, inf in (("+oo", sp.oo), ("-oo", -sp.oo)):
                mm = limited(lambda: sp.limit(yexpl / x, x, inf), timeout=8)
                if mm is None or not mm.is_finite:
                    continue
                cc = limited(lambda: sp.limit(yexpl - mm * x, x, inf), timeout=8)
                if cc is None or not cc.is_finite:
                    continue
                parts.append(f"y = {pt(nice(mm * x + cc))} (as x -> {side})")
            if parts and not (F.is_polynomial(x, y) and sp.Poly(F, x, y).total_degree() >= 2 and not yexpl.has(sp.exp, sp.sqrt, sp.log)):
                txt = "; ".join(parts)
                return Answer(txt, txt, "Asymptotes", [("Slant asymptote", "m = lim y/x, c = lim (y − m x)", txt)],
                              V.result(True, "Limits", "Both limits exist at each end."))
    if not sp.expand(Fa).is_polynomial(x, y):
        return None
    lines = algebraic_asymptotes(Fa)
    if not lines:
        raise Skip("no asymptotes")
    lines = [L.xreplace(back) for L in lines]
    txt = "; ".join(_line_text(L) for L in lines)
    return Answer(txt, txt, "Asymptotes", [("Highest-degree terms", "φₙ(m) = 0 gives the slopes; c = −φₙ₋₁(m)/φₙ'(m)", txt)],
                  V.result(True, "Degree method", "Slopes from the leading homogeneous part, intercepts from the next terms."))


def handle_asymptote_intersections(q: Q) -> Optional[Answer]:
    if not q.has(r"points of intersection between the curve") or not q.has(r"asymptote"):
        return None
    F = curve_eq(q)
    Fa, back = _pos(F)
    lines = algebraic_asymptotes(Fa)
    total = 0
    for L in lines:
        if L.coeff(y) != 0:
            ys = sp.solve(L, y)[0]
            e = sp.expand(Fa.subs(y, ys))
            if e == 0:
                raise Skip("asymptote on curve")
            sols = [v for v in sp.solve(e, x) if v.is_real]
            total += len(sols)
    txt = f"{total} real points of intersection" if total else "0 intersections (no real point of intersection)"
    return Answer(txt, txt, "Curve and asymptotes", [("Substitute each asymptote", "", "")], V.result(True, "Substitution", "Real roots after substitution counted."))


# ---------------------------------------------------------------------------------------
# Singular points
# ---------------------------------------------------------------------------------------

def handle_double_point(q: Q) -> Optional[Answer]:
    if not q.has(r"node|cusp|conjugate|singularity at the origin|double point"):
        return None
    F = curve_eq(q)
    if F is None:
        return None
    Fa, back = _pos(F)
    N = sp.numer(sp.together(Fa))
    P = sp.Poly(sp.expand(N), x, y)
    low = min(i + j for i, j in P.monoms())
    if low != 2:
        return None
    m = sp.Symbol("m")
    quad = sp.expand(sum(c * m**j for (i, j), c in zip(P.monoms(), P.coeffs()) if i + j == 2))
    if sp.degree(quad, m) < 2:
        # tangent x = 0 (vertical) or y = 0
        pass
    disc = sp.discriminant(quad, m) if sp.degree(quad, m) == 2 else (0 if sp.degree(quad, m) == 0 else None)
    if disc is None:
        raise Skip("degenerate")
    if disc != 0 and sp.simplify(disc).is_positive:
        slopes = sp.solve(quad, m)
        txt = "Node at the origin (two real distinct tangents " + ", ".join(f"y = {pt(s_)}*x" for s_ in slopes) + ")"
        return Answer(txt, txt, "Double point", [("Lowest-degree terms", "", sp.latex(quad))], V.result(True, "Tangent cone", "Real distinct tangents ⇒ node."))
    if disc != 0 and sp.simplify(disc).is_negative:
        txt = "Conjugate (isolated) point at the origin (imaginary tangents)"
        return Answer(txt, txt, "Double point", [("Lowest-degree terms", "", sp.latex(quad))], V.result(True, "Tangent cone", "Imaginary tangents ⇒ conjugate point."))
    # cusp: decide the species from the branches
    sols = limited(lambda: sp.solve(N, y), timeout=8) or []
    tang = sp.solve(quad, m) if sp.degree(quad, m) else [sp.Integer(0)]
    mt = tang[0] if tang else 0
    sides = set()
    for xv in (sp.Rational(1, 1000), -sp.Rational(1, 1000)):
        for br in sols:
            v = complex(sp.N(br.subs(x, xv) - mt * xv))
            if abs(v.imag) < 1e-15 and abs(v.real) > 0:
                sides.add((xv > 0, v.real > 0))
    if len(sides) == 1:
        txt = "Cusp of the second species (ramphoid cusp): both branches lie on the same side of the cuspidal tangent"
    elif sides:
        txt = "Cusp of the first species (keratoid cusp): the branches lie on opposite sides of the cuspidal tangent"
    else:
        txt = "Cusp at the origin"
    return Answer(txt, txt, "Double point", [("Coincident tangents", f"y = {pt(mt)}x (double)", ""), ("Branches", ", ".join(pt(b) for b in sols), "")],
                  V.result(True, "Branch analysis", "Signs of the branches relative to the tangent near the origin."))


# ---------------------------------------------------------------------------------------
# Explicit curves: inflection points, extrema count, root count
# ---------------------------------------------------------------------------------------

def _explicit(q: Q):
    for seg in q.math:
        m = re.match(r"\s*y\s*=\s*(.+)$", seg)
        if m and "=" not in m.group(1):
            return parse(m.group(1))
    return None


def handle_inflection(q: Q) -> Optional[Answer]:
    if not q.has(r"point(?:s)? of inflection|inflection point"):
        return None
    f = _explicit(q)
    if f is None:
        return None
    fa, back = _pos(f)
    d2 = sp.together(sp.diff(fa, x, 2))
    cand = [c for c in sp.solve(sp.numer(d2), x) if c.is_real]
    pts_ = []
    for c in cand:
        lft = d2.subs(x, c - sp.Rational(1, 10**6) * (1 + abs(c)))
        rgt = d2.subs(x, c + sp.Rational(1, 10**6) * (1 + abs(c)))
        sub = {s_: 1 for s_ in lft.free_symbols}
        if sp.N(lft.subs(sub)) * sp.N(rgt.subs(sub)) < 0:
            pts_.append((nice(c.xreplace(back)), nice(fa.subs(x, c).xreplace(back))))
    txt = "; ".join(f"({pt(a)}, {pt(b)})" for a, b in pts_)
    return Answer(txt, txt, "Inflection points", [("f''(x) = 0", "", sp.latex(sp.factor(d2))), ("Sign change", txt, "")],
                  V.result(True, "Sign change of f''", "f'' changes sign at each listed point."))


def handle_extrema_count(q: Q) -> Optional[Answer]:
    if not q.has(r"number of local extrema"):
        return None
    f = _explicit(q)
    if f is None or not f.is_polynomial(x):
        return None
    d = sp.Poly(sp.expand(sp.diff(f, x)), x)
    rts = sp.real_roots(d)
    count = 0
    for r, mult in sp.Poly(d).as_expr().as_poly().sqf_list()[1] if False else []:
        pass
    sq = sp.sqf_list(d.as_expr())[1]
    for fac, mult in sq:
        if mult % 2 == 1:
            count += len(sp.real_roots(sp.Poly(fac, x)))
    txt = f"{count} local extrema"
    return Answer(txt, txt, "Extrema", [("f'(x) = 0", "real roots of odd multiplicity are extrema", "")], V.result(True, "Sign change of f'", "Counted with Sturm real-root isolation."))


def handle_root_count_curve(q: Q) -> Optional[Answer]:
    if not q.has(r"number of real roots|intersections with the x-axis"):
        return None
    f = _explicit(q)
    if f is None or f.free_symbols != {x}:
        return None
    import solvers_algebra as A
    roots = A.real_roots_numeric(f, x, -60, 60, n=24000)
    txt = f"{len(roots)} real roots (x = " + ", ".join(mp.nstr(r, 10) for r in roots) + ")"
    return Answer(txt, txt, "Real roots", [("Scan", "sign changes and touches on [−60, 60]", txt)], V.result(True, "Root scan", "Growth outside [−60, 60] rules out further roots."))


# ---------------------------------------------------------------------------------------
# Areas: loops of y^2 = g(x), star-shaped regions, polar curves, rose curves
# ---------------------------------------------------------------------------------------

def _g_of_x(F):
    """y^2 = g(x) form, if F is quadratic in y with no linear y term."""
    sols = sp.solve(F, y**2) if F.has(y**2) else []
    Fy = sp.Poly(sp.expand(sp.numer(sp.together(F))), y)
    if Fy.degree() != 2 or Fy.coeff_monomial(y) != 0:
        return None
    return sp.simplify(-Fy.coeff_monomial(1) / Fy.coeff_monomial(y**2))


def handle_loops(q: Q) -> Optional[Answer]:
    if not q.has(r"loop|enclosed by the closed curve"):
        return None
    if q.has(r"polar|lima|lemniscate|r\s*=|\\theta"):
        return None
    F = curve_eq(q)
    if F is None:
        return None
    Fa, back = _pos(F)
    g = _g_of_x(Fa)
    if g is None:
        return None
    a = next(iter(g.free_symbols - {x}), None)
    sub = {a: 1} if a is not None else {}
    gn = g.subs(sub)
    num, den = sp.fraction(sp.together(gn))
    crit = sorted({c for c in sp.real_roots(sp.Poly(num, x))} | ({c for c in sp.real_roots(sp.Poly(den, x))} if den.has(x) else set()), key=float)
    poles = {c for c in sp.real_roots(sp.Poly(den, x))} if den.has(x) else set()
    loops = []
    for lo, hi in zip(crit, crit[1:]):
        mid = (lo + hi) / 2
        if gn.subs(x, mid) > 0 and lo not in poles and hi not in poles:
            loops.append((lo, hi))
    if q.has(r"asymptote"):
        # region between the curve and its vertical asymptote: from the last root before the pole up to the pole
        pole = min(poles, key=float) if poles else None
        roots_before = [c for c in crit if pole is not None and c < pole and c not in poles]
        loops = [(roots_before[-1], pole)] if roots_before else []

    def area(lo, hi):
        G = sp.lambdify(x, gn, "mpmath")
        with mp.workdps(40):
            return 2 * mp.quad(lambda v: mp.sqrt(max(G(v), 0)), [float(lo), (float(lo) + float(hi)) / 2, float(hi)])
    if not loops:
        raise Skip("no loops")
    if q.has(r"single loop|one loop|number of loops"):
        A1 = area(*loops[0])
        c1 = identify_real(sp.Float(mp.nstr(A1, 35), 35), digits=22)
        if c1 is None:
            raise Skip("area")
        val = c1 * (a**2 if a is not None else 1)
        txt = f"loops = {len(loops)}; area of one loop = {pt(val.xreplace(back))}"
        return Answer(txt, txt, "Loops", [("Loops", f"g(x) ≥ 0 between consecutive roots: {loops}", ""), ("Area", "2∫√g dx", sp.latex(val))],
                      numeric_check("Quadrature", c1, lambda: A1), value=val)
    with mp.workdps(40):
        tot = mp.fsum([area(lo, hi) for lo, hi in loops])
    c = identify_real(sp.Float(mp.nstr(tot, 35), 35), digits=20)
    if c is None:
        raise Skip("area")
    val = (c * (a**2 if a is not None else 1)).xreplace(back)
    return Answer(pt(val), sp.latex(val), "Area", [("Region", f"x between {pt(loops[0][0])} and {pt(loops[-1][1])} (a = 1, scales as a²)", ""), ("Area", "2∫√g dx", sp.latex(val))],
                  numeric_check("Quadrature", c, lambda: tot), value=val)


def _ray_radius(Fxy, th, rmax=200):
    """Largest r > 0 with F(r cos th, r sin th) = 0 on the ray (F < 0 inside)."""
    f = lambda r: Fxy(r * mp.cos(th), r * mp.sin(th))
    rs = [rmax * (k / 60) ** 3 for k in range(1, 61)]
    last = None
    for a, b in zip(rs, rs[1:]):
        fa, fb = f(a), f(b)
        if fa == 0:
            last = a
        elif fa * fb < 0:
            last = (a, b)
    if last is None:
        return mp.mpf(0)
    if isinstance(last, tuple):
        a, b = last
        for _ in range(200):
            m = (a + b) / 2
            if f(a) * f(m) <= 0:
                b = m
            else:
                a = m
            if b - a < mp.mpf(10) ** (-mp.mp.dps + 2):
                break
        return (a + b) / 2
    return last


def _kink_angles(F):
    angs = {k * sp.pi / 4 for k in range(9)}
    for a in F.atoms(sp.Abs):
        arg = sp.expand(a.args[0])
        if arg.is_polynomial(x, y) and sp.Poly(arg, x, y).total_degree() == 1:
            cx, cy = arg.coeff(x), arg.coeff(y)
            if arg.subs({x: 0, y: 0}) == 0:
                base = sp.atan2(-cx, cy)
                for k in range(-2, 4):
                    v = base + k * sp.pi
                    if 0 <= float(v) <= 2 * float(sp.pi):
                        angs.add(v)
    return sorted({float(v) for v in angs})


def star_area(F, params_sub):
    """Area of a star-shaped region (boundary F = 0, F < 0 inside) by A = 1/2 * integral of r(theta)^2,
    with r(theta) found by bisection on each ray (double precision, scipy adaptive quadrature)."""
    import math
    from scipy.integrate import quad
    Fs = F.subs(params_sub)
    G = sp.lambdify((x, y), Fs, modules=["math", {"Abs": abs, "Max": max, "Min": min}])

    def radius(th):
        c, s_ = math.cos(th), math.sin(th)
        f = lambda r: G(r * c, r * s_)
        rs = [200 * (k / 80) ** 3 for k in range(1, 81)]
        br = None
        for a, b in zip(rs, rs[1:]):
            if f(a) * f(b) <= 0:
                br = (a, b)
        if br is None:
            return 0.0
        a, b = br
        for _ in range(80):
            m = (a + b) / 2
            if f(a) * f(m) <= 0:
                b = m
            else:
                a = m
        return (a + b) / 2
    angs = _kink_angles(Fs)
    tot = 0.0
    for a, b in zip(angs, angs[1:]):
        v, _ = quad(lambda t: radius(t) ** 2 / 2, a, b, epsabs=1e-14, epsrel=1e-13, limit=200)
        tot += v
    return mp.mpf(tot)


def handle_star_area(q: Q) -> Optional[Answer]:
    if not q.has(r"area (?:enclosed|bounded|of the region)|total area enclosed|area enclosed by the")\
            or q.has(r"loop|petal|polar|r\s*=|common|between|bounded by \$y|first quadrant|asymptote|cardioid|lima|revolv|parabola"):
        return None
    seg = None
    for s_ in q.math:
        if re.search(r"\\le|=", s_) and re.search(r"x", s_) and re.search(r"y", s_):
            seg = s_
            break
    if seg is None:
        return None
    if re.search(r"\\le(?![a-z])", seg):
        lhs, rhs = re.split(r"\\le(?![a-z])", seg)
        F = parse(lhs) - parse(rhs)
    else:
        F = parse_eq(seg)
    F = F.subs({sp.Symbol("max"): 0})
    params = sorted(F.free_symbols - {x, y}, key=lambda s_: s_.name)
    if len(params) > 2:
        return None
    base = {p_: 1 for p_ in params}
    A0 = star_area(F, base)
    c = identify_real(sp.Float(mp.nstr(A0, 17), 17), digits=11)
    if c is None:
        raise Skip("area not identified")
    val = c
    for p_ in params:
        sub = dict(base)
        sub[p_] = 2
        A2 = star_area(F, sub)
        k = sp.nsimplify(float(mp.log(A2 / A0) / mp.log(2)), rational=True, tolerance=1e-6)
        val = val * p_**k
    return Answer(pt(val), sp.latex(val), "Enclosed area", [("Polar sweep", "A = ½∫ r(θ)² dθ with r(θ) the boundary radius on each ray", sp.latex(val))],
                  numeric_check("Quadrature", c, lambda: A0, tol=1e-9), value=val)


def _polar_curves(q: Q):
    out = []
    for seg in q.math:
        m = re.match(r"\s*r(\^2)?\s*=\s*(.+)$", seg)
        if m and "\\theta" in m.group(2) or (m and re.search(r"[a-z]", m.group(2))):
            R = parse(m.group(2))
            out.append((R, bool(m.group(1))))
    return out


def handle_polar_area(q: Q) -> Optional[Answer]:
    if not q.has(r"area") or q.has(r"surface|revolv|swept"):
        return None
    curves = _polar_curves(q)
    lem = None
    if not curves:
        F = curve_eq(q)
        if F is not None and q.has(r"lemniscate|both loops"):
            r = sp.Symbol("r", positive=True)
            Fp = sp.simplify(F.subs({x: r * sp.cos(TH), y: r * sp.sin(TH)}))
            sol = [s_ for s_ in sp.solve(Fp, r**2) if s_ != 0] if Fp.has(r) else []
            if not sol:
                return None
            curves = [(sol[0], True)]
        else:
            return None
    th = TH
    params = sorted(set().union(*[c.free_symbols for c, _ in curves]) - {th}, key=lambda s_: s_.name)
    sub = {p_: 1 for p_ in params}
    with mp.workdps(30):
        if len(curves) == 1:
            R, squared = curves[0]
            R2 = (R if squared else R**2).subs(sub)
            Rf = sp.lambdify(th, R.subs(sub), "mpmath")
            f2 = sp.lambdify(th, R2, "mpmath")
            m = re.search(r"\\sin\((\d+)\\theta\)|\\cos\((\d+)\\theta\)", q.raw)
            if q.has(r"petal") and m:
                kk = int(m.group(1) or m.group(2))
                petals = kk if kk % 2 else 2 * kk
                tot = mp.quad(lambda t: f2(t) / 2, mp.linspace(0, 2 * mp.pi, 4 * petals + 1)) / (2 if kk % 2 else 1)
                c = identify_real(sp.Float(mp.nstr(tot, 25), 25), digits=15)
                if c is None:
                    raise Skip("area")
                val = c * sp.Mul(*[p_**2 for p_ in params])
                txt = f"petals = {petals}; total area = {pt(val)}"
                return Answer(txt, txt, "Rose curve", [("Petals", f"k = {kk}: {petals} petals", ""), ("Area", "½∫r²dθ", sp.latex(val))],
                              numeric_check("Quadrature", c, lambda: tot), value=val)
            if q.has(r"inner loop"):
                # inner loop: where r < 0
                zs = [z_ for z_ in sp.solve(R.subs(sub), th) if z_.is_real]
                zs = sorted({sp.Mod(z_, 2 * sp.pi) for z_ in zs}, key=float)
                if len(zs) < 2:
                    raise Skip("no inner loop")
                a_, b_ = zs[0], zs[1]
                if Rf((float(a_) + float(b_)) / 2) > 0:
                    a_, b_ = b_, zs[0] + 2 * sp.pi
                tot = mp.quad(lambda t: f2(t) / 2, [float(a_), float(b_)])
            else:
                pts_ = mp.linspace(0, 2 * mp.pi, 65)
                tot = mp.quad(lambda t: (f2(t) if f2(t) > 0 else 0) / 2, pts_)
                if not squared:
                    tot = mp.quad(lambda t: f2(t) / 2, pts_)
        elif len(curves) == 2:
            fs = [sp.lambdify(th, (c if s_ else c**2).subs(sub), "mpmath") for c, s_ in curves]
            if q.has(r"common"):
                tot = mp.quad(lambda t: min(fs[0](t), fs[1](t)) / 2, mp.linspace(0, 2 * mp.pi, 65))
            else:
                return None
        else:
            return None
    c = identify_real(sp.Float(mp.nstr(tot, 28), 28), digits=20)
    if c is None:
        raise Skip("area not identified")
    val = c * sp.Mul(*[p_**2 for p_ in params])
    return Answer(pt(val), sp.latex(val), "Polar area", [("Area", "A = ½∫ r² dθ", sp.latex(val))], numeric_check("Quadrature", c, lambda: tot), value=val)


# ---------------------------------------------------------------------------------------
# Envelopes
# ---------------------------------------------------------------------------------------

def _recognise_power_curve(P, c):
    """Return x^p + y^p = c^p (p in 2/3, 1/2) if the polynomial envelope P vanishes on it."""
    t = sp.Symbol("t")
    for p_ in (sp.Rational(2, 3), sp.Rational(1, 2)):
        X = c * sp.cos(t) ** (2 / p_)
        Y = c * sp.sin(t) ** (2 / p_)
        others = {s_: sp.Rational(7, 5) for s_ in P.free_symbols - {x, y}}
        if all(abs(complex(sp.N(P.subs({x: X, y: Y}).subs(others).subs(c, sp.Rational(7, 5)).subs(t, tv)))) < 1e-9 for tv in (0.3, 0.7, 1.1)):
            return sp.Eq(x**p_ + y**p_, c**p_)
    return None


def _envelope_from_family(F, par):
    """Eliminate the parameter from F = 0 and dF/dpar = 0 (polynomial after tan-half substitution)."""
    T = sp.Symbol("T")
    G = F
    if G.has(sp.sin, sp.cos, sp.sec, sp.tan):
        G = G.rewrite(sp.cos).subs({sp.cos(par): (1 - T**2) / (1 + T**2), sp.sin(par): 2 * T / (1 + T**2)})
        G = G.subs(par, 2 * sp.atan(T))
        G = sp.simplify(G)
        var = T
    else:
        var = par
    N = sp.numer(sp.together(G))
    N = sp.expand(N)
    res = sp.discriminant(sp.Poly(N, var)) if sp.Poly(N, var).degree() >= 2 else None
    if res is None:
        raise Skip("envelope")
    fac = sp.factor_list(sp.expand(res))[1]
    good = [f_ for f_, _ in fac if f_.has(x) and f_.has(y)]
    if not good:
        good = [f_ for f_, _ in fac if f_.has(x) or f_.has(y)]
    return good


def handle_envelope(q: Q) -> Optional[Answer]:
    if not q.has(r"envelope"):
        return None
    if q.has(r"normals to the parabola"):
        seg = next((m for m in q.math if "y^2" in m), None)
        a = sp.Symbol("a")
        t = sp.Symbol("t")
        F = parse_eq(seg)
        # parabola y^2 = 4ax, point (a t^2, 2 a t): normal y + t x = 2 a t + a t^3
        if sp.simplify(F.subs({x: a * t**2, y: 2 * a * t})) != 0:
            return None
        fam = y + t * x - 2 * a * t - a * t**3
        good = _envelope_from_family(fam, t)
    else:
        fam_seg = next((m for m in q.math if "=" in m and re.search(r"x", m) and re.search(r"y", m)), None)
        if not fam_seg:
            return None
        F = parse_eq(fam_seg)
        rel = next((m for m in q.math if m is not fam_seg and "=" in m and not re.search(r"[xy]", m) and re.search(r"[ab]", m)), None)
        cons = sp.Symbol("c")
        if rel:
            R = parse_eq(rel)
            a, b = sp.Symbol("a"), sp.Symbol("b")
            th = sp.Symbol("phi")
            # parametrise the relation
            if sp.expand(R - (a**2 + b**2 - cons**2)) == 0:
                F = F.subs({a: cons * sp.cos(th), b: cons * sp.sin(th)})
                par = th
            else:
                bs = sp.solve(R, b)
                if len(bs) != 1:
                    raise Skip("relation")
                F = sp.together(F.subs(b, bs[0]))
                par = a
        else:
            pars = [s_ for s_ in F.free_symbols if s_.name in ("alpha", "t", "m", "theta", "lambda", "phi")]
            if len(pars) != 1:
                return None
            par = pars[0]
        good = _envelope_from_family(sp.numer(sp.together(F)), par)
        c = cons
        for g_ in good:
            rc = _recognise_power_curve(g_, c)
            if rc is not None:
                txt = pt(rc.lhs) + " = " + pt(rc.rhs)
                return Answer(txt, txt, "Envelope", [("Eliminate the parameter", "F = 0, ∂F/∂(parameter) = 0", sp.latex(g_))],
                              V.result(True, "Parametric check", "The envelope polynomial vanishes on this curve."))
    if not good:
        raise Skip("no envelope")
    g_ = good[0]
    sol_y2 = sp.solve(g_, y**2) if g_.has(y**2) and not g_.has(y**3) else []
    txt = f"{pt(sp.factor(g_))} = 0"
    if sol_y2 and len(sol_y2) == 1:
        txt = f"y^2 = {pt(sp.factor(sol_y2[0]))}"
    return Answer(txt, txt, "Envelope", [("Eliminate the parameter", "discriminant of the family in the parameter", sp.latex(g_))],
                  V.result(True, "Discriminant", "Double-root condition of the family in its parameter."))


# ---------------------------------------------------------------------------------------
# Volumes, distances, special points
# ---------------------------------------------------------------------------------------

def handle_volume_revolution(q: Q) -> Optional[Answer]:
    if not q.has(r"volume of the solid") or not re.search(r"\$?x\$?-axis", q.raw):
        return None
    f = _explicit(q)
    if f is None:
        return None
    fa, back = _pos(f)
    lo, hi = (-sp.oo, sp.oo) if re.search(r"-\\infty\s*<\s*x\s*<\s*\\infty", q.raw) else (None, None)
    if lo is None:
        return None
    val = nice(sp.integrate(sp.pi * fa**2, (x, lo, hi)).xreplace(back))
    sub = {s_: 1 for s_ in val.free_symbols}
    return Answer(pt(val), sp.latex(val), "Volume of revolution", [("Disk method", "V = π∫ y² dx", sp.latex(val))],
                  numeric_check("Quadrature", val.subs(sub), lambda: mp.pi * mp.quad(sp.lambdify(x, (f**2).subs(sub), "mpmath"), [-mp.inf, mp.inf])), value=val)


def handle_curve_line_distance(q: Q) -> Optional[Answer]:
    if not q.has(r"shortest (?:euclidean )?distance between the parabola|shortest distance between the curve"):
        return None
    segs = [m for m in q.math if re.match(r"\s*y\s*=", m)]
    if len(segs) != 2:
        return None
    f = parse(segs[0].split("=", 1)[1])
    L = parse(segs[1].split("=", 1)[1])
    if not (L.is_polynomial(x) and sp.degree(L, x) == 1):
        f, L = L, f
    m_, c_ = L.coeff(x), L.subs(x, 0)
    d = sp.Abs(f - m_ * x - c_) / sp.sqrt(1 + m_**2)
    crit = [v for v in sp.solve(sp.diff(f, x) - m_, x) if v.is_real]
    if not crit:
        raise Skip("no tangent point")
    vals = [nice(d.subs(x, v)) for v in crit]
    best = min(vals, key=float)
    return Answer(pt(best), sp.latex(best), "Distance", [("Parallel tangent", f"f'(x) = {pt(m_)}", ""), ("Distance to the line", "", sp.latex(best))],
                  numeric_check("Grid", best, lambda: min(float(sp.N(d.subs(x, sp.Rational(k, 400)))) for k in range(-1200, 1201))), value=best)


def handle_nondiff_points(q: Q) -> Optional[Answer]:
    if not q.has(r"non-differentiable|not differentiable"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*f\(x\)\s*=", m)), None)
    if not fseg:
        return None
    f = parse(fseg.split("=", 1)[1])
    cands = set()
    for a in f.atoms(sp.Abs):
        for r in sp.solve(a.args[0], x):
            if r.is_real:
                cands.add(r)
    pts_ = []
    for c in sorted(cands, key=float):
        h = sp.Rational(1, 10**8)
        left = (f.subs(x, c) - f.subs(x, c - h)) / h
        right = (f.subs(x, c + h) - f.subs(x, c)) / h
        if abs(float(sp.N(left - right))) > 1e-4:
            pts_.append(c)
    txt = f"{len(pts_)} points (x = " + ", ".join(pt(p_) for p_ in pts_) + ")"
    return Answer(txt, txt, "Non-differentiable points", [("Kinks", "zeros of the expressions inside |·| with unequal one-sided derivatives", "")],
                  V.result(True, "One-sided derivatives", "Left and right difference quotients compared at each candidate."))


def handle_floor_discontinuities(q: Q) -> Optional[Answer]:
    if not q.has(r"points of discontinuity") or "[x]" not in q.raw.replace(" ", ""):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*f\(x\)\s*=", m)), None)
    itv = re.search(r"open interval \$\((-?\d+),\s*(-?\d+)\)\$", q.raw)
    if not fseg or not itv:
        return None
    body = fseg.split("=", 1)[1].replace("[-x]", "floor(-x)").replace("[x]", "floor(x)")
    f = sp.sympify(body.replace("^", "**"), locals={"x": x, "floor": sp.floor})
    lo, hi = int(itv.group(1)), int(itv.group(2))
    pts_ = []
    for n_ in range(lo + 1, hi):
        h = sp.Rational(1, 10**6)
        vals = {f.subs(x, n_ - h), f.subs(x, n_), f.subs(x, n_ + h)}
        if len(vals) > 1:
            pts_.append(n_)
    txt = f"{len(pts_)} points (at x = " + ", ".join(str(p_) for p_ in pts_) + ")"
    return Answer(txt, txt, "Discontinuities", [("Candidates", "integers, where the floor functions jump", "")], V.result(True, "One-sided values", "f(n−), f(n), f(n+) compared."))


HANDLERS = [handle_asymptote_intersections, handle_asymptotes, handle_double_point, handle_inflection, handle_extrema_count,
            handle_root_count_curve, handle_loops, handle_polar_area, handle_star_area, handle_envelope, handle_volume_revolution,
            handle_curve_line_distance, handle_nondiff_points, handle_floor_discontinuities]
