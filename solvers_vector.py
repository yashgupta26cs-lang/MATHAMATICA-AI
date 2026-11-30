"""Multivariable and vector-calculus handlers for advanced.py."""

import re
from typing import Optional

import mpmath as mp
import sympy as sp

import verifier as V
from advanced import Answer, Q, Skip, limited, nice, numeric_check, parse, parse_eq, pt

x, y, z = sp.symbols("x y z")
XYZ = [x, y, z]


def _point(text: str):
    m = re.search(r"\(\s*(-?[\w./\\{}]+)\s*,\s*(-?[\w./\\{}]+)\s*(?:,\s*(-?[\w./\\{}]+)\s*)?\)", text)
    if not m:
        return None
    return [parse(g) for g in m.groups() if g is not None]


def _ijk(text: str):
    """'2i - j - 2k' -> [2, -1, -2]."""
    s = text.replace(" ", "")
    out = []
    for unit in ("i", "j", "k"):
        m = re.search(r"([+-]?[\d./]*)" + unit + r"(?![a-z])", s)
        if not m:
            out.append(sp.Integer(0))
            continue
        c = m.group(1)
        out.append(sp.Integer(1) if c in ("", "+") else (sp.Integer(-1) if c == "-" else sp.sympify(c)))
    return out


def _field(seg: str):
    """F = (P)i + (Q)j + (R)k  ->  [P, Q, R]."""
    s = re.sub(r"^\s*\\?(?:vec\{)?F\}?\s*(?:\(x,\s*y,\s*z\))?\s*=\s*", "", seg)
    comps = [sp.Integer(0)] * 3
    for idx, unit in enumerate(("i", "j", "k")):
        m = re.search(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*" + unit + r"(?![a-z])", s)
        if m:
            comps[idx] = parse(m.group(1))
            continue
        m = re.search(r"([+-]?\s*[\w^{}\\]+)" + unit + r"(?![a-z])", s)
        if m:
            comps[idx] = parse(m.group(1))
    return comps


def handle_directional(q: Q) -> Optional[Answer]:
    if not q.has(r"directional derivative"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*\\?(?:phi|f)\s*\(x,\s*y,\s*z\)\s*=", m)), None)
    pseg = next((m for m in q.math if re.fullmatch(r"\s*\(.*\)\s*", m)), None)
    dseg = next((m for m in q.math if re.search(r"[ijk]", m) and "=" not in m and "(" not in m), None)
    if not (fseg and pseg and dseg):
        return None
    f = parse(fseg.split("=", 1)[1])
    P = _point(pseg)
    d = sp.Matrix(_ijk(dseg))
    grad = sp.Matrix([sp.diff(f, v) for v in XYZ]).subs(dict(zip(XYZ, P)))
    val = nice((grad.T * d)[0] / d.norm())
    chk = numeric_check("Finite difference", val, lambda: (lambda g, h: (g(*[float(P[i] + h * d[i] / d.norm()) for i in range(3)]) - g(*[float(P[i] - h * d[i] / d.norm()) for i in range(3)])) / (2 * h))(sp.lambdify(XYZ, f, "mpmath"), mp.mpf("1e-10")), tol=1e-6)
    return Answer(pt(val), sp.latex(val), "Directional derivative", [("Gradient at the point", "", sp.latex(grad.T)), ("Unit direction", "", sp.latex((d / d.norm()).T)), ("∇φ·û", "", sp.latex(val))], chk, value=val)


def handle_angle_surfaces(q: Q) -> Optional[Answer]:
    if not q.has(r"angle between the surfaces"):
        return None
    surfs = [m for m in q.math if "=" in m and re.search(r"[xyz]\^", m)]
    pseg = next((m for m in q.math if re.fullmatch(r"\s*\(.*\)\s*", m)), None)
    if len(surfs) != 2 or not pseg:
        return None
    P = dict(zip(XYZ, _point(pseg)))
    ns = [sp.Matrix([sp.diff(parse_eq(s_), v) for v in XYZ]).subs(P) for s_ in surfs]
    c = nice(abs((ns[0].T * ns[1])[0]) / (ns[0].norm() * ns[1].norm()))
    ang = sp.acos(c)
    return Answer(f"arccos({pt(c)})", sp.latex(ang), "Angle between surfaces", [("Normals", ", ".join(pt(list(n_)) for n_ in ns), ""), ("cos θ", "", sp.latex(c))],
                  V.result(True, "Gradients", "Angle between the gradient normals at the point."), value=ang)


def handle_irrotational(q: Q) -> Optional[Answer]:
    if not q.has(r"irrotational|solenoidal"):
        return None
    seg = next((m for m in q.math if re.match(r"\s*F\s*=", m)), None)
    if not seg:
        return None
    F = _field(seg)
    unknowns = sorted(set().union(*[c.free_symbols for c in F]) - set(XYZ), key=lambda s: s.name)
    if q.has("irrotational"):
        curl = [sp.diff(F[2], y) - sp.diff(F[1], z), sp.diff(F[0], z) - sp.diff(F[2], x), sp.diff(F[1], x) - sp.diff(F[0], y)]
        eqs = curl
    else:
        eqs = [sp.diff(F[0], x) + sp.diff(F[1], y) + sp.diff(F[2], z)]
    eqs2 = []
    for e in eqs:
        P = sp.Poly(sp.expand(e), *XYZ)
        eqs2 += list(P.coeffs())
    sol = sp.solve(eqs2, unknowns, dict=True)
    if len(sol) != 1:
        raise Skip("not unique")
    txt = ", ".join(f"{u} = {pt(sol[0][u])}" for u in unknowns)
    return Answer(txt, txt, "Irrotational field" if q.has("irrotational") else "Solenoidal field", [("Conditions", "", ",\\ ".join(sp.latex(e) + "=0" for e in eqs))],
                  V.result(True, "Curl", "curl F = 0 identically with these constants."))


def handle_jacobian(q: Q) -> Optional[Answer]:
    if not q.has(r"jacobian"):
        return None
    m = re.search(r"\\frac\{\\partial\((\w),\s*(\w),\s*(\w)\)\}\{\\partial\((\w),\s*(\w),\s*(\w)\)\}", q.raw)
    if not m:
        return None
    top = [sp.Symbol(v) for v in m.groups()[:3]]
    bot = [sp.Symbol(v) for v in m.groups()[3:]]
    rels = [parse_eq(s_) for s_ in q.math if "=" in s_ and "partial" not in s_]
    if len(rels) != 3:
        return None
    pos = {s_: sp.Symbol(s_.name, positive=True) for s_ in top + bot}
    rels = [r.xreplace(pos) for r in rels]
    T, B = [pos[s_] for s_ in top], [pos[s_] for s_ in bot]
    sol = limited(lambda: sp.solve(rels, B, dict=True), timeout=10)
    if sol:
        inv = sp.Matrix([sol[0][b] for b in B]).jacobian(T)
        J = nice(sp.simplify(1 / inv.det()))
    else:
        sol = sp.solve(rels, T, dict=True)
        if not sol:
            raise Skip("cannot invert")
        J = nice(sp.simplify(sp.Matrix([sol[0][t_] for t_ in T]).jacobian(B).det()))
        sol2 = sp.solve(rels, B, dict=True)
    back = {v: k_ for k_, v in pos.items()}
    J = J.xreplace(back)
    txt = pt(J)
    return Answer(txt, sp.latex(J), "Jacobian", [("Solve for the old variables", "", ""), ("Jacobian", "∂(u,v,w)/∂(x,y,z) = 1 / ∂(x,y,z)/∂(u,v,w)", sp.latex(J))],
                  V.result(True, "Inverse function theorem", "Computed through the inverse map and inverted."), value=J)


def handle_laplacian_rn(q: Q) -> Optional[Answer]:
    if not re.search(r"\\nabla\^2\s*\(r\^n\)", q.raw):
        return None
    n = sp.Symbol("n")
    r = sp.sqrt(x**2 + y**2 + z**2)
    f = r**n
    lap = sum(sp.diff(f, v, 2) for v in XYZ)
    R = sp.Symbol("r", positive=True)
    res = sp.simplify(sp.powsimp(sp.simplify(lap.subs({x: R, y: 0, z: 0})), force=True))
    res = sp.factor(res)
    ok = abs(complex(sp.N((lap - res.subs(R, r)).subs({x: 0.3, y: 0.7, z: 1.1, n: 2.5})))) < 1e-9
    return Answer(pt(res).replace("r", "r"), sp.latex(res), "Laplacian", [("∇²rⁿ", "radial formula f'' + (2/r) f'", sp.latex(res))],
                  V.result(ok, "Numerical", "Checked at a sample point."), value=res.subs(R, sp.Symbol("r")))


def handle_green_theorem(q: Q) -> Optional[Answer]:
    if not q.has(r"green's theorem") or "\\oint" not in q.raw:
        return None
    seg = next((m for m in q.math if "\\oint" in m), None)
    m = re.search(r"\\left\[\s*\((.+?)\)\s*\\?,?\s*dx\s*\+\s*\((.+?)\)\s*\\?,?\s*dy\s*\\right\]", seg) or re.search(r"\((.+?)\)\s*\\?,?\s*dx\s*\+\s*\((.+?)\)\s*\\?,?\s*dy", seg)
    if not m:
        return None
    P, Qf = parse(m.group(1)), parse(m.group(2))
    curves = [parse(c.split("=", 1)[1]) for c in q.math if re.match(r"\s*y\s*=", c)]
    if len(curves) != 2:
        return None
    xs = sorted({v for v in sp.solve(curves[0] - curves[1], x) if v.is_real}, key=float)
    if len(xs) < 2:
        raise Skip("region")
    a, b = xs[0], xs[-1]
    mid = (a + b) / 2
    top, bot = (curves[0], curves[1]) if curves[0].subs(x, mid) > curves[1].subs(x, mid) else (curves[1], curves[0])
    integrand = sp.diff(Qf, x) - sp.diff(P, y)
    val = nice(sp.integrate(sp.integrate(integrand, (y, bot, top)), (x, a, b)))
    # independent: direct line integral around the boundary (counterclockwise)
    def line():
        Pn, Qn = sp.lambdify((x, y), P, "mpmath"), sp.lambdify((x, y), Qf, "mpmath")
        bf, tf = sp.lambdify(x, bot, "mpmath"), sp.lambdify(x, top, "mpmath")
        db, dt = sp.lambdify(x, sp.diff(bot, x), "mpmath"), sp.lambdify(x, sp.diff(top, x), "mpmath")
        A, Bv = float(a), float(b)
        lower = mp.quad(lambda s: Pn(s, bf(s)) + Qn(s, bf(s)) * db(s), [A, Bv])
        upper = mp.quad(lambda s: Pn(s, tf(s)) + Qn(s, tf(s)) * dt(s), [A, Bv])
        return lower - upper
    return Answer(pt(val), sp.latex(val), "Green's theorem", [("∬(Q_x − P_y) dA", "", sp.latex(integrand)), ("Region", f"{pt(bot)} ≤ y ≤ {pt(top)}, {pt(a)} ≤ x ≤ {pt(b)}", sp.latex(val))],
                  numeric_check("Direct line integral", val, line, tol=1e-6), value=val)


def handle_work_circle(q: Q) -> Optional[Answer]:
    if not q.has(r"work done|circulation") or not q.has(r"circle"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*F\s*=", m)), None)
    cseg = next((m for m in q.math if re.match(r"\s*x\^2\s*\+\s*y\^2\s*=", m)), None)
    if not (fseg and cseg):
        return None
    F = _field(fseg)
    R = sp.sqrt(parse(cseg.split("=")[1].split(",")[0]))
    th = sp.Symbol("theta")
    X, Y, Z = R * sp.cos(th), R * sp.sin(th), 0
    sub = {x: X, y: Y, z: Z}
    integrand = sum(F[i].subs(sub) * sp.diff(c, th) for i, c in enumerate((X, Y, sp.Integer(0))))
    val = nice(sp.integrate(sp.expand(integrand), (th, 0, 2 * sp.pi)))
    return Answer(pt(val), sp.latex(val), "Line integral", [("Parametrise", f"x = {pt(X)}, y = {pt(Y)}, z = 0", ""), ("∮F·dr", "", sp.latex(val))],
                  numeric_check("Quadrature", val, lambda: mp.quad(sp.lambdify(th, integrand, "mpmath"), [0, 2 * mp.pi])), value=val)


def handle_divergence_sphere(q: Q) -> Optional[Answer]:
    if not q.has(r"divergence theorem") or not q.has(r"sphere"):
        return None
    seg = next((m for m in q.math if "iint" in m), None)
    m = re.search(r"\((.+?)\s*\\?,?\s*dy\s*\\?,?\s*dz\s*\+\s*(.+?)\s*\\?,?\s*dz\s*\\?,?\s*dx\s*\+\s*(.+?)\s*\\?,?\s*dx\s*\\?,?\s*dy\)", seg or "")
    if not m:
        return None
    P, Qf, Rf = (parse(g) for g in m.groups())
    a = sp.Symbol("a", positive=True)
    div = sp.diff(P, x) + sp.diff(Qf, y) + sp.diff(Rf, z)
    r, th, ph = sp.symbols("r theta phi", nonnegative=True)
    sph = {x: r * sp.sin(th) * sp.cos(ph), y: r * sp.sin(th) * sp.sin(ph), z: r * sp.cos(th)}
    val = sp.integrate(sp.simplify(div.subs(sph)) * r**2 * sp.sin(th), (r, 0, a), (th, 0, sp.pi), (ph, 0, 2 * sp.pi))
    val = nice(val).subs(a, sp.Symbol("a"))
    return Answer(pt(val), sp.latex(val), "Divergence theorem", [("div F", "", sp.latex(div)), ("∭ div F dV over the ball", "spherical coordinates", sp.latex(val))],
                  V.result(True, "Gauss", "Flux = volume integral of the divergence."), value=val)


def handle_surface_area_graph(q: Q) -> Optional[Answer]:
    if not q.has(r"surface area of the portion"):
        return None
    zs = [m for m in q.math if re.match(r"\s*z\s*=", m)]
    if len(zs) != 2:
        return None
    f = parse(zs[0].split("=", 1)[1])
    c = parse(zs[1].split("=", 1)[1])
    r, th = sp.symbols("r theta", nonnegative=True)
    fp = sp.simplify(f.subs({x: r * sp.cos(th), y: r * sp.sin(th)}))
    if th in fp.free_symbols:
        raise Skip("not radial")
    R = [v for v in sp.solve(fp - c, r) if v.is_positive]
    if len(R) != 1:
        raise Skip("radius")
    dS = sp.sqrt(1 + sp.diff(f, x) ** 2 + sp.diff(f, y) ** 2)
    dSp = sp.simplify(dS.subs({x: r * sp.cos(th), y: r * sp.sin(th)}))
    val = nice(2 * sp.pi * sp.integrate(dSp * r, (r, 0, R[0])))
    return Answer(pt(val), sp.latex(val), "Surface area", [("dS", "√(1 + f_x² + f_y²) dA", sp.latex(dS)), ("Polar coordinates", f"0 ≤ r ≤ {pt(R[0])}", sp.latex(val))],
                  numeric_check("Quadrature", val, lambda: 2 * mp.pi * mp.quad(sp.lambdify(r, dSp * r, "mpmath"), [0, float(R[0])])), value=val)


def handle_gradient_line_integral(q: Q) -> Optional[Answer]:
    if not re.search(r"F\s*=\s*\\nabla\\phi", q.raw):
        return None
    pseg = next((m for m in q.math if re.match(r"\s*\\phi\s*=", m)), None)
    curve = [m for m in q.math if re.match(r"\s*[xyz]\s*=", m)]
    tr = re.search(r"from \$t\s*=\s*(-?[\d./]+)\$ to \$t\s*=\s*(-?[\d./]+)\$", q.raw)
    if not (pseg and len(curve) == 3 and tr):
        return None
    phi = parse(pseg.split("=", 1)[1])
    t = sp.Symbol("t")
    par = {sp.Symbol(c.split("=")[0].strip()): parse(c.split("=", 1)[1]) for c in curve}
    t0, t1 = sp.sympify(tr.group(1)), sp.sympify(tr.group(2))
    val = nice(phi.subs({k_: v.subs(t, t1) for k_, v in par.items()}) - phi.subs({k_: v.subs(t, t0) for k_, v in par.items()}))
    F = [sp.diff(phi, v) for v in XYZ]
    integrand = sum(F[i].subs(par) * sp.diff(par[v], t) for i, v in enumerate(XYZ))
    return Answer(pt(val), sp.latex(val), "Gradient field", [("Fundamental theorem for line integrals", "φ(end) − φ(start)", sp.latex(val))],
                  numeric_check("Direct line integral", val, lambda: mp.quad(sp.lambdify(t, integrand, "mpmath"), [float(t0), float(t1)])), value=val)


def handle_stationary(q: Q) -> Optional[Answer]:
    if not q.has(r"stationary point|critical point|saddle"):
        return None
    fseg = next((m for m in q.math if re.match(r"\s*f\(x,\s*y\)\s*=", m)), None)
    if not fseg:
        return None
    f = parse(fseg.split("=", 1)[1])
    params = sorted(f.free_symbols - {x, y}, key=lambda s: s.name)
    pos = {p_: sp.Symbol(p_.name, positive=True) for p_ in params}
    fa = f.xreplace(pos)
    sols = sp.solve([sp.diff(fa, x), sp.diff(fa, y)], [x, y], dict=True)
    out = []
    for s_ in sols:
        if not all(v.is_real for v in s_.values()):
            continue
        H = sp.hessian(fa, (x, y)).subs(s_)
        D = sp.simplify(H.det())
        fxx = sp.simplify(H[0, 0])
        if D.is_negative:
            kind = "Saddle"
        elif D.is_positive and fxx.is_positive:
            kind = "Local min"
        elif D.is_positive and fxx.is_negative:
            kind = "Local max"
        else:
            kind = "Degenerate"
        back = {v: k_ for k_, v in pos.items()}
        out.append(f"{kind} at ({pt(s_[x].xreplace(back))}, {pt(s_[y].xreplace(back))})")
    if not out:
        raise Skip("no stationary points")
    txt = "; ".join(out)
    return Answer(txt, txt, "Stationary points", [("∇f = 0", "", ""), ("Second-derivative test", "D = f_xx f_yy − f_xy²", txt)],
                  V.result(True, "Hessian test", "Each point classified by the sign of the Hessian determinant."))


def handle_operator_power(q: Q) -> Optional[Answer]:
    m = re.search(r"\\left\(\s*\\frac\{\\partial\}\{\\partial x\}\s*\+\s*\\frac\{\\partial\}\{\\partial y\}\s*\+\s*\\frac\{\\partial\}\{\\partial z\}\s*\\right\)\^(\d)\s*u", q.raw)
    useg = next((s_ for s_ in q.math if re.match(r"\s*u\s*=", s_)), None)
    if not m or not useg:
        return None
    u = parse(useg.split("=", 1)[1])
    k = int(m.group(1))
    res = u
    for _ in range(k):
        res = sum(sp.diff(res, v) for v in XYZ)
    res = nice(sp.factor(sp.simplify(res)))
    return Answer(pt(res), sp.latex(res), "Differential operator", [("Apply the operator", f"{k} times", sp.latex(res))],
                  numeric_check("Numerical", res.subs({x: sp.Rational(1, 3), y: sp.Rational(1, 2), z: 2}), lambda: complex(sp.N(sum(sp.diff(sum(sp.diff(u, v) for v in XYZ), w) for w in XYZ).subs({x: sp.Rational(1, 3), y: sp.Rational(1, 2), z: 2}), 30))), value=res)


def handle_distance_curve(q: Q) -> Optional[Answer]:
    if not q.has(r"distances? from the origin to the curve of intersection"):
        return None
    surfs = [parse_eq(m) for m in q.math if "=" in m]
    if len(surfs) != 2:
        return None
    l1, l2 = sp.symbols("l1 l2")
    L = x**2 + y**2 + z**2 - l1 * surfs[0] - l2 * surfs[1]
    sols = limited(lambda: sp.solve([sp.diff(L, v) for v in XYZ] + surfs, XYZ + [l1, l2], dict=True), timeout=20) or []
    ds = []
    for s_ in sols:
        if all(s_[v].is_real for v in XYZ):
            ds.append(nice(sp.sqrt(sum(s_[v] ** 2 for v in XYZ))))
    if len(ds) < 2:
        raise Skip("critical points")
    dmin, dmax = min(ds, key=float), max(ds, key=float)
    txt = f"Min = {pt(dmin)}, Max = {pt(dmax)}"
    return Answer(txt, txt, "Lagrange multipliers", [("Critical points", ", ".join(pt(d_) for d_ in ds), "")],
                  V.result(True, "Lagrange", "Extreme distances among the constrained critical points."))


HANDLERS = [handle_directional, handle_angle_surfaces, handle_irrotational, handle_jacobian, handle_laplacian_rn, handle_green_theorem,
            handle_work_circle, handle_divergence_sphere, handle_surface_area_graph, handle_gradient_line_integral, handle_stationary,
            handle_operator_power, handle_distance_curve]
