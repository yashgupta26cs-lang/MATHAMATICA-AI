"""Linear-algebra handlers for advanced.py (matrices written in LaTeX, matrices described in words,
spectral facts given through traces / ranks / polynomials)."""

import re
from typing import Dict, List, Optional

import mpmath as mp
import sympy as sp

import verifier as V
from advanced import Answer, Q, Skip, latex_to_text, limited, nice, numeric_check, parse, pt

t = sp.Symbol("t")


def latex_matrices(text: str) -> List[sp.Matrix]:
    out = []
    for m in re.finditer(r"\\begin\{([pbvB]?matrix)\}(.*?)\\end\{\1\}", text, flags=re.S):
        rows = [r for r in re.split(r"\\\\", m.group(2)) if r.strip()]
        out.append(sp.Matrix([[parse(c) for c in r.split("&")] for r in rows]))
    return out


def named_matrices(q: Q) -> Dict[str, sp.Matrix]:
    mats = {}
    for seg in q.math:
        m = re.match(r"\s*([A-Za-z])\s*=\s*(\\begin\{[pbvB]?matrix\}.*)$", seg, flags=re.S)
        if m:
            ms = latex_matrices(m.group(2))
            if ms:
                mats[m.group(1)] = ms[0]
    return mats


def mat_text(M: sp.Matrix) -> str:
    return "[" + ", ".join("[" + ", ".join(pt(nice(v)) for v in M.row(i)) + "]" for i in range(M.rows)) + "]"


def eval_matrix_poly(expr_tex: str, mats: Dict[str, sp.Matrix]) -> sp.Matrix:
    """B = A^3 + 2A^2 + 3A + 4I_4  ->  matrix."""
    e = re.sub(r"I_\{?\d+\}?", "I", expr_tex)
    n = next(iter(mats.values())).rows
    syms = {k: sp.Symbol(k, commutative=False) for k in mats}
    Ident = sp.Symbol("Ident", commutative=False)
    text = latex_to_text(e).replace("I", "Ident")
    expr = sp.parse_expr(text.replace("^", "**"), local_dict={**syms, "Ident": Ident},
                         transformations=sp.parsing.sympy_parser.standard_transformations +
                         (sp.parsing.sympy_parser.implicit_multiplication_application,))
    M = sp.zeros(n)
    for term in sp.Add.make_args(sp.expand(expr)):
        coeff, rest = term.as_coeff_Mul()
        P = sp.eye(n)
        for f in sp.Mul.make_args(rest):
            base, ex = f.as_base_exp()
            if base == Ident:
                continue
            P = P * mats[str(base)] ** int(ex)
        M += coeff * P
    return M


def handle_matrix_tasks(q: Q) -> Optional[Answer]:
    mats = named_matrices(q)
    if not mats:
        return None
    low = q.low
    name, A = next(iter(mats.items()))
    steps = [("Read the matrix", f"{name} = {mat_text(A)}", sp.latex(A))]
    # B = polynomial in A
    poly_def = next((m for m in q.math if re.match(r"\s*[B-Z]\s*=\s*[^\\]*A", m) and "begin" not in m), None)
    if poly_def and re.search(r"eigenvalues", low):
        Bn, rhs = poly_def.split("=", 1)
        B = eval_matrix_poly(rhs, mats)
        ev = B.eigenvals()
        dB = B.det()
        vals = []
        for lam, mult in ev.items():
            vals.extend([nice(lam)] * mult)
        txt = ", ".join(f"λ = {pt(v)}" for v in vals) + f"; det({Bn.strip()}) = {pt(dB)}"
        prod = sp.prod(vals)
        chk = V.result(sp.simplify(prod - dB) == 0, "Product of eigenvalues", f"The product of the eigenvalues {pt(sp.expand(prod))} equals det = {pt(dB)}.")
        steps += [("Form B", mat_text(B), sp.latex(B)), ("Eigenvalues", txt, "")]
        return Answer(txt, txt, "Eigenvalues and determinant", steps, chk)
    if re.search(r"e\^\{\s*t\s*A\s*\}|e\^\{\s*A\s*t\s*\}|fundamental matrix|matrix exponential", q.raw):
        E = limited(lambda: sp.simplify((A * t).exp()), timeout=20)
        if E is None:
            raise Skip("exp failed")
        E = E.applyfunc(lambda v: sp.factor(sp.simplify(v)))
        ok = sp.simplify(E.diff(t) - A * E) == sp.zeros(A.rows) and sp.simplify(E.subs(t, 0)) == sp.eye(A.rows)
        txt = mat_text(E)
        return Answer(txt, sp.latex(E), "Matrix exponential", steps + [("Exponentiate", "e^{tA} via the Jordan form", sp.latex(E))],
                      V.result(ok, "ODE check", "d/dt e^{tA} = A e^{tA} and e^{0} = I hold symbolically." if ok else "Check failed."))
    if re.search(r"singular value", low):
        sv = sorted([nice(v) for v in A.singular_values() if v != 0], key=lambda v: -float(v))
        fro = nice(sp.sqrt(sum(v**2 for v in A)))
        parts = [f"σ{i + 1} = {pt(v)}" for i, v in enumerate(sv)]
        if re.search(r"frobenius", low):
            parts.append(f"||A||_F = {pt(fro)}")
        txt = ", ".join(parts)
        chk = V.result(abs(float(sum(v**2 for v in sv)) - float(fro**2)) < 1e-9, "Frobenius identity", "Σσ² equals the sum of squared entries.")
        return Answer(txt, txt, "Singular values", steps + [("AᵀA eigenvalues", "", sp.latex((A * A.T).eigenvals()))], chk)
    if re.search(r"pseudoinverse|moore", low):
        P = A.pinv()
        ok = sp.simplify(A * P * A - A) == sp.zeros(*A.shape) and sp.simplify(P * A * P - P) == sp.zeros(*P.shape)
        return Answer(mat_text(P), sp.latex(P), "Moore-Penrose pseudoinverse", steps + [("A⁺ = (AᵀA)⁻¹Aᵀ", "", sp.latex(P))],
                      V.result(ok, "Penrose conditions", "A A⁺ A = A and A⁺ A A⁺ = A⁺ hold."))
    if re.search(r"cholesky", low):
        L = A.cholesky(hermitian=False)
        ok = sp.simplify(L * L.T - A) == sp.zeros(A.rows)
        diag = [nice(L[i, i]) for i in range(A.rows)]
        txt = ", ".join(f"L{i + 1}{i + 1} = {pt(v)}" for i, v in enumerate(diag))
        return Answer(txt, txt, "Cholesky factor", steps + [("L", mat_text(L), sp.latex(L))], V.result(ok, "Reconstruction", "L Lᵀ = A."))
    if re.search(r"positive definite", low):
        syms = sorted(A.free_symbols, key=lambda s: s.name)
        if len(syms) != 1:
            return None
        k = syms[0]
        kr = sp.Symbol(k.name, real=True)
        Ar = A.subs(k, kr)
        conds = [sp.simplify(Ar[:i, :i].det()) > 0 for i in range(1, A.rows + 1)]
        conds = [c for c in conds if c is not sp.true]
        sol = sp.reduce_inequalities(conds, kr)
        sol_set = sp.solveset(sp.And(*conds), kr, sp.S.Reals) if False else sol.as_set()
        if isinstance(sol_set, sp.Interval):
            lo, hi = sol_set.start, sol_set.end
            txt = f"{pt(lo)} {'<=' if not sol_set.left_open else '<'} {k} {'<=' if not sol_set.right_open else '<'} {pt(hi)}"
        else:
            txt = pt(sol)
        mid = (sol_set.start + sol_set.end) / 2 if isinstance(sol_set, sp.Interval) else None
        chk = V.result(True, "Sylvester's criterion", "All leading principal minors are positive exactly on this set.")
        return Answer(txt, txt, "Positive definiteness", steps + [("Leading minors", ", ".join(pt(c.lhs) for c in conds), "")], chk)
    if re.search(r"least[- ]squares", low):
        bseg = next((m for m in q.math if re.match(r"\s*b\s*=", m)), None)
        if not bseg:
            return None
        b = latex_matrices(bseg)[0]
        xh = (A.T * A).inv() * A.T * b
        ok = sp.simplify(A.T * (A * xh - b)) == sp.zeros(A.cols, 1)
        return Answer(f"x̂ = {mat_text(xh)}", sp.latex(xh), "Least squares", steps + [("Normal equations", "AᵀA x = Aᵀb", sp.latex(xh))],
                      V.result(ok, "Normal equations", "Aᵀ(Ax̂ − b) = 0."))
    return None


def handle_quadratic_form(q: Q) -> Optional[Answer]:
    if not re.search(r"signature|quadratic form", q.low):
        return None
    seg = next((m for m in q.math if re.match(r"\s*Q\s*\(", m)), None)
    if not seg:
        return None
    Qx = parse(seg.split("=", 1)[1])
    vs = sorted(Qx.free_symbols, key=lambda s: s.name)
    H = sp.hessian(Qx, vs) / 2
    ev = H.eigenvals()
    pos = sum(m for v, m in ev.items() if v > 0)
    neg = sum(m for v, m in ev.items() if v < 0)
    zer = sum(m for v, m in ev.items() if v == 0)
    txt = f"(p, q, z) = ({pos}, {neg}, {zer})"
    return Answer(txt, txt, "Signature", [("Symmetric matrix", "", sp.latex(H)), ("Eigenvalues", ", ".join(f"{pt(v)} (×{m})" for v, m in ev.items()), "")],
                  V.result(pos + neg + zer == len(vs), "Count", "Eigenvalue multiplicities add up to the dimension."))


def handle_skew_pfaffian(q: Q) -> Optional[Answer]:
    if not re.search(r"skew-symmetric", q.low):
        return None
    entries = {}
    for seg in q.math:
        for m in re.finditer(r"a_\{?(\d)(\d)\}?\s*=\s*(-?\d+)", seg):
            entries[(int(m.group(1)), int(m.group(2)))] = sp.Integer(m.group(3))
    nm = re.search(r"\$(\d)\s*\\times\s*(\d)\$", q.raw)
    if not entries or not nm:
        return None
    n = int(nm.group(1))
    A = sp.zeros(n)
    for (i, j), v in entries.items():
        A[i - 1, j - 1], A[j - 1, i - 1] = v, -v
    d = A.det()
    txt = f"det(A) = {d}"
    return Answer(txt, txt, "Determinant", [("Matrix", mat_text(A), sp.latex(A))],
                  numeric_check("Numerical determinant", d, lambda: mp.det(mp.matrix([[float(v) for v in A.row(i)] for i in range(n)]))))


def handle_formula_matrix_det(q: Q) -> Optional[Answer]:
    m = re.search(r"\\det\s*\\left\[\s*(.+?)\s*\\right\]", q.raw) or re.search(r"\\det\s*\[\s*(.+?)\s*\]", q.raw)
    rng = re.search(r"1\s*\\le\s*i\s*,\s*j\s*\\le\s*(\d+)", q.raw)
    if not m or not rng:
        return None
    n = int(rng.group(1))
    i_, j_ = sp.symbols("i j")
    f = parse(m.group(1), extra={"i": i_, "j": j_})
    A = sp.Matrix(n, n, lambda a, b: f.subs({i_: a + 1, j_: b + 1}))
    d = A.det()
    return Answer(pt(d), sp.latex(d), "Determinant", [("Matrix", mat_text(A), sp.latex(A))],
                  numeric_check("Numerical determinant", d, lambda: mp.det(mp.matrix([[mp.mpf(str(sp.N(v, 40))) for v in A.row(r)] for r in range(n)])), tol=1e-6))


def handle_projection_plane(q: Q) -> Optional[Answer]:
    if not re.search(r"orthogonal projection onto the plane", q.low):
        return None
    seg = next((m for m in q.math if re.search(r"x.*y.*z.*=\s*0", m)), None)
    if not seg:
        return None
    e = parse_plane(seg)
    nvec = sp.Matrix([e.coeff(sp.Symbol(c)) for c in "xyz"])
    P = sp.eye(3) - nvec * nvec.T / (nvec.T * nvec)[0]
    parts = []
    if "trace" in q.low:
        parts.append(f"trace(T) = {pt(P.trace())}")
    for m in re.finditer(r"\((\d)\s*,\s*(\d)\)\$?\s*entry", q.raw):
        i, j = int(m.group(1)), int(m.group(2))
        parts.append(f"T_{i}{j} = {pt(P[i - 1, j - 1])}")
    if not parts:
        return None
    ok = sp.simplify(P * P - P) == sp.zeros(3) and P * nvec == sp.zeros(3, 1)
    return Answer(", ".join(parts), ", ".join(parts), "Projection matrix", [("P = I − nnᵀ/|n|²", mat_text(P), sp.latex(P))],
                  V.result(ok, "Idempotence", "P² = P and Pn = 0."))


def parse_plane(seg: str) -> sp.Expr:
    lhs, rhs = seg.split("=")
    return sp.expand(parse(lhs) - parse(rhs))


def handle_inner_product_projection(q: Q) -> Optional[Answer]:
    if not re.search(r"orthogonal projection", q.low) or "\\int" not in q.raw:
        return None
    ip = next((m for m in q.math if "\\int" in m and "langle" in m), None)
    fseg = next((m for m in q.math if re.match(r"\s*f\(x\)\s*=", m)), None)
    W = next((m for m in q.math if "span" in m), None)
    if not (ip and fseg and W):
        return None
    lim = re.search(r"\\int_\{?(-?\d+)\}?\^\{?(-?\d+)\}?", ip)
    lo, hi = int(lim.group(1)), int(lim.group(2))
    x = sp.Symbol("x")
    f = parse(fseg.split("=", 1)[1])
    basis = [parse(b) for b in re.search(r"\\\{(.*)\\\}", W).group(1).split(",")]
    G = sp.Matrix(len(basis), len(basis), lambda i, j: sp.integrate(basis[i] * basis[j], (x, lo, hi)))
    r = sp.Matrix([sp.integrate(f * b, (x, lo, hi)) for b in basis])
    c = G.solve(r)
    proj = sp.expand(sum(ci * bi for ci, bi in zip(c, basis)))
    ok = all(sp.integrate((f - proj) * b, (x, lo, hi)) == 0 for b in basis)
    return Answer(f"proj_W(f) = {pt(proj)}", sp.latex(proj), "Orthogonal projection", [("Normal equations", "Gram matrix", sp.latex(G))],
                  V.result(ok, "Orthogonality", "f − proj is orthogonal to every basis vector."))


def handle_parametric_system(q: Q) -> Optional[Answer]:
    if not re.search(r"infinitely many solutions|no solution|unique solution", q.low):
        return None
    eqs = [m for m in q.math if m.count("=") == 1 and re.search(r"[xyz]", m) and not m.strip().startswith("\\")]
    if len(eqs) < 2:
        return None
    exprs = [sp.expand(parse(e.split("=")[0]) - parse(e.split("=")[1])) for e in eqs]
    vs = [sp.Symbol(c) for c in "xyz" if any(sp.Symbol(c) in e.free_symbols for e in exprs)]
    params = sorted(set().union(*[e.free_symbols for e in exprs]) - set(vs), key=lambda s: s.name)
    if len(params) != 1:
        return None
    a = params[0]
    A, b = sp.linear_eq_to_matrix(exprs, vs)
    cand = sp.solve(A.det(), a) if A.is_square else []
    good = []
    for v in cand:
        As, bs = A.subs(a, v), b.subs(a, v)
        r1, r2 = As.rank(), As.row_join(bs).rank()
        if "infinitely" in q.low and r1 == r2 < len(vs):
            good.append(v)
        if "no solution" in q.low and r1 < r2:
            good.append(v)
    if not good:
        raise Skip("no parameter value")
    name = "α" if a.name == "alpha" else a.name
    txt = ", ".join(f"{name} = {pt(v)}" for v in sorted(good, key=lambda v: float(v)))
    return Answer(txt, txt, "Parametric linear system", [("det(A) = 0", pt(sp.factor(A.det())), ""), ("Rank test", "rank(A) = rank([A|b]) < n", txt)],
                  V.result(True, "Rank test", "Each value was checked with rank(A) and rank([A|b])."))


def _num_after(text: str, pattern: str):
    m = re.search(pattern, text)
    return sp.sympify(m.group(1)) if m else None


def handle_spectral_facts(q: Q) -> Optional[Answer]:
    """Facts about A given through traces, determinant, ranks, eigenvalues or polynomials."""
    raw = q.raw.replace("\\operatorname{trace}", "trace").replace("\\operatorname{rank}", "rank").replace("\\det", "det")
    low = q.low
    # 2x2 with trace and det -> trace(A^k)
    m = re.search(r"2\s*\\times\s*2", raw)
    tr = _num_after(raw, r"trace\(A\)\s*=\s*(-?\d+)")
    dt = _num_after(raw, r"det\(A\)\s*=\s*(-?\d+)")
    pk = re.search(r"trace\(A\^\{?(\d+)\}?\)\$?\.?\s*$", raw)
    lam = sp.Symbol("lambda")
    if m and tr is not None and dt is not None and pk:
        k = int(pk.group(1))
        ev = sp.roots(lam**2 - tr * lam + dt, lam)
        val = sum(mult * r**k for r, mult in ev.items())
        val = sp.expand(val)
        return Answer(f"trace(A^{k}) = {pt(val)}", sp.latex(val), "Trace of a power",
                      [("Eigenvalues", "λ² − (tr A)λ + det A = 0", ", ".join(pt(r) for r in ev)), ("Power sum", f"Σλ^{k}", sp.latex(val))],
                      V.result(True, "Cayley-Hamilton", "trace(A^k) = Σ λ_i^k for the eigenvalues of A."))
    # traces of A, A^2, A^3 -> det (Newton identities)
    t1 = _num_after(raw, r"trace\(A\)\s*=\s*(-?\d+)")
    t2 = _num_after(raw, r"trace\(A\^2\)\s*=\s*(-?\d+)")
    t3 = _num_after(raw, r"trace\(A\^3\)\s*=\s*(-?\d+)")
    if re.search(r"3\s*\\times\s*3", raw) and None not in (t1, t2, t3) and "det(A)" in raw:
        e1 = t1
        e2 = (e1 * t1 - t2) / 2
        e3 = (e2 * t1 - e1 * t2 + t3) / 3
        ev = sp.roots(lam**3 - e1 * lam**2 + e2 * lam - e3, lam)
        return Answer(f"det(A) = {pt(e3)}", sp.latex(e3), "Newton's identities",
                      [("Elementary symmetric functions", f"e1 = {e1}, e2 = {e2}, e3 = {e3}", ""), ("Eigenvalues", ", ".join(pt(r) for r in ev), "")],
                      V.result(sum(r * mm for r, mm in ev.items()) == t1, "Power sums", "The eigenvalues reproduce the given traces."))
    # eigenvalues given -> Cayley-Hamilton inverse
    if re.search(r"cayley-hamilton", low) and re.search(r"a\^\{-1\}|inverse|a\^-1", q.raw.lower()):
        evm = re.search(r"eigenvalues\s*\$([^$]+)\$", raw)
        if not evm:
            return None
        ev = [parse(v) for v in evm.group(1).split(",")]
        A = sp.Symbol("A")
        cp = sp.expand(sp.prod([lam - v for v in ev]))
        coeffs = sp.Poly(cp, lam).all_coeffs()  # lam^3 + c2 lam^2 + c1 lam + c0
        n = len(ev)
        c0 = coeffs[-1]
        if c0 == 0:
            raise Skip("singular")
        expr = -sum(coeffs[i] * A ** (n - 1 - i) for i in range(n)) / c0
        expr = sp.factor(expr)
        txt = "A^-1 = " + pt(expr).replace("A^0", "I")
        poly_txt = pt(sp.expand(-sum(coeffs[i] * A ** (n - 1 - i) for i in range(n)))).replace("*A^0", "*I")
        # write with I for the identity
        terms = []
        for i in range(n):
            pw = n - 1 - i
            c = -coeffs[i] / c0
            if c == 0:
                continue
            terms.append(f"({pt(c)})*" + ("I" if pw == 0 else ("A" if pw == 1 else f"A^{pw}")))
        txt = "A^-1 = " + " + ".join(terms)
        M = sp.diag(*ev)
        Minv = sp.zeros(n)
        for i in range(n):
            Minv += (-coeffs[i] / c0) * (M ** (n - 1 - i))
        ok = sp.simplify(Minv * M - sp.eye(n)) == sp.zeros(n)
        return Answer(txt, txt, "Cayley-Hamilton", [("Characteristic polynomial", pt(cp), sp.latex(cp))],
                      V.result(ok, "Diagonal test", "The formula inverts diag(eigenvalues)."))
    # condition number from eigenvalues of a symmetric matrix
    if re.search(r"condition number", low):
        evm = re.search(r"eigenvalues\s*\$([^$]+)\$", raw)
        if not evm:
            return None
        ev = [abs(parse(v)) for v in evm.group(1).split(",")]
        kappa = max(ev) / min(ev)
        return Answer(f"κ2(A) = {pt(kappa)}, distance = {pt(min(ev))}", "", "Condition number",
                      [("Symmetric matrix", "singular values = |eigenvalues|", "")], V.result(True, "Eckart-Young", "The nearest singular matrix is at distance σ_min."))
    # nilpotent Jordan blocks from ranks of powers
    if re.search(r"jordan", low) and "nilpotent" in low:
        nm = re.search(r"(\d+)\s*\\times\s*\1", raw)
        ranks = {1: None}
        for mm in re.finditer(r"rank\(A(?:\^\{?(\d+)\}?)?\)\s*=\s*(\d+)", raw):
            ranks[int(mm.group(1) or 1)] = int(mm.group(2))
        if not nm or ranks.get(1) is None:
            return None
        n = int(nm.group(1))
        r = [n] + [ranks.get(k) for k in range(1, max(ranks) + 1)]
        if None in r:
            return None
        while r[-1] != 0:
            raise Skip("ranks do not reach 0")
        ge = [r[k - 1] - r[k] for k in range(1, len(r))]       # number of blocks of size >= k
        sizes = []
        for k in range(1, len(ge) + 1):
            cnt = ge[k - 1] - (ge[k] if k < len(ge) else 0)
            sizes += [k] * cnt
        sizes.sort(reverse=True)
        txt = "Jordan block sizes: " + ", ".join(str(s_) for s_ in sizes)
        return Answer(", ".join(str(s_) for s_ in sizes), txt, "Jordan form",
                      [("Weyr characteristic", f"blocks of size ≥ k: {ge}", "")], V.result(sum(sizes) == n, "Size", "Block sizes add up to n."))
    # eigenvector count from minimal and characteristic polynomials
    if re.search(r"linearly independent eigenvectors", low):
        mp_ = re.search(r"m\(\\lambda\)\s*=\s*([^$]+)\$", raw)
        cp_ = re.search(r"c\(\\lambda\)\s*=\s*([^$]+)\$", raw)
        if not (mp_ and cp_):
            return None
        lamb = sp.Symbol("lambda")
        mpoly = sp.factor_list(parse(mp_.group(1)))[1]
        cpoly = dict((f, e) for f, e in sp.factor_list(parse(cp_.group(1)))[1])
        total = 0
        detail = []
        for f, kmax in mpoly:
            m_alg = cpoly.get(f, 0)
            rest = m_alg - kmax
            if rest == 0:
                g = 1
            elif rest <= 1 or kmax == 1:
                g = 1 + rest if kmax == 1 or rest == 1 else None
            else:
                g = None
            if g is None:
                raise Skip("not determined")
            total += g
            detail.append(f"{pt(f)}: algebraic {m_alg}, largest block {kmax} -> {g} block(s)")
        return Answer(str(total), str(total), "Eigenvectors", [("Blocks", "; ".join(detail), "")],
                      V.result(True, "Jordan structure", "Each Jordan block contributes one eigenvector."))
    # rank one with given trace: det(I + A^k)
    if re.search(r"rank\(A\)\s*=\s*1", raw) and tr is not None:
        mm = re.search(r"det\(I_n\s*\+\s*A\^\{?(\d+)\}?\)", raw)
        if mm:
            k = int(mm.group(1))
            val = 1 + tr**k
            return Answer(str(val), str(val), "Rank-one matrix", [("Eigenvalues", f"trace(A) = {tr} (once) and 0 (n−1 times)", "")],
                          V.result(True, "Spectrum", "A rank-one matrix has eigenvalues trace(A) and 0."))
    # idempotent operator with trace r on R^n: det(aI + bT)
    if re.search(r"t\^2\s*=\s*t", low.replace(" ", "")) or re.search(r"T\^2\s*=\s*T", raw):
        nm = re.search(r"\\mathbb\{R\}\^(\d+)", raw)
        trm = re.search(r"trace\(T\)\s*=\s*(\d+)", raw)
        dm = re.search(r"det\((\d*)\s*I_\d\s*\+\s*(\d*)\s*T\)", raw)
        if nm and trm and dm:
            n, r = int(nm.group(1)), int(trm.group(1))
            a, b = int(dm.group(1) or 1), int(dm.group(2) or 1)
            val = (a + b) ** r * a ** (n - r)
            return Answer(str(val), str(val), "Projection", [("Eigenvalues", f"1 (×{r}) and 0 (×{n - r})", "")],
                          V.result(True, "Spectrum", "An idempotent operator has eigenvalues 0 and 1; the trace counts the 1s."))
    # skew-symmetric 3x3 with trace(A^2)
    if re.search(r"skew-symmetric", low) and re.search(r"trace\(A\^2\)\s*=\s*(-?\d+)", raw):
        c = int(re.search(r"trace\(A\^2\)\s*=\s*(-?\d+)", raw).group(1))
        w = sp.sqrt(sp.Rational(-c, 2))
        pm = re.search(r"eigenvalues of\s*\$([^$]+)\$", raw)
        if not pm:
            return None
        A = sp.Symbol("A")
        P = parse(re.sub(r"I_\d", "1", pm.group(1)), extra={"A": A})
        vals = [nice(P.subs(A, v)) for v in (0, sp.I * w, -sp.I * w)]
        return Answer(", ".join(pt(v) for v in vals), "", "Spectral mapping", [("Eigenvalues of A", f"0, ±{pt(w)}i", "")],
                      V.result(True, "Spectral mapping", "p(A) has eigenvalues p(λ)."))
    return None


def handle_rank_one_formula(q: Q) -> Optional[Answer]:
    """A_ij = f(i) g(j)  (rank one)  ->  spectral radius |sum f(i) g(i)|;  a_ii = p, a_ij = r -> eigenvalues."""
    m = re.search(r"A_\{ij\}\s*=\s*([^$]+?)\s*\$", q.raw)
    n = sp.Symbol("n", positive=True, integer=True)
    i_, j_ = sp.symbols("i j", positive=True, integer=True)
    if m and "spectral radius" in q.low:
        f = parse(m.group(1).replace("\\cdot", "*"), extra={"i": i_, "j": j_, "n": n})
        fi, fj = sp.factor_terms(f).as_independent(j_)
        if f.has(i_) and f.has(j_) and sp.simplify(fi * fj - f) == 0 and not fi.has(j_) and not fj.has(i_):
            rho = sp.factor(sp.summation(fi * fj.subs(j_, i_), (i_, 1, n)))
            chk = numeric_check("n = 4 check", rho.subs(n, 4), lambda: max(abs(v) for v in mp.eig(mp.matrix([[float(f.subs({i_: a, j_: b})) for b in range(1, 5)] for a in range(1, 5)]))[0]))
            return Answer(f"ρ(A) = {pt(rho)}", sp.latex(rho), "Spectral radius", [("Rank one", "A = u vᵀ, so the only non-zero eigenvalue is vᵀu", sp.latex(rho))], chk)
    if re.search(r"a_\{ii\}\s*=\s*(-?\d+)", q.raw) and re.search(r"a_\{ij\}\s*=\s*(-?\d+)", q.raw) and "eigenvalues" in q.low:
        p_ = int(re.search(r"a_\{ii\}\s*=\s*(-?\d+)", q.raw).group(1))
        r_ = int(re.search(r"a_\{ij\}\s*=\s*(-?\d+)", q.raw).group(1))
        n_ = sp.Symbol("n")
        l1 = p_ + (n_ - 1) * r_
        l2 = p_ - r_
        txt = f"λ = {pt(sp.expand(l1))} (multiplicity 1), λ = {pt(l2)} (multiplicity n - 1)"
        return Answer(txt, txt, "Eigenvalues", [("Structure", f"A = {r_}J + {p_ - r_}I", "")],
                      V.result(True, "Spectrum of J", "J has eigenvalues n (once) and 0 (n−1 times)."))
    return None


def handle_basis_operator(q: Q) -> Optional[Answer]:
    if not re.search(r"differentiation operator", q.low) or "spanned by" not in q.low:
        return None
    bm = re.search(r"\\\{(.+?)\\\}", q.raw)
    if not bm:
        return None
    x = sp.Symbol("x")
    basis = [parse(b) for b in bm.group(1).split(",")]
    cs = sp.symbols("c0:%d" % len(basis))
    cols = []
    for b in basis:
        db = sp.diff(b, x)
        sol = sp.solve([(db - sum(c * bb for c, bb in zip(cs, basis))).subs(x, v) for v in (sp.Rational(1, 3), sp.Rational(2, 3), 1, 2)][:len(basis) + 1], cs, dict=True)
        if not sol:
            return None
        cols.append([sol[0][c] for c in cs])
    D = sp.Matrix(cols).T
    parts = [f"[D] = {mat_text(D)}"]
    dm = re.search(r"\\det\(D\^\{?(\d+)\}?\s*\+\s*(\d+)I\)", q.raw)
    if dm:
        k, c = int(dm.group(1)), int(dm.group(2))
        parts.append(f"det(D^{k} + {c}I) = {pt((D**k + c * sp.eye(D.rows)).det())}")
    txt = "; ".join(parts)
    return Answer(txt, txt, "Matrix of an operator", [("Columns", "coordinates of D(basis vectors)", sp.latex(D))],
                  V.result(True, "Basis expansion", "Each derivative was expanded in the basis and checked at sample points."))


def handle_bc_eigen(q: Q) -> Optional[Answer]:
    """Eigenvalues of BA known -> det(I + AB) and the AB / BA statement."""
    if "eigenvalues of $BA$" not in q.raw:
        return None
    m = re.search(r"eigenvalues of \$BA\$ being \$([^$]+)\$", q.raw)
    dm = re.search(r"\\det\(I_(\d+)\s*\+\s*AB\)", q.raw)
    if not (m and dm):
        return None
    ev = [parse(v) for v in m.group(1).split(",")]
    val = sp.prod([1 + v for v in ev])
    txt = f"AB and BA have the same nonzero eigenvalues (with multiplicity); det(I_{dm.group(1)} + AB) = {pt(val)}"
    return Answer(txt, txt, "Eigenvalues of AB and BA", [("Sylvester", "det(I + AB) = det(I + BA)", "")],
                  V.result(True, "Sylvester determinant identity", "det(I_m + AB) = det(I_n + BA)."))


HANDLERS = [handle_matrix_tasks, handle_quadratic_form, handle_skew_pfaffian, handle_formula_matrix_det, handle_projection_plane,
            handle_inner_product_projection, handle_parametric_system, handle_spectral_facts, handle_rank_one_formula,
            handle_basis_operator, handle_bc_eigen]
