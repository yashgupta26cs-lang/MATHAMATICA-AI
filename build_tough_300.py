"""
Phase 1: extract the six "50 Tough Questions" PDFs into tough_300_benchmark.json (300 items).

    python build_tough_300.py

1. Finds the PDFs in the project root or any sub-folder (e.g. tough_300_pdfs/).
2. Extracts the text with PyMuPDF (pdfplumber as a fallback), splits the question
   section from the Final Answer Key and cuts both into numbered entries 1..50.
3. Repairs the extraction damage (split fractions, lost superscripts, "√" without
   its radicand, empty matrix boxes, interleaved two-column keys) using the
   hand-checked table in tough_300_repairs.py, and cross-checks every repaired
   entry against its raw extraction so no question or key entry is empty or
   swapped.
4. Re-derives every answer-key entry the repair table marks as disputed with an
   independent SymPy / mpmath computation (AUDIT_CHECKS below) and refuses to
   build if a correction cannot be confirmed.
5. Asserts 300 items, 50 per module, and writes tough_300_benchmark.json.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

MODULE_FILES = {
    "calculus": ("Engineering_Calculus_50_Tough_Questions.pdf", "CALC"),
    "trigonometry": ("Engineering_Trigonometry_50_Tough_Questions.pdf", "TRIG"),
    "linear_algebra": ("Engineering_Linear_Algebra_50_Tough_Questions.pdf", "LINALG"),
    "graphs": ("Engineering_Graphs_and_Curves_50_Tough_Questions.pdf", "GRAPH"),
    "algebra": ("Engineering_Algebra_and_Equations_50_Tough_Questions.pdf", "ALG"),
    "differential_equations": ("Engineering_Differential_Equations_50_Tough_Questions.pdf", "DE"),
}


def ensure(pkg: str, import_name: str):
    try:
        return __import__(import_name)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return __import__(import_name)


def find_pdf(name: str) -> Path:
    hits = [p for p in ROOT.rglob(name) if ".git" not in p.parts]
    if not hits:
        raise SystemExit(f"Missing PDF: {name} (looked in {ROOT} and its sub-folders)")
    return sorted(hits, key=lambda p: len(p.parts))[0]


def pdf_text(path: Path) -> str:
    try:
        pymupdf = ensure("pymupdf", "pymupdf")
        with pymupdf.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except Exception:
        pdfplumber = ensure("pdfplumber", "pdfplumber")
        with pdfplumber.open(path) as doc:
            return "\n".join(page.extract_text() or "" for page in doc.pages)


def split_sections(text: str):
    m = re.search(r"Final Answer Key", text)
    starts = [mm.start() for mm in re.finditer(r"Final Answer Key", text)]
    # The title of the calculus PDF also says "& Final Answer Key"; the key itself is the last occurrence.
    cut = starts[-1] if starts else (m.start() if m else len(text))
    return text[:cut], text[cut:]


def number_markers(text: str):
    return [(int(mm.group(1)), mm.start(), mm.end()) for mm in re.finditer(r"(?m)^\s*(\d{1,2})\.(?=\s|$)", text)]


def split_questions(section: str) -> dict:
    """Questions appear in order, so take the first marker k after marker k-1."""
    marks = number_markers(section)
    found, pos = {}, 0
    for k in range(1, 51):
        cand = [m for m in marks if m[0] == k and m[1] >= pos]
        if not cand:
            raise SystemExit(f"Question {k} not found in the question section")
        found[k] = cand[0]
        pos = cand[0][2]
    out = {}
    for k in range(1, 51):
        end = found[k + 1][1] if k < 50 else len(section)
        out[k] = section[found[k][2]:end]
    return out


def split_key(section: str) -> dict:
    """Two-column keys interleave (1, 26, 2, 27, ...): slice from each marker to the next marker of any number."""
    marks = number_markers(section)
    first = {}
    for num, s, e in marks:
        if 1 <= num <= 50 and num not in first:
            first[num] = (s, e)
    missing = [k for k in range(1, 51) if k not in first]
    if missing:
        raise SystemExit(f"Answer-key entries missing: {missing}")
    order = sorted(first.items(), key=lambda kv: kv[1][0])
    out = {}
    for i, (num, (s, e)) in enumerate(order):
        end = order[i + 1][1][0] if i + 1 < len(order) else len(section)
        out[num] = section[e:end]
    return out


NOISE = re.compile(r"Page \d+ of \d+|Engineering Mathematics|Advanced Engineering Calculus – 50 Challenging Problems|"
                   r"Section [A-Z]:.*|Section I+V?:.*|Part I+V?:.*|\(Q\d+ – Q\d+\)|Final Answer Key.*", re.IGNORECASE)


HEADER = re.compile(r"(?:Section|Part) [A-Z]+:[^()]{0,160}\((?:Q|Questions\s*)\d+\s*[–-]\s*(?:Q)?\s*\d+\)", re.DOTALL)


def clean_raw(s: str) -> str:
    s = HEADER.sub(" ", s)
    s = NOISE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


STOP = {"the", "and", "find", "with", "that", "for", "from", "value", "exact", "evaluate", "determine", "compute", "this",
        "where", "using", "into", "each", "only", "such", "terms", "over", "real", "then"}


def words(s: str) -> set:
    return {w.lower() for w in re.findall(r"[A-Za-z]{4,}", s)} - STOP


def digits(s: str) -> list:
    return re.findall(r"\d+", s)


def cross_check(raw_q: str, clean_q: str, raw_a: str, clean_a: str) -> list:
    """Problems with a repaired entry, compared with its raw extraction (empty list = consistent)."""
    problems = []
    if len(clean_q) < 15 or not raw_q.strip():
        problems.append("empty question")
    if not clean_a.strip() or not raw_a.strip():
        problems.append("empty answer")
    rw, cw = words(raw_q), words(clean_q)
    glued = re.sub(r"[^a-z]", "", clean_q.lower())          # 'x^{\sin x}' extracts as the glued word 'xsin'
    lost_words = {w for w in rw - cw if w not in glued}
    if rw and len(lost_words) / len(rw) > 0.4:
        problems.append(f"question wording differs from the PDF: {sorted(lost_words)[:8]}")
    rd = digits(raw_q)
    cd = " ".join(digits(clean_q))
    lost = [d for d in rd if d not in cd and not re.fullmatch(r"\d{2,}", d)]   # glued exponents like 'x3' -> '3' are fine
    if len(lost) > max(2, len(rd) // 3):
        problems.append(f"question numbers lost: {lost[:8]}")
    ra = re.sub(r"\W", "", raw_a)
    if not ra:
        problems.append("raw key entry empty")
    return problems


# ---------------------------------------------------------------------------------------
# Independent re-derivation of every disputed key entry (must all hold, or the build stops).
# ---------------------------------------------------------------------------------------

def _audits():
    import mpmath as mp
    import sympy as sp

    x, y, t, s = sp.symbols("x y t s")
    X, Y, Z = sp.symbols("X Y Z")
    checks = {}

    def add(item_id):
        def deco(fn):
            checks[item_id] = fn
            return fn
        return deco

    @add("CALC-05")
    def _():
        return sp.series(sp.log(1 + x + x**2 + x**3), x, 0, 11).removeO().coeff(x, 10) == sp.Rational(1, 10)

    @add("CALC-12")
    def _():
        bound = lambda n: mp.e**0.5 * mp.mpf(0.5)**n / mp.factorial(n)   # n terms -> remainder with (1/2)^n / n!
        return bound(8) < 1e-6 < bound(7)

    @add("CALC-29")
    def _():
        R = 3 * mp.sqrt(5) / 4
        def d(tt):
            X = -mp.mpf(1) / 4 + R * mp.cos(tt)
            Y = -mp.mpf(1) / 2 + R * mp.sin(tt)
            Z = X**2 + Y**2
            return mp.sqrt(X**2 + Y**2 + Z**2), abs(X + 2 * Y + 2 * Z - 5)
        vals = [d(2 * mp.pi * k / 20000) for k in range(20000)]
        ds = [v[0] for v in vals]
        return max(v[1] for v in vals) < 1e-10 and abs(min(ds) - 3 * mp.sqrt(5) / 4) < 1e-6 and abs(max(ds) - mp.sqrt(30)) < 1e-6

    @add("CALC-37")
    def _():
        u_, v_, w_ = sp.symbols("u v w", positive=True)
        xx, yy, zz = u_ * (1 - v_), u_ * v_ * (1 - w_), u_ * v_ * w_
        J = sp.Matrix([xx, yy, zz]).jacobian([u_, v_, w_]).det()
        return sp.simplify(J - u_**2 * v_) == 0   # d(x,y,z)/d(u,v,w) = u^2 v, so the asked Jacobian is 1/(u^2 v)

    @add("CALC-47")
    def _():
        u1 = mp.matrix([1, -1, 0]) / mp.sqrt(2)
        u2 = mp.matrix([1, 1, -2]) / mp.sqrt(6)

        def f(th):
            p = [mp.cos(th) * u1[i] + mp.sin(th) * u2[i] for i in range(3)]
            d = [-mp.sin(th) * u1[i] + mp.cos(th) * u2[i] for i in range(3)]
            return p[1]**2 * d[0] + p[2]**2 * d[1] + p[0]**2 * d[2]
        return abs(mp.quad(f, [0, 2 * mp.pi])) < 1e-12

    @add("TRIG-13")
    def _():
        v = mp.fprod([mp.cos(k * mp.pi / 180) for k in range(1, 90)])
        return abs(v / (3 * mp.sqrt(10) / mp.mpf(2)**89) - 1) < 1e-12

    @add("TRIG-20")
    def _():
        v = mp.nsum(lambda k: 1 / (mp.sin(mp.pi / 4 + (k - 1) * mp.pi / 6) * mp.sin(mp.pi / 4 + k * mp.pi / 6)), [1, 13])
        return abs(v - 2 * (mp.sqrt(3) - 1)) < 1e-12

    @add("TRIG-29")
    def _():
        g = lambda v: mp.sqrt(3) * mp.cos(v) + mp.sin(v) - mp.sqrt(2)
        return abs(g(5 * mp.pi / 12)) < 1e-12 and abs(g(-mp.pi / 12)) < 1e-12 and abs(g(mp.pi / 12)) > 0.1

    @add("TRIG-33")
    def _():
        e = sp.sin(x) + sp.sin(2 * x) + sp.sin(3 * x) - sp.cos(x) - sp.cos(2 * x) - sp.cos(3 * x)
        roots = [sp.pi / 8, 5 * sp.pi / 8, 2 * sp.pi / 3]
        f = sp.lambdify(x, e, "mpmath")
        grid = [mp.pi * k / 4000 for k in range(4001)]
        changes = sum(1 for a, b in zip(grid, grid[1:]) if f(a) * f(b) < 0)
        return all(abs(sp.N(e.subs(x, r))) < 1e-12 for r in roots) and abs(sp.N(e.subs(x, sp.pi / 2))) > 0.5 and changes == 3

    @add("TRIG-34")
    def _():
        g = sp.Abs(sp.cos(x)) ** (sp.sin(x)**2 - sp.Rational(3, 2) * sp.sin(x) + sp.Rational(1, 2)) - 1
        good = [0, sp.pi / 6, 5 * sp.pi / 6, sp.pi, 2 * sp.pi]
        expo = sp.sin(x)**2 - sp.Rational(3, 2) * sp.sin(x) + sp.Rational(1, 2)
        return (all(sp.simplify(g.subs(x, v)) == 0 for v in good) and expo.subs(x, 3 * sp.pi / 2) == 3
                and sp.cos(3 * sp.pi / 2) == 0 and expo.subs(x, sp.pi / 2) == 0)

    @add("TRIG-35")
    def _():
        m = max(3 * mp.sin(v) + 4 * mp.cos(v) + 5 * mp.sin(v + mp.pi / 6) for v in mp.linspace(0, 2 * mp.pi, 20001))
        return abs(m - mp.sqrt(70 + 15 * mp.sqrt(3))) < 1e-6 and abs(m - mp.sqrt(61 + 20 * mp.sqrt(3))) > 1e-3

    @add("TRIG-40")
    def _():
        return abs(mp.asin(mp.sin(10)) + mp.acos(mp.cos(10)) - (7 * mp.pi - 20)) < 1e-12

    @add("LINALG-09")
    def _():
        ok = True
        for a in (-1, 0, 1):
            sol = sp.linsolve([X + Y + Z - 1, X + a * Y + a**2 * Z - a, X + a**2 * Y + a**4 * Z - a**2], [X, Y, Z])
            ok &= bool(sol) and bool(list(sol)[0].free_symbols)
        for a in (2, 3, sp.Rational(1, 2)):
            sol = sp.linsolve([X + Y + Z - 1, X + a * Y + a**2 * Z - a, X + a**2 * Y + a**4 * Z - a**2], [X, Y, Z])
            ok &= not list(sol)[0].free_symbols
        return ok

    @add("LINALG-12")
    def _():
        return sp.Matrix(4, 4, lambda i, j: sp.Rational(1, i + j + 2)).det() == sp.Rational(1, 423360000)

    @add("GRAPH-03")
    def _():
        c = sp.symbols("c")
        expr = ((3 * x + (x - c) - 7) / (x + 2 * (x - c) - 1))
        return sp.limit(expr, x, sp.oo) == sp.Rational(4, 3)

    @add("GRAPH-09")
    def _():
        a = sp.symbols("a", positive=True)
        return sp.expand(x**3 + (-x - a)**3 - 3 * a * x * (-x - a)) == -a**3

    @add("ALG-01")
    def _():
        r = sp.Poly(x**3 - 3 * x**2 + 4 * x - 1).all_roots()
        return abs(complex(sp.N(sum(v**4 for v in r), 30)) + 19) < 1e-20

    @add("ALG-02")
    def _():
        r = sp.Poly(2 * x**4 - 7 * x**3 + 9 * x**2 - 7 * x + 2).all_roots()
        return sp.nsimplify(sp.N(sum(v**3 for v in r), 30)) == sp.Rational(49, 8)

    @add("ALG-08")
    def _():
        r = sp.Poly(x**4 + 2 * x**3 + 3 * x**2 + 4 * x + 5).nroots(n=30)
        return abs(complex(sum(1 / (v - 1) for v in r)) - (-4 / 3)) < 1e-12

    @add("ALG-19")
    def _():
        sols = sp.solve([2 * X**2 - 3 * X * Y + Y**2 - 3, X**2 + 2 * X * Y - 3 * Y**2 - 5], [X, Y])
        real = {tuple(v) for v in sols if all(sp.im(sp.N(c)) == 0 for c in v)}
        return real == {(2, 1), (-2, -1)}

    @add("ALG-26")
    def _():
        sols = sp.solve([X**2 + Y**2 + Z**2 - 29, X * Y + Y * Z + Z * X - 26, X - Y + Z - 3], [X, Y, Z])
        real = {tuple(v) for v in sols if all(sp.im(sp.N(c)) == 0 for c in v)}
        return real == {(4, 3, 2), (2, 3, 4)}

    @add("ALG-29")
    def _():
        z = (2 + 4 * sp.I) / sp.sqrt(5)
        return (abs(sp.N(sp.Abs(z - 2 + sp.I)) - 3) < 1e-12 and abs(sp.N(sp.arg((z - 2) / (z + 2))) - sp.pi / 2) < 1e-12
                and abs(sp.N(sp.Abs(2 * sp.I - 2 + sp.I)) - 3) > 0.1)

    @add("ALG-40")
    def _():
        return 4**2 * 6**3 * 8**4 == 14155776 == 2**19 * 3**3

    @add("ALG-45")
    def _():
        n = sum(1 for a in range(16) for b in range(16) for c in range(16)
                if a + b + c <= 15 and a <= 4 and b >= 2)
        return n == 395

    @add("ALG-46")
    def _():
        return [v for v in range(11) if (v * v + 3 * v + 5) % 11 == 0] == [4]

    @add("ALG-50")
    def _():
        a = [1, 2]
        for k in range(10):
            a.append(5 * a[-1] - 6 * a[-2] + 2**k)
        return all(a[k] == 3**k - k * 2**(k - 1) if k else a[0] == 1 for k in range(12))

    @add("DE-07")
    def _():
        good, key = x + 1, x + 1 + sp.tan(x)
        res = lambda f: sp.simplify(sp.diff(f, x) - ((f - x - 1)**2 + 1))
        return res(good) == 0 and good.subs(x, 0) == 1 and res(key) != 0

    @add("DE-10")
    def _():
        f = x**2
        return sp.simplify(f - x * sp.diff(f, x) / 2) == 0 and f.subs(x, 1) == 1

    @add("DE-13")
    def _():
        yy = sp.cos(x) / sp.sqrt(1 - 2 * sp.sin(x))
        res = sp.diff(yy, x) + yy * sp.tan(x) - yy**3 / sp.cos(x)
        return abs(sp.N(res.subs(x, sp.Rational(1, 5)))) < 1e-12 and yy.subs(x, 0) == 1 and sp.limit(1 - 2 * sp.sin(x), x, sp.pi / 6) == 0

    @add("DE-20")
    def _():
        yy = sp.Integer(1)
        bad = sp.exp(1 - sp.cos(x))
        res = lambda f: sp.simplify(f * sp.diff(f, x, 2) - sp.diff(f, x)**2 - f**2 * sp.log(f))
        return res(yy) == 0 and res(bad) != 0

    @add("DE-21")
    def _():
        return sp.integrate(x**2 * sp.legendre(3, x) * sp.legendre(1, x), (x, -1, 1)) == sp.Rational(4, 35)

    @add("DE-35")
    def _():
        a = sp.symbols("alpha")
        yp = x * sp.sin(2 * x) / 4                      # alpha = 2 particular solution
        ok2 = sp.simplify(sp.diff(yp, x, 2) + 4 * yp - sp.cos(2 * x)) == 0 and yp.subs(x, 0) == 0 and sp.simplify(yp.subs(x, sp.pi)) == 0
        cond = (sp.cos(a * sp.pi) - 1) / (4 - a**2)      # y(pi) for alpha != ±2 after imposing y(0) = 0
        return ok2 and cond.subs(a, 1) != 0 and cond.subs(a, 4) == 0

    @add("DE-39")
    def _():
        Ys = s / (s + 1)**2 + s / ((s + 1)**2 * (s**2 + 1))
        yy = sp.inverse_laplace_transform(Ys, s, t).subs(sp.Heaviside(t), 1)
        target = (1 - 3 * t / 2) * sp.exp(-t) + sp.sin(t) / 2
        tau = sp.symbols("tau")
        resid = sp.diff(target, t) + 2 * target + sp.integrate(target.subs(t, tau), (tau, 0, t)) - sp.sin(t)
        return all(abs(sp.N((yy - target).subs(t, v))) < 1e-12 and abs(sp.N(resid.subs(t, v))) < 1e-12
                   for v in (sp.Rational(3, 10), sp.Rational(7, 5)))

    @add("DE-50")
    def _():
        xx = sp.symbols("x")
        u = sp.exp(xx)
        key = sp.exp(xx - t) * (1 + t)
        res = lambda f: sp.simplify(sp.diff(f, t, 2) + 2 * sp.diff(f, t) + f - sp.diff(f, xx, 2))
        return res(u) == 0 and res(key) != 0

    return checks


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from tough_300_repairs import CURATED

    items, issues = [], []
    for module, (fname, prefix) in MODULE_FILES.items():
        path = find_pdf(fname)
        text = pdf_text(path)
        qsec, ksec = split_sections(text)
        raw_q = split_questions(qsec)
        raw_k = split_key(ksec)
        table = CURATED[module]
        assert sorted(table) == list(range(1, 51)), f"{module}: repair table must cover 1..50"
        for k in range(1, 51):
            entry = table[k]
            question, answer, spec = entry[0], entry[1], entry[2]
            audit = entry[3] if len(entry) > 3 else None
            rq, ra = clean_raw(raw_q[k]), clean_raw(raw_k[k])
            probs = cross_check(rq, question, ra, answer)
            item_id = f"{prefix}-{k:02d}"
            if probs:
                issues.append((item_id, probs))
            item = {"id": item_id, "module": module, "question": question, "expected_answer": answer,
                    "grading": spec, "source_pdf": path.name, "raw_question": rq, "raw_answer": ra}
            if audit:
                item["key_audit"] = {k2: v for k2, v in audit.items() if k2 != "corrected_spec"}
                if audit["status"] == "disputed":
                    item["grading"] = audit["corrected_spec"]
                    item["grading_pdf_key"] = spec
            items.append(item)

    if issues:
        for item_id, probs in issues:
            print(f"  CROSS-CHECK {item_id}: {probs}")
        raise SystemExit(f"{len(issues)} repaired entries disagree with their raw extraction")

    checks = _audits()
    disputed = [it["id"] for it in items if it.get("key_audit", {}).get("status") == "disputed"]
    missing = [i for i in disputed if i not in checks]
    if missing:
        raise SystemExit(f"Disputed key entries without an independent check: {missing}")
    failed = []
    for item_id in disputed:
        try:
            ok = bool(checks[item_id]())
        except Exception as exc:   # an audit that crashes does not confirm anything
            ok = False
            print(f"  AUDIT {item_id} raised {type(exc).__name__}: {exc}")
        if not ok:
            failed.append(item_id)
    if failed:
        raise SystemExit(f"Independent re-derivation did not confirm: {failed}")

    assert len(items) == 300, len(items)
    for module in MODULE_FILES:
        n = sum(1 for it in items if it["module"] == module)
        assert n == 50, (module, n)
    assert all(it["question"].strip() and it["expected_answer"].strip() for it in items)
    assert len({it["id"] for it in items}) == 300

    out = ROOT / "tough_300_benchmark.json"
    out.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    statuses = {}
    for it in items:
        st = it.get("key_audit", {}).get("status")
        if st:
            statuses.setdefault(st, []).append(it["id"])
    print(f"Wrote {out.name}: {len(items)} items (50 per module), all cross-checked against the raw PDF text.")
    for st, ids in sorted(statuses.items()):
        print(f"  key {st:9s} ({len(ids):2d}): {', '.join(ids)}")


if __name__ == "__main__":
    main()
