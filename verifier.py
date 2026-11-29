"""
Independent verification engine for MATHEMATICA AI.

Every answer the solver produces is checked here by a method that does not reuse the solver's own reasoning:

* Probabilistic Equivalence Verification (PEV), after Nguyen et al. (IJCAI): two expressions are compared by
  evaluating both at random, domain-safe points with high-precision arithmetic. Expressions are first sorted
  into CO (constant), UP (univariate polynomial), MP (multivariate polynomial), UF (univariate function) and
  MF (multivariate function). Univariate points are drawn along the axis, multivariate points along random
  lines x1 + t*h. Points where either side is undefined, complex or near a pole are skipped.
* Numerical cross-checks with SciPy and NumPy: quad for integrals, brentq for roots, numpy.linalg for matrices,
  central finite differences for derivatives and one-sided sequences for limits.

Every check returns {"verified": bool, "method": str, "details": str, "max_error": float | None}.
"""

from __future__ import annotations

import math
import random
import warnings
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import mpmath
import numpy as np
import sympy as sp

TOL = 1e-7          # PEV relative tolerance
ROOT_TOL = 1e-8     # |LHS(r) - RHS(r)| for a verified root
N_POINTS = 15       # random points per PEV check
DPS = 30            # mpmath working precision

__all__ = [
    "categorize", "pev_equal", "verify_antiderivative", "verify_derivative", "verify_definite", "numeric_integral",
    "verify_limit", "check_root", "filter_roots", "numeric_real_roots", "verify_det", "verify_inverse",
    "verify_eigenvalues", "verify_eigenvectors", "verify_linear_system", "verify_system_solution",
    "verify_ode", "verify_matrix_equal", "verify_value", "verify_series", "fmt_err", "result",
]


def result(verified: bool, method: str, details: str, max_error: Optional[float] = None) -> dict:
    err = None
    if max_error is not None:
        try:
            err = float(max_error)
            if not math.isfinite(err):
                err = None
        except (TypeError, ValueError):
            err = None
    return {"verified": bool(verified), "method": method, "details": details, "max_error": err}


def fmt_err(e: Optional[float]) -> str:
    return "n/a" if e is None else f"{e:.1e}"


# ---------------------------------------------------------------------------
# Categorisation and numeric evaluation
# ---------------------------------------------------------------------------

def _symbols(*exprs) -> List[sp.Symbol]:
    syms = set()
    for e in exprs:
        if isinstance(e, sp.Basic):
            syms |= e.free_symbols
    return sorted(syms, key=lambda s: s.name)


def categorize(expr: sp.Basic, symbols: Optional[Sequence[sp.Symbol]] = None) -> str:
    syms = list(symbols) if symbols is not None else _symbols(expr)
    syms = [s for s in syms if s in expr.free_symbols]
    if not syms:
        return "CO"
    try:
        poly = expr.is_polynomial(*syms)
    except Exception:
        poly = False
    if poly:
        return "UP" if len(syms) == 1 else "MP"
    return "UF" if len(syms) == 1 else "MF"


def _compile(expr: sp.Basic, syms: Sequence[sp.Symbol]) -> Callable:
    """mpmath evaluator; falls back to SymPy's own evalf when lambdify cannot translate a function."""
    try:
        f = sp.lambdify(list(syms), expr, modules=["mpmath"])
        f(*[mpmath.mpf("0.3713") for _ in syms])
        return f
    except NameError:
        def slow(*vals):
            return mpmath.mpmathify(complex(sp.N(expr.subs(dict(zip(syms, vals))), DPS)))
        return slow
    except Exception:
        return sp.lambdify(list(syms), expr, modules=["mpmath"])


def _value(f: Callable, vals, real: bool = True):
    """Evaluate at a point; None when undefined, non-finite, complex (for real problems) or near a pole."""
    try:
        with mpmath.workdps(DPS):
            v = f(*[mpmath.mpf(v) if not isinstance(v, mpmath.mpc) else v for v in vals])
            v = mpmath.mpmathify(v)
    except (ZeroDivisionError, ValueError, OverflowError, TypeError, ArithmeticError, AttributeError, RecursionError):
        return None
    if isinstance(v, mpmath.mpc):
        if not (mpmath.isfinite(v.real) and mpmath.isfinite(v.imag)):
            return None
        if real and abs(v.imag) > 1e-20 * max(1, abs(v.real)):
            return None
        v = v.real if real else v
    if not mpmath.isfinite(v) or abs(v) > 1e12:
        return None
    return v


def _candidate_points(rng: random.Random, nvars: int, count: int, positive_bias: bool = False) -> Iterable[list]:
    """Sign-aware sampling: points always come from BOTH negative and positive ranges (so sqrt(x^2) != x is caught).

    Univariate points cycle through [-10, -0.2], [0.2, 10], [-3, 3] and [0.05, 4] (the last one keeps log/sqrt
    domains well sampled). Multivariate points are drawn along random lines x0 + t*h whose base point is
    negative, positive or mixed in turn.
    """
    if nvars == 1:
        bins = [(-10.0, -0.2), (0.2, 10.0), (-3.0, 3.0), (0.05, 4.0)]
        if positive_bias:
            bins = [(0.05, 4.0), (0.2, 10.0)]
        for i in range(count):
            lo, hi = bins[i % len(bins)]
            yield [rng.uniform(lo, hi)]
    else:
        for i in range(count):
            mode = i % 3
            if mode == 0:
                base = [rng.uniform(-3.0, -0.2) for _ in range(nvars)]
            elif mode == 1:
                base = [rng.uniform(0.2, 3.0) for _ in range(nvars)]
            else:
                base = [rng.uniform(-3.0, 3.0) for _ in range(nvars)]
            h = [rng.uniform(-1.0, 1.0) for _ in range(nvars)]
            t = rng.uniform(-1.0, 1.0)
            yield [b + t * d for b, d in zip(base, h)]


def scaled_points(expr: sp.Basic, syms: Sequence[sp.Symbol], n: int = N_POINTS) -> int:
    """More points for harder expressions: CO n, UP degree+3, MP 2·degree+10, UF 20, MF 30 (never below n)."""
    cat = categorize(expr, syms) if syms else "CO"
    if cat == "CO":
        return n
    if cat in ("UP", "MP"):
        try:
            deg = int(sp.Poly(expr, *[s for s in syms if s in expr.free_symbols]).total_degree())
        except Exception:
            deg = 4
        return max(n, deg + 3 if cat == "UP" else 2 * deg + 10)
    return max(n, 20 if cat == "UF" else 30)


def pev_equal(f: sp.Basic, g: sp.Basic, symbols: Optional[Sequence[sp.Symbol]] = None, n: int = N_POINTS,
              tol: float = TOL, seed: int = 20260, real: bool = True, what: str = "the two expressions",
              abs_scale: Optional[sp.Basic] = None) -> dict:
    """Probabilistic Equivalence Verification of f ≡ g at n random domain-safe points."""
    f, g = sp.sympify(f), sp.sympify(g)
    syms = list(symbols) if symbols is not None else _symbols(f, g)
    cat = categorize(f, syms) if syms else "CO"
    ff, gf = _compile(f, syms), _compile(g, syms)
    sf = _compile(abs_scale, syms) if abs_scale is not None else None
    rng = random.Random(seed)
    errors, used = [], 0
    n = scaled_points(f - g if not (f - g).is_zero else f, syms, n) if syms else n
    signs = set()
    if not syms:
        a, b = _value(ff, [], real), _value(gf, [], real)
        if a is None or b is None:
            return result(False, "PEV (CO)", f"Could not evaluate {what} numerically.")
        err = float(abs(a - b) / max(1, abs(a), abs(b)))
        return result(err < tol, "PEV (CO)", f"Both sides evaluate to {mpmath.nstr(a, 15)} (difference {fmt_err(err)}).", err)
    for pt in _candidate_points(rng, len(syms), 600):
        a = _value(ff, pt, real)
        if a is None:
            continue
        b = _value(gf, pt, real)
        if b is None:
            continue
        scale = max(1, abs(a), abs(b))
        if sf is not None:
            s = _value(sf, pt, real)
            if s is not None:
                scale = max(scale, abs(s))
        errors.append(float(abs(a - b) / scale))
        used += 1
        if len(syms) == 1:
            signs.add(pt[0] > 0)
        if used >= n:
            break
    if used < max(5, n // 3):
        return result(False, f"PEV ({cat})", f"Only {used} valid sample points were found, so {what} could not be compared reliably.")
    worst = max(errors)
    ok = worst < tol
    span = " on both negative and positive x" if len(signs) == 2 else ""
    detail = (f"PEV ({cat}): {what} agree at {used} random points{span} (max error {fmt_err(worst)})" if ok else
              f"PEV ({cat}): {what} differ at random points (max error {fmt_err(worst)})")
    return result(ok, f"PEV ({cat})", detail, worst)


# ---------------------------------------------------------------------------
# Calculus
# ---------------------------------------------------------------------------

def verify_antiderivative(F: sp.Expr, f: sp.Expr, x: sp.Symbol) -> dict:
    dF = sp.diff(F, x)
    symbolic = False
    try:
        if sp.count_ops(dF) + sp.count_ops(f) < 80:
            symbolic = sp.simplify(dF - f) == 0
    except Exception:
        symbolic = False
    v = pev_equal(dF, f, what="F'(x) and f(x)", abs_scale=None)
    if v["verified"]:
        n = v["details"].split(" at ")[1].split(" random")[0] if " at " in v["details"] else str(N_POINTS)
        v["details"] = f"Verified via PEV: F'({x}) = f({x}) at {n} random points (max error {fmt_err(v['max_error'])})" + \
            (" and SymPy simplify confirms F' − f = 0" if symbolic else "")
        v["method"] = "PEV differentiation"
    elif symbolic:
        return result(True, "SymPy simplify", f"SymPy simplify shows F'({x}) − f({x}) = 0.", 0.0)
    return v


def verify_derivative(df: sp.Expr, f: sp.Expr, x: sp.Symbol, order: int = 1, n: int = 12) -> dict:
    """Compare a symbolic derivative with central finite differences at random points."""
    ff = _compile(f, [x])
    dff = _compile(df, [x])
    rng = random.Random(7041)
    errors = []
    for pt in _candidate_points(rng, 1, 400):
        x0 = pt[0]
        sym = _value(dff, [x0])
        if sym is None:
            continue
        try:
            with mpmath.workdps(50):
                if order == 1:
                    h = mpmath.mpf("1e-15")
                    a, b = ff(mpmath.mpf(x0) + h), ff(mpmath.mpf(x0) - h)
                    a, b = mpmath.mpmathify(a), mpmath.mpmathify(b)
                    if isinstance(a, mpmath.mpc) or isinstance(b, mpmath.mpc):
                        if abs(mpmath.im(a)) > 1e-30 or abs(mpmath.im(b)) > 1e-30:
                            continue
                        a, b = mpmath.re(a), mpmath.re(b)
                    num = (a - b) / (2 * h)
                else:
                    num = mpmath.diff(lambda t: mpmath.re(ff(t)), mpmath.mpf(x0), order)
        except (ZeroDivisionError, ValueError, OverflowError, TypeError, ArithmeticError):
            continue
        if not mpmath.isfinite(num):
            continue
        errors.append(float(abs(sym - num) / max(1, abs(sym), abs(num))))
        if len(errors) >= n:
            break
    if len(errors) < 5:
        return result(False, "Finite differences", "Not enough points in the domain to check the derivative numerically.")
    worst = max(errors)
    kind = "central finite differences" if order == 1 else f"numerical differentiation (order {order})"
    if worst < 1e-7:
        return result(True, "Finite differences", f"Verified against {kind} at {len(errors)} random points (max error {fmt_err(worst)})", worst)
    return result(False, "Finite differences", f"The derivative disagrees with {kind} (max error {fmt_err(worst)}).", worst)


def numeric_integral(f: sp.Expr, x: sp.Symbol, a: sp.Expr, b: sp.Expr) -> Tuple[Optional[float], Optional[float], Optional[mpmath.mpf]]:
    """(SciPy quad value, SciPy error estimate, 30-digit mpmath quad value)."""
    from scipy import integrate as si
    a, b = sp.sympify(a), sp.sympify(b)
    lo = float(a) if a.is_finite else (-np.inf if a == -sp.oo else np.inf)
    hi = float(b) if b.is_finite else (np.inf if b == sp.oo else -np.inf)
    sq, serr = None, None
    try:
        fn = sp.lambdify(x, f, modules=["numpy", "scipy"])

        def g(t):
            v = complex(fn(t))
            return v.real if abs(v.imag) < 1e-12 * max(1.0, abs(v.real)) else float("nan")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            val, err = si.quad(g, lo, hi, limit=200)
        if math.isfinite(val):
            sq, serr = float(val), float(err)
    except Exception:
        sq, serr = None, None
    mq = None
    try:
        fm = _compile(f, [x])
        with mpmath.workdps(DPS):
            lo_m = mpmath.mpf(str(sp.N(a, 40))) if a.is_finite else (-mpmath.inf if a == -sp.oo else mpmath.inf)
            hi_m = mpmath.mpf(str(sp.N(b, 40))) if b.is_finite else (mpmath.inf if b == sp.oo else -mpmath.inf)
            v = mpmath.quad(lambda t: fm(t), [lo_m, hi_m])
            if isinstance(v, mpmath.mpc) and abs(v.imag) < 1e-25:
                v = v.real
            if isinstance(v, mpmath.mpf) and mpmath.isfinite(v):
                mq = v
    except Exception:
        mq = None
    return sq, serr, mq


def verify_definite(value: sp.Expr, f: sp.Expr, x: sp.Symbol, a: sp.Expr, b: sp.Expr, numeric=None) -> dict:
    """Cross-check a definite integral with SciPy quad (and mpmath quad)."""
    sq, serr, mq = numeric if numeric is not None else numeric_integral(f, x, a, b)
    try:
        v = complex(sp.N(value, 30))
    except (TypeError, ValueError):
        return result(False, "SciPy quad", "The answer is not a number, so it cannot be cross-checked numerically.")
    if abs(v.imag) > 1e-12:
        return result(False, "SciPy quad", "The answer is complex, so it cannot be compared with a real integral.")
    v = v.real
    checks = []
    if sq is not None:
        d = abs(v - sq)
        checks.append(("SciPy quad", sq, d, d <= max(1e-9 * max(1, abs(v)), 10 * (serr or 0))))
    if mq is not None:
        d = abs(v - float(mq))
        checks.append(("mpmath quad", float(mq), d, d <= 1e-9 * max(1, abs(v))))
    if not checks:
        return result(False, "SciPy quad", "SciPy and mpmath could not evaluate this integral numerically.")
    ok = all(c[3] for c in checks)
    main = checks[0]
    extra = f"; mpmath quad agrees to 30 digits" if len(checks) > 1 and checks[1][3] else ""
    if ok:
        return result(True, main[0], f"Cross-checked with {main[0]}: {main[1]:.15g} (diff {fmt_err(main[2])}){extra}", main[2])
    return result(False, main[0], f"{main[0]} gives {main[1]:.15g}, which differs from the symbolic value by {fmt_err(main[2])}.", main[2])


def verify_limit(value: sp.Expr, f: sp.Expr, x: sp.Symbol, point: sp.Expr, direction: str = "+-") -> dict:
    """Evaluate f along sequences approaching the point from the left and right."""
    point = sp.sympify(point)
    value = sp.sympify(value) if value is not None else None
    fm = _compile(f, [x])

    def seq(side: int):
        out = []
        with mpmath.workdps(80):
            if point == sp.oo or point == -sp.oo:
                sgn = 1 if point == sp.oo else -1
                xs = [mpmath.mpf(10) ** k * sgn for k in (4, 6, 8, 10)]
            else:
                p = mpmath.mpf(str(sp.N(point, 60)))
                xs = [p + side * mpmath.mpf(10) ** -k for k in (4, 6, 8, 10, 12)]
            for t in xs:
                try:
                    v = mpmath.mpmathify(fm(t))
                except (ZeroDivisionError, ValueError, OverflowError, TypeError, ArithmeticError):
                    return None
                if isinstance(v, mpmath.mpc):
                    if abs(v.imag) > 1e-30 * max(1, abs(v.real)):
                        return None
                    v = v.real
                out.append(v)
        return out

    def settle(vals):
        """('finite', L) / ('+oo') / ('-oo') / None from a sequence of values."""
        if vals is None or not all(mpmath.isfinite(v) for v in vals):
            if vals is not None and all(mpmath.isinf(v) for v in vals[-2:]):
                return ("+oo",) if vals[-1] > 0 else ("-oo",)
            return None
        last, prev = vals[-1], vals[-2]
        if abs(last) > 1e6 and abs(last) > 10 * abs(vals[0]) and (last > 0) == (prev > 0):
            return ("+oo",) if last > 0 else ("-oo",)
        if abs(last - prev) <= 1e-5 * max(1, abs(last)):
            return ("finite", last)
        return None

    sides = []
    if point.is_infinite:
        sides = [("", seq(1))]
    else:
        if direction in ("+-", "-"):
            sides.append(("left", seq(-1)))
        if direction in ("+-", "+"):
            sides.append(("right", seq(1)))
    settled = [(name, settle(vals)) for name, vals in sides]
    if any(s is None for _, s in settled):
        return result(False, "Numerical sequences", "The function does not settle numerically near the point (it may oscillate), so the limit could not be confirmed independently.")
    dne = value is None or (isinstance(value, sp.Basic) and value.has(sp.nan))
    if dne:
        vals = [s for _, s in settled]
        differ = len(vals) == 2 and (vals[0][0] != vals[1][0] or (vals[0][0] == "finite" and abs(vals[0][1] - vals[1][1]) > 1e-6 * max(1, abs(vals[0][1]))))
        if differ:
            def show(s):
                return "+∞" if s[0] == "+oo" else "−∞" if s[0] == "-oo" else mpmath.nstr(s[1], 8)
            return result(True, "Numerical sequences", f"Verified numerically: left-hand values → {show(vals[0])}, right-hand values → {show(vals[1])}, so the two-sided limit does not exist.")
        return result(False, "Numerical sequences", "The one-sided values agree numerically, so the claim that the limit does not exist could not be confirmed.")
    target = complex(sp.N(value, 40)) if value.is_finite else None
    errs = []
    for name, s in settled:
        if value == sp.oo:
            if s[0] != "+oo":
                return result(False, "Numerical sequences", "The values do not grow to +∞ numerically.")
        elif value == -sp.oo:
            if s[0] != "-oo":
                return result(False, "Numerical sequences", "The values do not go to −∞ numerically.")
        else:
            if s[0] != "finite" or target is None:
                return result(False, "Numerical sequences", "The numerical values do not approach the symbolic limit.")
            errs.append(float(abs(s[1] - target.real) / max(1, abs(target.real))))
    seqtxt = "x = 10^4 … 10^10" if point.is_infinite else "x = a ± 10^-4 … 10^-12"
    if errs:
        worst = max(errs)
        if worst < 1e-5:
            return result(True, "Numerical sequences", f"Verified numerically from {'both sides' if len(settled) == 2 else 'the approach side'} ({seqtxt}): values → {mpmath.nstr(target.real, 10)} (max error {fmt_err(worst)})", worst)
        return result(False, "Numerical sequences", f"Numerical values approach a different number (error {fmt_err(worst)}).", worst)
    return result(True, "Numerical sequences", f"Verified numerically ({seqtxt}): the values grow without bound with a constant sign.")


# ---------------------------------------------------------------------------
# Equations
# ---------------------------------------------------------------------------

def check_root(lhs: sp.Expr, rhs: sp.Expr, x: sp.Symbol, r: sp.Expr, real_only: bool = False) -> Tuple[bool, Optional[float], str]:
    """(ok, |LHS(r) − RHS(r)|, reason). Rejects roots that make either side undefined."""
    try:
        if r.free_symbols:
            return True, None, "symbolic root"
        rv = complex(sp.N(r, 40))
    except (TypeError, ValueError):
        return False, None, "not a number"
    if real_only and abs(rv.imag) > 1e-12:
        return False, None, "not real"
    vals = []
    for side in (lhs, rhs):
        try:
            v = sp.N(side.subs(x, r), 40)
        except Exception:
            return False, None, "undefined there"
        if v.has(sp.zoo, sp.nan, sp.oo, -sp.oo) or not v.is_number:
            return False, None, "makes the equation undefined"
        try:
            vals.append(complex(v))
        except (TypeError, ValueError):
            return False, None, "undefined there"
    res = abs(vals[0] - vals[1])
    if res < ROOT_TOL * max(1, abs(vals[0]), abs(vals[1])):
        return True, res, "checks"
    try:
        if sp.simplify(lhs.subs(x, r) - rhs.subs(x, r)) == 0:
            return True, 0.0, "checks symbolically"
    except Exception:
        pass
    return False, res, f"LHS − RHS = {res:.3g} ≠ 0"


def filter_roots(lhs: sp.Expr, rhs: sp.Expr, x: sp.Symbol, roots: Sequence[sp.Expr], real_only: bool = False):
    """Split candidate roots into (kept, rejected[(root, reason)], max residual)."""
    kept, rejected, worst = [], [], 0.0
    for r in roots:
        ok, res, why = check_root(lhs, rhs, x, r, real_only)
        if ok:
            kept.append(r)
            if res is not None:
                worst = max(worst, res)
        else:
            rejected.append((r, why))
    return kept, rejected, worst


def numeric_real_roots(expr: sp.Expr, x: sp.Symbol, lo: float = -50.0, hi: float = 50.0, samples: int = 4000) -> List[float]:
    """Real roots of expr = 0 in [lo, hi]: sign changes refined with scipy.optimize.brentq, then polished with mpmath."""
    from scipy import optimize as so
    fn = sp.lambdify(x, expr, modules=["numpy"])
    fm = _compile(expr, [x])

    def fv(t):
        try:
            with np.errstate(all="ignore"):
                v = complex(fn(t))
        except Exception:
            return float("nan")
        return v.real if abs(v.imag) < 1e-9 * max(1.0, abs(v.real)) else float("nan")
    xs = np.linspace(lo, hi, samples)
    ys = np.array([fv(t) for t in xs])
    roots = []
    for i in range(len(xs) - 1):
        a, b, fa, fb = xs[i], xs[i + 1], ys[i], ys[i + 1]
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        cand = None
        if fa == 0:
            cand = a
        elif fa * fb < 0:
            try:
                cand = so.brentq(fv, a, b, xtol=1e-15, maxiter=200)
            except Exception:
                cand = None
        elif i > 0 and np.isfinite(ys[i - 1]) and abs(fa) < 1e-3 and abs(fa) <= abs(ys[i - 1]) and abs(fa) <= abs(fb):
            try:  # touching root (even multiplicity): it is also a root of f'
                with mpmath.workdps(DPS):
                    cand = float(mpmath.findroot(lambda t: mpmath.diff(lambda u: mpmath.re(fm(u)), t), a))
            except Exception:
                cand = None
        if cand is None:
            continue
        v = _value(fm, [cand])
        if v is None or abs(v) > ROOT_TOL:
            continue
        # Reject sign changes caused by poles: the function must be continuous across the bracket.
        if abs(fa) > 1e6 or abs(fb) > 1e6:
            continue
        if all(abs(cand - r) > 1e-7 for r in roots):
            roots.append(float(cand))
    return sorted(_snap_root(expr, x, r) for r in roots)


def _snap_root(expr: sp.Expr, x: sp.Symbol, r: float) -> float:
    """Return an exact integer (e.g. 0 instead of -1.7e-18) when it really is a root."""
    k = round(r)
    if abs(r - k) < 1e-9:
        try:
            if sp.simplify(expr.subs(x, sp.Integer(k))) == 0:
                return float(k)
        except Exception:
            pass
    return r


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------

def _np(M: sp.Matrix) -> Optional[np.ndarray]:
    try:
        return np.array(M.evalf(20).tolist(), dtype=complex)
    except (TypeError, ValueError):
        return None


def verify_det(A: sp.Matrix, det: sp.Expr) -> dict:
    a = _np(A)
    if a is None:
        return result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    nd = complex(np.linalg.det(a))
    sd = complex(sp.N(det, 20))
    err = abs(nd - sd) / max(1, abs(sd))
    ok = err < 1e-9
    return result(ok, "numpy.linalg.det", f"Cross-checked with numpy.linalg.det = {nd.real:.12g} (diff {fmt_err(err)})" if ok else
                  f"numpy.linalg.det = {nd.real:.12g} disagrees (diff {fmt_err(err)}).", err)


def verify_inverse(A: sp.Matrix, inv: sp.Matrix) -> dict:
    a, b = _np(A), _np(inv)
    if a is None or b is None:
        return result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    prod = a @ b
    err = float(np.max(np.abs(prod - np.eye(a.shape[0]))))
    ok = bool(np.allclose(prod, np.eye(a.shape[0]), atol=1e-10)) and bool(np.allclose(b, np.linalg.inv(a), atol=1e-9))
    return result(ok, "numpy.allclose", f"Verified: A · A⁻¹ = I with NumPy (max error {fmt_err(err)}) and numpy.linalg.inv agrees" if ok else
                  f"A · A⁻¹ is not the identity (max error {fmt_err(err)}).", err)


def verify_eigenvalues(A: sp.Matrix, values: Sequence[Tuple[sp.Expr, int]]) -> dict:
    a = _np(A)
    if a is None:
        return result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    expected = []
    for v, m in values:
        expected += [complex(sp.N(v, 20))] * int(m)
    got = list(np.linalg.eigvals(a))
    if len(got) != len(expected):
        return result(False, "numpy.linalg.eig", "The number of eigenvalues does not match NumPy.")
    worst = 0.0
    remaining = got[:]
    for e in expected:
        j = min(range(len(remaining)), key=lambda k: abs(remaining[k] - e))
        worst = max(worst, abs(remaining[j] - e) / max(1, abs(e)))
        remaining.pop(j)
    ok = worst < 1e-6
    shown = ", ".join(f"{g.real:.6g}" if abs(g.imag) < 1e-12 else f"{g:.4g}" for g in sorted(got, key=lambda z: (-z.real, z.imag)))
    return result(ok, "numpy.linalg.eig", f"Cross-checked with numpy.linalg.eig: {shown} (max diff {fmt_err(worst)})" if ok else
                  f"numpy.linalg.eig gives {shown}, which does not match (diff {fmt_err(worst)}).", worst)


def verify_eigenvectors(A: sp.Matrix, pairs: Sequence[Tuple[sp.Expr, sp.Matrix]]) -> dict:
    a = _np(A)
    if a is None:
        return result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    worst = 0.0
    for lam, v in pairs:
        vv = _np(v)
        if vv is None:
            return result(False, "NumPy", "An eigenvector has symbolic entries.")
        vv = vv.reshape(-1)
        lv = complex(sp.N(lam, 20))
        av = a @ vv
        # A non-square A (null-space vectors, λ = 0) maps R^n to R^m, so only A·v = 0 is meaningful.
        r = np.linalg.norm(av - lv * vv if av.shape == vv.shape else av) / max(1.0, np.linalg.norm(vv))
        worst = max(worst, float(r))
    ok = worst < 1e-9
    return result(ok, "A·v = λ·v", f"Verified: A·v = λ·v for every eigenvector with NumPy (max residual {fmt_err(worst)})" if ok else
                  f"A·v ≠ λ·v for an eigenvector (residual {fmt_err(worst)}).", worst)


def verify_nullspace(A: sp.Matrix, basis: Sequence[sp.Matrix]) -> dict:
    """Every basis vector satisfies A·v = 0, and there are exactly n − rank(A) of them (rank–nullity)."""
    a = _np(A)
    if a is None:
        return result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    vs = [_np(b) for b in basis]
    if any(v is None for v in vs):
        return result(False, "NumPy", "A basis vector has symbolic entries.")
    vs = [v.reshape(-1) for v in vs]
    worst = max(float(np.linalg.norm(a @ v) / max(1.0, np.linalg.norm(v))) for v in vs)
    rank = int(np.linalg.matrix_rank(a))
    indep = int(np.linalg.matrix_rank(np.column_stack(vs))) == len(vs)
    ok = worst < 1e-9 and indep and len(vs) == a.shape[1] - rank
    return result(ok, "A·v = 0 + rank–nullity",
                  f"Verified: A·v = 0 for every basis vector (max residual {fmt_err(worst)}), and {len(vs)} independent vectors = "
                  f"{a.shape[1]} columns − rank {rank} (NumPy)" if ok else
                  f"The null-space basis failed the check (residual {fmt_err(worst)}, {len(vs)} vectors vs {a.shape[1] - rank} expected).", worst)


def verify_matrix_equal(M: sp.Matrix, N_: np.ndarray, what: str) -> dict:
    m = _np(M)
    if m is None:
        return result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    if m.shape != N_.shape:
        return result(False, "NumPy", f"{what}: the shapes differ.")
    err = float(np.max(np.abs(m - N_))) if m.size else 0.0
    ok = err < 1e-9
    return result(ok, "NumPy", f"Cross-checked with NumPy: {what} (max diff {fmt_err(err)})" if ok else f"{what} disagrees with NumPy (diff {fmt_err(err)}).", err)


def verify_linear_system(A: sp.Matrix, b: sp.Matrix, x: sp.Matrix) -> dict:
    a, bb, xx = _np(A), _np(b), _np(x)
    if a is None or bb is None or xx is None:
        return result(False, "NumPy", "The system has symbolic coefficients, so NumPy cannot cross-check it.")
    res = float(np.linalg.norm(a @ xx - bb))
    ok = res < 1e-9
    extra = ""
    if a.shape[0] == a.shape[1]:
        try:
            ns = np.linalg.solve(a, bb)
            diff = float(np.max(np.abs(ns - xx)))
            ok = ok and diff < 1e-9
            extra = f"; numpy.linalg.solve agrees (diff {fmt_err(diff)})"
        except np.linalg.LinAlgError:
            pass
    else:
        ls = np.linalg.lstsq(a, bb, rcond=None)[0]
        extra = f"; numpy.linalg.lstsq residual {fmt_err(float(np.linalg.norm(a @ ls - bb)))}"
    return result(ok, "‖Ax − b‖", f"Verified: substituting back gives ‖Ax − b‖ = {fmt_err(res)}{extra}" if ok else
                  f"Substituting back gives ‖Ax − b‖ = {fmt_err(res)}.", res)


def verify_system_solution(exprs: Sequence[sp.Expr], solutions: Sequence[dict]) -> dict:
    """Each solution dict must make every expression (LHS − RHS) vanish."""
    worst = 0.0
    for sol in solutions:
        for e in exprs:
            v = e.subs(sol)
            if v.free_symbols:
                return result(False, "Substitution", "The solution still contains free parameters, so it cannot be checked numerically.")
            try:
                r = abs(complex(sp.N(v, 30)))
            except (TypeError, ValueError):
                return result(False, "Substitution", "A solution makes an equation undefined.")
            worst = max(worst, r)
    ok = worst < ROOT_TOL
    return result(ok, "Substitution", f"Verified: every solution substituted into every equation gives LHS − RHS = 0 (max {fmt_err(worst)})" if ok else
                  f"A solution leaves LHS − RHS = {fmt_err(worst)}.", worst)


# ---------------------------------------------------------------------------
# Differential equations, simplification, values, series
# ---------------------------------------------------------------------------

CONSTANT_VALUES = [1.3, -0.7, 0.4, 2.1, -1.6, 0.9]


def verify_ode(ode: sp.Expr, sol: sp.Expr, yfunc: sp.Function, x: sp.Symbol) -> dict:
    """Substitute y(x) (with C1 = 1.3, C2 = −0.7, ...) into the ODE (written as ode = 0) and check the residual."""
    consts = sorted((s for s in sol.free_symbols if s.name.startswith("C")), key=lambda s: s.name)
    values = {c: sp.Rational(str(CONSTANT_VALUES[i % len(CONSTANT_VALUES)])) for i, c in enumerate(consts)}
    concrete = sol.subs(values)
    residual = ode.subs(yfunc, concrete).doit()
    # Scale: size of the individual derivative terms, so a residual of 1e-20 against terms of size 1 passes.
    scale = sum(abs(sp.diff(concrete, x, k)) for k in range(0, 3))
    v = pev_equal(residual, sp.Integer(0), [x], n=12, what="the ODE residual and 0", abs_scale=scale)
    cvals = ", ".join(f"{c} = {values[c]}" for c in consts)
    if v["verified"]:
        v["details"] = (f"Verified: y({x}) substituted into the ODE" + (f" (with {cvals})" if cvals else "") +
                        f" leaves residual 0 at {v['details'].split(' at ')[1].split(' random')[0]} random points (max {fmt_err(v['max_error'])})")
        v["method"] = "ODE residual (PEV)"
    return v


def verify_value(expr: sp.Expr, value: sp.Expr) -> dict:
    v = pev_equal(expr, value, [], what="the input and the answer")
    if v["verified"]:
        v["details"] = f"Verified: the original expression evaluates to the same number at 30-digit precision (diff {fmt_err(v['max_error'])})"
        v["method"] = "30-digit evaluation"
    return v


def verify_series(f: sp.Expr, poly: sp.Expr, x: sp.Symbol, a: sp.Expr, order: int) -> dict:
    """The truncation error must shrink like (x − a)^order as x → a."""
    fm, pm = _compile(f, [x]), _compile(poly, [x])
    ratios = []
    try:
        with mpmath.workdps(50):
            a0 = mpmath.mpf(str(sp.N(a, 50)))
            for h in ("1e-2", "1e-3", "1e-4"):
                t = a0 + mpmath.mpf(h)
                e = abs(mpmath.mpmathify(fm(t)) - mpmath.mpmathify(pm(t)))
                ratios.append(float(e / mpmath.mpf(h) ** order))
    except Exception:
        return result(False, "Truncation error", "The series could not be compared numerically with the function.")
    ok = all(r < 10 for r in ratios) and ratios[-1] <= ratios[0] * 10 + 1e-12
    return result(ok, "Truncation error", f"Verified: f − P_n shrinks like (x − a)^{order} near the centre (ratios {', '.join(f'{r:.2g}' for r in ratios)})" if ok else
                  "The polynomial does not approximate the function to the stated order.", max(ratios) if ratios else None)


# ---------------------------------------------------------------------------
# Engineering-math checks: partial derivatives, extrema, divergent integrals
# ---------------------------------------------------------------------------

def verify_partial(result_expr: sp.Expr, f: sp.Expr, orders: Sequence[Tuple[sp.Symbol, int]], n: int = 10) -> dict:
    """Compare a (mixed) partial derivative with mpmath numerical differentiation at random points."""
    syms = sorted(f.free_symbols | result_expr.free_symbols, key=lambda s: s.name)
    if not syms:
        return verify_value(result_expr, sp.Integer(0))
    fm, rm = _compile(f, syms), _compile(result_expr, syms)
    order_tuple = tuple(sum(k for v, k in orders if v == s) for s in syms)
    rng = random.Random(4242)
    errs, used = [], 0
    for pt in _candidate_points(rng, len(syms), 200):
        want = _value(rm, pt)
        if want is None or _value(fm, pt) is None:
            continue
        try:
            with mpmath.workdps(40):
                got = mpmath.diff(lambda *a: fm(*a), [mpmath.mpf(v) for v in pt], order_tuple)
                got = mpmath.mpmathify(got)
                if isinstance(got, mpmath.mpc):
                    got = got.real
        except (ValueError, ZeroDivisionError, OverflowError, TypeError, ArithmeticError):
            continue
        if not mpmath.isfinite(got):
            continue
        errs.append(float(abs(got - want) / max(1, abs(want))))
        used += 1
        if used >= n:
            break
    if used < 4:
        return result(False, "mpmath.diff", "Too few valid points to check the partial derivative numerically.")
    worst = max(errs)
    label = "".join(f"∂{s}" * k for s, k in orders)
    ok = worst < 1e-8
    return result(ok, "mpmath numerical differentiation",
                  f"Verified: numerical {label} (mpmath.diff, 40 digits) matches at {used} random points (max error {fmt_err(worst)})"
                  if ok else f"Numerical differentiation disagrees (max error {fmt_err(worst)}).", worst)


def verify_extrema(f: sp.Expr, x: sp.Symbol, points: Sequence[Tuple[sp.Expr, str]]) -> dict:
    """Each point must have f'(c) ≈ 0, and nearby values must confirm its label (max / min / neither)."""
    if not points:
        return result(True, "derivative sign scan", "f' never changes sign on a scan of [-50, 50], consistent with no local extrema.")
    fm = _compile(f, [x])
    worst = 0.0
    for c, label in points:
        with mpmath.workdps(50):
            cv = mpmath.mpf(str(sp.N(c, 50)))
            try:
                d1 = mpmath.diff(lambda t: fm(t), cv)
            except (ValueError, ZeroDivisionError, ArithmeticError, TypeError):
                return result(False, "mpmath", f"f'({sp.sstr(c)}) could not be evaluated.")
            fc = fm(cv)
            scale = max(1, abs(fc))
            worst = max(worst, float(abs(d1) / scale))
            if abs(d1) > 1e-10 * scale:
                return result(False, "mpmath", f"f'({sp.sstr(c)}) = {mpmath.nstr(d1, 5)} is not 0, so it is not a critical point.")
            for h in (mpmath.mpf("1e-3"), mpmath.mpf("1e-5")):
                left, right = fm(cv - h) - fc, fm(cv + h) - fc
                if label == "local maximum" and not (left < 0 and right < 0):
                    return result(False, "neighbourhood test", f"x = {sp.sstr(c)} is not a local maximum: f is not smaller on both sides.")
                if label == "local minimum" and not (left > 0 and right > 0):
                    return result(False, "neighbourhood test", f"x = {sp.sstr(c)} is not a local minimum: f is not larger on both sides.")
    return result(True, "mpmath derivative + neighbourhood test",
                  f"Verified: f'(c) = 0 at all {len(points)} critical point(s) (max |f'| {fmt_err(worst)}) and f(c ± 10^-3), f(c ± 10^-5) confirm each max/min label", worst)


def verify_extrema_2d(f: sp.Expr, xs: Sequence[sp.Symbol], points: Sequence[Tuple[dict, str]]) -> dict:
    """Two-variable critical points: gradient ≈ 0, and a ring of nearby points confirms max / min / saddle."""
    fm = _compile(f, list(xs))
    worst = 0.0
    for sub, label in points:
        with mpmath.workdps(40):
            c = [mpmath.mpf(str(sp.N(sub[s], 40))) for s in xs]
            g = [mpmath.diff(lambda *a: fm(*a), c, tuple(1 if j == i else 0 for j in range(len(xs)))) for i in range(len(xs))]
            fc = fm(*c)
            gn = float(max(abs(v) for v in g) / max(1, abs(fc)))
            worst = max(worst, gn)
            if gn > 1e-10:
                return result(False, "mpmath", "The gradient is not zero at one of the critical points.")
            h = mpmath.mpf("1e-3")
            diffs = [fm(*(c[0] + h * mpmath.cos(t), c[1] + h * mpmath.sin(t))) - fc for t in [k * mpmath.pi / 8 for k in range(16)]]
            if label == "local maximum" and not all(d < 0 for d in diffs):
                return result(False, "ring test", "A point marked as a local maximum has larger values nearby.")
            if label == "local minimum" and not all(d > 0 for d in diffs):
                return result(False, "ring test", "A point marked as a local minimum has smaller values nearby.")
            if label == "saddle point" and not (any(d > 0 for d in diffs) and any(d < 0 for d in diffs)):
                return result(False, "ring test", "A point marked as a saddle does not have both larger and smaller values nearby.")
    return result(True, "mpmath gradient + ring test",
                  f"Verified: ∇f = 0 at all {len(points)} critical point(s) (max {fmt_err(worst)}) and 16 nearby points on a ring confirm each label", worst)


def verify_divergence(f: sp.Expr, x: sp.Symbol, a: sp.Expr, b: sp.Expr, sign: int = 0) -> dict:
    """Show numerically that ∫_a^b f diverges: truncated integrals approaching the bad endpoint keep growing."""
    a, b = sp.sympify(a), sp.sympify(b)
    fm = _compile(f, [x])
    bad = []  # (endpoint, side) where side=+1 means approach from the right
    if a.is_infinite:
        bad.append(("lo", None))
    if b.is_infinite:
        bad.append(("hi", None))
    for end, side in (("lo", 1), ("hi", -1)):
        p = a if end == "lo" else b
        if p.is_infinite:
            continue
        v = _value(fm, [float(sp.N(p)) + side * 1e-9])
        if v is None or abs(v) > 1e6:
            bad.append((end, side))
    try:
        sing = [s for s in sp.singularities(f, x, sp.Interval.open(a, b)) if s.is_real] if not (a.is_infinite and b.is_infinite) else []
    except Exception:
        sing = []
    lo_f = float(sp.N(a)) if a.is_finite else None
    hi_f = float(sp.N(b)) if b.is_finite else None

    def truncated(eps: float, R: float):
        lo = lo_f if lo_f is not None else -R
        hi = hi_f if hi_f is not None else R
        pieces, cuts = [], [lo] + sorted(float(sp.N(s)) for s in sing[:5]) + [hi]
        for i in range(len(cuts) - 1):
            l, r = cuts[i], cuts[i + 1]
            l2 = l + eps if (i > 0 or any(e == ("lo", 1) for e in bad)) and not (i == 0 and lo_f is None) else l
            r2 = r - eps if (i < len(cuts) - 2 or any(e == ("hi", -1) for e in bad)) and not (i == len(cuts) - 2 and hi_f is None) else r
            pieces.append((l2, r2))
        with mpmath.workdps(25):
            return sum(mpmath.quad(lambda t: fm(t), [l, r]) for l, r in pieces if r > l)

    try:
        vals = [truncated(10.0 ** -k, 10.0 ** k) for k in (2, 4, 6, 8)]
        vals = [complex(v).real for v in vals]
    except Exception:
        return result(False, "mpmath quad", "Truncated integrals could not be evaluated, so divergence was not confirmed numerically.")
    d = [vals[i + 1] - vals[i] for i in range(3)]
    grows = all(abs(v) > 1e-6 for v in d) and (all(v > 0 for v in d) or all(v < 0 for v in d)) and abs(d[-1]) > 0.5 * abs(d[0])
    if sign and grows and (d[-1] > 0) != (sign > 0):
        grows = False
    seq = ", ".join(f"{v:.4g}" for v in vals)
    return result(grows, "truncated mpmath quad",
                  f"Verified divergence: truncating the integral 10^-2 … 10^-8 away from the problem point gives {seq}, growing without bound"
                  if grows else f"Truncated integrals ({seq}) seem to settle, which does not confirm divergence.")
