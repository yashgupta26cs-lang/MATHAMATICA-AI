"""
100-question multi-module benchmark + 50-case randomized stress test for MATHEMATICA AI.

About 16–17 hard student questions per module (Calculus, Trigonometry, Linear Algebra, Graphs & Curves,
Algebra & Equations, Differential Equations). A question passes only when the answer is mathematically
correct AND the independent verifier (verifier.py) marked it verified (or, for garbage input, when it is
rejected cleanly).

The stress test generates 50 fresh problems with a seeded `random.Random` (polynomial roots, derivatives,
partial fractions, definite integrals, trig identities, 2×2/3×3 determinants and inverses) and checks each
answer against an independent reference (the known construction, mpmath, or NumPy).

Exit code 0 only when the benchmark is ≥ 98% and the stress test is 100%.

Run against a local in-process server:
    python benchmark_test.py
Run against a deployed server:
    python benchmark_test.py https://mathematica-ai.onrender.com
Skip the stress test:
    python benchmark_test.py --no-fuzz
"""

import json
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import mpmath
import numpy as np
import sympy as sp

x, y, C1, C2, C3 = sp.symbols("x y C1 C2 C3")


def sym(text: str) -> sp.Expr:
    text = text.replace("^", "**").replace("≈", "").strip()
    text = re.sub(r"\s*\+\s*O\(.*\)\s*$", "", text)
    return sp.sympify(text, locals={"x": x, "y": y, "C1": C1, "C2": C2, "C3": C3, "e": sp.E, "E": sp.E, "pi": sp.pi, "I": sp.I,
                                    "LambertW": sp.LambertW, "Abs": sp.Abs})


def rhs(d: dict) -> sp.Expr:
    """The exact value of the answer: the part after the first '=' (if any), before any '≈ decimal'."""
    text = d["answer_text"]
    text = text.split("=", 1)[1] if "=" in text else text
    return sym(text.split("≈", 1)[0])


def top_level_split(text: str):
    """Split on commas that are not inside brackets, e.g. 'LambertW(a, -1), 2' → ['LambertW(a, -1)', '2']."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return parts + [cur]


def same(a: sp.Expr, b: sp.Expr) -> bool:
    return sp.simplify(a - b) == 0


def roots_in(d: dict, var: str = "x"):
    return sorted(sym(v) for v in re.findall(var + r" = ([^,]+?)(?:,|$)", d["answer_text"]))


def close(a, b, tol=1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def real_roots(d: dict):
    """Numeric values of every real root in the answer (exact or ≈)."""
    out = []
    for part in top_level_split(d["answer_text"]):
        value = re.sub(r"^\s*x\s*[=≈]\s*", "", part.strip())
        if value:
            out.append(complex(sp.N(sym(value))))
    return sorted(v.real for v in out if abs(v.imag) < 1e-9)


def same_roots(d: dict, expected, tol=1e-6) -> bool:
    got = real_roots(d)
    return len(got) == len(expected) and all(abs(a - b) <= tol * max(1, abs(b)) for a, b in zip(got, sorted(expected)))


def ode_ok(d: dict, residual) -> bool:
    """residual(Y) must simplify to 0 for the returned y(x)."""
    return same(residual(rhs(d)), 0)


def eig_list(d: dict):
    return sorted(float(sp.N(sym(v))) for v in re.findall(r"λ = ([^,;(]+?)(?=\s*(?:,|;|\(|$))", d["answer_text"]))


def plot_roots(d: dict) -> int:
    m = re.search(r"(\d+) root\(s\)", d["verification"]["details"])
    return int(m.group(1)) if m else 0


# (module, question, check(response) -> bool, expectation shown in the report)
CASES = [
    # ---------------- Calculus ----------------
    ("Calculus", r"Evaluate \(\lim_{x \to 0} \frac{\sin(4x)}{x}\).", lambda d: d["answer_latex"].replace(" ", "").endswith("=4"), "4"),
    ("Calculus", r"\int_{-2}^{2} \frac{1+x^2}{1+2^x} dx", lambda d: d["answer_latex"].endswith(r"= \frac{14}{3}"), "14/3 (King's Property)"),
    ("Calculus", "integrate e^(-x^2) from 0 to 1", lambda d: close(d["numeric_value"], 0.746824132812427, 1e-12), "≈ 0.746824132812427"),
    ("Calculus", "integrate x * sin(x) dx", lambda d: same(sym(d["answer_text"].replace("+ C", "")), sp.sin(x) - x * sp.cos(x)), "sin(x) − x·cos(x) + C"),
    ("Calculus", "find dy/dx if y = ln(x^2 + 1) / x", lambda d: same(rhs(d), sp.diff(sp.log(x ** 2 + 1) / x, x)), "2/(x²+1) − ln(x²+1)/x²"),
    ("Calculus", "lim (x -> 0) (1/x)", lambda d: "does not exist" in d["answer_latex"], "does not exist (left ≠ right)"),
    # ---------------- Trigonometry ----------------
    ("Trigonometry", "Evaluate lim (x → 0) [sin(4x) / x]", lambda d: d["answer_latex"].replace(" ", "").endswith("=4"), "4"),
    ("Trigonometry", "simplify (sin(x) + cos(x))/sqrt(2) - sin(x + pi/4)", lambda d: d["answer_latex"].replace(" ", "").endswith("=0"), "0"),
    ("Trigonometry", "tan(x)*cos(x)", lambda d: same(sym(d["answer_text"]), sp.sin(x)), "sin(x)"),
    ("Trigonometry", "cos(x) = x", lambda d: close(re.search(r"≈\s*([-\d.]+)", d["answer_text"]).group(1), 0.739085133215161, 1e-9), "≈ 0.739085"),
    ("Trigonometry", "solve sin(x) = 1/2", lambda d: r"\frac{\pi}{6}" in d["answer_latex"] and r"\frac{5 \pi}{6}" in d["answer_latex"], "π/6, 5π/6"),
    ("Trigonometry", "sin^-1(1/2) + cos(60°)", lambda d: same(sym(d["answer_text"].split("≈")[0]), sp.pi / 6 + sp.Rational(1, 2)), "π/6 + 1/2"),
    # ---------------- Linear Algebra ----------------
    ("Linear Algebra", "inverse of [[4, 7], [2, 6]]",
     lambda d: sp.Matrix(sym(d["answer_text"])) == sp.Matrix([[4, 7], [2, 6]]).inv(), "[[3/5, −7/10], [−1/5, 2/5]]"),
    ("Linear Algebra", "eigenvalues of [[4, 1], [2, 3]]", lambda d: sorted(int(v) for v in re.findall(r"λ = (-?\d+)", d["answer_text"])) == [2, 5], "5, 2"),
    ("Linear Algebra", "solve 2x + y = 5, x - y = 1", lambda d: d["answer_text"].replace(" ", "") == "x=2,y=1", "x = 2, y = 1"),
    ("Linear Algebra", "det [1 2 3; 0 1 4; 5 6 0]", lambda d: d["answer_latex"].replace(" ", "").endswith("=1"), "1"),
    ("Linear Algebra", "rank of [[1, 2], [2, 4]]", lambda d: d["answer_text"].split()[0] == "1", "1"),
    ("Linear Algebra", "[[1,2],[3,4]] * [[0,1],[1,0]]", lambda d: sp.Matrix(sym(d["answer_text"])) == sp.Matrix([[2, 1], [4, 3]]), "[[2, 1], [4, 3]]"),
    # ---------------- Graphs & Curves ----------------
    ("Graphs & Curves", "sin(x), x^2 - 2", lambda d: len(d["plot_data"]["traces"]) == 2, "2 curves"),
    ("Graphs & Curves", "plot x^2 - 4", lambda d: sorted(round(m["x"], 6) for m in d["plot_data"]["markers"] if m.get("kind") == "root") == [-2, 2]
     if any(m.get("kind") == "root" for m in d["plot_data"]["markers"]) else "2 root(s)" in d["verification"]["details"], "roots ±2"),
    ("Graphs & Curves", "y = x^3 - 3x", lambda d: "3 root(s)" in d["verification"]["details"], "3 roots"),
    ("Graphs & Curves", "graph sin(x) and cos(x)", lambda d: len(d["plot_data"]["traces"]) == 2, "2 curves"),
    ("Graphs & Curves", "plot 1/x", lambda d: len(d["plot_data"]["traces"]) == 1 and None in d["plot_data"]["traces"][0]["y"], "pole at 0 left as a gap"),
    ("Graphs & Curves", "plot e^(-x^2)", lambda d: len(d["plot_data"]["traces"]) == 1, "bell curve"),
    # ---------------- Algebra & Equations ----------------
    ("Algebra & Equations", "sqrt(x + 3) = x - 3", lambda d: d["answer_text"] == "x = 6" and "rejected extraneous x = 1" in d["verification"]["details"], "x = 6 only (x = 1 rejected)"),
    ("Algebra & Equations", "x^2 - 5x + 6 = 0", lambda d: roots_in(d) == [2, 3], "2, 3"),
    ("Algebra & Equations", "2^x = 16", lambda d: roots_in(d) == [4], "4"),
    ("Algebra & Equations", "roots of x^3 - 6x^2 + 11x - 6", lambda d: roots_in(d) == [1, 2, 3], "1, 2, 3"),
    ("Algebra & Equations", "partial fractions of (3x+5)/(x^2-1)", lambda d: same(sym(d["answer_text"]), (3 * x + 5) / (x ** 2 - 1)) and "4/(x - 1)" in d["answer_text"], "4/(x−1) − 1/(x+1)"),
    ("Algebra & Equations", "L114 20", None, "rejected cleanly"),
    # ---------------- Differential Equations ----------------
    ("Differential Equations", "y'' + 4y = 0", lambda d: same(sp.diff(rhs(d), x, 2) + 4 * rhs(d), 0), "C1·sin 2x + C2·cos 2x"),
    ("Differential Equations", "dy/dx = x*y", lambda d: same(sp.diff(rhs(d), x) - x * rhs(d), 0), "C1·e^(x²/2)"),
    ("Differential Equations", "y' + 2y = 0", lambda d: same(sp.diff(rhs(d), x) + 2 * rhs(d), 0), "C1·e^(−2x)"),
    ("Differential Equations", "y'' - 3y' + 2y = 0", lambda d: same(sp.diff(rhs(d), x, 2) - 3 * sp.diff(rhs(d), x) + 2 * rhs(d), 0), "C1·eˣ + C2·e²ˣ"),
    ("Differential Equations", "d^2y/dx^2 + y = cos(x)", lambda d: same(sp.diff(rhs(d), x, 2) + rhs(d) - sp.cos(x), 0), "particular x·sin(x)/2"),
    ("Differential Equations", "y'' + y = 0, y(0) = 1, y'(0) = 0", lambda d: same(rhs(d), sp.cos(x)), "cos(x)"),
    # ================= v4.0 engineering-math additions =================
    # ---------------- Calculus (11 more) ----------------
    ("Calculus", "Find partial derivative of x^2*y + sin(y) with respect to y", lambda d: same(sym(d["answer_text"]), x ** 2 + sp.cos(y)), "x² + cos(y)"),
    ("Calculus", "d^2/dxdy (x^2*y^3)", lambda d: same(sym(d["answer_text"]), 6 * x * y ** 2), "6xy²"),
    ("Calculus", "f_xy if f = x^3*y^2 + sin(x*y)", lambda d: same(sym(d["answer_text"]), sp.diff(x ** 3 * y ** 2 + sp.sin(x * y), x, y)), "6x²y + cos(xy) − xy·sin(xy)"),
    ("Calculus", "Taylor expansion of sin(x) around 0 up to x^5", lambda d: same(rhs(d), x - x ** 3 / 6 + x ** 5 / 120), "x − x³/6 + x⁵/120"),
    ("Calculus", "Maclaurin series of e^x up to order 4", lambda d: same(rhs(d), sum(x ** k / sp.factorial(k) for k in range(5))), "1 + x + … + x⁴/24"),
    ("Calculus", "Find the local maxima and minima of x^3 - 3x^2 + 2",
     lambda d: "local maximum at x = 0, f = 2" in d["answer_text"] and "local minimum at x = 2, f = -2" in d["answer_text"], "max (0, 2), min (2, −2)"),
    ("Calculus", "integrate e^(-x^2) from 0 to oo", lambda d: same(rhs(d), sp.sqrt(sp.pi) / 2), "√π/2"),
    ("Calculus", "integrate 1/x from 0 to 1", lambda d: "oo" in d["answer_text"] and "divergence" in d["verification"]["details"], "diverges (∞)"),
    ("Calculus", "limit of |x|/x as x -> 0", lambda d: "does not exist" in d["answer_latex"], "DNE (−1 ≠ 1)"),
    ("Calculus", "integrate 1/(x^2 + 4x + 13) dx", lambda d: same(sp.diff(sym(d["answer_text"].replace("+ C", "")), x), 1 / (x ** 2 + 4 * x + 13)), "atan((x+2)/3)/3"),
    ("Calculus", r"\frac{d}{dx}\left(x^{x}\right)", lambda d: same(rhs(d), sp.diff(x ** x, x)), "xˣ(ln x + 1)"),
    # ---------------- Trigonometry (11 more) ----------------
    ("Trigonometry", "maximum and minimum values of sin(x) + cos(x)",
     lambda d: "local maximum at x = pi/4, f = sqrt(2)" in d["answer_text"] and "local minimum at x = 5*pi/4, f = -sqrt(2)" in d["answer_text"], "max √2 at π/4, min −√2 at 5π/4"),
    ("Trigonometry", "Find all roots of sin(x) = 0.2x", lambda d: same_roots(d, [-2.595739080144, 0, 2.595739080144], 1e-9), "0, ±2.5957"),
    ("Trigonometry", "solve 2sin(x)^2 - sin(x) - 1 = 0", lambda d: all(t in d["answer_latex"] for t in (r"\frac{\pi}{2}", r"\frac{7 \pi}{6}", r"\frac{11 \pi}{6}")), "π/2, 7π/6, 11π/6"),
    ("Trigonometry", "simplify (1 - cos(2x))/sin(2x)", lambda d: all(abs(complex(sp.N((sym(d["answer_text"].split("=")[-1]) - sp.tan(x)).subs(x, v)))) < 1e-9 for v in (0.3, 1.1, -0.7)), "tan(x)"),
    ("Trigonometry", "prove sin(2x) = 2 sin(x) cos(x)", lambda d: "identity" in (d["answer_latex"] + d["answer_text"]).lower(), "identity holds"),
    ("Trigonometry", "simplify tan(x)^2 + 1", lambda d: all(abs(complex(sp.N((sym(d["answer_text"].split("=")[-1]) - 1 / sp.cos(x) ** 2).subs(x, v)))) < 1e-9 for v in (0.3, 1.1, -0.7)), "sec²(x)"),
    ("Trigonometry", "sin(75°)", lambda d: same(sym(d["answer_text"].split("≈")[0].split("=")[-1]), (sp.sqrt(6) + sp.sqrt(2)) / 4), "(√6 + √2)/4"),
    ("Trigonometry", "solve tan(x) = 1", lambda d: r"\frac{\pi}{4}" in d["answer_latex"] and r"\frac{5 \pi}{4}" in d["answer_latex"], "π/4, 5π/4"),
    ("Trigonometry", "expand cos(3x)", lambda d: same(sym(d["answer_text"].split("=")[-1]), 4 * sp.cos(x) ** 3 - 3 * sp.cos(x)), "4cos³x − 3cos x"),
    ("Trigonometry", "d/dx (sin^-1(x))", lambda d: same(rhs(d), 1 / sp.sqrt(1 - x ** 2)), "1/√(1 − x²)"),
    ("Trigonometry", "integrate sin(x)^2 from 0 to pi", lambda d: same(rhs(d), sp.pi / 2), "π/2"),
    # ---------------- Linear Algebra (11 more) ----------------
    ("Linear Algebra", "Find the rank and RREF of [[1,2,1,0],[2,4,2,0],[0,1,1,1],[1,3,2,1]]",
     lambda d: "rank = 2" in d["answer_text"] and "pivot columns 1, 2" in d["answer_text"] and
     sp.Matrix(sym(re.search(r"RREF = (\[\[.*?\]\])", d["answer_text"]).group(1))) == sp.Matrix([[1, 2, 1, 0], [2, 4, 2, 0], [0, 1, 1, 1], [1, 3, 2, 1]]).rref()[0], "rank 2, pivots 1, 2"),
    ("Linear Algebra", "inverse of [[1, 2], [2, 4]]", lambda d: "singular" in d["answer_text"].lower() and "singular" in d["answer_latex"], "singular / non-invertible"),
    ("Linear Algebra", "det [[2,0,0],[0,3,0],[0,0,4]]", lambda d: d["answer_latex"].replace(" ", "").endswith("=24"), "24"),
    ("Linear Algebra", "eigenvalues of [[2, 1], [0, 2]]", lambda d: eig_list(d) == [2.0] and "multiplicity 2" in (d["answer_text"] + json.dumps(d["steps"])), "2 (repeated, multiplicity 2)"),
    ("Linear Algebra", "eigenvalues of [[2,0,0],[0,3,4],[0,4,9]]", lambda d: eig_list(d) == [1.0, 2.0, 11.0], "1, 2, 11"),
    ("Linear Algebra", "nullspace of [[1, 2, 3], [2, 4, 6]]", lambda d: d["answer_latex"].count("matrix") >= 4, "2 basis vectors"),
    ("Linear Algebra", "solve x + y + z = 6, 2x - y + z = 3, x + 2y - z = 2", lambda d: d["answer_text"].replace(" ", "") == "x=1,y=2,z=3", "(1, 2, 3)"),
    ("Linear Algebra", "transpose of [[1,2,3],[4,5,6]]", lambda d: sp.Matrix(sym(d["answer_text"])) == sp.Matrix([[1, 4], [2, 5], [3, 6]]), "3×2"),
    ("Linear Algebra", "pivot columns of [[1,2,3],[2,4,6],[1,0,1]]", lambda d: "rank = 2" in d["answer_text"] and "pivot columns 1, 2" in d["answer_text"], "rank 2, pivots 1, 2"),
    ("Linear Algebra", "inv [1 2; 3 4]", lambda d: sp.Matrix(sym(d["answer_text"])) == sp.Matrix([[1, 2], [3, 4]]).inv(), "[[−2, 1], [3/2, −1/2]]"),
    ("Linear Algebra", "eigenvalues of [[0, 1], [-2, -3]]", lambda d: eig_list(d) == [-2.0, -1.0], "−1, −2"),
    # ---------------- Graphs & Curves (10 more) ----------------
    ("Graphs & Curves", "plot sin(x)/x", lambda d: len(d["plot_data"]["traces"]) == 1, "sinc curve"),
    ("Graphs & Curves", "graph ln(x)", lambda d: plot_roots(d) == 1, "root at x = 1"),
    ("Graphs & Curves", "plot x^3 - 6x^2 + 11x - 6", lambda d: plot_roots(d) == 3, "roots 1, 2, 3"),
    ("Graphs & Curves", "plot |x|", lambda d: plot_roots(d) == 1, "V shape, root 0"),
    ("Graphs & Curves", "graph e^x and ln(x)", lambda d: len(d["plot_data"]["traces"]) == 2, "2 curves"),
    ("Graphs & Curves", "plot sqrt(x)", lambda d: len(d["plot_data"]["traces"]) == 1, "x ≥ 0 only"),
    ("Graphs & Curves", "y = 1/(x^2 - 1)", lambda d: len(d["plot_data"]["traces"]) == 1 and None in d["plot_data"]["traces"][0]["y"], "poles at ±1"),
    ("Graphs & Curves", "plot 2*x + 1", lambda d: plot_roots(d) == 1, "root −1/2"),
    ("Graphs & Curves", "x^4 - 5x^2 + 4", lambda d: plot_roots(d) == 4, "roots ±1, ±2"),
    ("Graphs & Curves", "plot tan(x)", lambda d: len(d["plot_data"]["traces"]) == 1, "asymptotes left as gaps"),
    # ---------------- Algebra & Equations (11 more) ----------------
    ("Algebra & Equations", "log(x-1) + log(x-2) = log(2)", lambda d: d["answer_text"] == "x = 3" and "rejected extraneous x = 0" in d["verification"]["details"], "x = 3 (x = 0 rejected)"),
    ("Algebra & Equations", "e^x = 3x + 2", lambda d: same_roots(d, [-0.4552333555852, 2.1253911988111], 1e-9), "two roots ≈ −0.4552, 2.1254"),
    ("Algebra & Equations", "|2x - 3| = 5", lambda d: same_roots(d, [-1, 4]), "−1, 4"),
    ("Algebra & Equations", "x^4 - 5x^2 + 4 = 0", lambda d: same_roots(d, [-2, -1, 1, 2]), "±1, ±2"),
    ("Algebra & Equations", "1/(x-1) + 1/(x+1) = 1", lambda d: same_roots(d, [1 - 2 ** 0.5, 1 + 2 ** 0.5]), "1 ± √2"),
    ("Algebra & Equations", "factor x^3 - 8", lambda d: same(sym(d["answer_text"].split("=")[-1]), x ** 3 - 8) and "(x - 2)" in d["answer_text"], "(x − 2)(x² + 2x + 4)"),
    ("Algebra & Equations", "solve x^2 + 2x + 5 = 0", lambda d: sorted(complex(sp.N(sym(v))).imag for v in re.findall(r"x = ([^,]+)", d["answer_text"])) == [-2.0, 2.0], "−1 ± 2i"),
    ("Algebra & Equations", "2^x = x^2", lambda d: same_roots(d, [-0.7666646959621, 2, 4], 1e-9), "≈ −0.7667, 2, 4"),
    ("Algebra & Equations", "sqrt(2x+1) - sqrt(x) = 1", lambda d: same_roots(d, [0, 4]), "0, 4"),
    ("Algebra & Equations", "simplify sqrt(x^2)", lambda d: "Abs(x)" in d["answer_text"] or "|x|" in d["answer_text"], "|x| (not x)"),
    ("Algebra & Equations", "12 34 + x = 7", None, "rejected cleanly"),
    # ---------------- Differential Equations (10 more) ----------------
    ("Differential Equations", "solve y'' + 2y' + y = e^x", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x, 2) + 2 * sp.diff(Y, x) + Y - sp.exp(x)), "(C1 + C2x)e⁻ˣ + eˣ/4"),
    ("Differential Equations", "y' = y^2", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x) - Y ** 2), "−1/(C1 + x)"),
    ("Differential Equations", "y'' + 9y = sin(x)", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x, 2) + 9 * Y - sp.sin(x)), "… + sin(x)/8"),
    ("Differential Equations", "dy/dx + y = x", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x) + Y - x), "C1e⁻ˣ + x − 1"),
    ("Differential Equations", "x*y' + y = x^2", lambda d: ode_ok(d, lambda Y: x * sp.diff(Y, x) + Y - x ** 2), "C1/x + x²/3"),
    ("Differential Equations", "y'' - 4y = 0, y(0) = 1, y'(0) = 0", lambda d: same(rhs(d).rewrite(sp.exp), sp.cosh(2 * x).rewrite(sp.exp)), "cosh(2x)"),
    ("Differential Equations", "y' = 2y, y(0) = 3", lambda d: same(rhs(d), 3 * sp.exp(2 * x)), "3e²ˣ"),
    ("Differential Equations", "y''' - y' = 0", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x, 3) - sp.diff(Y, x)) and len({s for s in rhs(d).free_symbols if s.name.startswith("C")}) == 3, "C1 + C2eˣ + C3e⁻ˣ"),
    ("Differential Equations", "y'' + 4y' + 13y = 0", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x, 2) + 4 * sp.diff(Y, x) + 13 * Y), "e⁻²ˣ(C1 sin 3x + C2 cos 3x)"),
    ("Differential Equations", "y'' + y = x^2", lambda d: ode_ok(d, lambda Y: sp.diff(Y, x, 2) + Y - x ** 2), "… + x² − 2"),
]

# ---------------------------------------------------------------------------------------------------------------
# Randomized stress test: 50 freshly generated problems, each checked against an INDEPENDENT reference
# (NumPy / mpmath / the known construction), never against the app's own SymPy pipeline.
# ---------------------------------------------------------------------------------------------------------------
FUZZ_SEED = 20261129


def _num(e, at):
    return complex(sp.N(e.subs(x, at), 30))


def _agree_at_points(got: sp.Expr, ref, pts, tol=1e-8) -> bool:
    """got(x) (a SymPy expression) matches ref(x) (a Python/mpmath callable) at every sample point."""
    for p_ in pts:
        a, b = _num(got, p_), complex(ref(mpmath.mpf(p_)))
        if abs(a - b) > tol * max(1.0, abs(b)):
            return False
    return True


def _poly_text(coeffs) -> str:
    """[a3, a2, a1, a0] → 'a3x^3 + a2x^2 + …' written the way a student types it."""
    n = len(coeffs) - 1
    out = ""
    for i, c in enumerate(coeffs):
        k = n - i
        if c == 0:
            continue
        sign = " - " if c < 0 else (" + " if out else "")
        if c < 0 and not out:
            sign = "-"
        mag = abs(c)
        body = ("" if mag == 1 and k > 0 else str(mag)) + ("x" if k >= 1 else "") + (f"^{k}" if k > 1 else "")
        out += sign + body
    return out or "0"


def fuzz_cases(seed: int = FUZZ_SEED):
    rng = random.Random(seed)
    cases = []
    # 1) Polynomial equations with known integer roots (9).
    for _ in range(9):
        rts = rng.sample([r for r in range(-6, 7)], rng.choice([2, 3, 3, 4]))
        lead = rng.choice([1, 1, 2, -1])
        p = sp.expand(lead * sp.prod([x - r for r in rts]))
        coeffs = [int(c) for c in sp.Poly(p, x).all_coeffs()]
        cases.append(("Polynomial roots", f"solve {_poly_text(coeffs)} = 0", "algebra",
                      (lambda rts: lambda d: same_roots(d, rts, 1e-9))(rts), f"roots {sorted(rts)}"))
    # 2) Derivatives of random compositions, checked with mpmath numeric differentiation (9).
    inner = [lambda a, b: (f"sin({a}x)", lambda t: mpmath.sin(a * t)),
             lambda a, b: (f"cos({a}x + {b})", lambda t: mpmath.cos(a * t + b)),
             lambda a, b: (f"e^({a}x)", lambda t: mpmath.exp(a * t)),
             lambda a, b: (f"ln(x^2 + {b})", lambda t: mpmath.log(t ** 2 + b)),
             lambda a, b: (f"sqrt(x^2 + {b})", lambda t: mpmath.sqrt(t ** 2 + b)),
             lambda a, b: (f"x^{a}", lambda t: t ** a),
             lambda a, b: (f"atan({a}x)", lambda t: mpmath.atan(a * t))]
    for _ in range(9):
        a, b = rng.randint(2, 4), rng.randint(1, 5)
        g1, g2 = rng.sample(inner, 2)
        (t1, f1), (t2, f2) = g1(a, b), g2(b, a)
        op = rng.choice(["*", "/", "+"])
        text = re.sub(r"(?<![\d.])1x", "x", f"({t1}){op}({t2})")
        ref = {"*": lambda t, f1=f1, f2=f2: f1(t) * f2(t), "/": lambda t, f1=f1, f2=f2: f1(t) / f2(t),
               "+": lambda t, f1=f1, f2=f2: f1(t) + f2(t)}[op]
        pts = [0.37, 1.21, 2.03]
        cases.append(("Derivatives", f"differentiate {text}", "calculus",
                      (lambda ref, pts: lambda d: _agree_at_points(rhs(d), lambda t: mpmath.diff(ref, t), pts))(ref, pts),
                      "matches mpmath.diff at 3 points"))
    # 3) Partial fractions with distinct linear factors (8).
    for _ in range(8):
        while True:  # no common factor, so the answer really has two terms
            r1, r2 = rng.sample([r for r in range(-5, 6) if r], 2)
            a, b = rng.randint(1, 6), rng.randint(-6, 6)
            if a * r1 + b != 0 and a * r2 + b != 0:
                break
        f = (a * x + b) / ((x - r1) * (x - r2))
        text = f"({_poly_text([a, b])})/((x {'-' if r1 > 0 else '+'} {abs(r1)})(x {'-' if r2 > 0 else '+'} {abs(r2)}))"
        cases.append(("Partial fractions", f"partial fractions of {text}", "algebra",
                      (lambda f: lambda d: (lambda g: _agree_at_points(g, sp.lambdify(x, f, "mpmath"), [0.3, 7.7, -8.1])
                                            and isinstance(g, sp.Add) and all(sp.degree(sp.denom(t_), x) <= 1 for t_ in g.args))(rhs(d)))(f),
                      "sum of A/(x − r) terms equal to the input"))
    # 4) Definite integrals cross-checked with mpmath.quad (8).
    integrands = [("x^{k}*e^(-x)", lambda k: lambda t: t ** k * mpmath.exp(-t)),
                  ("x*sin({k}x)", lambda k: lambda t: t * mpmath.sin(k * t)),
                  ("1/(x^2 + {k})", lambda k: lambda t: 1 / (t ** 2 + k)),
                  ("x^{k} - 3x + 1", lambda k: lambda t: t ** k - 3 * t + 1),
                  ("cos(x)^{k}", lambda k: lambda t: mpmath.cos(t) ** k),
                  ("e^(x)/(1 + e^(x))", lambda k: lambda t: mpmath.exp(t) / (1 + mpmath.exp(t))),
                  ("sqrt(x + {k})", lambda k: lambda t: mpmath.sqrt(t + k)),
                  ("ln(x + {k})", lambda k: lambda t: mpmath.log(t + k))]
    rng.shuffle(integrands)
    for tmpl, mk in integrands:
        k = rng.randint(2, 4)
        lo = rng.randint(0, 1)
        hi = lo + rng.randint(1, 3)
        ref = float(mpmath.quad(mk(k), [lo, hi]))
        cases.append(("Definite integrals", f"integrate {tmpl.format(k=k)} from {lo} to {hi}", "calculus",
                      (lambda ref: lambda d: close(d["numeric_value"], ref, 1e-9))(ref), f"≈ {ref:.10g} (mpmath.quad)"))
    # 5) Trig identities with a random frequency/coefficient (8).
    idents = [("sin({k}x)^2 + cos({k}x)^2", lambda k: sp.Integer(1)),
              ("2*sin({k}x)*cos({k}x)", lambda k: sp.sin(2 * k * x)),
              ("cos({k}x)^2 - sin({k}x)^2", lambda k: sp.cos(2 * k * x)),
              ("(1 - cos({m}x))/2", lambda k: sp.sin(k * x) ** 2),
              ("tan({k}x)*cos({k}x)", lambda k: sp.sin(k * x)),
              ("sec({k}x)^2 - tan({k}x)^2", lambda k: sp.Integer(1)),
              ("sin(x + {k}*pi)", lambda k: (-1) ** k * sp.sin(x)),
              ("cos(x)^4 - sin(x)^4", lambda k: sp.cos(2 * x))]
    for tmpl, expect in idents:
        k = rng.randint(2, 5)
        want = expect(k)
        cases.append(("Trig identities", "simplify " + tmpl.format(k=k, m=2 * k), "trigonometry",
                      (lambda want: lambda d: same(rhs(d), want) and sp.count_ops(rhs(d)) <= sp.count_ops(want) + 1)(want),
                      f"{sp.sstr(want)}"))
    # 6) Random 2×2 / 3×3 matrices: determinant and inverse vs NumPy (8).
    for i in range(8):
        n = 2 if i % 2 == 0 else 3
        while True:
            M = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(n)]
            if round(np.linalg.det(np.array(M, float))) != 0:
                break
        A = np.array(M, float)
        if i < 4:
            ref = float(np.linalg.det(A))
            cases.append(("Matrices (det/inv)", f"determinant of {M}", "linear_algebra",
                          (lambda ref: lambda d: close(float(sp.N(sym(d["answer_text"]))), ref, 1e-9))(ref), f"{ref:.6g} (numpy.linalg.det)"))
        else:
            ref = np.linalg.inv(A)
            cases.append(("Matrices (det/inv)", f"inverse of {M}", "linear_algebra",
                          (lambda ref: lambda d: np.allclose(np.array(sp.Matrix(sp.sympify(d["answer_text"])).evalf(), float), ref, atol=1e-10))(ref),
                          "numpy.linalg.inv"))
    return cases


SUBJECT = {"Calculus": "calculus", "Trigonometry": "trigonometry", "Linear Algebra": "linear_algebra",
           "Graphs & Curves": "graphs", "Algebra & Equations": "algebra", "Differential Equations": "differential_equations"}


def post(base: str, body: dict, attempts: int = 2):
    """POST /api/chat. A dropped connection or timeout (a sleeping or restarting free-plan host) is retried once
    after 20 s; HTTP error statuses are answers and are never retried."""
    for attempt in range(attempts):
        req = urllib.request.Request(base + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            if attempt == attempts - 1:
                return 599, {"ok": False, "error": f"network error: {exc}"}
            print(f"        (network error: {exc}; retrying in 20 s)")
            time.sleep(20)


def start_local() -> str:
    import uvicorn
    import app as mathematica
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(mathematica.app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            return f"http://127.0.0.1:{port}"
        time.sleep(0.05)
    raise RuntimeError("The local server did not start.")


def ask(base: str, question: str, subject: str, check):
    t0 = time.time()
    status, d = post(base, {"message": question, "subject": subject})
    secs = time.time() - t0
    if check is None:  # garbage must be rejected cleanly
        ok = status == 400 and not d.get("ok") and bool(d.get("error"))
        return ok, ok, ok, ("rejected" if ok else (d.get("answer_text") or d.get("error"))), "clean rejection", secs
    try:
        correct = status == 200 and bool(d.get("ok")) and bool(check(d))
    except Exception:  # a malformed answer counts as wrong
        correct = False
    verified = bool((d.get("verification") or {}).get("verified")) if status == 200 else False
    got = d.get("answer_text") if status == 200 else d.get("error")
    note = (d.get("verification") or {}).get("details", "") if status == 200 else ""
    return correct and verified, correct, verified, got, note, secs


def table(title: str, groups, rows, width=86):
    print("\n" + "=" * width)
    print(title.center(width))
    print("=" * width)
    print(f"{'Module':<28}{'Passed/Total':>14}{'Accuracy %':>14}{'Verified %':>14}{'Correct %':>14}")
    print("-" * width)
    for g in list(groups) + ["TOTAL"]:
        sel = [r for r in rows if g == "TOTAL" or r["group"] == g]
        if not sel:
            continue
        n = len(sel)
        if g == "TOTAL":
            print("-" * width)
        passed, ver, cor = (sum(r[k] for r in sel) for k in ("ok", "verified", "correct"))
        frac = f"{passed}/{n}"
        print(f"{g:<28}{frac:>14}{100 * passed / n:>13.1f}%{100 * ver / n:>13.1f}%{100 * cor / n:>13.1f}%")
    print("=" * width)


def run(base: str, with_fuzz: bool = True) -> int:
    rows = []
    print(f"Benchmark: {len(CASES)} hard questions")
    for module, question, check, expected in CASES:
        ok, correct, verified, got, note, secs = ask(base, question, SUBJECT[module], check)
        rows.append({"group": module, "ok": ok, "correct": correct, "verified": verified, "secs": secs})
        print(f"{'PASS' if ok else 'FAIL'}  {secs:5.1f}s  [{module}] {question}\n        got: {str(got)[:110]}\n        check: {note[:140]}"
              + ("" if ok else f"\n        expected: {expected}  (correct={correct}, verified={verified})"))
    table("PER-MODULE ACCURACY & VERIFICATION REPORT (100-question benchmark)", SUBJECT, rows)
    bench = sum(r["ok"] for r in rows)
    print(f"Average time per question: {sum(r['secs'] for r in rows) / len(rows):.2f} s")
    fuzz_rows = []
    if with_fuzz:
        cases = fuzz_cases()
        print(f"\nRandomized stress test: {len(cases)} generated problems (seed {FUZZ_SEED})")
        for group, question, subject, check, expected in cases:
            ok, correct, verified, got, note, secs = ask(base, question, subject, check)
            fuzz_rows.append({"group": group, "ok": ok, "correct": correct, "verified": verified, "secs": secs})
            print(f"{'PASS' if ok else 'FAIL'}  {secs:5.1f}s  [{group}] {question}\n        got: {str(got)[:110]}"
                  + ("" if ok else f"\n        expected: {expected}  (correct={correct}, verified={verified})\n        check: {note[:140]}"))
        table("RANDOMIZED STRESS TEST: AGREEMENT WITH INDEPENDENT REFERENCES", dict.fromkeys(c[0] for c in cases), fuzz_rows)
    bench_pct = 100 * bench / len(rows)
    fuzz_ok = sum(r["ok"] for r in fuzz_rows)
    print(f"\nBenchmark: {bench}/{len(rows)} ({bench_pct:.1f}%, target ≥ 98%)"
          + (f"   Stress test: {fuzz_ok}/{len(fuzz_rows)} ({100 * fuzz_ok / max(1, len(fuzz_rows)):.1f}%, target 100%)" if with_fuzz else ""))
    return 0 if bench_pct >= 98 and fuzz_ok == len(fuzz_rows) else 1


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    target = args[0].rstrip("/") if args else start_local()
    sys.exit(run(target, with_fuzz="--no-fuzz" not in sys.argv))
