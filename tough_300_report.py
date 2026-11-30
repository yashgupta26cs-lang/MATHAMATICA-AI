"""Writes TOUGH_300_REPORT.md from tough_300_results_before.json / tough_300_results_after.json.

    python tough_300_report.py [--bench "150/150 ..."]
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = ["calculus", "trigonometry", "linear_algebra", "graphs", "algebra", "differential_equations"]
NAMES = {"calculus": "Calculus", "trigonometry": "Trigonometry", "linear_algebra": "Linear Algebra",
         "graphs": "Graphs & Curves", "algebra": "Algebra & Equations", "differential_equations": "Differential Equations"}

# Why each still-unsolved item is unsolved (reviewed by hand from the AFTER answers / errors).
ABSTRACT = {
    "CALC-04": "general n-th derivative recurrence (Leibniz) at x = 0",
    "CALC-09": "extremal inequality over all admissible functions",
    "CALC-28": "Euler's theorem: express the result as a function of u",
    "CALC-34": "Dirichlet integral with symbolic exponents",
    "TRIG-01": "eliminate two angles from two equations",
    "TRIG-02": "identity under the condition A + B + C = pi",
    "TRIG-03": "constrained maximum over three angles",
    "TRIG-04": "eliminate theta into a polynomial relation",
    "TRIG-06": "all values from a functional condition",
    "TRIG-08": "conditional identity",
    "TRIG-10": "minimum over all acute triangles",
    "TRIG-14": "product for general n",
    "TRIG-15": "sum for general n",
    "TRIG-18": "sum for general n",
    "TRIG-21": "infinite product with a symbolic x",
    "TRIG-22": "sum for general n",
    "TRIG-25": "sum for general n",
    "TRIG-49": "complex condition, solve for theta",
    "TRIG-50": "binomial sum for general n",
    "LINALG-02": "n x n determinant for general n",
    "LINALG-03": "inverse entries for general n",
    "LINALG-04": "n x n determinant for general n",
    "LINALG-05": "n x n matrix for general n",
    "LINALG-06": "all matrices with A^3 + A = 0",
    "LINALG-07": "block-matrix determinant identity",
    "LINALG-08": "existence argument",
    "LINALG-10": "Sherman-Morrison formula (symbolic vectors)",
    "LINALG-13": "every orthogonal matrix with det = -1",
    "LINALG-14": "dimension count on M_n",
    "LINALG-15": "nilpotency index of ad_A",
    "LINALG-16": "kernel of a difference operator on P_4",
    "LINALG-17": "existence / rank argument",
    "LINALG-19": "dimension of a sum of subspaces",
    "LINALG-20": "rank of L_A for general n, r",
    "LINALG-21": "rank inequality (Frobenius)",
    "LINALG-23": "Sylvester rank bound",
    "LINALG-25": "annihilator in the dual space",
    "LINALG-30": "minimal polynomial from rank data",
    "LINALG-33": "AM-GM bound for general n",
    "LINALG-35": "Kronecker product spectra",
    "LINALG-41": "Eckart-Young-Mirsky statement",
    "LINALG-45": "Courant-Fischer statement",
    "LINALG-49": "classification of normal matrices",
    "ALG-13": "sum over roots for general n",
    "ALG-30": "geometric argument on the unit circle",
    "ALG-34": "product over roots of unity for general n",
    "ALG-39": "inequality (AM-GM) proof",
    "ALG-44": "functional equation for polynomials",
    "DE-06": "orthogonal trajectories of a whole family",
    "DE-10": "modelling a curve from a geometric condition",
    "DE-35": "solvability of a BVP for every alpha",
    "DE-49": "membrane eigenfrequency (separation of variables in 2-D)",
}


def load(label):
    p = ROOT / f"tough_300_results_{label}.json"
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="")
    ap.add_argument("--tests", default="")
    args = ap.parse_args()
    items = json.loads((ROOT / "tough_300_benchmark.json").read_text(encoding="utf-8"))
    before, after = load("before"), load("after")

    L = []
    L.append("# MATHEMATICA AI: Tough-300 benchmark report (v4.3.0-tough300)\n")
    L.append("Six PDFs of 50 university-level questions each (calculus, trigonometry, linear algebra, graphs & curves, "
             "algebra & equations, differential equations) were extracted, repaired and run through the app exactly the "
             "way a student would use it: each question is posted to `/api/chat` with the `subject` of its module box.\n")

    L.append("## Scoreboard\n")
    L.append("| Module Box | Before (/50) | After (/50) | Gain | After vs raw PDF key (/50) |")
    L.append("|---|---|---|---|---|")
    tb = ta = tk = 0
    for m in MODULES:
        ids = [it["id"] for it in items if it["module"] == m]
        b = sum(before[i]["passed"] for i in ids)
        a = sum(after[i]["passed"] for i in ids)
        k = sum(after[i]["passed_vs_pdf_key"] for i in ids)
        tb, ta, tk = tb + b, ta + a, tk + k
        L.append(f"| {NAMES[m]} | {b}/50 | {a}/50 | +{a - b} | {k}/50 |")
    L.append(f"| **Total** | **{tb}/300** | **{ta}/300** | **+{ta - tb}** | **{tk}/300** |\n")
    L.append(f"Overall accuracy: {100 * tb / 300:.1f}% before, {100 * ta / 300:.1f}% after.\n")
    if args.bench:
        L.append(f"Regression suite: `benchmark_test.py` {args.bench}" + (f"; `test_app.py` {args.tests}." if args.tests else ".") + "\n")

    answered_wrong = [i for i, r in after.items() if r["answer_text"] and not r["passed"]]
    L.append("## How the scores were produced\n")
    L.append("- **Questions** (`build_tough_300.py`, `tough_300_repairs.py`): PyMuPDF text for every question and Final "
             "Answer Key entry, cut into numbered items 1-50 (two-column keys are de-interleaved). The raw extraction loses "
             "superscripts (`x3`), splits fractions over several lines, drops radicands after `√` and draws some matrices "
             "as empty boxes, so each item was re-typeset from the rendered page as prose with inline LaTeX "
             "(`\\alpha`, `\\sqrt{...}`, `\\frac{..}{..}`, `\\begin{pmatrix}`). The build cross-checks every repaired item "
             "against its raw text (wording and numbers) and asserts 300 items, 50 per module.")
    L.append("- **Runner** (`run_tough_300.py --isolate`): FastAPI `TestClient`, `POST /api/chat` with "
             "`{message, subject}` as in `templates/index.html`; `GEMINI_API_KEY` removed so only the local engine answers. "
             "Each module box runs in its own fresh process (a stuck SymPy thread from one question cannot slow the next box). "
             "BEFORE is the untouched v4.2.1 code from `origin/main`, AFTER is this version; both use the same dataset and grader. "
             "In the old code four stuck SymPy jobs fill its shared worker pool and every later request then waits out the "
             "time limit, so its algebra and graphs boxes crawled; the last 16 BEFORE questions (GRAPH-47..50, ALG-39..50) "
             "were therefore run one question per fresh process, which only helps the old code. All 16 were still rejected. "
             "BEFORE answer texts were saved from the run logs (first 150 characters).")
    L.append("- **Grader** (no access to app internals, nothing from the key is sent to the app): `simplify(pred - exp) == 0` "
             "with a random-point numerical fallback (relative 1e-5); exact set matching for multiple roots (extra or missing "
             "roots fail); tuple matching for systems; element-wise matrices; interval endpoints and open/closed ends; curve "
             "equations equal up to a non-zero constant factor; general solutions modulo the period; ODE answers are "
             "substituted into the stated equation and must carry exactly as many arbitrary constants as the order (and "
             "meet the initial conditions); worded answers need the specific keywords (e.g. 'second species', 'hyperbolic'). "
             "An unevaluated Integral/Limit/Sum never passes.")
    L.append(f"- **Wrong answers returned (AFTER):** {len(answered_wrong)} "
             f"({', '.join(sorted(answered_wrong)) or 'none'}). Every other miss is an explicit 'cannot solve' message.\n")

    L.append("## Answer-key audit\n")
    L.append("The PDFs' own answer keys contain errors. An entry is marked **disputed** only when an independent SymPy / "
             "mpmath computation in `build_tough_300.py` (`_audits`) confirms the correction; the build stops if any "
             "audit fails. The main scoreboard grades against the corrected answer; the last column above grades the same "
             "AFTER answers against the raw PDF key.\n")
    L.append("| Item | PDF key | Corrected | Why |")
    L.append("|---|---|---|---|")
    for it in items:
        ka = it.get("key_audit")
        if ka and ka["status"] == "disputed":
            L.append(f"| {it['id']} | {it['expected_answer']} | {ka['corrected']} | {ka['note']} |")
    L.append("")
    other = [it for it in items if it.get("key_audit") and it["key_audit"]["status"] != "disputed"]
    if other:
        L.append("Other notes on the key (graded as described):\n")
        for it in other:
            L.append(f"- **{it['id']}** ({it['key_audit']['status']}): {it['key_audit']['note']}")
        L.append("")

    L.append("## Remaining unsolved items (AFTER)\n")
    fails = [it for it in items if not after[it["id"]]["passed"]]
    abstract = [it for it in fails if it["id"] in ABSTRACT]
    timeouts = [it for it in fails if it["id"] not in ABSTRACT and "too long" in (after[it["id"]].get("error") or "")]
    concrete = [it for it in fails if it["id"] not in ABSTRACT and it not in timeouts]
    L.append(f"**{len(fails)} unsolved**: {len(abstract)} abstract / general-n / proof-style, "
             f"{len(concrete)} concrete computations the engine does not cover yet, {len(timeouts)} that hit the 25 s limit.\n")
    L.append("### Abstract, general-$n$ or proof-style\n")
    for it in abstract:
        L.append(f"- {it['id']}: {ABSTRACT[it['id']]}")
    L.append("\n### Concrete computations not covered yet\n")
    for it in concrete:
        q = it["question"]
        L.append(f"- {it['id']}: {q[:140]}{'…' if len(q) > 140 else ''}")
    if timeouts:
        L.append("\n### Hit the 25-second time limit\n")
        for it in timeouts:
            L.append(f"- {it['id']}")
    L.append("\n## What changed in the engine\n")
    L.append("- `advanced.py`: reads prose with inline LaTeX (`\\frac`, `\\sqrt`, `\\sin^2 x`, `^\\circ`, `\\log_2`, `|x|`, "
             "pmatrix, `\\sum`/`\\prod`, `\\lim`, `\\cdots` patterns), parses assumptions such as `(a > 0)` or `0 < p < 1`, "
             "routes by wording, and returns a card only when the answer passed its own independent check. "
             "`app.chat_solve` calls it first and falls back to the original router when it declines.")
    L.append("- `solvers_calculus.py`: limits (incl. `\\cdots` sums and limits with unknown parameters), Frullani / "
             "improper / iterated integrals with PSLQ identification of high-precision quadrature, series coefficients, "
             "curvature, arc length, surfaces of revolution.")
    L.append("- `solvers_vector.py`: directional derivatives, angles between surfaces, irrotational fields, Jacobians, "
             "Green / Stokes-type line integrals, divergence theorem, surface area, gradient fields, stationary points, "
             "Lagrange multipliers.")
    L.append("- `solvers_linalg.py`: matrix polynomials, e^{tA}, SVD, pseudoinverse, Cholesky, positive-definiteness ranges, "
             "least squares, signatures, matrices given by formulas, projections, spectral facts from traces / ranks.")
    L.append("- `solvers_algebra.py`: exact constants (minimal polynomials, PSLQ), sums and products, symmetric functions "
             "of roots (Vieta), systems, complex roots, equations and root counts on intervals, inequalities, extrema, "
             "recurrences, modular equations, loci.")
    L.append("- `solvers_graphs.py`: asymptotes of algebraic and explicit curves, singular points and cusp species, "
             "inflection points, loops of y² = g(x), star-shaped and polar areas, envelopes, volumes, distances.")
    L.append("- `solvers_de.py`: ODEs written in LaTeX (differential form, D-operator, IVPs), integrating factors, "
             "reduction of order, normal form, change of variable, variation of parameters, Wronskian, Frobenius, "
             "Laplace transforms, systems (incl. Euler), phase plane, Sturm-Liouville, Green's functions, simple PDEs.")
    L.append("- `app.run_limited` now gives each request its own daemon thread. Before, four SymPy calls that never "
             "returned filled the shared 4-worker pool and every later request failed with 'taking too long'.")
    (ROOT / "TOUGH_300_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("Wrote TOUGH_300_REPORT.md", tb, ta)


if __name__ == "__main__":
    main()
