"""
36-question multi-module benchmark for MATHEMATICA AI.

Six realistic student questions per module (Calculus, Trigonometry, Linear Algebra, Graphs & Curves,
Algebra & Equations, Differential Equations). A question passes only when the answer is mathematically
correct AND the independent verifier (verifier.py) marked it verified (or, for garbage input, when it is
rejected cleanly).

Run against a local in-process server:
    python benchmark_test.py
Run against a deployed server:
    python benchmark_test.py https://mathematica-ai.onrender.com
"""

import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import sympy as sp

x, y, C1, C2 = sp.symbols("x y C1 C2")


def sym(text: str) -> sp.Expr:
    text = text.replace("^", "**").replace("≈", "").strip()
    return sp.sympify(text, locals={"x": x, "y": y, "C1": C1, "C2": C2, "e": sp.E, "E": sp.E, "pi": sp.pi, "I": sp.I})


def rhs(d: dict) -> sp.Expr:
    return sym(d["answer_text"].split("=", 1)[1])


def same(a: sp.Expr, b: sp.Expr) -> bool:
    return sp.simplify(a - b) == 0


def roots_in(d: dict, var: str = "x"):
    return sorted(sym(v) for v in re.findall(var + r" = ([^,]+?)(?:,|$)", d["answer_text"]))


def close(a, b, tol=1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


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
    ("Linear Algebra", "rank of [[1, 2], [2, 4]]", lambda d: d["answer_latex"].replace(" ", "").endswith("=1"), "1"),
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
]

SUBJECT = {"Calculus": "calculus", "Trigonometry": "trigonometry", "Linear Algebra": "linear_algebra",
           "Graphs & Curves": "graphs", "Algebra & Equations": "algebra", "Differential Equations": "differential_equations"}


def post(base: str, body: dict):
    req = urllib.request.Request(base + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json; charset=utf-8"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read())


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


def run(base: str) -> int:
    rows, per_module = [], {}
    for module, question, check, expected in CASES:
        t0 = time.time()
        status, d = post(base, {"message": question, "subject": SUBJECT[module]})
        secs = time.time() - t0
        if check is None:  # garbage must be rejected
            ok = status == 400 and not d.get("ok") and "check" in (d.get("error") or "").lower()
            verified, got, note = ok, "rejected" if ok else (d.get("answer_text") or d.get("error")), "clean rejection"
        else:
            try:
                correct = status == 200 and d.get("ok") and bool(check(d))
            except Exception as exc:  # a malformed answer counts as wrong
                correct = False
            verified = bool(d.get("verification", {}).get("verified")) if status == 200 else False
            ok = correct and verified
            got = d.get("answer_text") if status == 200 else d.get("error")
            note = (d.get("verification") or {}).get("details", "") if status == 200 else ""
        per_module.setdefault(module, []).append(ok)
        rows.append((module, question, expected, got, ok, verified, secs, note))
        print(f"{'PASS' if ok else 'FAIL'}  {secs:5.1f}s  [{module}] {question}\n        got: {str(got)[:110]}\n        check: {note[:140]}")
    total = sum(ok for *_, ok, _, _, _ in [(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]) for r in rows])
    print("\n" + "=" * 78)
    print("PER-MODULE ACCURACY & VERIFICATION REPORT".center(78))
    print("=" * 78)
    print(f"{'Module':<26}{'Passed':>10}{'Verified':>12}{'Accuracy':>12}")
    print("-" * 78)
    for module in SUBJECT:
        res = per_module.get(module, [])
        ver = sum(1 for r in rows if r[0] == module and r[5])
        print(f"{module:<26}{f'{sum(res)}/{len(res)}':>10}{f'{ver}/{len(res)}':>12}{f'{100 * sum(res) / max(1, len(res)):.0f}%':>12}")
    print("-" * 78)
    allv = sum(1 for r in rows if r[5])
    print(f"{'TOTAL':<26}{f'{total}/{len(rows)}':>10}{f'{allv}/{len(rows)}':>12}{f'{100 * total / len(rows):.0f}%':>12}")
    print("=" * 78)
    print(f"Average time per question: {sum(r[6] for r in rows) / len(rows):.2f} s")
    return 0 if total == len(rows) else 1


if __name__ == "__main__":
    target = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else start_local()
    sys.exit(run(target))
