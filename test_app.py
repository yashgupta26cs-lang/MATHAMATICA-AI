"""
Automated verification for MATHEMATICA AI.

Starts the real FastAPI app on a free local port in a background thread and
checks it over HTTP with Python's built-in urllib (no extra packages needed).

Run:
    python test_app.py
"""

import json
import re
import socket
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

import sympy as sp
import uvicorn

import app as mathematica


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


PORT = free_port()
BASE = f"http://127.0.0.1:{PORT}"
SERVER = uvicorn.Server(uvicorn.Config(mathematica.app, host="127.0.0.1", port=PORT, log_level="warning"))


def setUpModule():
    threading.Thread(target=SERVER.run, daemon=True).start()
    for _ in range(100):
        if SERVER.started:
            return
        time.sleep(0.1)
    raise RuntimeError("The test server did not start.")


def tearDownModule():
    SERVER.should_exit = True


def post(path: str, body: dict):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read())


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return r.status, r.headers.get("content-type", ""), r.read().decode("utf-8")


def chat(message: str, subject: str) -> dict:
    status, data = post("/api/chat", {"message": message, "subject": subject})
    assert status == 200 and data.get("ok"), f"{message!r} failed: {data.get('error')}"
    for key in ("interpreted_latex", "answer_latex", "numeric_value", "steps", "alternate_forms", "plot_data", "error"):
        assert key in data, f"{message!r}: response is missing '{key}'"
    assert data["steps"], f"{message!r}: no steps"
    for step in data["steps"]:
        assert {"title", "explanation", "latex"} <= set(step), f"{message!r}: malformed step {step}"
    return data


class TestSubjects(unittest.TestCase):
    # ---------------- Calculus ----------------
    def test_calculus_derivative(self):
        d = chat("d/dx (x^3 * sin(x))", "calculus")
        x = sp.Symbol("x")
        expected = sp.diff(x ** 3 * sp.sin(x), x)
        self.assertIn(r"\cos", d["answer_latex"])
        got = sp.sympify(d["answer_text"].split("=", 1)[1].replace("^", "**"))
        self.assertEqual(sp.simplify(got - expected), 0)
        self.assertIsNotNone(d["plot_data"])

    def test_calculus_definite_integral(self):
        d = chat("integrate x^2 * sin(x) from 0 to 1", "calculus")
        exact = sp.N(sp.integrate(sp.Symbol("x") ** 2 * sp.sin(sp.Symbol("x")), (sp.Symbol("x"), 0, 1)), 15)
        self.assertAlmostEqual(float(d["numeric_value"]), float(exact), places=12)
        self.assertAlmostEqual(float(d["numeric_value"]), 0.2232442754839, places=10)

    def test_calculus_limit(self):
        d = chat("limit of sin(3*x)/x as x -> 0", "calculus")
        self.assertTrue(d["answer_latex"].endswith("= 3"), d["answer_latex"])

    # ---------------- Trigonometry ----------------
    def test_trig_identity(self):
        d = chat("simplify sin(x)^2 + cos(x)^2", "trigonometry")
        self.assertTrue(d["answer_latex"].endswith("= 1"), d["answer_latex"])

    def test_trig_equation(self):
        d = chat("solve sin(x) = 1/2", "trigonometry")
        self.assertIn(r"\frac{\pi}{6}", d["answer_latex"])
        self.assertIn(r"\frac{5 \pi}{6}", d["answer_latex"])

    # ---------------- Linear algebra ----------------
    def test_determinant(self):
        d = chat("determinant of [[2, 5], [1, 3]]", "linear_algebra")
        self.assertTrue(d["answer_latex"].endswith("= 1"), d["answer_latex"])

    def test_eigenvalues(self):
        d = chat("eigenvalues of [[4, 1], [2, 3]]", "linear_algebra")
        values = sorted(int(v) for v in re.findall(r"\\lambda = (-?\d+)", d["answer_latex"]))
        self.assertEqual(values, [2, 5])

    def test_linear_system(self):
        d = chat("solve 2x + y = 5, x - y = 1", "linear_algebra")
        self.assertEqual(d["answer_text"].replace(" ", ""), "x=2,y=1")

    # ---------------- Algebra ----------------
    def test_quadratic(self):
        d = chat("2x^2 + 3x - 5 = 0", "algebra")
        self.assertIn("x = 1", d["answer_text"])
        self.assertIn("x = -5/2", d["answer_text"])

    def test_factoring(self):
        d = chat("factor x^2 - 9", "algebra")
        self.assertIn("(x - 3)*(x + 3)", d["answer_text"])

    # ---------------- Differential equations ----------------
    def test_ode(self):
        d = chat("y' + 2y = 0", "differential_equations")
        x, C1 = sp.Symbol("x"), sp.Symbol("C1")
        got = sp.sympify(d["answer_text"].split("=", 1)[1].replace("^", "**"), locals={"C1": C1, "x": x})
        self.assertEqual(sp.simplify(got - C1 * sp.exp(-2 * x)), 0)
        self.assertTrue(any("residual" in s["latex"] for s in d["steps"]), "solution was not checked by substitution")

    # ---------------- Graphs ----------------
    def test_graph(self):
        d = chat("sin(x), x^2 - 2", "graphs")
        pd = d["plot_data"]
        self.assertEqual(len(pd["traces"]), 2)
        for tr in pd["traces"]:
            finite = [(a, b) for a, b in zip(tr["x"], tr["y"]) if b is not None]
            self.assertGreater(len(finite), 300)
        xs, ys = pd["traces"][1]["x"], pd["traces"][1]["y"]
        i = min(range(len(xs)), key=lambda k: abs(xs[k] - 2.0))
        self.assertAlmostEqual(ys[i], xs[i] ** 2 - 2, places=3)

    # ---------------- Extra coverage ----------------
    def test_more_problems(self):
        cases = [
            ("second derivative of e^(2x)", "calculus", "4 e^{2 x}"),
            ("integrate x^2*cos(x)", "calculus", r"+ C"),
            ("definite integral of e^(-x) from 0 to oo", "calculus", "= 1"),
            ("lim (1 + 1/x)^x as x -> oo", "calculus", "= e"),
            ("series of sin(x) around 0 up to 5", "calculus", r"\frac{x^{3}}{6}"),
            ("prove tan(x)*cos(x) = sin(x)", "trigonometry", r"\checkmark"),
            ("sin(30 deg)", "trigonometry", r"\frac{1}{2}"),
            ("solve 2*cos(x)^2 - 1 = 0", "trigonometry", r"\frac{\pi}{4}"),
            ("inverse of [1,2; 3,4]", "linear_algebra", r"\frac{3}{2}"),
            ("x^3 - 6x^2 + 11x - 6 = 0", "algebra", "x = 3"),
            ("partial fractions of (3x+5)/(x^2-1)", "algebra", r"\frac{4}{x - 1}"),
            ("y'' + y = sin(x)", "differential_equations", r"\frac{x}{2}"),
            ("dy/dx = x*y", "differential_equations", r"e^{\frac{x^{2}}{2}}"),
        ]
        for message, subject, fragment in cases:
            with self.subTest(message=message):
                self.assertIn(fragment, chat(message, subject)["answer_latex"])

    def test_friendly_error(self):
        status, data = post("/api/chat", {"message": "hello world", "subject": "algebra"})
        self.assertEqual(status, 400)
        self.assertFalse(data["ok"])
        self.assertTrue(data["error"] and data["example"])


class TestPages(unittest.TestCase):
    def test_home_page(self):
        status, ctype, html = get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("<title>MATHEMATICA AI</title>", html)
        self.assertNotRegex(html, r"\{\{|\{%|%\}|\}\}")  # no unrendered template tags
        self.assertEqual(html.count("<script"), html.count("</script>"))

    def test_health(self):
        status, _, body = get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "ok")

    def test_ocr_without_key_uses_browser(self):
        boundary = "----mathematica"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + b"\x89PNG\r\n" + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(BASE + "/api/ocr", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
        self.assertTrue(data["ok"])
        self.assertEqual(data["engine"], "browser")


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    total = result.testsRun
    failed = len(result.failures) + len(result.errors)
    print(f"\n{total - failed}/{total} test groups passed.")
    sys.exit(1 if failed else 0)
