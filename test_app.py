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


class TestAccuracyUpgrade(unittest.TestCase):
    """The 12 required cases for version 2.1-accurate-latex (pasted LaTeX, natural math, King's Property, garbage)."""

    def solved(self, message, subject="calculus"):
        return chat(message, subject)

    def assertEndsWithValue(self, d, value):
        self.assertTrue(d["answer_latex"].replace(" ", "").endswith("=" + value), d["answer_latex"])

    def test_01_latex_limit_with_delimiters(self):
        self.assertEndsWithValue(self.solved(r"Evaluate \(\lim_{x \to 0} \frac{\sin(4x)}{x}\)."), "4")

    def test_02_unicode_limit_with_brackets(self):
        self.assertEndsWithValue(self.solved("Evaluate lim (x \u2192 0) [sin(4x) / x]"), "4")

    def test_03_latex_kings_property(self):
        d = self.solved(r"\int_{-2}^{2} \frac{1+x^2}{1+2^x} dx")
        self.assertTrue(d["answer_latex"].endswith(r"= \frac{14}{3}"), d["answer_latex"])
        self.assertTrue(any("King" in s["title"] for s in d["steps"]), "King's Property step missing")

    def test_04_words_kings_property(self):
        d = self.solved("integrate (1+x^2)/(1+2^x) from -2 to 2")
        self.assertTrue(d["answer_latex"].endswith(r"= \frac{14}{3}"), d["answer_latex"])

    def test_05_latex_display_integral(self):
        d = self.solved(r"Evaluate \[\int_{0}^{1} x^2 \sin(x) \, dx\]")
        got = sp.sympify(d["answer_text"].split("≈")[0].replace("^", "**"))
        self.assertEqual(sp.simplify(got - (2 * sp.sin(1) + sp.cos(1) - 2)), 0)
        self.assertAlmostEqual(float(d["numeric_value"]), 0.223244, places=6)

    def test_06_latex_quotient_derivative(self):
        d = self.solved(r"Find \frac{d}{dx} \left(\frac{x^2 + 1}{x - 1}\right)")
        x = sp.Symbol("x")
        got = sp.sympify(d["answer_text"].split("=", 1)[1].replace("^", "**"))
        self.assertEqual(sp.simplify(got - (x ** 2 - 2 * x - 1) / (x - 1) ** 2), 0)

    def test_07_latex_limit_e(self):
        self.assertEndsWithValue(self.solved(r"\lim_{x \to \infty} \left(1 + \frac{1}{x}\right)^x"), "e")

    def test_08_determinant(self):
        self.assertEndsWithValue(self.solved("determinant of [[2, 5], [1, 3]]", "linear_algebra"), "1")

    def test_09_eigenvalues(self):
        d = self.solved("eigenvalues of [[4, 1], [2, 3]]", "linear_algebra")
        self.assertEqual(sorted(int(v) for v in re.findall(r"\\lambda = (-?\d+)", d["answer_latex"])), [2, 5])

    def test_10_quadratic(self):
        d = self.solved("solve 2x^2 + 3x - 5 = 0", "algebra")
        self.assertIn("x = 1", d["answer_text"])
        self.assertIn("x = -5/2", d["answer_text"])

    def test_11_second_order_ode(self):
        d = self.solved("y'' + y = 0", "differential_equations")
        x, C1, C2 = sp.symbols("x C1 C2")
        got = sp.sympify(d["answer_text"].split("=", 1)[1].replace("^", "**"), locals={"C1": C1, "C2": C2, "x": x})
        self.assertEqual(sp.simplify(sp.diff(got, x, 2) + got), 0)
        self.assertEqual({C1, C2} & got.free_symbols, {C1, C2})

    def test_12_garbage_rejected(self):
        status, data = post("/api/chat", {"message": "L114 20", "subject": "algebra"})
        self.assertEqual(status, 400)
        self.assertFalse(data["ok"])
        self.assertIn("check", data["error"].lower())
        self.assertNotIn("2280", data["error"])

    def test_extra_formats(self):
        cases = [
            ("lim_{x -> 0} sin(4x)/x", "algebra", "= 4"),
            ("limit of sin(4x)/x as x -> 0", "trigonometry", "= 4"),
            ("limit x -> 0 sin(4x)/x", "graphs", "= 4"),
            ("lim x->0+ 1/x", "calculus", r"= \infty"),
            ("lim x->0 1/x", "calculus", "does not exist"),
            ("lim x->oo log(x)/x", "calculus", "= 0"),
            ("\u222b_0^1 x^2 dx", "algebra", r"\frac{1}{3}"),
            ("1. Find the derivative of x^3", "algebra", "3 x^{2}"),
            ("Q1: Solve x^2 = 4?", "calculus", "x = -2"),
            (r"$\sqrt[3]{8}$", "algebra", "= 2"),
            ("integrate log(sin(x)) from 0 to pi/2", "calculus", r"\frac{\pi \log{\left(2 \right)}}{2}"),
            ("integrate sqrt(sin(x))/(sqrt(sin(x))+sqrt(cos(x))) from 0 to pi/2", "calculus", r"\frac{\pi}{4}"),
        ]
        for message, subject, fragment in cases:
            with self.subTest(message=message):
                self.assertIn(fragment, chat(message, subject)["answer_latex"])

    def test_divergent_integral_is_not_zero(self):
        status, data = post("/api/chat", {"message": "integrate 1/x from -1 to 1", "subject": "calculus"})
        self.assertEqual(status, 400)
        self.assertIn("diverges", data["error"])


class TestVision(unittest.TestCase):
    def upload(self, headers=None):
        boundary = "----mathematica"
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + b"\x89PNG\r\n" + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(BASE + "/api/ocr", data=body,
                                     headers={"Content-Type": f"multipart/form-data; boundary={boundary}", **(headers or {})})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())

    def test_status_without_server_key(self):
        _, _, body = get("/api/ocr/status")
        self.assertEqual(json.loads(body), {"vision_enabled": False, "provider": "none"})

    def test_server_key_and_browser_headers(self):
        calls = []
        orig_g, orig_c = mathematica.gemini_vision, mathematica.claude_vision
        mathematica.gemini_vision = lambda b64, mt, key, model="": calls.append(("gemini", key)) or "$$\\int_{0}^{1} x\\,dx$$"
        mathematica.claude_vision = lambda b64, mt, key: calls.append(("claude", key)) or "x^2 = 4"
        try:
            import os
            os.environ["GEMINI_API_KEY"] = "server-test-key"
            _, _, body = get("/api/ocr/status")
            self.assertEqual(json.loads(body), {"vision_enabled": True, "provider": "gemini"})
            data = self.upload()
            self.assertEqual((data["engine"], data["text"]), ("gemini", r"\int_{0}^{1} x\,dx"))
            del os.environ["GEMINI_API_KEY"]
            data = self.upload({"X-Anthropic-Key": "browser-test-key"})
            self.assertEqual((data["engine"], data["text"]), ("claude", "x^2 = 4"))
            self.assertEqual(calls, [("gemini", "server-test-key"), ("claude", "browser-test-key")])
        finally:
            os.environ.pop("GEMINI_API_KEY", None)
            mathematica.gemini_vision, mathematica.claude_vision = orig_g, orig_c


class TestGeminiDiscovery(unittest.TestCase):
    """Gemini Vision: retired models are skipped, 503/429 are retried once, and an active Flash model is discovered."""

    MODELS = [
        ("gemini-2.0-flash", ["generateContent"]), ("gemini-2.5-flash", ["generateContent"]),
        ("gemini-3.5-flash", ["generateContent"]), ("gemini-3.6-flash", ["generateContent"]),
        ("gemini-3.7-flash", ["generateContent"]), ("gemini-3.8-flash", ["generateContent", "countTokens"]),
        ("gemini-3.8-flash-lite", ["generateContent"]), ("gemini-3.6-flash-lite", ["generateContent"]),
        ("gemini-3.8-flash-image", ["generateContent"]), ("gemini-3.8-flash-tts", ["generateContent"]),
        ("gemini-3.9-flash-preview", ["generateContent"]), ("gemini-3.8-pro", ["generateContent"]),
        ("text-embedding-004", ["embedContent"]), ("gemini-4-flash", ["embedContent"]),
        ("gemini-flash-latest", ["generateContent"]),
    ]

    def fake_google(self, behaviour, calls, bad_key=False, list_status=200):
        """behaviour: model -> list of outcomes per call ('ok', 404, 503, 429, 'timeout'); default 404."""
        import io
        from unittest import mock
        counters = {}

        def urlopen(req, timeout=None):
            url = req.full_url
            calls.append(url.split("/v1beta/")[1])

            def fail(code, message):
                raise urllib.error.HTTPError(url, code, "err", {}, io.BytesIO(json.dumps({"error": {"message": message}}).encode()))
            if bad_key:
                fail(400, "API key not valid. Please pass a valid API key.")
            if "/models?" in url:
                if list_status != 200:
                    fail(list_status, "list failed")
                body = {"models": [{"name": "models/" + n, "supportedGenerationMethods": m} for n, m in self.MODELS]}
            else:
                name = url.split("/models/")[1].split(":")[0]
                outcomes = behaviour.get(name, [404])
                i = counters.get(name, 0)
                counters[name] = i + 1
                outcome = outcomes[min(i, len(outcomes) - 1)]
                if outcome == "timeout":
                    raise urllib.error.URLError(TimeoutError("timed out"))
                if outcome == 404:
                    fail(404, f"This model models/{name} is no longer available to new users.")
                if outcome == 503:
                    fail(503, "The model is overloaded. Please try again later. (experiencing high demand)")
                if outcome == 429:
                    fail(429, "Resource has been exhausted")
                body = {"candidates": [{"content": {"parts": [{"text": "x^2 = 4 via " + name}]}}]}
            resp = mock.MagicMock()
            resp.__enter__.return_value.read.return_value = json.dumps(body).encode()
            return resp
        return mock.patch.object(mathematica.urllib.request, "urlopen", urlopen)

    def setUp(self):
        from unittest import mock
        mathematica._GEMINI_MODEL_CACHE.clear()
        self.sleeps = []
        self._sleep = mock.patch.object(mathematica.time, "sleep", lambda s: self.sleeps.append(s))
        self._sleep.start()

    def tearDown(self):
        self._sleep.stop()

    def test_normalize_model(self):
        n = mathematica.normalize_gemini_model
        self.assertEqual(mathematica.GEMINI_DEFAULT_MODEL, "gemini-3.8-flash")
        self.assertEqual(n("models/gemini-3.8-flash"), "gemini-3.8-flash")
        for retired in ("gemini-2.0-flash", "models/gemini-2.0-flash-001", "gemini-2.5-flash", "gemini-2.5-flash-lite", ""):
            self.assertEqual(n(retired), "gemini-3.8-flash", retired)
        self.assertEqual(n("gemini-3.6-flash-lite"), "gemini-3.6-flash-lite")

    def test_ranking_default_then_lite_then_newest(self):
        calls = []
        with self.fake_google({}, calls):
            ranked = mathematica.discover_gemini_models("k")
        self.assertEqual(ranked[:6], ["gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-3.6-flash-lite",
                                      "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"])
        self.assertEqual(ranked[-1], "gemini-2.5-flash")
        for bad in ("gemini-2.0-flash", "gemini-3.8-flash-image", "gemini-3.8-flash-tts", "gemini-3.8-pro", "text-embedding-004", "gemini-4-flash"):
            self.assertNotIn(bad, ranked)

    def test_404_discovers_and_caches(self):
        calls = []
        with self.fake_google({"gemini-3.8-flash": [404], "gemini-3.8-flash-lite": ["ok"]}, calls):
            text = mathematica.gemini_vision("AAAA", "image/png", "key-1", "models/gemini-3.8-flash")
            self.assertEqual(text, "x^2 = 4 via gemini-3.8-flash-lite")
            self.assertEqual(calls, ["models/gemini-3.8-flash:generateContent", "models?pageSize=1000",
                                     "models/gemini-3.8-flash-lite:generateContent"])
            calls.clear()
            mathematica.gemini_vision("AAAA", "image/png", "key-1", "")
            self.assertEqual(calls, ["models/gemini-3.8-flash-lite:generateContent"])  # cached, no 404 round trip

    def test_retired_model_is_never_called(self):
        calls = []
        with self.fake_google({"gemini-3.8-flash": ["ok"]}, calls):
            mathematica.gemini_vision("AAAA", "image/png", "key-2", "gemini-2.5-flash")
        self.assertEqual(calls, ["models/gemini-3.8-flash:generateContent"])

    def test_503_is_retried_once_after_2s(self):
        calls = []
        with self.fake_google({"gemini-3.8-flash": [503, "ok"]}, calls):
            text = mathematica.gemini_vision("AAAA", "image/png", "key-3")
        self.assertEqual(text, "x^2 = 4 via gemini-3.8-flash")
        self.assertEqual(calls, ["models/gemini-3.8-flash:generateContent"] * 2)
        self.assertEqual(self.sleeps, [2.0])

    def test_503_falls_back_to_flash_lite(self):
        calls = []
        with self.fake_google({"gemini-3.8-flash": [503], "gemini-3.8-flash-lite": [429, "ok"]}, calls):
            text = mathematica.gemini_vision("AAAA", "image/png", "key-4")
        self.assertEqual(text, "x^2 = 4 via gemini-3.8-flash-lite")
        self.assertEqual(calls, ["models/gemini-3.8-flash:generateContent"] * 2 + ["models?pageSize=1000"]
                         + ["models/gemini-3.8-flash-lite:generateContent"] * 2)

    def test_all_busy_gives_short_retryable_message(self):
        calls = []
        busy = {n: [503] for n, _ in self.MODELS}
        busy["gemini-3.7-flash"] = ["timeout"]
        with self.fake_google(busy, calls):
            with self.assertRaises(mathematica.MathInputError) as ctx:
                mathematica.gemini_vision("AAAA", "image/png", "key-5")
        self.assertEqual(str(ctx.exception), mathematica.GEMINI_BUSY_MESSAGE)
        self.assertTrue(ctx.exception.retryable)
        self.assertIn("gemini-3.8-flash: 503", ctx.exception.detail)
        self.assertLessEqual(len([c for c in calls if "generateContent" in c]), 10)

    def test_all_404_reports_short_reason(self):
        calls = []
        with self.fake_google({}, calls):
            with self.assertRaises(mathematica.MathInputError) as ctx:
                mathematica.gemini_vision("AAAA", "image/png", "key-6")
        msg = str(ctx.exception)
        self.assertIn("404", msg)
        self.assertLess(len(msg), 260)
        self.assertFalse(ctx.exception.retryable)
        for name in ("gemini-3.8-flash: 404", "gemini-3.8-flash-lite: 404"):
            self.assertIn(name, ctx.exception.detail)

    def test_bad_key_stops_immediately(self):
        calls = []
        with self.fake_google({}, calls, bad_key=True):
            with self.assertRaises(mathematica.MathInputError) as ctx:
                mathematica.gemini_vision("AAAA", "image/png", "bad")
        self.assertIn("rejected the key", str(ctx.exception))
        self.assertEqual(len(calls), 1)

    def test_model_list_failure_is_logged(self):
        calls = []
        with self.fake_google({}, calls, list_status=500):
            with self.assertRaises(mathematica.MathInputError) as ctx:
                mathematica.gemini_vision("AAAA", "image/png", "key-7")
        self.assertIn("gemini-3.8-flash: 404", ctx.exception.detail)
        self.assertIn("model list: 500", ctx.exception.detail)

    def test_api_returns_short_error_with_retry_flag(self):
        orig = mathematica.gemini_vision

        def busy(*a, **k):
            raise mathematica.gemini_failure([("gemini-3.8-flash", mathematica.VisionAPIError("x", 503, "503: overloaded"))])
        mathematica.gemini_vision = busy
        try:
            boundary = "----mathematica"
            body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n"
                    f"Content-Type: image/png\r\n\r\n").encode() + b"\x89PNG\r\n" + f"\r\n--{boundary}--\r\n".encode()
            req = urllib.request.Request(BASE + "/api/ocr", data=body, headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}", "X-Gemini-Key": "AIza-test"})
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=30)
            data = json.loads(ctx.exception.read())
            self.assertEqual(ctx.exception.code, 502)
            self.assertEqual(data["error"], mathematica.GEMINI_BUSY_MESSAGE)
            self.assertTrue(data["retryable"])
            self.assertIn("503: overloaded", data["details"])
        finally:
            mathematica.gemini_vision = orig


def post_with_headers(path: str, body: dict, headers: dict):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        with e:
            return e.code, json.loads(e.read())


class TestTranslator(unittest.TestCase):
    """Gemini only translates wording into a JSON intent; SymPy solves it and verifier.py checks it."""

    WORDY = "what is the slope of the curve x cubed plus two x when x equals three"

    def test_every_operation_maps_to_a_command_the_local_parser_solves(self):
        intents = [
            ({"operation": "derivative", "expr": "x^3 + 2*x", "var": "x"}, "derivative"),
            ({"operation": "derivative", "expr": "sin(x)", "extra": {"order": 2}}, "derivative"),
            ({"operation": "partial_derivative", "expr": "x^2*y^3", "extra": {"vars": ["x", "y"]}}, "partial"),
            ({"operation": "integral_indef", "expr": "x*sin(x)", "var": "x"}, "integral"),
            ({"operation": "integral_def", "expr": "x^2", "extra": {"lower": "0", "upper": "3"}}, "integral"),
            ({"operation": "limit", "expr": "sin(4*x)/x", "extra": {"point": "0"}}, "limit"),
            ({"operation": "solve", "expr": "x^2 - 5*x + 6 = 0"}, "solve"),
            ({"operation": "system", "expr": "x + y = 3; x - y = 1"}, "system"),
            ({"operation": "ode", "expr": "y' = 2*y", "extra": {"ics": ["y(0)=3"]}}, "ode"),
            ({"operation": "taylor", "expr": "exp(x)", "extra": {"point": "0", "order": "4"}}, "series"),
            ({"operation": "extrema", "expr": "x^3 - 3*x^2 + 2"}, "extrema"),
            ({"operation": "extrema", "expr": "x^2", "extra": {"interval": ["-1", "2"]}}, "extrema"),
            ({"operation": "simplify", "expr": "sin(x)^2 + cos(x)^2"}, "simplify"),
            ({"operation": "factor", "expr": "x^2 - 9"}, "factor"),
            ({"operation": "expand", "expr": "(x + 1)^3"}, "expand"),
            ({"operation": "partial_fractions", "expr": "1/(x^2 - 1)"}, "apart"),
            ({"operation": "matrix_det", "expr": "[[1,2],[3,4]]"}, "det"),
            ({"operation": "matrix_inv", "expr": "[[1,2],[3,4]]"}, "inv"),
            ({"operation": "matrix_rref", "expr": "[[1,2],[2,4]]"}, "rref"),
            ({"operation": "matrix_rank", "expr": "[[1,2],[2,4]]"}, "rank"),
            ({"operation": "matrix_eigen", "expr": "[[2,0],[0,3]]"}, "eigen"),
            ({"operation": "graph", "expr": "sin(x); x^2"}, "graph"),
        ]
        for intent, label in intents:
            with self.subTest(label=label, intent=intent):
                cmd = mathematica.intent_to_command(intent)
                d = mathematica.chat_answer(cmd, "algebra")
                self.assertTrue(d["ok"], cmd)
                self.assertTrue(d["verification"]["verified"], f"{cmd}: {d['verification']}")
        self.assertEqual(mathematica.intent_to_command({"operation": "derivative", "expr": "x^3 + 2*x"}), "d/dx x^3 + 2*x")
        self.assertIn("with respect to x then y",
                      mathematica.intent_to_command({"operation": "partial_derivative", "expr": "x*y", "extra": {"vars": ["x", "y"]}}))

    def test_translator_never_solves_and_unsafe_text_is_refused(self):
        bad = [{"operation": "solve", "expr": "4"},                       # an answer instead of the problem
               {"operation": "integral_def", "expr": "2.5"},
               {"operation": "simplify", "expr": "__import__('os')"},     # code injection
               {"operation": "solve", "expr": "x; import os"},
               {"operation": "launch_rockets", "expr": "x"},
               {"operation": "none"},
               {"operation": "integral_def", "expr": "x^2"},              # missing limits
               {"operation": "matrix_det", "expr": "x^2"},                # no matrix
               {"operation": "partial_derivative", "expr": "x*y", "extra": {"vars": ["x1y"]}},
               "not a dict"]
        for intent in bad:
            with self.subTest(intent=intent):
                with self.assertRaises(mathematica.MathInputError):
                    # Refused either by the intent guard or by the deterministic parser (which never evaluates code).
                    mathematica.chat_answer(mathematica.intent_to_command(intent), "algebra")
        self.assertEqual(mathematica.parse_intent_json('```json\n{"operation": "solve", "expr": "x = 1"}\n```')["operation"], "solve")
        for text in ["", "sorry, I can't", "{not json}"]:
            with self.assertRaises(mathematica.MathInputError):
                mathematica.parse_intent_json(text)
        self.assertTrue(mathematica.translatable(self.WORDY))
        self.assertFalse(mathematica.translatable("L114 20"))
        self.assertFalse(mathematica.translatable("x^2 = 4"))

    def test_chat_falls_back_to_the_translator_only_with_a_key(self):
        import os
        from unittest import mock
        intent = {"operation": "derivative", "expr": "x^3 + 2*x", "var": "x"}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}), \
                mock.patch.object(mathematica, "translate_intent", return_value=intent) as tr:
            # No key anywhere: the local parser's friendly error is kept and Gemini is never called.
            status, d = post("/api/chat", {"message": self.WORDY, "subject": "calculus"})
            self.assertEqual(status, 400)
            self.assertFalse(d["ok"])
            tr.assert_not_called()
            # Math notation the local parser understands never reaches Gemini, even with a key.
            status, d = post_with_headers("/api/chat", {"message": "d/dx x^3", "subject": "calculus"}, {"X-Gemini-Key": "test-key"})
            self.assertEqual(status, 200)
            tr.assert_not_called()
            self.assertNotIn("translated", d)
            # Wordy question + browser key: Gemini translates, SymPy solves, verifier.py checks.
            status, d = post_with_headers("/api/chat", {"message": self.WORDY, "subject": "calculus"},
                                          {"X-Gemini-Key": "test-key", "X-Gemini-Model": "gemini-3.8-flash"})
            self.assertEqual(status, 200, d)
            tr.assert_called_once()
            self.assertEqual(tr.call_args.args[1], "test-key")
            self.assertEqual(d["translated"]["command"], "d/dx x^3 + 2*x")
            self.assertEqual(d["steps"][0]["badge"], "Translator")
            self.assertIn("does not solve", d["steps"][0]["explanation"])
            self.assertTrue(d["verification"]["verified"])
            self.assertEqual(sp.simplify(sp.sympify(d["answer_text"].split("=", 1)[1].replace("^", "**")) - (3 * sp.Symbol("x") ** 2 + 2)), 0)
        # The translator answering with a number, or failing, keeps the original local error.
        for side in [dict(return_value={"operation": "solve", "expr": "29"}),
                     dict(side_effect=mathematica.MathInputError("Gemini is busy right now."))]:
            with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}), mock.patch.object(mathematica, "translate_intent", **side):
                status, d = post_with_headers("/api/chat", {"message": self.WORDY, "subject": "calculus"}, {"X-Gemini-Key": "test-key"})
                self.assertEqual(status, 400)
                self.assertIn("slope", d["error"])
        # The server's own GEMINI_API_KEY is used when the browser sends none.
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "server-key"}), \
                mock.patch.object(mathematica, "translate_intent", return_value=intent) as tr:
            status, d = post("/api/chat", {"message": self.WORDY, "subject": "calculus"})
            self.assertEqual(status, 200)
            self.assertEqual(tr.call_args.args[1], "server-key")


class TestPages(unittest.TestCase):
    def test_home_page(self):
        status, ctype, html = get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("<title>MATHEMATICA AI</title>", html)
        self.assertNotRegex(html, r"\{\{|\{%|%\}|\}\}")  # no unrendered template tags
        self.assertEqual(html.count("<script"), html.count("</script>"))

    def test_solve_alias(self):
        status, d = post("/api/solve", {"message": "x^2 - 4 = 0", "subject": "algebra"})
        self.assertEqual(status, 200, d)
        self.assertTrue(d["ok"] and d["verification"]["verified"])
        self.assertIn("x = 2", d["answer_text"])

    def test_health(self):
        status, _, body = get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok", "version": "4.2-architectural-ui"})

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
