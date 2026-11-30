"""
MATHEMATICA AI - FastAPI + SymPy backend.

A verified symbolic solver for six subjects (calculus, trigonometry, linear
algebra, graphs, algebra and differential equations). Every answer comes back
as structured JSON with the interpreted problem, the exact answer, a decimal
value, truthful step-by-step working, alternate forms and Plotly data.

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --host 127.0.0.1 --port 8000

Deploy on Render:
    Build command: pip install -r requirements.txt
    Start command: uvicorn app:app --host 0.0.0.0 --port $PORT
"""

import base64
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import mpmath
import numpy as np
import sympy as sp
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

import verifier as V
import advanced
from sympy.integrals.manualintegrate import integral_steps, manualintegrate, Rule as IntegralRule
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "templates" / "index.html"

app = FastAPI(title="MATHEMATICA AI", version="3.0.0")

# A small worker pool so a very slow computation cannot block the server forever.
EXECUTOR = ThreadPoolExecutor(max_workers=4)
TIME_LIMIT_SECONDS = 25


# ---------------------------------------------------------------------------
# Errors and step collection
# ---------------------------------------------------------------------------

class MathInputError(Exception):
    """Raised for problems the user can fix by changing their input."""


class Steps:
    """Collects numbered solution steps in plain text and LaTeX."""

    def __init__(self, limit: int = 40):
        self.items: List[dict] = []
        self.limit = limit

    def add(self, title: str, text: str = "", latex: str = "") -> None:
        if len(self.items) >= self.limit:
            return
        self.items.append(
            {"number": len(self.items) + 1, "title": title, "text": text, "latex": latex, "badge": badge_for(title)}
        )

    @property
    def full(self) -> bool:
        return len(self.items) >= self.limit


BADGE_KEYWORDS = [
    ("cofactor", "Cofactor Expansion"), ("minor", "Cofactor Expansion"), ("characteristic", "Characteristic Equation"),
    ("solve for λ", "Eigenvalues"), ("null space", "Null Space"), ("gauss", "Gaussian Elimination"),
    ("pivot", "Pivots"), ("entry (", "Matrix Product"), ("sizes", "Dimensions"), ("2×2", "Formula"),
    ("add the diagonal", "Trace"), ("swap rows", "Transpose"), ("separate the variables", "Separation of Variables"),
    ("integrating factor", "Integrating Factor"), ("standard form y'", "Standard Form"), ("classify", "Classify"),
    ("homogeneous solution", "Homogeneous Solution"), ("particular solution", "Particular Solution"),
    ("initial condition", "Initial Conditions"), ("integrate both sides", "Integration"), ("k = ", "Taylor Coefficient"),
    ("maclaurin formula", "Series Formula"), ("taylor formula", "Series Formula"), ("counterexample", "Counterexample"),
    ("compare", "Compare"), ("decompose", "Partial Fractions"), ("polynomial division", "Polynomial Division"),
    ("interpret", "Setup"), ("check", "Verify"), ("final", "Result"), ("conclusion", "Result"),
    ("l'hôpital", "L'Hôpital's Rule"), ("by parts", "Integration by Parts"), ("u-substitution", "u-Substitution"),
    ("trigonometric substitution", "Trig Substitution"), ("quadratic formula", "Quadratic Formula"),
    ("discriminant", "Discriminant"), ("nature of the roots", "Discriminant"), ("vertex", "Vertex"),
    ("fundamental theorem", "FTC"), ("substitute the bounds", "FTC"), ("improper", "Improper Integral"),
    ("quadratic", "Quadratic"), ("linear equation", "Linear Equation"), ("polynomial", "Polynomial"),
    ("constant of integration", "+ C"), ("absolute value", "Absolute Value"),
    ("matrix", "Linear Algebra"), ("determinant", "Linear Algebra"), ("row reduce", "Gaussian Elimination"),
    ("identit", "Trig Identity"), ("rewrite in sine", "Trig Identity"), ("angle", "Trig Identity"),
    ("general solution", "General Solution"), ("one period", "Principal Solutions"), ("numeric", "Numerical"),
    ("factor", "Factoring"), ("common factor", "Factoring"), ("expand", "Expansion"), ("multiply out", "Expansion"),
    ("cancel", "Cancellation"), ("indeterminate", "Indeterminate Form"), ("direct substitution", "Direct Substitution"),
    ("one-sided", "One-sided Limits"), ("degree", "Degree Comparison"), ("heavy", "Degree Comparison"),
    ("intercept", "Intercepts"), ("roots", "Roots"), ("function:", "Plot"),
    ("move", "Rearrange"), ("isolate", "Rearrange"), ("divide", "Rearrange"), ("clear the fractions", "Rearrange"),
    ("contradiction", "No Solution"), ("identity", "Identity"), ("simplif", "Simplify"), ("combine", "Simplify"),
    ("evaluate", "Evaluate"), ("decimal", "Evaluate"), ("value of", "Solution"), ("solution", "Solution"),
]


def badge_for(title: str) -> str:
    """Short rule badge shown next to each step (Power Rule, Quadratic Formula, ...)."""
    t = title.lower()
    if "hôpital" in t:
        return "L'Hôpital's Rule"
    words = re.findall(r"([a-z'\-]+) rule", t)
    if words:
        names = {"multiple": "Constant Multiple"}
        return " + ".join(names.get(w, w.title()) + " Rule" for w in words)
    if t.startswith("derivative of"):
        return "Known Derivative"
    for key, badge in BADGE_KEYWORDS:
        if key in t:
            return badge
    return "Step"


def pt(expr) -> str:
    """Plain-text form of an expression using ^ for powers (SymPy's internal _u shown as u)."""
    return re.sub(r"(?<![A-Za-z0-9])_(?=[A-Za-z])", "", str(expr).replace("**", "^"))


def tex(expr) -> str:
    return sp.latex(expr)


def approx_text(value) -> str:
    """Return ' ≈ 1.2345' when a value is a non-integer real number."""
    try:
        if value.is_number and not value.is_Integer:
            num = sp.N(value, 8)
            if num.is_real and num.is_finite:
                return f" ≈ {float(num):.6g}"
    except (AttributeError, TypeError, ValueError):
        pass
    return ""


def result(title: str, input_latex: str, steps: Steps, answer_text: str, answer_latex: str, **extra) -> dict:
    data = {
        "ok": True,
        "title": title,
        "input_latex": input_latex,
        "steps": steps.items,
        "answer": {"text": answer_text, "latex": answer_latex},
    }
    data.update(extra)
    return data


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------

TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

FUNCTION_NAMES = [
    "arcsin", "arccos", "arctan", "arcsec", "arccsc", "arccot",
    "asinh", "acosh", "atanh", "asin", "acos", "atan", "asec", "acsc", "acot",
    "sinh", "cosh", "tanh", "sin", "cos", "tan", "sec", "csc", "cot",
    "sqrt", "cbrt", "exp", "log", "ln", "abs", "sign", "erfi", "erf", "floor", "ceiling",
]
FUNCTION_PATTERN = re.compile("(" + "|".join(sorted(FUNCTION_NAMES, key=len, reverse=True)) + ")")

GREEK = ["alpha", "beta", "gamma", "delta", "theta", "phi", "omega", "lambda_", "mu", "sigma", "tau"]

LOCAL_DICT = {
    "e": sp.E,
    "E": sp.E,
    "pi": sp.pi,
    "oo": sp.oo,
    "inf": sp.oo,
    "infinity": sp.oo,
    "ln": sp.log,
    "log": sp.log,
    "exp": sp.exp,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "abs": sp.Abs,
    "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan,
    "arcsec": sp.asec, "arccsc": sp.acsc, "arccot": sp.acot,
}
for _name in GREEK:
    LOCAL_DICT[_name] = sp.Symbol(_name.rstrip("_"))
for _letter in "abcdfghjklmnpqrstuvwxyz":
    LOCAL_DICT[_letter] = sp.Symbol(_letter)

ALLOWED_CHARS = re.compile(r"^[A-Za-z0-9_\s+\-*/^().,=!]*$")
MAX_INPUT_LENGTH = 500


def check_text(text: str, what: str = "expression") -> str:
    if text is None or not str(text).strip():
        raise MathInputError(f"Please type an {what} first.")
    text = str(text).strip()
    if len(text) > MAX_INPUT_LENGTH:
        raise MathInputError(f"That {what} is too long. Please keep it under {MAX_INPUT_LENGTH} characters.")
    if not ALLOWED_CHARS.match(text):
        bad = sorted({ch for ch in text if not ALLOWED_CHARS.match(ch)})
        raise MathInputError(
            f"The character(s) {' '.join(bad)} are not supported. "
            "Use + - * / ^ ( ) and names like sin, cos, log, sqrt, pi, e."
        )
    if "__" in text or re.search(r"\.[A-Za-z_]", text):
        raise MathInputError("That input contains something that is not math. Please type a math expression.")
    depth = 0
    for ch in text:
        depth += ch == "("
        depth -= ch == ")"
        if depth < 0:
            raise MathInputError("There is a closing ')' without a matching '('. Check your parentheses.")
    if depth > 0:
        raise MathInputError("A '(' is never closed. Add the missing ')'.")
    return text


def prepare(text: str) -> str:
    """Make common hand-written math readable for SymPy."""
    text = text.replace("**", "^")
    # Put spaces around function names so 'sinx' -> 'sin x' and '2xsin(x)' -> '2x sin (x)'.
    text = FUNCTION_PATTERN.sub(r" \1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_math(text: str, what: str = "expression", evaluate: bool = True) -> sp.Expr:
    text = check_text(text, what)
    if "=" in text:
        raise MathInputError(f"The {what} should not contain '='. Remove the '=' part.")
    try:
        expr = parse_expr(prepare(text), local_dict=dict(LOCAL_DICT), transformations=TRANSFORMATIONS, evaluate=evaluate)
    except Exception:
        raise MathInputError(
            f"I couldn't understand \"{text}\". Check for missing operators or brackets. "
            "Examples: 2x^2 + 3x - 5, sin(x)/x, e^(2x)."
        )
    if isinstance(expr, (tuple, list)):
        raise MathInputError(f"Please enter a single {what}, not a list separated by commas.")
    if not isinstance(expr, sp.Basic) or isinstance(expr, sp.logic.boolalg.BooleanAtom) or not isinstance(expr, sp.Expr):
        raise MathInputError(f"\"{text}\" is not a valid math {what}.")
    return expr


def parse_equation(text: str) -> sp.Eq:
    """Parse 'lhs = rhs'. Without '=', the input is treated as 'expression = 0'."""
    text = check_text(text, "equation")
    text = text.replace("==", "=")
    parts = text.split("=")
    if len(parts) > 2:
        raise MathInputError("An equation can only contain one '=' sign.")
    if len(parts) == 2:
        if not parts[0].strip() or not parts[1].strip():
            raise MathInputError("Both sides of the '=' need something on them, for example 2x + 1 = 7.")
        lhs = parse_math(parts[0], "left side")
        rhs = parse_math(parts[1], "right side")
    else:
        lhs = parse_math(parts[0], "equation")
        rhs = sp.Integer(0)
    return sp.Eq(lhs, rhs, evaluate=False)


def parse_variable(name: Optional[str], expr: sp.Basic = None) -> sp.Symbol:
    name = (name or "").strip()
    if not name:
        free = sorted(expr.free_symbols, key=lambda s: s.name) if expr is not None else []
        x = sp.Symbol("x")
        if not free or x in free:
            return x
        return free[0]
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise MathInputError("The variable must be a letter such as x, y or t.")
    return sp.Symbol(name)


def parse_point(text: Optional[str], what: str) -> sp.Expr:
    if text is None or not str(text).strip():
        raise MathInputError(f"Please enter the {what}.")
    t = str(text).strip().lower().replace(" ", "")
    if t in ("oo", "inf", "infinity", "+oo", "+inf", "+infinity"):
        return sp.oo
    if t in ("-oo", "-inf", "-infinity"):
        return -sp.oo
    value = parse_math(text, what)
    if value.free_symbols:
        raise MathInputError(f"The {what} must be a number (you can use pi, e, oo for infinity).")
    return value


def split_list(text: str) -> List[str]:
    """Split a multi-line or semicolon separated list."""
    return [p.strip() for p in re.split(r"[;\n]", text or "") if p.strip()]


def run_limited(func: Callable, *args):
    """Run one request with a time limit. Each request gets its own daemon thread, so a SymPy call that never
    returns cannot occupy a shared worker and make every later request time out."""
    box: Dict[str, object] = {}

    def work():
        try:
            box["value"] = func(*args)
        except BaseException as exc:  # re-raised in the request thread below
            box["error"] = exc

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    worker.join(TIME_LIMIT_SECONDS)
    if worker.is_alive():
        raise MathInputError("This problem is taking too long to solve. Try a simpler expression.")
    if "error" in box:
        raise box["error"]
    return box["value"]


# ---------------------------------------------------------------------------
# Calculus: derivatives
# ---------------------------------------------------------------------------

def d_latex(expr, x) -> str:
    return rf"\frac{{d}}{{d{tex(x)}}}\left[{tex(expr)}\right]"


def explain_derivative(expr: sp.Expr, x: sp.Symbol, steps: Steps, depth: int = 0) -> None:
    """Describe which differentiation rule applies to expr, recursing into sub-parts."""
    if steps.full or depth > 4:
        return
    deriv = sp.diff(expr, x)
    eq = f"{d_latex(expr, x)} = {tex(deriv)}"

    if not expr.has(x):
        steps.add("Constant rule", f"{pt(expr)} does not contain {x}, so its derivative is 0.", eq)
        return
    if expr == x:
        steps.add("Basic rule", f"The derivative of {x} with respect to {x} is 1.", eq)
        return

    if expr.is_Add:
        terms = list(expr.as_ordered_terms())
        split = " + ".join(d_latex(t, x) for t in terms)
        steps.add(
            "Sum rule",
            "Differentiate each term separately and add the results.",
            f"{d_latex(expr, x)} = {split}",
        )
        for term in terms:
            explain_derivative(term, x, steps, depth + 1)
        return

    if expr.is_Mul:
        const, rest = expr.as_independent(x, as_Add=False)
        if const != 1:
            steps.add(
                "Constant multiple rule",
                f"Pull the constant {pt(const)} out front: d/d{x}[c·f] = c·f'.",
                f"{d_latex(expr, x)} = {tex(const)}\\cdot{d_latex(rest, x)}",
            )
            explain_derivative(rest, x, steps, depth + 1)
            return
        num, den = sp.fraction(expr)
        if den.has(x) and num != 1:
            f, g = num, den
            steps.add(
                "Quotient rule",
                f"For f/g use (f'g − fg')/g² with f = {pt(f)} and g = {pt(g)}.",
                rf"\frac{{d}}{{d{tex(x)}}}\left[\frac{{f}}{{g}}\right] = \frac{{f'g - fg'}}{{g^2}},\quad f = {tex(f)},\ g = {tex(g)}",
            )
            explain_derivative(f, x, steps, depth + 1)
            explain_derivative(g, x, steps, depth + 1)
            steps.add("Combine with the quotient rule", "Substitute f, f', g and g' into the formula.", eq)
            return
        factors = expr.as_ordered_factors()
        f = factors[0]
        g = sp.Mul(*factors[1:])
        steps.add(
            "Product rule",
            f"For f·g use f'g + fg' with f = {pt(f)} and g = {pt(g)}.",
            rf"\frac{{d}}{{d{tex(x)}}}[f g] = f'g + fg',\quad f = {tex(f)},\ g = {tex(g)}",
        )
        explain_derivative(f, x, steps, depth + 1)
        explain_derivative(g, x, steps, depth + 1)
        steps.add("Combine with the product rule", "Substitute f, f', g and g' into f'g + fg'.", eq)
        return

    if expr.is_Pow:
        base, exponent = expr.as_base_exp()
        if not exponent.has(x):
            if base == x:
                steps.add(
                    "Power rule",
                    f"d/d{x}[{x}^n] = n·{x}^(n−1) with n = {pt(exponent)}.",
                    eq,
                )
            else:
                steps.add(
                    "Power rule + chain rule",
                    f"Treat u = {pt(base)}: d/d{x}[u^n] = n·u^(n−1)·u' with n = {pt(exponent)}.",
                    rf"{d_latex(expr, x)} = {tex(exponent)}\left({tex(base)}\right)^{{{tex(exponent - 1)}}}\cdot{d_latex(base, x)}",
                )
                explain_derivative(base, x, steps, depth + 1)
                steps.add("Simplify", "Multiply the pieces together.", eq)
            return
        if not base.has(x):
            steps.add(
                "Exponential rule",
                f"d/d{x}[a^u] = a^u·ln(a)·u' with a = {pt(base)} and u = {pt(exponent)}.",
                eq,
            )
            if exponent != x:
                explain_derivative(exponent, x, steps, depth + 1)
            return
        steps.add(
            "Logarithmic differentiation",
            "Both base and exponent contain the variable, so write it as e^(exponent·ln(base)) and differentiate.",
            eq,
        )
        return

    if isinstance(expr, sp.Function) and len(expr.args) == 1:
        u = expr.args[0]
        dummy = sp.Symbol("u")
        outer = expr.func(dummy)
        outer_d = sp.diff(outer, dummy)
        name = expr.func.__name__
        if u == x:
            steps.add(
                f"Derivative of {name}",
                f"Known derivative: d/d{x}[{pt(outer.subs(dummy, x))}] = {pt(outer_d.subs(dummy, x))}.",
                eq,
            )
        else:
            steps.add(
                "Chain rule",
                f"Outer function {name}(u) with inner u = {pt(u)}: d/d{x}[f(u)] = f'(u)·u', where f'(u) = {pt(outer_d)}.",
                rf"{d_latex(expr, x)} = {tex(outer_d.subs(dummy, u))}\cdot{d_latex(u, x)}",
            )
            explain_derivative(u, x, steps, depth + 1)
            steps.add("Simplify", "Multiply the outer derivative by the inner derivative.", eq)
        return

    steps.add("Differentiate", "Apply the standard derivative rules.", eq)


def solve_derivative(expr: sp.Expr, x: sp.Symbol, order: int) -> dict:
    if order < 1 or order > 10:
        raise MathInputError("The derivative order must be a whole number from 1 to 10.")
    # Treat the variable as real so abs(x), sqrt(x^2) etc. give textbook answers.
    real_x = sp.Symbol(x.name, real=True)
    expr, x = expr.subs(x, real_x), real_x
    steps = Steps()
    if x not in expr.free_symbols:
        steps.add("Check the variable", f"The expression does not contain {x}, so it is a constant with respect to {x}.")
    steps.add("Interpret the input", f"Differentiate {pt(expr)} with respect to {x}.", d_latex(expr, x))
    current = expr
    for k in range(1, order + 1):
        if k == 1:
            explain_derivative(current, x, steps)
        else:
            steps.add(
                f"Derivative number {k}",
                "Differentiate the previous result again.",
                f"{d_latex(current, x)} = {tex(sp.diff(current, x))}",
            )
        current = sp.simplify(sp.diff(current, x))
    raw = sp.diff(expr, x, order)
    simplified = sp.simplify(raw)
    nicer = simplified if sp.count_ops(simplified) < sp.count_ops(raw) else raw
    label = "f'" if order == 1 else ("f''" if order == 2 else f"f^({order})")
    lhs = rf"\frac{{d^{{{order}}}}}{{d{tex(x)}^{{{order}}}}}\left[{tex(expr)}\right]" if order > 1 else d_latex(expr, x)
    factored = sp.factor(nicer)
    if factored != nicer and sp.count_ops(factored) <= sp.count_ops(nicer) - 2:
        steps.add("Simplify the result", "Combine and factor the terms for a cleaner final form.", f"{tex(nicer)} = {tex(factored)}")
        nicer = factored
    steps.add("Final simplified result", f"{label}({x}) = {pt(nicer)}", f"{lhs} = {tex(nicer)}")
    return result("Derivative", lhs, steps, f"{label}({x}) = {pt(nicer)}", f"{lhs} = {tex(nicer)}")


# ---------------------------------------------------------------------------
# Calculus: integrals
# ---------------------------------------------------------------------------

def _camel_to_words(name: str) -> str:
    name = name.replace("Rule", "")
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).strip() + " rule"


def describe_integral_rule(rule) -> (str, str):
    name = type(rule).__name__
    x = pt(rule.variable)
    g = lambda attr: getattr(rule, attr, None)
    if name == "ConstantRule":
        return "Constant rule", f"The integrand {pt(rule.integrand)} is a constant, so ∫c d{x} = c·{x}."
    if name == "PowerRule":
        return "Power rule", f"∫u^n du = u^(n+1)/(n+1) for n ≠ −1, here u = {pt(g('base'))} and n = {pt(g('exp'))}."
    if name == "ReciprocalRule":
        return "Reciprocal rule", f"∫1/u du = ln|u|, here u = {pt(g('base'))}."
    if name == "ExpRule":
        base = g("base")
        if base == sp.E:
            return "Exponential rule", f"∫e^u du = e^u, here u = {pt(g('exp'))}."
        return "Exponential rule", f"∫a^u du = a^u / ln(a), here a = {pt(base)}."
    simple = {
        "SinRule": ("Sine rule", "∫sin(u) du = −cos(u)."),
        "CosRule": ("Cosine rule", "∫cos(u) du = sin(u)."),
        "SecTanRule": ("Secant-tangent rule", "∫sec(u)tan(u) du = sec(u)."),
        "CscCotRule": ("Cosecant-cotangent rule", "∫csc(u)cot(u) du = −csc(u)."),
        "Sec2Rule": ("Secant squared rule", "∫sec²(u) du = tan(u)."),
        "Csc2Rule": ("Cosecant squared rule", "∫csc²(u) du = −cot(u)."),
        "ArctanRule": ("Arctangent rule", "∫1/(a + b·u²) du = arctan(u·√(b/a)) / √(ab)."),
        "ArcsinRule": ("Arcsine rule", "∫1/√(1 − u²) du = arcsin(u)."),
        "ArcsinhRule": ("Inverse hyperbolic sine rule", "∫1/√(1 + u²) du = asinh(u)."),
        "SinhRule": ("Hyperbolic sine rule", "∫sinh(u) du = cosh(u)."),
        "CoshRule": ("Hyperbolic cosine rule", "∫cosh(u) du = sinh(u)."),
        "AddRule": ("Sum rule", "Integrate each term separately and add the results."),
        "CyclicPartsRule": (
            "Repeated integration by parts",
            "After integrating by parts twice the original integral appears again, so solve for it algebraically.",
        ),
        "CompleteSquareRule": ("Complete the square", "Rewrite the quadratic by completing the square."),
        "PiecewiseRule": ("Piecewise rule", "Integrate each piece of the function separately."),
        "DontKnowRule": ("No elementary rule found", "There is no simple rule for this part; SymPy evaluates it directly."),
    }
    if name in simple:
        return simple[name]
    if name == "ConstantTimesRule":
        return "Constant multiple rule", f"Pull the constant {pt(g('constant'))} outside the integral: ∫c·f d{x} = c·∫f d{x}."
    if name == "URule":
        u_var, u_func = pt(g("u_var")), g("u_func")
        du = sp.diff(u_func, rule.variable)
        return "u-substitution", f"Let {u_var} = {pt(u_func)}, so d{u_var} = {pt(du)} d{x}. Rewrite the integral in terms of {u_var}."
    if name == "PartsRule":
        u, dv = g("u"), g("dv")
        v = g("v_step").eval() if g("v_step") is not None else sp.integrate(dv, rule.variable)
        return (
            "Integration by parts",
            f"Use ∫u dv = u·v − ∫v du with u = {pt(u)}, dv = {pt(dv)} d{x}, so du = {pt(sp.diff(u, rule.variable))} d{x} and v = {pt(v)}.",
        )
    if name == "RewriteRule":
        return "Rewrite the integrand", f"Rewrite {pt(rule.integrand)} as {pt(g('rewritten'))}."
    if name == "TrigSubstitutionRule":
        return "Trigonometric substitution", f"Substitute {x} = {pt(g('func'))} using θ = {pt(g('theta'))}."
    return _camel_to_words(name), "Apply this standard integration rule."


def _child_rules(rule):
    if type(rule).__name__ == "AlternativeRule":
        alts = getattr(rule, "alternatives", []) or []
        return alts[:1]
    children = []
    if is_dataclass(rule):
        for f in fields(rule):
            value = getattr(rule, f.name)
            if isinstance(value, IntegralRule):
                children.append(value)
            elif isinstance(value, (list, tuple)):
                children.extend(v for v in value if isinstance(v, IntegralRule))
    return children


def walk_integral(rule, steps: Steps, depth: int = 0) -> bool:
    """Add a step for this rule and its sub-rules. Returns False if a part could not be done by rules."""
    if steps.full or depth > 12:
        return True
    name = type(rule).__name__
    if name == "AlternativeRule":
        return all(walk_integral(c, steps, depth) for c in _child_rules(rule))
    title, text = describe_integral_rule(rule)
    try:
        antiderivative = rule.eval()
        eq = rf"\int {tex(rule.integrand)}\,d{tex(rule.variable)} = {tex(antiderivative)}"
    except Exception:
        eq = rf"\int {tex(rule.integrand)}\,d{tex(rule.variable)}"
    steps.add(title, text, eq)
    ok = name != "DontKnowRule"
    for child in _child_rules(rule):
        ok = walk_integral(child, steps, depth + 1) and ok
    return ok


def antiderivative_with_steps(expr: sp.Expr, x: sp.Symbol, steps: Steps) -> sp.Expr:
    try:
        rule = integral_steps(expr, x)
        ok = walk_integral(rule, steps)
        F = rule.eval() if ok else sp.integrate(expr, x)
        if F.has(sp.Integral):
            F = sp.integrate(expr, x)
    except Exception:
        steps.add("Direct integration", "No step-by-step rule matched, so SymPy integrates the expression directly.")
        F = sp.integrate(expr, x)
    if F.has(sp.Integral):
        raise MathInputError("This integral has no closed-form answer in elementary functions.")
    simplified = sp.simplify(F)
    if sp.count_ops(simplified) < sp.count_ops(F):
        steps.add("Simplify", "Tidy up the antiderivative.", f"{tex(F)} = {tex(simplified)}")
        F = simplified
    return F


def _integration_strategies(expr: sp.Expr, x: sp.Symbol):
    yield "risch=False", lambda: sp.integrate(expr, x, risch=False)
    yield "manualintegrate", lambda: manualintegrate(expr, x)
    yield "apart", lambda: sp.integrate(sp.apart(expr, x), x)
    yield "trigsimp", lambda: sp.integrate(sp.trigsimp(expr), x)
    yield "radsimp", lambda: sp.integrate(sp.radsimp(expr), x)
    yield "powsimp", lambda: sp.integrate(sp.powsimp(expr, force=True), x)
    yield "expand", lambda: sp.integrate(sp.expand(expr), x)
    yield "simplify", lambda: sp.integrate(sp.simplify(expr), x)


def solve_indefinite(expr: sp.Expr, x: sp.Symbol) -> dict:
    steps = Steps()
    head = rf"\int {tex(expr)}\,d{tex(x)}"
    steps.add("Interpret the input", f"Find the antiderivative of {pt(expr)} with respect to {x}.", head)
    F, first_error = None, None
    try:
        F = antiderivative_with_steps(expr, x, steps)
    except MathInputError as exc:
        first_error = exc
    ver = checked(V.verify_antiderivative, F, expr, x) if F is not None else None
    wrong = ver is not None and not ver["verified"] and ver.get("max_error") is not None
    if F is None or wrong:
        for name, attempt in _integration_strategies(expr, x):
            G = aux(attempt, timeout=6.0)
            if G is None or not isinstance(G, sp.Expr) or G.has(sp.Integral):
                continue
            G = aux(sp.simplify, G, default=G)
            v2 = checked(V.verify_antiderivative, G, expr, x)
            if v2["verified"]:
                why = "could not be found directly" if F is None else "failed the independent check"
                steps.add("Retry with another strategy", f"The first antiderivative {why}, so it was recomputed with SymPy ({name}) and verified.",
                          f"F({tex(x)}) = {tex(G)}")
                F, ver, wrong = G, v2, False
                break
        else:
            if F is None:
                raise first_error or MathInputError("This integral has no closed-form answer in elementary functions.")
            raise MathInputError("I found an antiderivative but it failed the independent check, so I won't show a possibly wrong answer. "
                                 "Try rewriting the integrand (for example expand it or split the fraction).")
    if ver and ver["verified"]:
        steps.add("Check by differentiating", "Differentiating the answer gives back the original integrand.",
                  f"{d_latex(F, x)} = {tex(expr)}")
    steps.add("Add the constant of integration", "Every antiderivative is only defined up to a constant C.",
              f"{head} = {tex(F)} + C")
    return result("Indefinite integral", head, steps, f"{pt(F)} + C", f"{head} = {tex(F)} + C", _F=F, verification=ver)


def _is_odd(expr: sp.Expr, x: sp.Symbol) -> bool:
    return aux(lambda: sp.simplify(expr.subs(x, -x) + expr) == 0, timeout=4.0, default=False)


def _exact_from_numeric(val: sp.Float):
    """Recognise a closed form (rational, pi, e, log 2) for a 30-digit number, or None."""
    def run():
        for consts in ([sp.pi, sp.E, sp.log(2)], [sp.sqrt(2)], [sp.sqrt(3)], [sp.pi * sp.log(2)], [sp.pi ** 2], [sp.sqrt(sp.pi)], [sp.log(3)]):
            try:
                cand = sp.nsimplify(val, consts, tolerance=1e-10)
            except Exception:
                continue
            if cand.has(sp.Float) or sp.count_ops(cand) > 14:
                continue
            if abs(float(sp.N(cand - val, 30))) <= 1e-20 * max(1.0, abs(float(val))):
                return cand
        return None
    return aux(run, timeout=4.0)


def solve_definite(expr: sp.Expr, x: sp.Symbol, a: sp.Expr, b: sp.Expr) -> dict:
    steps = Steps()
    head = rf"\int_{{{tex(a)}}}^{{{tex(b)}}} {tex(expr)}\,d{tex(x)}"
    steps.add("Interpret the input", f"Integrate {pt(expr)} from {pt(a)} to {pt(b)}.", head)

    # 1. Direct symbolic integration.
    value = aux(lambda: sp.integrate(expr, (x, a, b)), timeout=8.0)
    if value is not None:
        value = aux(sp.simplify, value, timeout=4.0, default=value)
    if value is not None and (value is sp.nan or value.has(sp.nan)):
        raise MathInputError(f"This integral diverges: {pt(expr)} blows up inside [{pt(a)}, {pt(b)}], so the area is not finite.")
    closed = value is not None and not value.has(sp.Integral)
    if a.is_finite and b.is_finite and not (closed and value.is_infinite):
        from sympy.calculus.util import continuous_domain
        dom = aux(lambda: continuous_domain(expr, x, sp.Interval(a, b)), timeout=4.0)
        if dom is not None and (sp.Interval.open(a, b) - dom) != sp.S.EmptySet:
            bad = sp.Interval.open(a, b) - dom
            removable = aux(lambda: all(sp.limit(expr, x, p).is_finite for p in bad), default=False) if bad.is_FiniteSet else False
            if not removable:
                raise MathInputError(f"This integral is improper: {pt(expr)} is undefined at {pt(bad)} inside the interval. "
                                     "Split it at that point and check each part.")

    # Independent numerical value (SciPy quad + 30-digit mpmath quad), computed once.
    numeric = aux(V.numeric_integral, expr, x, a, b, timeout=12.0, default=(None, None, None))
    method, ver = "direct", None
    if closed and not value.is_infinite:
        ver = V.verify_definite(value, expr, x, a, b, numeric)
        if not ver["verified"] and ver.get("max_error") is not None:
            steps.add("Independent check failed", f"SymPy's value {pt(value)} disagrees with SciPy quad, so it is discarded and recomputed another way.",
                      rf"{tex(value)} \ne {numeric[0] if numeric[0] is not None else sp.N(numeric[2], 15)}")
            closed = False

    if closed:
        F = None
        try:
            F = antiderivative_with_steps(expr, x, steps)
        except MathInputError:
            F = None
        if F is not None and a.is_finite and b.is_finite:
            Fb, Fa = aux(sp.simplify, F.subs(x, b), default=F.subs(x, b)), aux(sp.simplify, F.subs(x, a), default=F.subs(x, a))
            steps.add(
                "Fundamental Theorem of Calculus",
                f"Evaluate the antiderivative F({x}) = {pt(F)} at the bounds: F({pt(b)}) − F({pt(a)}).",
                rf"\left[{tex(F)}\right]_{{{tex(a)}}}^{{{tex(b)}}} = F({tex(b)}) - F({tex(a)})",
            )
            if Fb.is_finite and Fa.is_finite and aux(lambda: sp.simplify(Fb - Fa - value) == 0, default=False):
                steps.add("Substitute the bounds", f"F({pt(b)}) = {pt(Fb)} and F({pt(a)}) = {pt(Fa)}.",
                          rf"\left({tex(Fb)}\right) - \left({tex(Fa)}\right) = {tex(value)}")
            else:
                steps.add("Handle the discontinuity", "The antiderivative is not continuous on the whole interval, so the value is computed with limits.",
                          f"{head} = {tex(value)}")
        elif F is not None:
            steps.add("Improper integral", "A bound is infinite, so take the limit of F at that bound.", f"{head} = {tex(value)}")
        else:
            steps.add("Evaluate the integral", "SymPy evaluates the definite integral directly.", f"{head} = {tex(value)}")
    else:
        if value is None or value.has(sp.Integral):
            steps.add("No elementary antiderivative", f"SymPy cannot find an antiderivative of {pt(expr)} in closed form, "
                      "so use the properties of definite integrals instead.", head)
        value = None
        # 2. Odd function on a symmetric interval.
        if a.is_finite and b.is_finite and sp.simplify(a + b) == 0 and _is_odd(expr, x):
            cand_ver = V.verify_definite(sp.Integer(0), expr, x, a, b, numeric)
            if cand_ver["verified"] or cand_ver.get("max_error") is None:
                steps.add("Odd-function symmetry", f"f(−{x}) = −f({x}) and the interval [{pt(a)}, {pt(b)}] is symmetric about 0, "
                          "so the areas on each side cancel.",
                          rf"f(-{tex(x)}) = -f({tex(x)}) \Rightarrow \int_{{-{tex(b)}}}^{{{tex(b)}}} f({tex(x)})\,d{tex(x)} = 0")
                value, method, ver = sp.Integer(0), "odd", cand_ver
        # 3. King's property: I = ∫ f(a+b-x) dx, so 2I = ∫ [f(x) + f(a+b-x)] dx.
        if value is None and a.is_finite and b.is_finite:
            reflected = expr.subs(x, a + b - x)
            summed = aux(lambda: sp.simplify(sp.powsimp(sp.together(expr + reflected), force=True)), timeout=6.0)
            if summed is not None and not summed.has(sp.Integral):
                half = aux(lambda: sp.integrate(summed / 2, (x, a, b)), timeout=8.0)
                if half is not None:
                    half = aux(sp.simplify, half, default=half)
                if half is not None and not half.has(sp.Integral) and half.is_finite:
                    cand_ver = V.verify_definite(half, expr, x, a, b, numeric)
                    if cand_ver["verified"]:
                        steps.add("King's Property", "Replacing x by a + b − x does not change a definite integral. "
                                  "Adding the two forms of I often cancels the hard part.",
                                  rf"I = \int_{{a}}^{{b}} f(x)\,dx = \int_{{a}}^{{b}} f(a+b-x)\,dx \;\Rightarrow\; "
                                  rf"2I = \int_{{a}}^{{b}} \left[f(x) + f(a+b-x)\right]dx")
                        steps.add("Reflect the integrand", f"Here a + b = {pt(sp.simplify(a + b))}, so f(a + b − {x}) = {pt(reflected)}.",
                                  rf"f({tex(sp.simplify(a + b - x))}) = {tex(reflected)}")
                        steps.add("Add f(x) and f(a + b − x)", "The two terms combine into a function we can integrate.",
                                  rf"{tex(expr)} + {tex(reflected)} = {tex(summed)}")
                        steps.add("Integrate and halve", "Integrate the simpler sum, then divide by 2.",
                                  rf"I = \frac{{1}}{{2}}\int_{{{tex(a)}}}^{{{tex(b)}}} {tex(summed)}\,d{tex(x)} = {tex(half)}")
                        value, method, ver = half, "king", cand_ver
        # 4. High-precision numerical integration.
        if value is None:
            sq, serr, mq = numeric
            if sq is None and mq is None:
                raise MathInputError("This definite integral could not be evaluated. It may diverge, for example when "
                                     "the function is undefined inside the interval.")
            best = sp.Float(mq, 30) if mq is not None else sp.Float(sq, 17)
            steps.add("Numerical integration", "Compute the integral numerically with SciPy quad and 30-digit adaptive quadrature (mpmath).",
                      rf"{head} \approx {sp.N(best, 20)}")
            exact = _exact_from_numeric(best)
            if exact is not None and V.verify_definite(exact, expr, x, a, b, numeric)["verified"]:
                steps.add("Recognise the exact value", f"The number matches {pt(exact)} to more than 20 digits.",
                          rf"{sp.N(best, 20)} = {tex(exact)}")
                value, method = exact, "numeric_exact"
                ver = V.verify_definite(exact, expr, x, a, b, numeric)
            else:
                value, method = sp.Float(best, 15), "numeric"
                if sq is not None and mq is not None:
                    diff = abs(sq - float(mq))
                    ok = diff <= max(1e-10 * max(1.0, abs(sq)), 10 * (serr or 0))
                    ver = V.result(ok, "SciPy quad + mpmath quad",
                                   f"Numerical result: SciPy quad = {sq:.15g} (error estimate {V.fmt_err(serr)}) and 30-digit mpmath quad agree (diff {V.fmt_err(diff)}); no exact closed form was matched." if ok else
                                   f"SciPy quad ({sq:.15g}) and mpmath quad disagree by {V.fmt_err(diff)}, so the numerical value is uncertain.", diff)
                else:
                    ver = V.result(False, "numerical fallback", "Only one numerical method could evaluate this integral, so it is not independently confirmed.")

    if value is not None and value in (sp.oo, -sp.oo, sp.zoo):
        steps.add("Conclusion", "The integral diverges (its value is infinite).", f"{head} = {tex(value)}")
        ver = checked(V.verify_divergence, expr, x, a, b, 1 if value == sp.oo else -1 if value == -sp.oo else 0)
    if method == "numeric":
        steps.add("Final result", f"≈ {sp.N(value, 15)} (no simpler exact form was found)", rf"{head} \approx {sp.N(value, 15)}")
        return result("Definite integral", head, steps, f"≈ {sp.N(value, 15)}", rf"{head} \approx {sp.N(value, 15)}",
                      value=str(value), _value=value, _method=method, verification=ver)
    steps.add("Final result", f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}")
    return result("Definite integral", head, steps, f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}",
                  value=str(value), _value=value, _method=method, verification=ver)


# ---------------------------------------------------------------------------
# Calculus: limits
# ---------------------------------------------------------------------------

def solve_limit(expr: sp.Expr, x: sp.Symbol, point: sp.Expr, direction: str) -> dict:
    direction = direction if direction in ("+", "-", "+-") else "+-"
    steps = Steps()
    if point.is_infinite:
        direction = "-" if point == sp.oo else "+"
        side = ""
    else:
        side = {"+": "^{+}", "-": "^{-}", "+-": ""}[direction]
    head = rf"\lim_{{{tex(x)} \to {tex(point)}{side}}} {tex(expr)}"
    side_words = {"+": " from the right", "-": " from the left", "+-": ""}[direction] if point.is_finite else ""
    steps.add("Interpret the input", f"Find the limit of {pt(expr)} as {x} approaches {pt(point)}{side_words}.", head)

    num, den = sp.fraction(sp.together(expr))
    if point.is_finite:
        n0 = sp.simplify(num.subs(x, point))
        d0 = sp.simplify(den.subs(x, point))
        if d0 != 0 and d0.is_finite and n0.is_finite:
            direct = sp.simplify(n0 / d0)
            steps.add("Direct substitution", f"Plugging in {x} = {pt(point)} gives a finite value, so the function is continuous there.",
                      f"{tex(expr)}\\Big|_{{{tex(x)}={tex(point)}}} = {tex(direct)}")
        elif n0 == 0 and d0 == 0:
            steps.add("Indeterminate form 0/0", "Direct substitution gives 0/0, which tells us nothing yet.",
                      rf"\frac{{{tex(num)}}}{{{tex(den)}}}\Big|_{{{tex(x)}={tex(point)}}} = \frac{{0}}{{0}}")
            cancelled = sp.cancel(expr)
            cn, cd = sp.fraction(cancelled)
            if cancelled != expr and sp.simplify(cd.subs(x, point)) != 0:
                steps.add("Factor and cancel", "Factor the numerator and denominator and cancel the common factor.",
                          rf"\frac{{{tex(sp.factor(num))}}}{{{tex(sp.factor(den))}}} = {tex(cancelled)}")
                steps.add("Substitute again", f"Now plug in {x} = {pt(point)}.",
                          f"{tex(cancelled)}\\Big|_{{{tex(x)}={tex(point)}}} = {tex(sp.simplify(cancelled.subs(x, point)))}")
            else:
                dn, dd = sp.diff(num, x), sp.diff(den, x)
                steps.add("L'Hôpital's rule", "Differentiate the numerator and denominator separately.",
                          rf"\lim \frac{{{tex(num)}}}{{{tex(den)}}} = \lim \frac{{{tex(dn)}}}{{{tex(dd)}}}")
                n1, d1 = sp.simplify(dn.subs(x, point)), sp.simplify(dd.subs(x, point))
                if d1 != 0 and d1.is_finite:
                    steps.add("Substitute again", f"Now plug in {x} = {pt(point)}.",
                              rf"\frac{{{tex(n1)}}}{{{tex(d1)}}} = {tex(sp.simplify(n1 / d1))}")
        elif d0 == 0 and n0 != 0:
            steps.add("Division by zero", f"The denominator becomes 0 while the numerator is {pt(n0)}, so the function grows without bound near {x} = {pt(point)}. Check each side.",
                      rf"\frac{{{tex(n0)}}}{{0}}")
        else:
            steps.add("Evaluate the limit", "Direct substitution is not defined here, so compute the limit carefully.")
    else:
        if expr.is_rational_function(x) and den.has(x):
            pn, pd = sp.Poly(num, x), sp.Poly(den, x)
            dn, dd = pn.degree(), pd.degree()
            steps.add("Compare degrees", f"Numerator degree = {dn}, denominator degree = {dd}.",
                      rf"\deg({tex(num)}) = {dn},\quad \deg({tex(den)}) = {dd}")
            if dn == dd:
                ratio = sp.simplify(pn.LC() / pd.LC())
                steps.add("Equal degrees", "The limit is the ratio of the leading coefficients.",
                          rf"\frac{{{tex(pn.LC())}}}{{{tex(pd.LC())}}} = {tex(ratio)}")
            elif dn < dd:
                steps.add("Bottom-heavy", "The denominator grows faster, so the fraction goes to 0.", r"\to 0")
            else:
                steps.add("Top-heavy", "The numerator grows faster, so the fraction grows without bound.", r"\to \pm\infty")
        else:
            ln_ = aux(lambda: sp.limit(num, x, point), default=None) if den.has(x) else None
            ld_ = aux(lambda: sp.limit(den, x, point), default=None) if den.has(x) else None
            if ln_ is not None and ld_ is not None and ln_.is_infinite and ld_.is_infinite:
                dn, dd = sp.diff(num, x), sp.diff(den, x)
                steps.add("Indeterminate form ∞/∞", "Both the numerator and the denominator grow without bound.",
                          rf"\frac{{{tex(num)}}}{{{tex(den)}}} \to \frac{{\infty}}{{\infty}}")
                steps.add("L'Hôpital's rule", "Differentiate the numerator and denominator separately.",
                          rf"\lim \frac{{{tex(num)}}}{{{tex(den)}}} = \lim \frac{{{tex(dn)}}}{{{tex(dd)}}}")
            else:
                steps.add("Dominant terms", f"As {x} → {pt(point)}, look at which part of the expression grows fastest.")

    if direction == "+-":
        left = sp.limit(expr, x, point, "-")
        right = sp.limit(expr, x, point, "+")
        if left != right:
            steps.add("Compare one-sided limits", f"Left-hand limit = {pt(left)}, right-hand limit = {pt(right)}.",
                      rf"\lim_{{{tex(x)}\to {tex(point)}^-}} = {tex(left)},\quad \lim_{{{tex(x)}\to {tex(point)}^+}} = {tex(right)}")
            steps.add("Conclusion", "The one-sided limits are different, so the two-sided limit does not exist.",
                      rf"{head}\ \text{{does not exist}}")
            return result("Limit", head, steps, "The limit does not exist (left and right limits differ).",
                          rf"{head}\ \text{{does not exist}}", verification=checked(V.verify_limit, None, expr, x, point, "+-"))
        value = right
    else:
        value = sp.limit(expr, x, point, direction)
    if isinstance(value, sp.AccumBounds):
        steps.add("Conclusion", f"The function keeps oscillating between {pt(value.min)} and {pt(value.max)}, so there is no single limit.")
        return result("Limit", head, steps, "The limit does not exist (the function oscillates).", rf"{head}\ \text{{does not exist}}",
                      verification=V.result(False, "Numerical sequences", "The function oscillates, so no numerical sequence can settle; the result comes from SymPy's bounded-oscillation analysis only."))
    value = sp.simplify(value)
    ver = checked(V.verify_limit, value, expr, x, point, direction)
    steps.add("Final result", f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}")
    return result("Limit", head, steps, f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}", value=str(value), verification=ver)


# ---------------------------------------------------------------------------
# Trigonometry
# ---------------------------------------------------------------------------

def to_sin_cos(expr: sp.Expr) -> sp.Expr:
    return expr.replace(sp.tan, lambda a: sp.sin(a) / sp.cos(a)) \
               .replace(sp.cot, lambda a: sp.cos(a) / sp.sin(a)) \
               .replace(sp.sec, lambda a: 1 / sp.cos(a)) \
               .replace(sp.csc, lambda a: 1 / sp.sin(a))


def half_angle_forms(expr: sp.Expr) -> List[sp.Expr]:
    """Candidates from cos 2u = 1 − 2sin²u and cos 2u = 2cos²u − 1 (power reduction run backwards)."""
    out = []
    cos_atoms = list(expr.atoms(sp.cos))
    if not cos_atoms:
        return out
    for to in (lambda u: 1 - 2 * sp.sin(u) ** 2, lambda u: 2 * sp.cos(u) ** 2 - 1):
        cand = expr.xreplace({c: to(c.args[0] / 2) for c in cos_atoms})
        out += [sp.factor(cand), sp.expand(cand), sp.cancel(cand)]
    return out


def trig_simplify(expr: sp.Expr) -> dict:
    steps = Steps()
    steps.add("Interpret the input", f"Simplify {pt(expr)}.", tex(expr))
    current = expr
    rewritten = to_sin_cos(current)
    if rewritten != current:
        steps.add("Rewrite in sine and cosine", "Use tan = sin/cos, cot = cos/sin, sec = 1/cos, csc = 1/sin.",
                  f"{tex(current)} = {tex(rewritten)}")
        current = rewritten
    combined = sp.together(current)
    if combined != current:
        steps.add("Combine into one fraction", "Put everything over a common denominator.", f"{tex(current)} = {tex(combined)}")
        current = combined
    expanded = sp.expand_trig(current)
    if expanded != current and sp.count_ops(sp.trigsimp(expanded)) <= sp.count_ops(sp.trigsimp(current)):
        steps.add("Expand multiple angles", "Use double/compound-angle identities such as sin(2x) = 2sin(x)cos(x).",
                  f"{tex(current)} = {tex(expanded)}")
        current = expanded
    simplified = sp.trigsimp(current)
    if simplified != current:
        steps.add("Apply trig identities (trigsimp)",
                  "Use identities like sin²x + cos²x = 1, 1 + tan²x = sec²x and cancel common factors.",
                  f"{tex(current)} = {tex(simplified)}")
        current = simplified
    final = sp.simplify(current)
    if sp.count_ops(final) < sp.count_ops(current):
        steps.add("Simplify further", "Tidy the result.", f"{tex(current)} = {tex(final)}")
        current = final
    # Fu's transformation rules catch identities trigsimp misses (2 sin 4x cos 4x = sin 8x, (1 − cos 6x)/2 = sin²3x).
    if current.has(sp.sin, sp.cos, sp.tan, sp.cot, sp.sec, sp.csc):
        fu_form = aux(lambda: min(half_angle_forms(current) + [sp.fu(current)], key=sp.count_ops), timeout=3.0)
        if fu_form is not None and sp.count_ops(fu_form) < sp.count_ops(current) and V.pev_equal(fu_form, current)["verified"]:
            steps.add("Apply double-angle / power-reduction identities",
                      "Use sin 2A = 2 sin A cos A, cos 2A = cos²A − sin²A and sin²A = (1 − cos 2A)/2 to shorten the expression.",
                      f"{tex(current)} = {tex(fu_form)}")
            current = fu_form
    # Real variables: sqrt(x^2) = |x|, (x^3)^(1/3) = x, etc. Accepted only if it is simpler AND PEV agrees on ± x.
    if current.free_symbols and (current.has(sp.Pow) or current.has(sp.log)):
        real_map = {v: sp.Symbol(v.name, real=True) for v in current.free_symbols}
        back = {r: v for v, r in real_map.items()}
        cand = aux(lambda: sp.simplify(sp.refine(current.subs(real_map))).subs(back), timeout=3.0)
        if cand is not None and sp.count_ops(cand) < sp.count_ops(current) and V.pev_equal(cand, current)["verified"]:
            steps.add("Use real variables", "For real numbers √(u²) = |u| (not u), so the square root of a square becomes an absolute value.",
                      f"{tex(current)} = {tex(cand)}")
            current = cand
    if sp.count_ops(expr) < sp.count_ops(current):
        current = expr
        steps.add("Already simple", "The original expression is already in its simplest form.")
    steps.add("Final simplified result", pt(current), f"{tex(expr)} = {tex(current)}")
    return result("Simplify", tex(expr), steps, pt(current), f"{tex(expr)} = {tex(current)}",
                  verification=pev_check(expr, current, "the simplified form and the original"))


def trig_expand(expr: sp.Expr) -> dict:
    steps = Steps()
    steps.add("Interpret the input", f"Expand {pt(expr)} using trig identities.", tex(expr))
    identities = []
    for f in expr.atoms(sp.sin, sp.cos, sp.tan):
        arg = f.args[0]
        if arg.is_Add:
            identities.append((f, "compound-angle identity",
                               {sp.sin: r"\sin(A+B) = \sin A\cos B + \cos A\sin B",
                                sp.cos: r"\cos(A+B) = \cos A\cos B - \sin A\sin B",
                                sp.tan: r"\tan(A+B) = \frac{\tan A + \tan B}{1 - \tan A\tan B}"}[f.func]))
        elif arg.is_Mul and arg.args[0].is_Integer and abs(arg.args[0]) >= 2:
            n = abs(arg.args[0])
            name = "double-angle identity" if n == 2 else f"multiple-angle identity (n = {n})"
            formula = {sp.sin: r"\sin 2A = 2\sin A\cos A", sp.cos: r"\cos 2A = \cos^2 A - \sin^2 A",
                       sp.tan: r"\tan 2A = \frac{2\tan A}{1-\tan^2 A}"}[f.func] if n == 2 else \
                      f"{tex(f)} = {tex(sp.expand_trig(f))}"
            identities.append((f, name, formula))
    for f, name, formula in identities:
        steps.add(f"Use the {name}", f"Applies to {pt(f)}.", formula)
    expanded = sp.expand_trig(expr)
    if expanded == expr:
        steps.add("Nothing to expand", "There are no compound or multiple angles in this expression.")
    else:
        steps.add("Expand with expand_trig", "Replace each compound/multiple angle with its identity.", f"{tex(expr)} = {tex(expanded)}")
    multiplied = sp.expand(expanded)
    if multiplied != expanded:
        steps.add("Multiply out", "Expand the products algebraically.", f"{tex(expanded)} = {tex(multiplied)}")
        expanded = multiplied
    steps.add("Final expanded result", pt(expanded), f"{tex(expr)} = {tex(expanded)}")
    return result("Expand", tex(expr), steps, pt(expanded), f"{tex(expr)} = {tex(expanded)}",
                  verification=pev_check(expr, expanded, "the expanded form and the original"))


def numeric_roots_in(f_expr: sp.Expr, x: sp.Symbol, lo: float, hi: float, samples: int = 400) -> List[float]:
    f = sp.lambdify(x, f_expr, modules=["math", "mpmath", "sympy"])
    return find_roots(f, lo, hi, samples)


def trig_solve(eq: sp.Eq, x: sp.Symbol) -> dict:
    steps = Steps()
    head = f"{tex(eq.lhs)} = {tex(eq.rhs)}"
    steps.add("Interpret the input", f"Solve {pt(eq.lhs)} = {pt(eq.rhs)} for {x}.", head)
    expr = eq.lhs - eq.rhs
    if eq.rhs != 0:
        steps.add("Move everything to one side", "Subtract the right side from both sides.", f"{tex(expr)} = 0")
    simplified = sp.trigsimp(expr)
    if simplified != expr:
        steps.add("Simplify with trig identities", "Use trigsimp to rewrite the left side.", f"{tex(simplified)} = 0")
        expr = simplified
    factored = sp.factor(expr)
    if factored != expr and factored.is_Mul and sum(1 for f in factored.args if f.has(x)) >= 2:
        steps.add("Factor", "Each factor can be set equal to zero separately.", f"{tex(factored)} = 0")
        for fac in factored.args:
            if fac.has(x):
                steps.add("Set a factor to zero", f"{pt(fac)} = 0", f"{tex(fac)} = 0")
    if x not in expr.free_symbols:
        if sp.simplify(expr) == 0:
            steps.add("Identity", f"The equation is true for every {x}.")
            return result("Solve trig equation", head, steps, f"True for all real {x}", rf"{tex(x)} \in \mathbb{{R}}")
        raise MathInputError(f"The equation does not contain {x}. Check the variable.")

    general = aux(lambda: sp.solveset(expr, x, sp.S.Reals), timeout=8.0)
    principal = aux(lambda: sp.solveset(expr, x, sp.Interval.Ropen(0, 2 * sp.pi)), timeout=8.0)
    if general is None or principal is None or isinstance(general, sp.ConditionSet) or isinstance(principal, sp.ConditionSet):
        period = aux(lambda: sp.periodicity(expr, x), default=None)
        lo, hi, where = (0.0, float(sp.N(period)), "one period [0, " + pt(period) + ")") if period is not None and period.is_number \
            else (-50.0, 50.0, "[−50, 50]")
        roots = aux(V.numeric_real_roots, expr, x, lo, hi, timeout=10.0, default=[]) or []
        if not roots:
            raise MathInputError(f"SymPy could not solve this equation and no real solutions were found numerically in {where}.")
        nums = ", ".join(f"{r:.10g}" for r in roots)
        steps.add("Numerical fallback (SciPy brentq)", f"There is no exact formula, so real roots in {where} are bracketed by sign changes "
                  "and refined with scipy.optimize.brentq.", rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.10g}" for r in roots))
        kept, rejected, worst = V.filter_roots(eq.lhs, eq.rhs, x, [sp.Float(r, 17) for r in roots])
        steps.add("Check", f"|LHS − RHS| < 1e-8 at every root (max {V.fmt_err(worst)}).",
                  ",\\ ".join(rf"\left|{tex(expr.subs(x, sp.Float(r, 8)))}\right| \approx 0" for r in roots[:3]))
        ver = V.result(bool(kept) and not rejected, "SciPy brentq + substitution",
                       f"Verified numerically: scipy.optimize.brentq root(s) satisfy |LHS − RHS| < 1e-8 (max {V.fmt_err(worst)})", worst)
        return result("Solve trig equation", head, steps, f"{x} ≈ {nums}" + (" in " + where if period is not None else ""),
                      rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.10g}" for r in roots), solutions=[str(r) for r in roots], verification=ver)
    if general == sp.S.EmptySet:
        steps.add("No real solution", "The equation has no real solutions (for example, sin and cos are always between −1 and 1).",
                  r"\varnothing")
        return result("Solve trig equation", head, steps, "No real solutions", r"\text{No real solutions}")
    steps.add("General solution", "All real solutions (n is any integer).", rf"{tex(x)} \in {tex(general).replace('n_{1}', 'n').replace('n_{2}', 'n')}")
    if isinstance(principal, sp.FiniteSet):
        sols = sorted(principal, key=lambda s: float(sp.N(s)))
        sol_tex = ",\\ ".join(tex(s) for s in sols)
        sol_txt = ", ".join(pt(s) for s in sols)
        approx = ", ".join(f"{float(sp.N(s)):.4f}" for s in sols)
        steps.add("Solutions in one period [0, 2π)", f"{x} = {sol_txt}  (≈ {approx})", rf"{tex(x)} = {sol_tex}")
        for s in sols:
            val = sp.simplify(eq.lhs.subs(x, s) - eq.rhs.subs(x, s))
            if val == 0:
                steps.add(f"Check {x} = {pt(s)}", "Substituting back makes both sides equal.",
                          rf"{tex(eq.lhs.subs(x, s))} = {tex(eq.rhs.subs(x, s))}")
                if steps.full:
                    break
        kept, rejected, worst = V.filter_roots(eq.lhs, eq.rhs, x, sols)
        n_extra = sp.Symbol("n", integer=True)
        gen_ok = True
        if isinstance(general, sp.Union) or isinstance(general, sp.ImageSet):
            for part in (general.args if isinstance(general, sp.Union) else [general]):
                if isinstance(part, sp.ImageSet):
                    lam = part.lamda
                    for k in (-2, 3):
                        member = lam(k)
                        ok_k, _, _ = V.check_root(eq.lhs, eq.rhs, x, member)
                        gen_ok = gen_ok and ok_k
        ver = V.result(not rejected and gen_ok, "Substitution",
                       f"Verified: each solution in [0, 2π) and sample members of the general solution (n = −2, 3) satisfy LHS − RHS = 0 (max residual {V.fmt_err(worst)})"
                       if not rejected and gen_ok else "A listed solution failed substitution into the equation.", worst)
        return result("Solve trig equation", head, steps, f"{x} = {sol_txt} in [0, 2π)",
                      rf"{tex(x)} = {sol_tex}\quad \text{{in }} [0, 2\pi)",
                      general_latex=rf"{tex(x)} \in {tex(general)}", solutions=[str(s) for s in sols], verification=ver)
    steps.add("Final result", "", rf"{tex(x)} \in {tex(general)}")
    return result("Solve trig equation", head, steps, pt(general), rf"{tex(x)} \in {tex(general)}")


# ---------------------------------------------------------------------------
# Algebra
# ---------------------------------------------------------------------------

def verify_solutions(eq: sp.Eq, x: sp.Symbol, sols, steps: Steps) -> None:
    for s in list(sols)[:6]:
        diff = sp.simplify(eq.lhs.subs(x, s) - eq.rhs.subs(x, s))
        if diff == 0:
            shown = sp.Symbol(r"\left(" + tex(s) + r"\right)")
            lhs_val, rhs_val = sp.simplify(eq.lhs.subs(x, s)), sp.simplify(eq.rhs.subs(x, s))
            steps.add(f"Check {x} = {pt(s)}", "Substitute back into the original equation: both sides match.",
                      rf"{tex(eq.lhs.subs(x, shown))} = {tex(lhs_val)} = {tex(rhs_val)}\ \checkmark" if eq.rhs.has(x) else
                      rf"{tex(eq.lhs.subs(x, shown))} = {tex(lhs_val)}\ \checkmark")


def _excluded_values(eq: sp.Eq, x: sp.Symbol) -> list:
    out = []
    for side in (eq.lhs, eq.rhs):
        for d in {sp.fraction(sp.together(t))[1] for t in sp.Add.make_args(side)}:
            if d.has(x):
                out += [r for r in (aux(lambda: sp.solve(d, x), default=[]) or []) if r not in out]
    return out


def identity_result(eq: sp.Eq, x: sp.Symbol, head: str, steps: Steps) -> dict:
    excluded = _excluded_values(eq, x)
    if excluded:
        ex = ", ".join(pt(e) for e in excluded)
        steps.add("Identity (with excluded values)", f"Both sides are equal wherever they are defined, so every {x} works except {x} = {ex}, "
                  "which makes a denominator zero.", rf"{tex(x)} \in \mathbb{{R}} \setminus \{{{', '.join(tex(e) for e in excluded)}\}}")
        ans_t, ans_l = f"All {x} except {x} = {ex}", rf"{tex(x)} \in \mathbb{{R}} \setminus \{{{', '.join(tex(e) for e in excluded)}\}}"
    else:
        steps.add("Identity", "Both sides are always equal, so every value is a solution.")
        ans_t, ans_l = f"All values of {x}", rf"{tex(x)} \in \mathbb{{C}}"
    return result("Solve equation", head, steps, ans_t, ans_l, verification=pev_check(eq.lhs, eq.rhs, "the left and right sides"))


def no_solution_check(eq: sp.Eq, constant: sp.Expr) -> dict:
    """'No solution' is confirmed when LHS − RHS equals a non-zero constant at random points."""
    if constant.free_symbols or constant == 0:
        return V.result(False, "PEV", "Could not confirm that the equation has no solution.")
    v = pev_check(eq.lhs - eq.rhs, constant, "LHS − RHS and the non-zero constant " + pt(constant))
    if v["verified"]:
        v["details"] += ", so LHS − RHS is never 0"
    return v


def _is_real_number(r) -> bool:
    try:
        return abs(complex(sp.N(r, 20)).imag) < 1e-12
    except (TypeError, ValueError):
        return False


def algebra_solve(eq: sp.Eq, var: Optional[str]) -> dict:
    steps = Steps()
    expr = eq.lhs - eq.rhs
    x = parse_variable(var, expr)
    head = f"{tex(eq.lhs)} = {tex(eq.rhs)}"
    steps.add("Interpret the input", f"Solve {pt(eq.lhs)} = {pt(eq.rhs)} for {x}.", head)
    if x not in expr.free_symbols:
        if sp.simplify(expr) == 0:
            return identity_result(eq, x, head, steps)
        if not expr.free_symbols:
            steps.add("Contradiction", f"Moving everything to one side leaves {pt(expr)} = 0, which is never true.", f"{tex(expr)} = 0")
            return result("Solve equation", head, steps, "No solution", r"\text{No solution}", verification=no_solution_check(eq, expr))
        raise MathInputError(f"The equation does not contain the variable {x}.")

    num, den = sp.fraction(sp.together(expr))
    excluded = []
    if den.has(x):
        excluded = [s for s in sp.solve(den, x)]
        steps.add("Clear the fractions", f"Multiply both sides by the denominator {pt(den)} (it cannot be 0).",
                  f"{tex(sp.expand(num))} = 0")
    standard = sp.expand(num)
    if eq.rhs != 0 and not den.has(x):
        steps.add("Move every term to one side", "Subtract the right side from both sides and collect like terms.",
                  f"{tex(standard)} = 0")

    if standard.is_polynomial(x):
        poly = sp.Poly(standard, x)
        degree = poly.degree()
        if degree <= 0:
            if standard == 0:
                return identity_result(eq, x, head, steps)
            steps.add("Contradiction", f"The equation simplifies to {pt(standard)} = 0, which is never true" +
                      (f" (and {x} = {', '.join(pt(e) for e in excluded)} is not allowed because it makes a denominator zero)." if excluded else "."))
            return result("Solve equation", head, steps, "No solution", r"\text{No solution}", verification=no_solution_check(eq, standard))
        if degree == 1:
            a, b = poly.all_coeffs()
            steps.add("Identify a linear equation", f"It has the form a·{x} + b = 0 with a = {pt(a)}, b = {pt(b)}.",
                      rf"{tex(a)}{tex(x)} + \left({tex(b)}\right) = 0")
            steps.add("Isolate the variable term", f"Subtract {pt(b)} from both sides.", rf"{tex(a * x)} = {tex(-b)}")
            sol = sp.simplify(-b / a)
            steps.add("Divide by the coefficient", f"Divide both sides by {pt(a)}.", rf"{tex(x)} = \frac{{{tex(-b)}}}{{{tex(a)}}} = {tex(sol)}")
            sols = [sol]
        elif degree == 2:
            a, b, c = poly.all_coeffs()
            steps.add("Identify a quadratic equation", f"Standard form a{x}² + b{x} + c = 0 with a = {pt(a)}, b = {pt(b)}, c = {pt(c)}.",
                      rf"a = {tex(a)},\quad b = {tex(b)},\quad c = {tex(c)}")
            D = sp.simplify(b**2 - 4 * a * c)
            steps.add("Compute the discriminant", f"D = b² − 4ac = {pt(D)}.",
                      rf"D = b^2 - 4ac = \left({tex(b)}\right)^2 - 4\left({tex(a)}\right)\left({tex(c)}\right) = {tex(D)}")
            if D.is_number:
                if D > 0:
                    nature = "D > 0, so there are two different real roots."
                elif D == 0:
                    nature = "D = 0, so there is one repeated real root."
                else:
                    nature = "D < 0, so there are two complex (non-real) roots."
                steps.add("Nature of the roots", nature)
            steps.add("Apply the quadratic formula", f"{x} = (−b ± √D) / (2a)",
                      rf"{tex(x)} = \frac{{-b \pm \sqrt{{D}}}}{{2a}} = \frac{{{tex(-b)} \pm \sqrt{{{tex(D)}}}}}{{{tex(2 * a)}}}")
            sols = [sp.simplify((-b + sp.sqrt(D)) / (2 * a)), sp.simplify((-b - sp.sqrt(D)) / (2 * a))]
            sols = list(dict.fromkeys(sols))
            steps.add("Simplify the roots", ", ".join(f"{x} = {pt(s)}{approx_text(s)}" for s in sols),
                      ",\\quad ".join(f"{tex(x)} = {tex(s)}" for s in sols))
            fact = sp.factor(standard)
            if fact != standard:
                steps.add("Factored form", "The roots give the factored form of the quadratic.", f"{tex(fact)} = 0")
            vx = sp.simplify(-b / (2 * a))
            vy = sp.simplify(poly.as_expr().subs(x, vx))
            steps.add("Vertex of the parabola", f"Vertex at ({pt(vx)}, {pt(vy)}) — the turning point of y = {pt(standard)}.",
                      rf"\left({tex(vx)},\ {tex(vy)}\right)")
        else:
            steps.add(f"Identify a degree-{degree} polynomial", f"A polynomial of degree {degree} has {degree} roots (counting repeats and complex roots).",
                      f"{tex(standard)} = 0")
            fact = sp.factor(standard)
            if fact != standard:
                steps.add("Factor the polynomial", "Look for common factors and rational roots (Rational Root Theorem), then factor.",
                          f"{tex(fact)} = 0")
                for fac in sp.Mul.make_args(fact):
                    base = fac.as_base_exp()[0]
                    if base.has(x):
                        steps.add("Set each factor to zero", f"{pt(base)} = 0", f"{tex(base)} = 0")
                        if steps.full:
                            break
            root_map = sp.roots(poly)
            if sum(root_map.values()) == degree:
                sols = list(root_map.keys())
            else:
                sols = list(sp.solve(standard, x))
            if not sols:
                sols = [r for r in sp.Poly(standard, x).nroots()]
                steps.add("Numeric roots", "No exact formula is practical, so the roots are found numerically.")
            if any(s.has(sp.CRootOf) for s in sols):
                steps.add("No exact radical formula", "These roots cannot be written with square/cube roots, so they are given as decimals.")
                sols = [sp.N(s, 10) if s.has(sp.CRootOf) else s for s in sols]
            sols = sorted(sols, key=lambda s: (0 if s.is_real else 1, float(sp.re(sp.N(s))), float(sp.im(sp.N(s)))))
            steps.add("Roots", ", ".join(f"{x} = {pt(s)}{approx_text(s)}" for s in sols),
                      ",\\quad ".join(f"{tex(x)} = {tex(s)}" for s in sols))
    else:
        steps.add("Solve", "This is not a polynomial equation, so SymPy's general solver is used.")
        sols, candidates = [], []
        try:
            if expr.has(sp.Abs):
                xr = sp.Symbol(x.name, real=True)
                steps.add("Split the absolute value", "|u| = c means u = c or u = −c, so solve over the real numbers.")
                sols = [s_.subs(xr, x) for s_ in sp.solve(sp.Eq(eq.lhs.subs(x, xr), eq.rhs.subs(x, xr)), xr)]
            else:
                sols = list(aux(lambda: sp.solve(sp.Eq(eq.lhs, eq.rhs), x), timeout=8.0, default=[]) or [])
                # Unchecked candidates (e.g. from squaring both sides) are tested independently below.
                candidates = list(aux(lambda: sp.solve(sp.Eq(eq.lhs, eq.rhs), x, check=False), timeout=8.0, default=[]) or [])
                # Radical equations: square away the roots to get every candidate, then let the checker reject extras.
                from sympy.solvers.solvers import unrad
                ur = aux(lambda: unrad(sp.together(expr), x), timeout=6.0)
                if ur and not ur[1]:
                    poly_cands = aux(lambda: sp.solve(ur[0], x), timeout=6.0, default=[]) or []
                    if poly_cands:
                        steps.add("Remove the radicals", "Isolate the root and square both sides. Squaring can add extra roots, so every candidate is checked afterwards.",
                                  f"{tex(sp.expand(ur[0]))} = 0")
                        candidates += [c for c in poly_cands if c not in candidates]
        except (NotImplementedError, ValueError, TypeError):
            sols = []
        extra = [c for c in candidates if all(aux(lambda: sp.simplify(c - s_) != 0, default=True) for s_ in sols)]
        rejected_extra = []
        if extra:
            kept_extra, rejected_extra, _ = V.filter_roots(eq.lhs, eq.rhs, x, extra)
            nonreal = [r for r, _ in rejected_extra if not _is_real_number(r)]
            rejected_extra = [(r, why) for r, why in rejected_extra if _is_real_number(r)]
            if nonreal:
                steps.add("Discard non-real candidates", f"{len(nonreal)} candidate(s) from the general solver are complex numbers, so they are not real solutions.")
            if eq.lhs.has(sp.Pow) or eq.rhs.has(sp.Pow):
                steps.add("Candidate roots", "Removing roots/logs (for example squaring both sides) can create extra candidates, so every candidate is checked.",
                          ",\\quad ".join(f"{tex(x)} = {tex(c)}" for c in list(sols) + extra))
            for r, why in rejected_extra:
                steps.add(f"Reject extraneous root {x} = {pt(r)}", f"Substituting {x} = {pt(r)} into the original equation gives {why}, so it is not a solution.",
                          rf"{tex(eq.lhs.subs(x, r))} \ne {tex(eq.rhs.subs(x, r))}")
            sols += kept_extra
        # Lambert W has two real branches: SymPy returns W_0 only, so also try W_{-1}.
        for s_ in list(sols):
            for w in s_.atoms(sp.LambertW):
                if len(w.args) == 1:
                    alt = s_.xreplace({w: sp.LambertW(w.args[0], -1)})
                    if alt != s_ and abs(complex(sp.N(alt)).imag) < 1e-12 and all(sp.N(alt - t) != 0 for t in sols):
                        ok, _, _ = V.check_root(eq.lhs, eq.rhs, x, alt, real_only=True)
                        if ok:
                            steps.add("Second Lambert W branch", "W(z) has two real branches for −1/e < z < 0, so W₋₁ gives another root.",
                                      f"{tex(x)} = {tex(alt)}")
                            sols.append(alt)
        if not sols:
            roots = aux(V.numeric_real_roots, expr, x, -50.0, 50.0, timeout=10.0, default=[]) or []
            if not roots:
                raise MathInputError("No solution could be found for this equation, symbolically or numerically in [−50, 50].")
            steps.add("Numerical fallback (SciPy brentq)", "SymPy has no exact formula, so real roots are bracketed by sign changes on [−50, 50] "
                      "and refined with scipy.optimize.brentq.", rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.10g}" for r in roots))
            sols = [sp.Integer(int(r)) if float(r).is_integer() else sp.Float(r, 15) for r in roots]
        elif not expr.has(sp.Abs):
            # Completeness check: a numerical scan must not find real roots that the symbolic solver missed.
            roots = aux(V.numeric_real_roots, expr, x, -50.0, 50.0, timeout=8.0, default=[]) or []
            known = []
            for s_ in sols:
                try:
                    c = complex(sp.N(s_, 20))
                    if abs(c.imag) < 1e-9:
                        known.append(c.real)
                except (TypeError, ValueError):
                    pass
            missing = [r for r in roots if all(abs(r - k) > 1e-6 * max(1, abs(r)) for k in known)]
            if missing and len(roots) <= 30:
                steps.add("Completeness check (SciPy brentq)", "A sign-change scan of [−50, 50] found real root(s) that the symbolic solver missed; "
                          "they are added and verified like the others.", rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.10g}" for r in missing))
                sols += [sp.Integer(int(r)) if float(r).is_integer() else sp.Float(r, 15) for r in missing]
    if excluded:
        kept = [s for s in sols if all(sp.simplify(s - e) != 0 for e in excluded)]
        if len(kept) != len(sols):
            steps.add("Reject excluded values", f"{x} cannot make the denominator zero ({', '.join(pt(e) for e in excluded)}).")
        sols = kept
    # Independent check: substitute every root into LHS − RHS (symbolically and at 40-digit precision).
    sols, rejected, worst = V.filter_roots(eq.lhs, eq.rhs, x, sols)
    pre_rejected = locals().get("rejected_extra") or []
    for r, why in rejected:
        steps.add(f"Reject extraneous root {x} = {pt(r)}", f"Substituting it back gives {why}.")
    verify_solutions(eq, x, sols, steps)
    if not sols:
        steps.add("Final result", "No solution.")
        return result("Solve equation", head, steps, "No solution", r"\text{No solution}",
                      verification=V.result(bool(rejected), "Substitution", "Every candidate failed substitution into the original equation." if rejected
                                            else "No candidate roots were found to check."))
    try:
        sols = sorted(sols, key=lambda s_: (0 if abs(complex(sp.N(s_)).imag) < 1e-12 else 1, complex(sp.N(s_)).real, complex(sp.N(s_)).imag))
    except (TypeError, ValueError):
        pass
    symbolic = [s for s in sols if s.free_symbols]
    numeric_only = any(s.has(sp.Float) for s in sols)
    shown_rej = [(r, w) for r, w in pre_rejected + rejected if _is_real_number(r)]
    rej_txt = ("; rejected extraneous " + ", ".join(f"{x} = {pt(r)}" for r, _ in shown_rej)) if shown_rej else ""
    if symbolic:
        ver = V.result(False, "Substitution", "Some roots contain parameters, so they could not be checked numerically.")
    elif numeric_only:
        how = "found by scipy.optimize.brentq" if "brentq" in str(steps.items) else "(numerical roots)"
        ver = V.result(True, "Numerical substitution", f"Verified numerically: |LHS − RHS| < 1e-8 at every root {how} (max {V.fmt_err(worst)}){rej_txt}", worst)
    else:
        ver = V.result(True, "Substitution", f"Verified: every root substituted into LHS − RHS gives 0 (max residual {V.fmt_err(worst)}){rej_txt}", worst)
    ans_txt = ", ".join(f"{x} = {pt(s)}" if not s.has(sp.Float) else f"{x} ≈ {pt(sp.N(s, 10))}" for s in sols)
    ans_tex = ",\\quad ".join(f"{tex(x)} = {tex(s)}" if not s.has(sp.Float) else rf"{tex(x)} \approx {tex(sp.N(s, 10))}" for s in sols)
    steps.add("Final result", ans_txt, ans_tex)
    return result("Solve equation", head, steps, ans_txt, ans_tex, solutions=[str(s) for s in sols], verification=ver)


def algebra_factor(expr: sp.Expr) -> dict:
    steps = Steps()
    steps.add("Interpret the input", f"Factor {pt(expr)}.", tex(expr))
    expanded = sp.expand(expr)
    if expanded != expr:
        steps.add("Expand to standard form", "Multiply everything out and collect like terms.", f"{tex(expr)} = {tex(expanded)}")
    common = sp.factor_terms(expanded)
    if common != expanded:
        steps.add("Take out the greatest common factor", "Pull out what every term shares.", f"{tex(expanded)} = {tex(common)}")
    factored = sp.factor(expanded)
    if factored != common:
        hint = "Factor the remaining polynomial (difference of squares, trinomial patterns, grouping or rational roots)."
        steps.add("Factor the remaining part", hint, f"{tex(common)} = {tex(factored)}")
    if factored == expanded:
        steps.add("Irreducible", "It cannot be factored further over the rational numbers.")
    check = sp.expand(factored) - expanded
    if check == 0:
        steps.add("Check by expanding", "Multiplying the factors gives back the original expression.", f"{tex(factored)} = {tex(expanded)}")
    steps.add("Final factored form", pt(factored), f"{tex(expr)} = {tex(factored)}")
    return result("Factor", tex(expr), steps, pt(factored), f"{tex(expr)} = {tex(factored)}",
                  verification=pev_check(expr, factored, "the factored form and the original"))


def algebra_system(text: str) -> dict:
    lines = split_list(text)
    if len(lines) < 2:
        raise MathInputError("Enter at least two equations, one per line or separated by semicolons (;).")
    if len(lines) > 6:
        raise MathInputError("Please enter at most 6 equations.")
    eqs = [parse_equation(line) for line in lines]
    exprs = [sp.expand(e.lhs - e.rhs) for e in eqs]
    symbols = sorted(set().union(*[e.free_symbols for e in exprs]), key=lambda s: s.name)
    if not symbols:
        raise MathInputError("The equations do not contain any variables.")
    steps = Steps()
    head = r"\begin{cases}" + r"\\ ".join(f"{tex(e.lhs)} = {tex(e.rhs)}" for e in eqs) + r"\end{cases}"
    steps.add("Interpret the system", f"{len(eqs)} equations in the unknowns {', '.join(s.name for s in symbols)}.", head)
    linear = all(sp.Poly(e, *symbols).total_degree() <= 1 for e in exprs if e.is_polynomial(*symbols)) and \
        all(e.is_polynomial(*symbols) for e in exprs)
    if linear:
        A, B = sp.linear_eq_to_matrix(exprs, symbols)
        X = sp.Matrix(symbols)
        steps.add("Write in matrix form A·X = B", "Collect the coefficients of each unknown.",
                  f"{tex(A)}{tex(X)} = {tex(B)}")
        if A.shape[0] == A.shape[1]:
            det = A.det()
            steps.add("Determinant of A", "If det(A) ≠ 0 there is exactly one solution." if det != 0 else
                      "det(A) = 0, so there are either no solutions or infinitely many.", rf"\det(A) = {tex(det)}")
        aug = A.row_join(B)
        rref, _ = aug.rref()
        steps.add("Row reduce (Gaussian elimination)", "Use row operations on the augmented matrix [A | B] to reach reduced row echelon form.",
                  rf"{tex(aug)} \sim {tex(rref)}")
        solset = sp.linsolve((A, B), *symbols)
        if solset == sp.S.EmptySet:
            steps.add("Inconsistent system", "A row reads 0 = nonzero, so the system has no solution.")
            return result("System of equations", head, steps, "No solution", r"\text{No solution}")
        sol = list(solset)[0]
        pairs = list(zip(symbols, sol))
        free = [s for s, v in pairs if v == s]
        if free or any(v.free_symbols for _, v in pairs):
            steps.add("Infinitely many solutions", "Some variables are free parameters.")
    else:
        steps.add("Nonlinear system", "Solve one equation for a variable and substitute into the others (SymPy's solve).")
        found = sp.solve(exprs, symbols, dict=True)
        if not found:
            steps.add("No solution", "The equations have no common solution.")
            return result("System of equations", head, steps, "No solution", r"\text{No solution}")
        sols_tex, sols_txt = [], []
        for i, s in enumerate(found, 1):
            t = ",\\ ".join(f"{tex(k)} = {tex(s[k])}" for k in symbols if k in s)
            sols_txt.append("(" + ", ".join(f"{k} = {pt(s[k])}" for k in symbols if k in s) + ")")
            sols_tex.append(r"\left(" + t + r"\right)")
            steps.add(f"Solution {i}", sols_txt[-1], t)
        steps.add("Final result", "; ".join(sols_txt), r",\quad ".join(sols_tex))
        return result("System of equations", head, steps, "; ".join(sols_txt), r",\quad ".join(sols_tex),
                      verification=checked(V.verify_system_solution, exprs, found))
    for s, v in pairs:
        if v == s:
            steps.add(f"Value of {s}", f"{s} is a free variable: it can be any number.", rf"{tex(s)} \in \mathbb{{R}}")
        else:
            steps.add(f"Value of {s}", f"{s} = {pt(v)}", f"{tex(s)} = {tex(v)}")
    subs = dict(pairs)
    pairs = [(s, v) for s, v in pairs if v != s] or pairs
    if all(sp.simplify(e.subs(subs)) == 0 for e in exprs):
        steps.add("Check", "Substituting the values into every equation makes both sides equal.",
                  r"\begin{cases}" + r"\\ ".join(f"{tex(e.lhs.subs(subs))} = {tex(e.rhs.subs(subs))}" for e in eqs) + r"\end{cases}")
    ans_txt = ", ".join(f"{s} = {pt(v)}" for s, v in pairs)
    ans_tex = ",\\quad ".join(f"{tex(s)} = {tex(v)}" for s, v in pairs)
    steps.add("Final result", ans_txt, ans_tex)
    if all(not v.free_symbols for _, v in pairs) and len(pairs) == len(symbols):
        ver = checked(V.verify_linear_system, A, B, sp.Matrix([v for _, v in pairs]))
    else:
        ver = V.result(False, "Substitution", "The system has infinitely many solutions (free parameters), so there is no single point to check numerically.")
    return result("System of equations", head, steps, ans_txt, ans_tex, verification=ver)


# ---------------------------------------------------------------------------
# Grapher
# ---------------------------------------------------------------------------

def safe_value(f: Callable, xv: float) -> Optional[float]:
    try:
        y = f(xv)
        if isinstance(y, (complex, mpmath.mpc)):
            if abs(complex(y).imag) > 1e-9:
                return None
            y = complex(y).real
        y = float(y)
        if math.isfinite(y):
            return y
    except (ValueError, ZeroDivisionError, OverflowError, TypeError, ArithmeticError):
        return None
    return None


def crosses_pole(f: Callable, a: float, b: float, fa: float, fb: float) -> bool:
    """A sign change between a and b is a pole (not a root) when |f| grows as the bracket shrinks."""
    start = max(abs(fa), abs(fb))
    for _ in range(45):
        m = 0.5 * (a + b)
        fm = safe_value(f, m)
        if fm is None:
            return True
        if fm == 0:
            return False
        if (fm < 0) == (fa < 0):
            a, fa = m, fm
        else:
            b, fb = m, fm
    return min(abs(fa), abs(fb)) > 100 * max(start, 1.0)


def find_roots(f: Callable, lo: float, hi: float, samples: int = 1200) -> List[float]:
    """Find real roots of f in [lo, hi] by sign changes and touching points."""
    xs = [lo + (hi - lo) * i / samples for i in range(samples + 1)]
    ys = [safe_value(f, xv) for xv in xs]
    finite = [abs(y) for y in ys if y is not None]
    scale = max(1.0, sorted(finite)[len(finite) // 2] if finite else 1.0)
    if finite and max(finite) < 1e-12:
        return []  # identically zero (only floating-point noise): there are no isolated roots
    tol_x = (hi - lo) * 1e-6
    roots: List[float] = []

    def add(r: float):
        if lo - tol_x <= r <= hi + tol_x and all(abs(r - q) > tol_x * 10 for q in roots):
            roots.append(r)

    for i in range(samples):
        y0, y1 = ys[i], ys[i + 1]
        if y0 is None or y1 is None:
            continue
        if y0 == 0:
            add(xs[i])
        elif y0 * y1 < 0:
            a, b, fa = xs[i], xs[i + 1], y0
            for _ in range(80):
                m = (a + b) / 2
                fm = safe_value(f, m)
                if fm is None:
                    break
                if fa * fm <= 0:
                    b = m
                else:
                    a, fa = m, fm
            m = (a + b) / 2
            fm = safe_value(f, m)
            if fm is not None and abs(fm) < 1e-6 * scale:
                add(m)
    if ys[-1] == 0:
        add(xs[-1])
    # Touching roots such as x^2 at 0 (no sign change).
    for i in range(1, samples):
        y_prev, y, y_next = ys[i - 1], ys[i], ys[i + 1]
        if None in (y_prev, y, y_next):
            continue
        if abs(y) <= abs(y_prev) and abs(y) <= abs(y_next) and abs(y) < 1e-2 * scale and y_prev * y_next > 0:
            a, b = xs[i - 1], xs[i + 1]
            g = lambda t: abs(safe_value(f, t) if safe_value(f, t) is not None else 1e300)
            phi = (math.sqrt(5) - 1) / 2
            c, d = b - phi * (b - a), a + phi * (b - a)
            for _ in range(100):
                if g(c) < g(d):
                    b = d
                else:
                    a = c
                c, d = b - phi * (b - a), a + phi * (b - a)
            m = (a + b) / 2
            if g(m) < 1e-9 * scale:
                add(m)
    return sorted(round(r, 8) + 0.0 for r in roots)


def clean_function_text(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^(y|f\s*\(\s*x\s*\)|[a-z]\s*\(\s*x\s*\))\s*=", "", t, flags=re.IGNORECASE)
    return t.strip()


def graph_functions(text: str, xmin: float, xmax: float, points: int, shade: Optional[List[float]] = None) -> dict:
    items = split_list(text)
    if not items:
        raise MathInputError("Type at least one function of x, for example sin(x) + x^2.")
    if len(items) > 6:
        raise MathInputError("Please plot at most 6 functions at a time.")
    if not (math.isfinite(xmin) and math.isfinite(xmax)) or xmin >= xmax:
        raise MathInputError("The x-range is invalid: x min must be smaller than x max.")
    if xmax - xmin > 1e6:
        raise MathInputError("The x-range is too wide. Please keep it under 1,000,000.")
    points = max(200, min(int(points or 800), 2000))
    x = sp.Symbol("x")
    traces, steps = [], Steps(limit=60)
    all_y: List[float] = []
    for raw in items:
        expr = parse_math(clean_function_text(raw), "function")
        extra = expr.free_symbols - {x}
        if extra:
            raise MathInputError(f"\"{raw}\" uses {', '.join(sorted(s.name for s in extra))}. The grapher only supports the variable x.")
        f = sp.lambdify(x, expr, modules=["math", "mpmath", "sympy"])
        xs = [xmin + (xmax - xmin) * i / (points - 1) for i in range(points)]
        ys = [safe_value(f, xv) for xv in xs]
        finite = sorted(y for y in ys if y is not None)
        if finite:
            lo_q, hi_q = finite[int(len(finite) * 0.05)], finite[int(len(finite) * 0.95) - 1 if len(finite) > 1 else 0]
            span = max(hi_q - lo_q, 1.0)
            limit = 25 * span + max(abs(lo_q), abs(hi_q))
            # Break the line at vertical asymptotes (huge jumps with a sign change).
            checked_poles = 0
            for i in range(1, len(ys)):
                a, b = ys[i - 1], ys[i]
                if a is None or b is None or a * b >= 0:
                    continue
                pole = abs(a - b) > 2 * limit
                if not pole and checked_poles < 200:
                    checked_poles += 1
                    pole = crosses_pole(f, xs[i - 1], xs[i], a, b)
                if pole:
                    ys[i - 1] = None if abs(a) > abs(b) else ys[i - 1]
                    ys[i] = None if abs(b) >= abs(a) else ys[i]
            ys = [None if (y is not None and abs(y) > 10 * limit) else y for y in ys]
            all_y.extend(y for y in ys if y is not None and lo_q - 3 * span <= y <= hi_q + 3 * span)
        roots = find_roots(f, xmin, xmax)
        y0 = safe_value(f, 0.0) if xmin <= 0 <= xmax else None
        exact_roots = []
        if expr.is_polynomial(x) and sp.degree(expr, x) > 0:
            try:
                exact_roots = [r for r in sp.real_roots(sp.Poly(expr, x)) if xmin <= float(r) <= xmax]
                exact_roots = list(dict.fromkeys(exact_roots))
            except Exception:
                exact_roots = []
        label = pt(expr)
        steps.add(f"Function: y = {label}", "Parsed and sampled across the visible x-range.", f"y = {tex(expr)}")
        if y0 is not None:
            steps.add("y-intercept", f"Set x = 0: y = {y0:.6g}. Point (0, {y0:.6g}).", rf"f(0) = {tex(sp.nsimplify(y0, rational=False) if abs(y0 - round(y0)) < 1e-12 else sp.Float(y0, 6))}")
        if roots:
            shown = roots[:12]
            rt_txt = ", ".join(f"{r:.6g}" for r in shown) + (" …" if len(roots) > 12 else "")
            if exact_roots:
                rt_tex = ",\\ ".join(tex(r) for r in exact_roots[:12])
            else:
                rt_tex = ",\\ ".join(f"{r:.6g}" for r in shown)
            steps.add("Roots (x-intercepts)", f"f(x) = 0 at x ≈ {rt_txt} in the visible range.", rf"x = {rt_tex}")
        else:
            steps.add("Roots (x-intercepts)", "The graph does not cross the x-axis in the visible range.")
        traces.append({
            "label": label,
            "latex": tex(expr),
            "x": xs,
            "y": ys,
            "roots": roots,
            "y_intercept": y0,
        })
    shade_trace = None
    if shade and traces and len(shade) == 2:
        lo, hi = max(min(shade), xmin), min(max(shade), xmax)
        if lo < hi:
            f0 = sp.lambdify(x, parse_math(clean_function_text(items[0]), "function"), modules=["math", "mpmath", "sympy"])
            sx = [lo + (hi - lo) * i / 300 for i in range(301)]
            shade_trace = {"x": sx, "y": [safe_value(f0, v) for v in sx]}
    if all_y:
        ylo, yhi = min(all_y), max(all_y)
        pad = max((yhi - ylo) * 0.1, 0.5)
        y_range = [ylo - pad, yhi + pad]
    else:
        y_range = [-10, 10]
    return {"ok": True, "title": "Graph", "traces": traces, "y_range": y_range, "steps": steps.items, "shade": shade_trace}


# ---------------------------------------------------------------------------
# Visual editor input: LaTeX (from MathLive) to SymPy-readable text
# ---------------------------------------------------------------------------

LATEX_FUNCTIONS = {
    "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "coth", "sech", "csch",
    "arcsin", "arccos", "arctan", "arcsec", "arccsc", "arccot", "ln", "log", "exp",
}
LATEX_GREEK = {"alpha", "beta", "gamma", "delta", "theta", "phi", "varphi", "omega", "mu", "sigma", "tau", "lambda"}
LATEX_SPACES = {",", ";", ":", "!", " ", "quad", "qquad", "thinspace", "medspace", "thickspace", "enspace", "displaystyle"}
LATEX_WRAPPERS = {"mathrm", "text", "textrm", "mathit", "textit", "mathbf", "boldsymbol", "mathsf", "operatorname"}
LATEX_SIMPLE = {
    "cdot": "*", "times": "*", "ast": "*", "div": "/", "pi": " pi ", "infty": " oo ",
    "exponentialE": " E ", "differentialD": " d ", "imaginaryI": " I ", "lbrace": "(", "rbrace": ")",
    "lparen": "(", "rparen": ")", "%": "/100", "{": "(", "}": ")",
}
LATEX_UNSUPPORTED = {"le", "ge", "leq", "geq", "lt", "gt", "neq", "ne", "approx", "pm", "mp", "sum", "prod", "partial", "nabla"}


class LatexReader:
    """A small recursive reader that turns MathLive LaTeX into plain math text."""

    def __init__(self, source: str):
        self.s = source
        self.i = 0
        self.out: List[str] = []
        self.abs_open = 0

    # -- low level helpers --
    def _skip_spaces(self) -> None:
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def _read_command_name(self) -> str:
        self.i += 1  # skip the backslash
        if self.i >= len(self.s):
            return ""
        if self.s[self.i].isalpha():
            start = self.i
            while self.i < len(self.s) and self.s[self.i].isalpha():
                self.i += 1
            return self.s[start:self.i]
        self.i += 1
        return self.s[self.i - 1]

    def _read_braced_raw(self) -> str:
        """Read a {...} group (self.i points at '{') and return its raw inside."""
        depth, start = 0, self.i
        while self.i < len(self.s):
            ch = self.s[self.i]
            if ch == "\\":
                self.i += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return self.s[start + 1:self.i - 1]
            self.i += 1
        raise MathInputError("A '{' in the math editor is never closed.")

    def read_arg(self) -> str:
        """Read one argument: a {group}, a single command, or a single character."""
        self._skip_spaces()
        if self.i >= len(self.s):
            raise MathInputError("Something is missing at the end of the expression (an empty box or exponent).")
        ch = self.s[self.i]
        if ch == "{":
            return latex_to_text(self._read_braced_raw())
        if ch == "\\":
            sub = LatexReader(self.s)
            sub.i = self.i
            sub._command(sub._read_command_name())
            self.i = sub.i
            return "".join(sub.out)
        self.i += 1
        return ch

    def _read_function_argument(self) -> str:
        """Read the argument after a function name: \\left(...\\right), (...) or one token."""
        self._skip_spaces()
        rest = self.s[self.i:]
        if rest.startswith("\\left(") or rest.startswith("\\mleft("):
            depth, j = 0, self.i
            while j < len(self.s):
                if self.s.startswith("\\left", j) or self.s.startswith("\\mleft", j):
                    depth += 1
                elif self.s.startswith("\\right", j) or self.s.startswith("\\mright", j):
                    depth -= 1
                    if depth == 0:
                        inner_start = self.s.index("(", self.i) + 1
                        close = self.s.index(")", j)
                        text = latex_to_text(self.s[inner_start:j])
                        self.i = close + 1
                        return text
                j += 1
            raise MathInputError("A bracket in the math editor is never closed.")
        if rest.startswith("("):
            depth = 0
            for j in range(self.i, len(self.s)):
                depth += self.s[j] == "("
                depth -= self.s[j] == ")"
                if depth == 0:
                    text = latex_to_text(self.s[self.i + 1:j])
                    self.i = j + 1
                    return text
            raise MathInputError("A '(' is never closed.")
        return self.read_arg()

    def _abs_bar(self) -> None:
        prev = "".join(self.out).rstrip()
        opening = not prev or prev[-1] in "+-*/^(,=" or self.abs_open == 0
        if opening:
            self.out.append("Abs(")
            self.abs_open += 1
        else:
            self.out.append(")")
            self.abs_open -= 1

    def _delimiter(self, side: str) -> None:
        self._skip_spaces()
        if self.i >= len(self.s):
            return
        ch = self.s[self.i]
        if ch == "\\":
            name = self._read_command_name()
            if name in ("vert", "lvert", "rvert", "|"):
                ch = "|"
            elif name in ("{", "lbrace"):
                ch = "("
            elif name in ("}", "rbrace"):
                ch = ")"
            else:
                ch = ""
        else:
            self.i += 1
        if ch == "|":
            if side == "left":
                self.out.append("Abs(")
                self.abs_open += 1
            else:
                self.out.append(")")
                self.abs_open -= 1
        elif ch in "([":
            self.out.append("(")
        elif ch in ")]":
            self.out.append(")")

    def _command(self, name: str) -> None:
        if name in ("frac", "dfrac", "tfrac", "cfrac"):
            top, bottom = self.read_arg(), self.read_arg()
            self.out.append(f"(({top})/({bottom}))")
        elif name == "sqrt":
            self._skip_spaces()
            if self.i < len(self.s) and self.s[self.i] == "[":
                end = self.s.index("]", self.i)
                index = latex_to_text(self.s[self.i + 1:end])
                self.i = end + 1
                self.out.append(f"(({self.read_arg()})^(1/({index})))")
            else:
                self.out.append(f"sqrt({self.read_arg()})")
        elif name in LATEX_FUNCTIONS:
            self._skip_spaces()
            if name == "log" and self.i < len(self.s) and self.s[self.i] == "_":
                self.i += 1
                base = self.read_arg()
                self.out.append(f" (1/log({base}))*log ")
            else:
                fname = {"arcsin": "asin", "arccos": "acos", "arctan": "atan"}.get(name, name)
                if self.i < len(self.s) and self.s[self.i] == "^":
                    # sin^2(x) means (sin(x))^2
                    self.i += 1
                    power = self.read_arg()
                    self.out.append(f"({fname}({self._read_function_argument()}))^({power})")
                else:
                    self.out.append(f" {fname} ")
        elif name in LATEX_GREEK:
            self.out.append(f" {name} ")
        elif name in LATEX_WRAPPERS:
            self._skip_spaces()
            if self.i < len(self.s) and self.s[self.i] == "{":
                inner = self._read_braced_raw()
                self.out.append(f" {inner} " if name == "operatorname" else latex_to_text(inner))
        elif name in LATEX_SPACES:
            self.out.append(" ")
        elif name in LATEX_SIMPLE:
            self.out.append(LATEX_SIMPLE[name])
        elif name in ("left", "mleft", "bigl", "Bigl", "big", "Big"):
            self._delimiter("left")
        elif name in ("right", "mright", "bigr", "Bigr"):
            self._delimiter("right")
        elif name in ("vert", "lvert", "rvert", "|"):
            self._abs_bar()
        elif name in ("begin", "end"):
            self._skip_spaces()
            if self.i < len(self.s) and self.s[self.i] == "{":
                self._read_braced_raw()
        elif name == "\\":
            self.out.append(";")
        elif name == "placeholder":
            raise MathInputError("Fill in every empty box in the math editor first.")
        elif name in ("degree", "circ"):
            self.out.append("*(pi/180)")
        elif name in ("to", "rightarrow", "longrightarrow"):
            raise MathInputError("An arrow (→) only works inside a limit. Use the lim button.")
        elif name in ("int", "lim"):
            raise MathInputError("Put the integral or limit at the start of the problem.")
        elif name in LATEX_UNSUPPORTED:
            raise MathInputError(f"The symbol \\{name} is not supported yet. Try an equation with '=' instead.")
        else:
            raise MathInputError(f"The math editor symbol \\{name} is not supported.")

    def run(self) -> str:
        while self.i < len(self.s):
            ch = self.s[self.i]
            if ch == "\\":
                self._command(self._read_command_name())
            elif ch == "{":
                self.out.append(f"({latex_to_text(self._read_braced_raw())})")
            elif ch == "^":
                self.i += 1
                self.out.append(f"^({self.read_arg()})")
            elif ch == "_":
                raise MathInputError("Subscripts such as x_1 are not supported. Use plain letters like a, b, x, y.")
            elif ch == "|":
                self.i += 1
                self._abs_bar()
            elif ch in "&~":
                self.i += 1
                self.out.append(" ")
            else:
                self.i += 1
                self.out.append(ch)
        if self.abs_open > 0:
            raise MathInputError("An absolute value bar | is never closed.")
        return "".join(self.out)


def latex_to_text(latex: str) -> str:
    latex = re.sub(r"\^\{?\\circ\}?", r"\\degree ", latex)
    text = LatexReader(latex).run()
    return re.sub(r"\s+", " ", text).strip()


def looks_like_latex(text: str) -> bool:
    return "\\" in text or "{" in text


# ---------------------------------------------------------------------------
# Problem detection (integral / derivative / limit / system / equation / expression)
# ---------------------------------------------------------------------------

DIFF_D = r"(?:\\mathrm\{d\}|\\differentialD|\\operatorname\{d\}|d)"


def _balanced_group(s: str, start: int) -> (str, int):
    """Return (inside, end_index) for the {...} or single token at s[start]."""
    while start < len(s) and s[start].isspace():
        start += 1
    if start >= len(s):
        return "", start
    if s[start] == "{":
        depth = 0
        for j in range(start, len(s)):
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
                if depth == 0:
                    return s[start + 1:j], j + 1
        raise MathInputError("A '{' in the math editor is never closed.")
    if s[start] == "\\":
        m = re.match(r"\\[A-Za-z]+|\\.", s[start:])
        return m.group(0), start + len(m.group(0))
    return s[start], start + 1


def _is_empty_slot(raw: str) -> bool:
    return not raw.strip() or bool(re.fullmatch(r"\s*\\placeholder\{\s*\}\s*", raw))


def detect_latex_structure(s: str) -> dict:
    s = s.strip()
    m = re.match(r"\\int(?:\\limits)?", s)
    if m:
        pos, lower, upper = m.end(), None, None
        for _ in range(2):
            rest = s[pos:].lstrip()
            pos = len(s) - len(rest)
            if rest.startswith("_"):
                lower, pos = _balanced_group(s, pos + 1)
            elif rest.startswith("^"):
                upper, pos = _balanced_group(s, pos + 1)
        body = s[pos:]
        var = "x"
        dm = re.search(r"(?:\\[,;:!]|\s)*" + DIFF_D + r"\s*([A-Za-z])\s*$", body)
        if dm:
            var, body = dm.group(1), body[:dm.start()]
        if body.strip().startswith("\\left(") and body.strip().endswith("\\right)"):
            body = body.strip()[6:-7]
        empty_lo = lower is None or _is_empty_slot(lower)
        empty_hi = upper is None or _is_empty_slot(upper)
        if empty_lo != empty_hi:
            raise MathInputError("A definite integral needs both a lower and an upper limit.")
        if empty_lo:
            return {"kind": "integral", "body": body, "var": var}
        return {"kind": "definite", "body": body, "var": var,
                "lower": latex_to_text(lower), "upper": latex_to_text(upper)}
    m = re.match(r"\\[dt]?frac\{\s*" + DIFF_D + r"\s*(?:\^\{?(\d+)\}?)?\s*\}\{\s*" + DIFF_D + r"\s*([A-Za-z])\s*(?:\^\{?\d+\}?)?\s*\}", s)
    if m:
        body = s[m.end():].strip()
        if body.startswith("\\left(") and body.endswith("\\right)"):
            body = body[6:-7]
        return {"kind": "derivative", "body": body, "var": m.group(2), "order": int(m.group(1) or 1)}
    m = re.match(r"\\lim(?:\\limits)?\s*_", s)
    if m:
        sub, pos = _balanced_group(s, m.end())
        lm = re.match(r"\s*([A-Za-z])\s*(?:\\to|\\rightarrow|\\longrightarrow|->)\s*(.+?)\s*$", sub)
        if not lm or _is_empty_slot(lm.group(2)):
            raise MathInputError("Fill in where the variable approaches, for example x → 0.")
        point, direction = lm.group(2), "+-"
        dm = re.search(r"\^\{?\s*([+-])\s*\}?\s*$", point)
        if dm:
            direction, point = dm.group(1), point[:dm.start()]
        return {"kind": "limit", "body": s[pos:], "var": lm.group(1),
                "point": latex_to_text(point), "direction": direction}
    return {"kind": None, "body": s}


def detect_text_structure(s: str) -> dict:
    s = s.strip()
    m = re.match(r"^d(?:\^(\d+))?\s*/\s*d(theta|phi|alpha|beta|[a-z])(?:\^\d+)?\s*(.+)$", s, flags=re.IGNORECASE)
    if m:
        return {"kind": "derivative", "body": m.group(3), "var": m.group(2), "order": int(m.group(1) or 1)}
    m = re.match(r"^(?:integrate|integral|int|∫)\s*(.+)$", s, flags=re.IGNORECASE)
    if m:
        body, lower, upper = m.group(1).strip(), None, None
        fm = re.search(r"\s+from\s+(\S+)\s+to\s+(\S+)\s*$", body, flags=re.IGNORECASE)
        if fm:
            lower, upper, body = fm.group(1), fm.group(2), body[:fm.start()]
        var = "x"
        dm = re.search(r"\s*\bd(theta|phi|alpha|beta|[a-z])\s*$", body)
        if dm:
            var, body = dm.group(1), body[:dm.start()]
        if lower is not None:
            return {"kind": "definite", "body": body, "var": var, "lower": lower, "upper": upper}
        return {"kind": "integral", "body": body, "var": var}
    m = re.match(r"^lim(?:it)?\s*\(?\s*([a-z])\s*(?:->|→|to)\s*([^\s)]+?)([+-])?\s*\)?\s+(.+)$", s, flags=re.IGNORECASE)
    if m:
        point, sign = m.group(2), m.group(3)
        if point in ("-", "+"):
            raise MathInputError("Write the limit point, for example lim x->0 sin(x)/x.")
        return {"kind": "limit", "body": m.group(4), "var": m.group(1), "point": point, "direction": sign or "+-"}
    return {"kind": None, "body": s}


def split_top_level(text: str) -> List[str]:
    parts, depth, current = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch in ";\n" and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


TRIG_FUNCS = (sp.sin, sp.cos, sp.tan, sp.sec, sp.csc, sp.cot)


def has_trig(expr: sp.Basic) -> bool:
    return any(expr.has(f) for f in TRIG_FUNCS)


# ---------------------------------------------------------------------------
# Wolfram-style cards: alternate forms, key properties, graph spec
# ---------------------------------------------------------------------------

AUX_EXECUTOR = ThreadPoolExecutor(max_workers=8)


AUX_STRAGGLERS: List = []      # side computations that timed out but are still burning CPU in their thread
AUX_STRAGGLER_LIMIT = 2         # above this, optional extras (alternate forms, property cards) are skipped


def aux_busy() -> bool:
    """True while earlier timed-out side computations are still running (threads cannot be killed)."""
    AUX_STRAGGLERS[:] = [f for f in AUX_STRAGGLERS if not f.done()]
    return len(AUX_STRAGGLERS) >= AUX_STRAGGLER_LIMIT


def aux(func: Callable, *args, timeout: float = 4.0, default=None, optional: bool = False):
    """Run a side computation with its own short time limit; failures return default.
    optional=True marks a nice-to-have extra that is skipped while the CPU is still busy with stragglers,
    so a slow host (Render's 0.1 CPU) never piles up runaway SymPy work across requests."""
    if optional and aux_busy():
        return default
    future = AUX_EXECUTOR.submit(func, *args)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout:
        AUX_STRAGGLERS.append(future)
        return default
    except Exception:
        return default


def checked(func: Callable, *args, timeout: float = 10.0) -> dict:
    """Run an independent verification with its own time limit; a timeout or crash counts as unverified."""
    v = aux(func, *args, timeout=timeout)
    if isinstance(v, dict) and "verified" in v:
        return v
    return V.result(False, "timeout", "The independent check did not finish in time, so this answer is not marked as verified.")


def pev_check(original: sp.Expr, answer: sp.Expr, what: str = "the answer and the original expression") -> dict:
    v = checked(V.pev_equal, original, answer, None, V.N_POINTS, V.TOL, 20260, True, what)
    if v["verified"]:
        n = v["details"].split(" at ")[1].split(" random")[0] if " at " in v["details"] else str(V.N_POINTS)
        v["details"] = f"Verified via {v['method']}: {what} agree at {n} random points (max error {V.fmt_err(v['max_error'])})"
    return v


def form(label: str, expr) -> dict:
    return {"label": label, "latex": tex(expr), "text": pt(expr)}


def alternate_forms(expr: sp.Expr, x: Optional[sp.Symbol]) -> List[dict]:
    forms, seen = [], {sp.srepr(expr)}

    def add(label: str, value):
        if value is None:
            return
        key = sp.srepr(value)
        if key not in seen and len(forms) < 6:
            seen.add(key)
            forms.append(form(label, value))

    if not expr.free_symbols:
        add("Exact value", aux(sp.nsimplify, expr, optional=True) if expr.is_Float else aux(sp.simplify, expr, optional=True))
        num = sp.N(expr, 12)
        if num.is_number and not expr.is_Integer:
            forms.append({"label": "Decimal", "latex": tex(num), "text": str(num)})
        return forms
    add("Simplified", aux(sp.simplify, expr, optional=True))
    add("Expanded", aux(sp.expand, expr, optional=True))
    add("Factored", aux(sp.factor, expr, optional=True))
    if x is not None and expr.is_rational_function(x) and sp.fraction(sp.together(expr))[1].has(x):
        add("Partial fractions", aux(sp.apart, expr, x, optional=True))
        add("Single fraction", aux(sp.together, expr, optional=True))
    if has_trig(expr):
        add("Trig identities applied", aux(sp.trigsimp, expr, optional=True))
        add("Multiple angles expanded", aux(sp.expand_trig, expr, optional=True))
    return forms


def equation_forms(eq: sp.Eq) -> List[dict]:
    expr = eq.lhs - eq.rhs
    forms = []
    std = aux(sp.expand, expr, optional=True)
    if std is not None:
        forms.append({"label": "Standard form", "latex": f"{tex(std)} = 0", "text": f"{pt(std)} = 0"})
    fac = aux(sp.factor, std if std is not None else expr, optional=True)
    if fac is not None and std is not None and fac != std:
        forms.append({"label": "Factored form", "latex": f"{tex(fac)} = 0", "text": f"{pt(fac)} = 0"})
    simp_l, simp_r = aux(sp.simplify, eq.lhs, optional=True), aux(sp.simplify, eq.rhs, optional=True)
    if simp_l is not None and simp_r is not None and (simp_l != eq.lhs or simp_r != eq.rhs):
        forms.append({"label": "Simplified", "latex": f"{tex(simp_l)} = {tex(simp_r)}", "text": f"{pt(simp_l)} = {pt(simp_r)}"})
    return forms


def real_roots_property(f: sp.Expr, x: sp.Symbol) -> dict:
    zero = aux(lambda: V.pev_equal(f, sp.Integer(0), [x], n=8)["verified"], timeout=2.0, optional=True)
    if zero:
        return {"label": "Real roots", "latex": rf"\text{{every real }} {tex(x)}", "text": "every real x (the expression is identically 0)"}
    sols = aux(lambda: sp.solveset(f, x, sp.S.Reals), timeout=4.0, optional=True)
    if isinstance(sols, sp.FiniteSet) and len(sols) <= 10:
        items = sorted(sols, key=lambda s: float(sp.N(s)))
        if not items:
            return {"label": "Real roots", "latex": r"\text{none}", "text": "none"}
        approx = ", ".join(f"{float(sp.N(s)):.6g}" for s in items)
        return {"label": "Real roots", "latex": f"{tex(x)} = " + ",\\ ".join(tex(s) for s in items),
                "text": f"{x} ≈ {approx}"}
    if sols == sp.S.EmptySet:
        return {"label": "Real roots", "latex": r"\text{none}", "text": "none"}
    if isinstance(sols, (sp.Union, sp.ImageSet)):
        return {"label": "Real roots", "latex": rf"{tex(x)} \in {tex(sols)}", "text": "periodic family of roots (n is any integer)"}
    fn = sp.lambdify(x, f, modules=["math", "mpmath", "sympy"])
    roots = find_roots(fn, -10.0, 10.0)
    if not roots:
        return {"label": "Real roots (in −10 ≤ x ≤ 10)", "latex": r"\text{none found}", "text": "none found"}
    shown = roots[:10]
    return {"label": "Real roots (numeric, −10 ≤ x ≤ 10)",
            "latex": rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.6g}" for r in shown),
            "text": ", ".join(f"{r:.6g}" for r in shown)}


def key_properties(f: sp.Expr, x: Optional[sp.Symbol], label: str = "f", integral: bool = True) -> List[dict]:
    props: List[dict] = []
    if x is None or x not in f.free_symbols:
        if not f.free_symbols:
            val = sp.N(f, 12)
            props.append({"label": "Value", "latex": tex(f), "text": pt(f)})
            if val.is_number:
                props.append({"label": "Decimal", "latex": tex(val), "text": str(val)})
                if f.is_Rational:
                    props.append({"label": "Type", "latex": r"\text{rational number}", "text": "rational number"})
        return props
    props.append({"label": f"Function {label}({x})", "latex": f"{label}({tex(x)}) = {tex(f)}", "text": pt(f)})
    others = sorted(f.free_symbols - {x}, key=lambda s: s.name)
    if not others:
        roots = aux(real_roots_property, f, x, timeout=6.0, optional=True)
        if roots:
            props.append(roots)
        y0 = aux(lambda: sp.simplify(f.subs(x, 0)), optional=True)
        if y0 is not None and y0.is_finite and y0.is_real:
            props.append({"label": "y-intercept", "latex": rf"\left(0,\ {tex(y0)}\right)", "text": f"(0, {pt(y0)})"})
        else:
            props.append({"label": "y-intercept", "latex": r"\text{none (undefined at } x = 0)", "text": "none"})
    d = aux(lambda: sp.simplify(sp.diff(f, x)), optional=True)
    if d is not None:
        props.append({"label": "First derivative", "latex": rf"{label}'({tex(x)}) = {tex(d)}", "text": pt(d)})
    F = aux(lambda: sp.integrate(f, x), timeout=5.0, optional=True) if integral else None
    if F is None:
        pass  # not asked for, or it did not finish in time: say nothing rather than guess
    elif F.has(sp.Integral):
        props.append({"label": "Indefinite integral", "latex": r"\text{no elementary antiderivative}", "text": "no elementary antiderivative"})
    else:
        Fs = aux(sp.simplify, F, optional=True) or F
        props.append({"label": "Indefinite integral", "latex": rf"\int {tex(f)}\,d{tex(x)} = {tex(Fs)} + C", "text": f"{pt(Fs)} + C"})
    if others:
        props.append({"label": "Other symbols", "latex": ",\\ ".join(tex(s) for s in others),
                      "text": "treated as constants"})
    return props


def graph_spec(exprs: List[sp.Expr], labels: List[str], x: Optional[sp.Symbol], center: List[float] = None,
               shade: Optional[List[float]] = None) -> Optional[dict]:
    if x is None:
        return None
    gx = sp.Symbol("x")
    functions, names = [], []
    for e, name in zip(exprs, labels):
        if e is None or e.has(sp.I) or e.has(sp.Integral) or e.has(sp.Piecewise):
            continue
        e = e.subs(x, gx)
        if e.free_symbols - {gx}:
            continue
        functions.append(pt(e))
        names.append(name)
    if not functions:
        return None
    xmin, xmax = -10.0, 10.0
    if any(has_trig(e) for e in exprs if e is not None):
        xmin, xmax = -2 * math.pi, 2 * math.pi
    pts = [c for c in (center or []) if c is not None and math.isfinite(c)]
    if pts:
        lo, hi = min(pts), max(pts)
        if shade:
            pad = max((hi - lo) * 0.5, 2.0)
            xmin, xmax = lo - pad, hi + pad
        else:
            xmin, xmax = min(xmin, lo - 2.0), max(xmax, hi + 2.0)
    return {"functions": functions, "labels": names, "xmin": round(xmin, 4), "xmax": round(xmax, 4), "shade": shade}


def real_numbers(values) -> List[float]:
    out = []
    for v in values or []:
        try:
            n = complex(sp.N(v))
            if abs(n.imag) < 1e-9:
                out.append(n.real)
        except (TypeError, ValueError):
            pass
    return out


# ---------------------------------------------------------------------------
# Unified solver used by the main MATHEMATICA AI input
# ---------------------------------------------------------------------------

MODES = {"auto", "solve", "simplify", "factor", "expand", "derivative", "integral", "limit", "graph", "evaluate"}

KIND_LABELS = {
    "derivative": "Derivative", "integral": "Indefinite integral", "definite": "Definite integral",
    "limit": "Limit", "system": "System of equations", "equation": "Equation", "trig_equation": "Trigonometric equation",
    "simplify": "Simplification", "factor": "Factorization", "expand": "Expansion", "evaluate": "Arithmetic",
    "graph": "Plot", "partial": "Partial derivative", "extrema": "Maxima & minima", "series": "Series",
}


def parse_body(body: str, is_latex: bool) -> str:
    text = latex_to_text(body) if is_latex else body
    if not text.strip():
        raise MathInputError("Type a math problem first, or pick a sample.")
    return text


def solve_problem(raw: str, fmt: str, mode: str, variable: Optional[str]) -> dict:
    raw = (raw or "").strip()
    if not raw:
        raise MathInputError("Type a math problem first, or pick a sample.")
    if len(raw) > 2000:
        raise MathInputError("That input is too long.")
    mode = mode if mode in MODES else "auto"
    is_latex = fmt == "latex" or (fmt != "text" and looks_like_latex(raw))
    structure = detect_latex_structure(raw) if is_latex else detect_text_structure(raw)
    input_latex = raw if is_latex else None

    kind = structure["kind"]
    if kind is None and mode in ("derivative", "integral"):
        kind = mode
        structure.setdefault("var", variable or "")
    if kind is None and mode == "limit":
        raise MathInputError("Use the lim button (or type: lim x->0 sin(x)/x) to say where the variable approaches.")

    # --- calculus problems with an explicit structure ---
    if kind in ("derivative", "integral", "definite", "limit"):
        expr = parse_math(parse_body(structure["body"], is_latex), "expression")
        x = parse_variable(structure.get("var") or variable, expr)
        center, shade = [], None
        if kind == "derivative":
            out = solve_derivative(expr, x, int(structure.get("order", 1)))
            rx = sp.Symbol(x.name, real=True)
            res = sp.diff(expr.subs(x, rx), rx, int(structure.get("order", 1))).subs(rx, x)
            res = aux(sp.simplify, res) or res
            out["verification"] = checked(V.verify_derivative, res, expr, x, int(structure.get("order", 1)))
            forms = alternate_forms(res, x)
            label = f"Derivative of {pt(expr)} with respect to {x}" + (f" (order {structure.get('order')})" if structure.get("order", 1) > 1 else "")
            graph = graph_spec([expr, res], [f"f({x}) = {pt(expr)}", f"f'({x}) = {pt(res)}"], x)
        elif kind == "integral":
            out = solve_indefinite(expr, x)
            res = out.pop("_F", None)
            forms = alternate_forms(res, x) if res is not None else []
            label = f"Indefinite integral of {pt(expr)} with respect to {x}"
            graph = graph_spec([expr, res], [f"f({x}) = {pt(expr)}", f"F({x}) = {pt(res)}"], x)
        elif kind == "definite":
            a, b = parse_point(structure["lower"], "lower limit"), parse_point(structure["upper"], "upper limit")
            out = solve_definite(expr, x, a, b)
            value = out.pop("_value")
            elementary = out.pop("_method", "direct") == "direct"
            forms = alternate_forms(value, None)
            label = f"Definite integral of {pt(expr)} from {pt(a)} to {pt(b)}"
            lo = float(a) if a.is_finite else None
            hi = float(b) if b.is_finite else None
            center = [v for v in (lo, hi) if v is not None]
            shade = [lo if lo is not None else -1e6, hi if hi is not None else 1e6]
            graph = graph_spec([expr], [f"f({x}) = {pt(expr)}"], x, center, shade)
        else:
            point = parse_point(structure["point"], "limit point")
            out = solve_limit(expr, x, point, structure.get("direction", "+-"))
            forms = alternate_forms(expr, x)
            label = f"Limit of {pt(expr)} as {x} → {pt(point)}"
            center = [float(point)] if point.is_finite else []
            graph = graph_spec([expr], [f"f({x}) = {pt(expr)}"], x, center)
        # The antiderivative card only adds information for an elementary definite integral; for derivatives and
        # limits it is unrelated, and for indefinite integrals it repeats the answer (and costs a second integrate()).
        props = key_properties(expr, x, integral=kind == "definite" and elementary)
        return build_card_response(kind, out, input_latex, label, forms, graph, props)

    # --- plain bodies: systems, equations, expressions, plots ---
    body_text = parse_body(raw, is_latex)
    parts = split_top_level(body_text)
    if not any("=" in p for p in parts) and (mode == "graph" or len(parts) > 1):
        return solve_graph_mode(parts, input_latex)
    if len(parts) > 1:
        out = algebra_system(";".join(parts))
        eqs = [parse_equation(p) for p in parts]
        symbols = sorted(set().union(*[(e.lhs - e.rhs).free_symbols for e in eqs]), key=lambda s: s.name)
        forms = [{"label": f"Equation {i}", "latex": f"{tex(sp.expand(e.lhs - e.rhs))} = 0",
                  "text": f"{pt(sp.expand(e.lhs - e.rhs))} = 0"} for i, e in enumerate(eqs, 1)]
        graph = None
        if [s.name for s in symbols] == ["x", "y"]:
            y = sp.Symbol("y")
            curves, names = [], []
            for e in eqs:
                for branch in (aux(lambda: sp.solve(e, y)) or [])[:2]:
                    curves.append(branch)
                    names.append(f"{pt(e.lhs)} = {pt(e.rhs)}")
            graph = graph_spec(curves, names, sp.Symbol("x"))
        linear = all(sp.Poly(sp.expand(e.lhs - e.rhs), *symbols).total_degree() <= 1 for e in eqs) if symbols else False
        props = [
            {"label": "Unknowns", "latex": ",\\ ".join(tex(s) for s in symbols), "text": ", ".join(s.name for s in symbols)},
            {"label": "Type", "latex": r"\text{linear}" if linear else r"\text{nonlinear}", "text": "linear" if linear else "nonlinear"},
            {"label": "Equations", "latex": str(len(eqs)), "text": str(len(eqs))},
        ]
        return build_card_response("system", out, input_latex, f"System of {len(eqs)} equations", forms, graph, props)

    text = parts[0]
    if "=" in text or mode == "solve":
        eq = parse_equation(text)
        expr = eq.lhs - eq.rhs
        x = parse_variable(variable, expr)
        trig = has_trig(expr)
        out = trig_solve(eq, x) if trig and x in expr.free_symbols else algebra_solve(eq, variable)
        sols = []
        for item in out.get("solutions", []):
            try:
                sols.append(sp.sympify(item))
            except (sp.SympifyError, TypeError, SyntaxError):
                pass
        graph_exprs, names = ([eq.lhs, eq.rhs], [f"y = {pt(eq.lhs)}", f"y = {pt(eq.rhs)}"]) if eq.rhs.has(x) or eq.rhs != 0 else ([eq.lhs], [f"y = {pt(eq.lhs)}"])
        graph = graph_spec(graph_exprs, names, x, real_numbers(sols))
        forms = equation_forms(eq)
        props = key_properties(sp.expand(expr), x, "g")
        if props:
            props[0]["label"] = f"Left side − right side, g({x})"
        return build_card_response("trig_equation" if trig else "equation", out, input_latex,
                                   f"Solve {pt(eq.lhs)} = {pt(eq.rhs)} for {x}", forms, graph, props)

    expr = parse_math(text, "expression")
    x = parse_variable(variable, expr) if expr.free_symbols else None
    if not expr.free_symbols or mode == "evaluate":
        out = evaluate_numeric(text)
        return build_card_response("evaluate", out, input_latex, f"Evaluate {pt(parse_math(text, 'expression', evaluate=False)).replace('*pi/180', '°')}",
                                   alternate_forms(expr, None), None, key_properties(expr, None))
    if mode == "factor" or (mode == "auto" and not has_trig(expr) and x is not None and expr.is_polynomial(x)
                            and sp.degree(expr, x) >= 2 and sp.factor(expr) != sp.expand(expr)):
        kind, out = "factor", algebra_factor(expr)
    elif mode == "expand":
        kind, out = "expand", trig_expand(expr)
    else:
        kind, out = "simplify", trig_simplify(expr)
    single = x is not None and expr.free_symbols == {x}
    graph = graph_spec([expr], [f"y = {pt(expr)}"], x) if single else None
    return build_card_response(kind, out, input_latex, f"{KIND_LABELS[kind]} of {pt(expr)}",
                               alternate_forms(expr, x), graph, key_properties(expr, x))


def show_tex(e) -> str:
    """LaTeX for an unevaluated expression, written the way a person would type it."""
    try:
        if e.is_Add:
            out = ""
            for i, term in enumerate(e.args):
                neg = term.is_Mul and term.args and term.args[0] == -1 or (term.is_Number and term < 0)
                if neg:
                    rest = -term if term.is_Number else sp.Mul(*term.args[1:], evaluate=False)
                    body = show_tex(rest)
                    out += ("-" if i == 0 else " - ") + (rf"\left({body}\right)" if rest.is_Add else body)
                else:
                    out += ("" if i == 0 else " + ") + show_tex(term)
            return out
        if e.is_Mul:
            args = list(e.args)
            sign = ""
            if args and args[0] == -1 and len(args) > 1:
                sign, args = "-", args[1:]
            nums = [a for a in args if not (a.is_Pow and a.exp == -1)]
            dens = [a.base for a in args if a.is_Pow and a.exp == -1]
            nums = [a for a in nums if a != 1] or [sp.Integer(1)]

            def join(items):
                parts = []
                for a in items:
                    t = show_tex(a)
                    parts.append((rf"\left({t}\right)" if a.is_Add else t, a.is_Number))
                out = parts[0][0]
                for (prev, prev_num), (cur, cur_num) in zip(parts, parts[1:]):
                    out += (r" \cdot " if prev_num and cur_num else " ") + cur
                return out
            if dens:
                return sign + rf"\frac{{{join(nums)}}}{{{join(dens)}}}"
            return sign + join(nums)
        if e.is_Pow:
            if e.exp == sp.Rational(1, 2):
                return rf"\sqrt{{{show_tex(e.base)}}}"
            base = show_tex(e.base)
            if e.base.is_Add or e.base.is_Mul or e.base.is_Pow or (e.base.is_Number and e.base < 0):
                base = rf"\left({base}\right)"
            return rf"{base}^{{{show_tex(e.exp)}}}"
        if isinstance(e, sp.Function) and e.args:
            return rf"\{e.func.__name__}\left({', '.join(show_tex(a) for a in e.args)}\right)" if e.func.__name__ in (
                "sin", "cos", "tan", "sec", "csc", "cot", "sinh", "cosh", "tanh", "log", "exp") else tex(e)
        return tex(e)
    except Exception:
        return tex(e)


def evaluate_numeric(text: str) -> dict:
    shown_expr = parse_math(text, "expression", evaluate=False)
    shown_tex = re.sub(r"\\frac\{(\d+(?:\.\d+)?) \\pi\}\{180\}", r"\1^{\\circ}", show_tex(shown_expr))
    value = sp.simplify(parse_math(text, "expression"))
    steps = Steps()
    steps.add("Interpret the input", f"Evaluate {pt(shown_expr).replace('*pi/180', '°')}.", shown_tex)
    if value.free_symbols:
        raise MathInputError("This expression contains variables, so it can't be evaluated to a number.")
    steps.add("Evaluate exactly", "Combine fractions, powers, roots and known function values exactly.", f"{shown_tex} = {tex(value)}")
    num = sp.N(value, 15)
    if value != num and num.is_number:
        steps.add("Decimal approximation", f"{pt(value)} ≈ {num}", rf"{tex(value)} \approx {tex(num)}")
    steps.add("Final result", pt(value), f"{shown_tex} = {tex(value)}")
    return result("Evaluate", shown_tex, steps, pt(value) + approx_text(value), f"{shown_tex} = {tex(value)}", value=str(value),
                  verification=checked(V.verify_value, shown_expr, value))


def verify_graph_data(exprs: List[sp.Expr], x: sp.Symbol, data: dict) -> dict:
    """Re-evaluate sampled points with 30-digit mpmath and check every reported root."""
    import random as _random
    rng, worst, count, roots_checked = _random.Random(99), 0.0, 0, 0
    for e, tr in zip(exprs, data["traces"]):
        fm = sp.lambdify(x, e, modules=["mpmath"])
        idx = [i for i, yv in enumerate(tr["y"]) if yv is not None and math.isfinite(yv) and abs(yv) < 1e6]
        for i in rng.sample(idx, min(15, len(idx))):
            try:
                with mpmath.workdps(30):
                    ref = mpmath.mpmathify(fm(mpmath.mpf(tr["x"][i])))
            except Exception:
                continue
            if isinstance(ref, mpmath.mpc):
                if abs(ref.imag) > 1e-12:
                    continue
                ref = ref.real
            worst = max(worst, float(abs(ref - tr["y"][i]) / max(1, abs(ref))))
            count += 1
        for r in tr.get("roots") or []:
            try:
                with mpmath.workdps(30):
                    val = abs(mpmath.mpmathify(fm(mpmath.mpf(r))))
            except Exception:
                return V.result(False, "Graph sampling", f"A reported root x = {r:.6g} is not in the domain of the function.")
            if val > 1e-6:
                return V.result(False, "Graph sampling", f"A reported root x = {r:.6g} does not satisfy f(x) = 0 (|f| = {float(val):.1e}).")
            roots_checked += 1
    if count < 5:
        return V.result(False, "Graph sampling", "Too few plotted points could be re-evaluated.")
    ok = worst < 1e-6
    return V.result(ok, "Graph sampling", f"Verified: {count} plotted points re-evaluated with 30-digit mpmath (max error {V.fmt_err(worst)})"
                    + (f" and {roots_checked} root(s) satisfy f(x) = 0" if roots_checked else "") if ok else
                    f"Plotted points differ from a 30-digit re-evaluation (max error {V.fmt_err(worst)}).", worst)


def solve_graph_mode(parts: List[str], input_latex: Optional[str]) -> dict:
    x = sp.Symbol("x")
    exprs = [parse_math(clean_function_text(p), "function") for p in parts]
    for e in exprs:
        if e.free_symbols - {x}:
            raise MathInputError("Graph mode plots functions of x only, for example sin(x); x^2.")
    data = graph_functions(";".join(pt(e) for e in exprs), -10, 10, 400)
    steps = Steps()
    for s in data["steps"]:
        steps.add(s["title"], s["text"], s["latex"])
    answer_latex = r",\quad ".join(f"y = {tex(e)}" for e in exprs)
    out = result("Graph", answer_latex, steps, "; ".join(f"y = {pt(e)}" for e in exprs), answer_latex,
                 verification=checked(verify_graph_data, exprs, x, data))
    graph = graph_spec(exprs, [f"y = {pt(e)}" for e in exprs], x)
    props = key_properties(exprs[0], x) if len(exprs) == 1 else [
        {"label": f"Function {i}", "latex": f"y = {tex(e)}", "text": pt(e)} for i, e in enumerate(exprs, 1)]
    forms = alternate_forms(exprs[0], x) if len(exprs) == 1 else []
    return build_card_response("graph", out, input_latex, "Plot of " + "; ".join(pt(e) for e in exprs), forms, graph, props)


def build_card_response(kind: str, out: dict, input_latex: Optional[str], label: str, forms: List[dict],
                        graph: Optional[dict], props: List[dict]) -> dict:
    return {
        "ok": True,
        "kind": kind,
        "kind_label": KIND_LABELS.get(kind, kind.title()),
        "title": out.get("title", ""),
        "interpretation": {
            "label": label,
            "latex": out.get("input_latex") or input_latex or "",
            "input_latex": input_latex or "",
        },
        "alternate_forms": forms,
        "steps": out.get("steps", []),
        "answer": out.get("answer", {"text": "", "latex": ""}),
        "general_latex": out.get("general_latex"),
        "graph": graph,
        "properties": props,
        "value": out.get("value"),
        "solutions": out.get("solutions"),
        "verification": out.get("verification"),
    }

# ---------------------------------------------------------------------------
# Input clean-up for typed text, OCR output and natural-language prompts
# ---------------------------------------------------------------------------

UNICODE_REPLACEMENTS = [
    ("\u00a0", " "), ("×", "*"), ("·", "*"), ("⋅", "*"), ("∙", "*"), ("÷", "/"), ("∕", "/"),
    ("−", "-"), ("–", "-"), ("—", "-"), ("‐", "-"), ("⁻¹", "^(-1)"),
    ("²", "^2"), ("³", "^3"), ("⁴", "^4"), ("⁵", "^5"), ("⁶", "^6"), ("⁷", "^7"), ("⁸", "^8"), ("⁹", "^9"),
    ("¹", "^1"), ("⁰", "^0"), ("ⁿ", "^n"), ("π", "pi"), ("∞", "oo"), ("θ", "theta"), ("λ", "lambda"),
    ("→", "->"), ("⟶", "->"), ("⇒", "->"), ("′′", "''"), ("″", "''"), ("′", "'"), ("’", "'"), ("‘", "'"),
    ("“", '"'), ("”", '"'), ("∫", " integrate "), ("½", "(1/2)"), ("¼", "(1/4)"), ("¾", "(3/4)"),
]

FILLER_PATTERNS = [
    r"^\s*(?:please\s+)?(?:can you\s+|could you\s+)?",
    r"^\s*(?:what\s+is|what's|whats|find|calculate|compute|determine|work out|evaluate the|give me|show me)\s+(?:the\s+)?",
]

TRIG_POWER_FUNCS = "arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|log|ln"


def _matching_paren(s: str, start: int) -> int:
    depth = 0
    for j in range(start, len(s)):
        if s[j] == "(":
            depth += 1
        elif s[j] == ")":
            depth -= 1
            if depth == 0:
                return j
    return -1


def rewrite_function_powers(text: str) -> str:
    """sin^2(x) -> (sin(x))^2 and sin^2 x -> (sin(x))^2, so powers apply to the value, not the argument."""
    pattern = re.compile(r"\b(" + TRIG_POWER_FUNCS + r")\s*\^\s*(\(\s*-?\d+\s*\)|-?\d+)\s*")
    for _ in range(10):
        m = pattern.search(text)
        if not m:
            break
        name, power, pos = m.group(1), m.group(2).strip("() "), m.end()
        if pos < len(text) and text[pos] == "(":
            end = _matching_paren(text, pos)
            if end < 0:
                break
            arg = text[pos + 1:end]
            text = text[:m.start()] + f"({name}({arg}))^({power})" + text[end + 1:]
        else:
            am = re.match(r"[A-Za-z0-9.]+", text[pos:])
            if not am:
                break
            arg = am.group(0)
            text = text[:m.start()] + f"({name}({arg}))^({power})" + text[pos + len(arg):]
    return text


def latex_matrices_to_text(text: str) -> str:
    def repl(m):
        rows = [r.strip() for r in re.split(r"\\\\", m.group(2)) if r.strip()]
        return "[" + "; ".join(", ".join(c.strip() for c in r.split("&")) for r in rows) + "]"
    return re.sub(r"\\begin\{([pbvBV]?matrix|array)\}(?:\{[^}]*\})?(.*?)\\end\{\1\}", repl, text, flags=re.DOTALL)


def normalize_text(text: str) -> str:
    """Fix common OCR and typing quirks before any parsing."""
    for old, new in UNICODE_REPLACEMENTS:
        text = text.replace(old, new)
    text = re.sub(r"√\s*\(", "sqrt(", text)
    text = re.sub(r"√\s*([A-Za-z0-9.]+)", r"sqrt(\1)", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s*=\s*\?+\s*$", "", text)          # "2+2 = ?" -> "2+2"
    text = re.sub(r"[?.!]+\s*$", "", text).strip()     # trailing punctuation
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:°|degrees?\b|deg\b)", r"(\1*pi/180)", text, flags=re.IGNORECASE)
    for pat in FILLER_PATTERNS:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bln\b", "log", text)
    # sin^-1(x) / sin^(-1)(x) / sin⁻¹(x) mean the inverse function, not 1/sin(x).
    text = re.sub(r"\b(sinh|cosh|tanh|sin|cos|tan|sec|csc|cot)\s*\^\s*\(?\s*-\s*1\s*\)?", lambda m: "a" + m.group(1), text)
    text = rewrite_log_bases(text)
    text = rewrite_function_powers(text)
    return text.strip()


def split_commas_top(text: str) -> List[str]:
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch in ",;\n" and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def strip_wrt(body: str, default: str = "x"):
    m = re.search(r"\s+(?:with respect to|wrt|w\.r\.t\.?|for)\s+([a-z])\s*$", body, flags=re.IGNORECASE)
    if m:
        return body[:m.start()].strip(), m.group(1)
    return body.strip(), default


ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "1st": 1, "2nd": 2, "3rd": 3}


def num_value(expr) -> Optional[str]:
    """High-precision decimal for a real or complex number, or None."""
    try:
        if expr is None or not isinstance(expr, sp.Basic) or expr.free_symbols or expr.has(sp.zoo, sp.nan):
            return None
        if expr in (sp.oo, -sp.oo):
            return None
        val = sp.N(expr, 20)
        if not val.is_number:
            return None
        re_part, im_part = val.as_real_imag()
        if abs(im_part) < sp.Float("1e-18"):
            text = mpmath.nstr(mpmath.mpf(str(re_part)), 15)
            return text[:-2] if text.endswith(".0") else text
        return f"{mpmath.nstr(mpmath.mpf(str(re_part)), 12)} {'+' if im_part >= 0 else '-'} {mpmath.nstr(abs(mpmath.mpf(str(im_part))), 12)}i"
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Linear algebra
# ---------------------------------------------------------------------------

MATRIX_ENTRY_LIMIT = 6


def _bracket_groups(text: str) -> List[tuple]:
    """Top-level [...] groups as (start, end) index pairs."""
    groups, depth, start = [], 0, None
    for i, ch in enumerate(text):
        if ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth < 0:
                raise MathInputError("There is a ']' without a matching '['.")
            if depth == 0:
                groups.append((start, i + 1))
    if depth != 0:
        raise MathInputError("A '[' is never closed. Matrices look like [[1, 2], [3, 4]] or [1, 2; 3, 4].")
    return groups


def parse_matrix(literal: str) -> sp.Matrix:
    inner = literal.strip()[1:-1].strip()
    if not inner:
        raise MathInputError("The matrix is empty. Example: [[1, 2], [3, 4]].")
    if "[" in inner:
        rows_text = [inner[a + 1:b - 1] for a, b in _bracket_groups(inner)]
    else:
        rows_text = [r for r in inner.split(";") if r.strip()]
    rows = []
    for r in rows_text:
        cells = split_commas_top(r) if "," in r else r.split()
        rows.append([parse_math(normalize_text(c), "matrix entry") for c in cells])
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        raise MathInputError("Every row of the matrix needs the same number of entries.")
    if len(rows) > MATRIX_ENTRY_LIMIT or len(rows[0]) > MATRIX_ENTRY_LIMIT:
        raise MathInputError(f"Please keep matrices at most {MATRIX_ENTRY_LIMIT}×{MATRIX_ENTRY_LIMIT}.")
    return sp.Matrix(rows)


MATRIX_KEYWORDS = [
    ("eigenvector", "eigenvectors"), ("eigen vector", "eigenvectors"), ("eigenvalue", "eigenvalues"),
    ("eigen value", "eigenvalues"), ("characteristic polynomial", "charpoly"), ("determinant", "det"),
    ("det", "det"), ("inverse", "inverse"), ("invert", "inverse"), ("inv", "inverse"), ("transpose", "transpose"),
    ("reduced row echelon", "rref"), ("row echelon", "rref"), ("row reduce", "rref"), ("rref", "rref"),
    ("rank", "rank"), ("trace", "trace"), ("null space", "nullspace"), ("nullspace", "nullspace"),
    ("kernel", "nullspace"), ("pivot", "rref"), ("basis", "rref"), ("column space", "rref"), ("echelon", "rref"),
]


def matrix_shape_text(M: sp.Matrix) -> str:
    return f"{M.rows}×{M.cols}"


def solve_matrix_problem(text: str) -> dict:
    groups = _bracket_groups(text)
    if not groups:
        raise MathInputError("Write the matrix in brackets, for example determinant of [[2, 5], [1, 3]].")
    mats, skeleton, last = [], "", 0
    for i, (a, b) in enumerate(groups):
        mats.append(parse_matrix(text[a:b]))
        skeleton += text[last:a] + f" M{i} "
        last = b
    skeleton += text[last:]
    low = skeleton.lower()
    op = None
    for key, name in MATRIX_KEYWORDS:
        if re.search(r"\b" + re.escape(key), low):
            op = name
            break
    A = mats[0]
    if op is None:
        rest = re.sub(r"\b(of|the|matrix|matrices|compute|calculate|find)\b", " ", skeleton, flags=re.IGNORECASE).strip()
        rest = re.sub(r"\b(multiply|product)\b", "", rest, flags=re.IGNORECASE)
        rest = re.sub(r"\band\b|\bby\b|\btimes\b", "*", rest, flags=re.IGNORECASE)
        if len(mats) == 1 and re.fullmatch(r"\s*M0\s*", rest):
            return matrix_summary(A)
        return matrix_expression(rest, mats)
    if op in ("det", "inverse", "eigenvalues", "eigenvectors", "charpoly", "trace") and A.rows != A.cols:
        raise MathInputError(f"That needs a square matrix, but this one is {matrix_shape_text(A)}.")
    return {
        "det": matrix_det, "inverse": matrix_inverse, "transpose": matrix_transpose, "rref": matrix_rref,
        "rank": matrix_rank, "trace": matrix_trace, "eigenvalues": matrix_eigenvalues,
        "eigenvectors": matrix_eigenvectors, "charpoly": matrix_eigenvalues, "nullspace": matrix_nullspace,
    }[op](A)


def la_result(title: str, label: str, head: str, steps: Steps, answer_text: str, answer_latex: str,
              forms: List[dict] = None, props: List[dict] = None, numeric: Optional[str] = None,
              verification: Optional[dict] = None) -> dict:
    out = result(title, head, steps, answer_text, answer_latex, verification=verification)
    card = build_card_response("linear_algebra", out, None, label, forms or [], None, props or [])
    card["numeric_value"] = numeric
    return card


def matrix_props(A: sp.Matrix) -> List[dict]:
    props = [{"label": "Size", "latex": rf"{A.rows} \times {A.cols}", "text": matrix_shape_text(A)},
             {"label": "Rank", "latex": str(A.rank()), "text": str(A.rank())}]
    if A.rows == A.cols:
        det = sp.simplify(A.det())
        props.append({"label": "Determinant", "latex": tex(det), "text": pt(det)})
        props.append({"label": "Trace", "latex": tex(A.trace()), "text": pt(A.trace())})
        props.append({"label": "Invertible", "latex": r"\text{yes}" if det != 0 else r"\text{no}", "text": "yes" if det != 0 else "no"})
        props.append({"label": "Symmetric", "latex": r"\text{yes}" if A == A.T else r"\text{no}", "text": "yes" if A == A.T else "no"})
    return props


def matrix_det(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\det {tex(A)}"
    steps.add("Interpret the input", f"Find the determinant of the {matrix_shape_text(A)} matrix.", head)
    det = sp.simplify(A.det())
    if A.rows == 1:
        steps.add("1×1 matrix", "The determinant of a 1×1 matrix is its only entry.", f"{head} = {tex(det)}")
    elif A.rows == 2:
        a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
        steps.add("2×2 formula", "For [[a, b], [c, d]] the determinant is ad − bc.",
                  r"\det\begin{pmatrix}a & b\\ c & d\end{pmatrix} = ad - bc")
        steps.add("Substitute the entries", f"a = {pt(a)}, b = {pt(b)}, c = {pt(c)}, d = {pt(d)}.",
                  rf"({tex(a)})({tex(d)}) - ({tex(b)})({tex(c)}) = {tex(sp.expand(a * d))} - {tex(sp.expand(b * c))} = {tex(det)}")
    elif A.rows == 3:
        steps.add("Cofactor expansion along row 1", "det(A) = a₁₁C₁₁ + a₁₂C₁₂ + a₁₃C₁₃, where C₁ⱼ = (−1)^(1+j)·M₁ⱼ.",
                  r"\det A = \sum_{j=1}^{3} (-1)^{1+j} a_{1j} M_{1j}")
        terms = []
        for j in range(3):
            minor = A.minor_submatrix(0, j)
            mdet = sp.simplify(minor.det())
            sign = (-1) ** j
            steps.add(f"Minor M1{j + 1}", f"Delete row 1 and column {j + 1}, then take the 2×2 determinant.",
                      rf"M_{{1{j + 1}}} = \det{tex(minor)} = {tex(mdet)}")
            terms.append(sp.simplify(sign * A[0, j] * mdet))
        sum_tex = " + ".join(f"({tex(t)})" for t in terms)
        steps.add("Combine the cofactors", "Multiply each entry by its signed minor and add.",
                  rf"\det A = {sum_tex} = {tex(det)}")
    else:
        steps.add("Row reduction (Bareiss algorithm)",
                  "For larger matrices the determinant is computed exactly by fraction-free elimination: the product of the pivots, with a sign for each row swap.",
                  f"{head} = {tex(det)}")
    note = "det ≠ 0, so the matrix is invertible." if det != 0 else "det = 0, so the matrix is singular (not invertible)."
    steps.add("Final result", note, f"{head} = {tex(det)}")
    return la_result("Determinant", f"Determinant of a {matrix_shape_text(A)} matrix", head, steps, pt(det),
                     f"{head} = {tex(det)}", props=matrix_props(A), numeric=num_value(det) if not det.is_Integer else None,
                     verification=V.verify_det(A, det))


def matrix_inverse(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"{tex(A)}^{{-1}}"
    steps.add("Interpret the input", f"Find the inverse of the {matrix_shape_text(A)} matrix.", head)
    det = sp.simplify(A.det())
    steps.add("Check the determinant", "A matrix has an inverse only when its determinant is not 0.", rf"\det A = {tex(det)}")
    if det == 0:
        steps.add("Conclusion", "det(A) = 0, so A is singular and has no inverse.")
        return la_result("Inverse", "Inverse of a matrix", head, steps, "The matrix is singular (no inverse).",
                         r"\det A = 0 \Rightarrow A \text{ is singular (non-invertible)},\ A^{-1}\ \text{does not exist}", props=matrix_props(A), verification=V.verify_det(A, det))
    inv = sp.simplify(A.inv())
    if A.rows == 2:
        a, b, c, d = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
        steps.add("2×2 inverse formula", "Swap a and d, negate b and c, and divide by the determinant.",
                  r"A^{-1} = \frac{1}{ad-bc}\begin{pmatrix}d & -b\\ -c & a\end{pmatrix}")
        adj = sp.Matrix([[d, -b], [-c, a]])
        steps.add("Substitute", "", rf"A^{{-1}} = \frac{{1}}{{{tex(det)}}}{tex(adj)} = {tex(inv)}")
    else:
        aug = A.row_join(sp.eye(A.rows))
        rref, _ = aug.rref()
        steps.add("Gauss–Jordan elimination on [A | I]", "Row reduce A next to the identity matrix; when the left half becomes I, the right half is A⁻¹.",
                  rf"{tex(aug)} \sim {tex(rref)}")
    check = sp.simplify(A * inv)
    if check == sp.eye(A.rows):
        steps.add("Check", "Multiplying A by its inverse gives the identity matrix.", rf"A\,A^{{-1}} = {tex(check)}\ \checkmark")
    steps.add("Final result", "", f"{head} = {tex(inv)}")
    return la_result("Inverse", "Inverse of a matrix", head, steps, pt(inv.tolist()), f"{head} = {tex(inv)}", props=matrix_props(A),
                     verification=V.verify_inverse(A, inv))


def matrix_transpose(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"{tex(A)}^{{T}}"
    steps.add("Interpret the input", f"Transpose the {matrix_shape_text(A)} matrix.", head)
    steps.add("Swap rows and columns", "Row i of A becomes column i of Aᵀ, so entry (i, j) moves to (j, i).", r"(A^T)_{ij} = A_{ji}")
    steps.add("Final result", f"The result is {matrix_shape_text(A.T)}.", f"{head} = {tex(A.T)}")
    an = V._np(A)
    return la_result("Transpose", "Transpose of a matrix", head, steps, pt(A.T.tolist()), f"{head} = {tex(A.T)}", props=matrix_props(A),
                     verification=V.verify_matrix_equal(A.T, an.T, "numpy .T gives the same matrix") if an is not None else None)


def verify_rref(A: sp.Matrix, R: sp.Matrix, pivots) -> dict:
    """R must be in reduced row echelon form and have the same row space as A (NumPy rank test)."""
    an, rn = V._np(A), V._np(R)
    if an is None or rn is None:
        return V.result(False, "NumPy", "The matrix has symbolic entries, so NumPy cannot cross-check it.")
    form_ok = all(R[i, p] == 1 and all(R[k, p] == 0 for k in range(R.rows) if k != i) for i, p in enumerate(pivots))
    ra, rr, rs = (int(np.linalg.matrix_rank(m)) for m in (an, rn, np.vstack([an, rn])))
    ok = form_ok and ra == rr == rs
    return V.result(ok, "NumPy row-space test", f"Verified: pivots are 1 with zeros above and below, and NumPy ranks agree (rank A = rank R = rank [A; R] = {ra}), so the row spaces match"
                    if ok else "The RREF failed the row-space check.")


def verify_matrix_expression(expr_text: str, mats: List[sp.Matrix], value: sp.Matrix) -> dict:
    """Recompute the matrix expression with NumPy arrays."""
    arrays = {f"M{i}": V._np(m) for i, m in enumerate(mats)}
    if any(v is None for v in arrays.values()):
        return V.result(False, "NumPy", "The matrices have symbolic entries, so NumPy cannot cross-check them.")
    code = re.sub(r"transpose\(", "_T(", expr_text)
    env = {"_T": lambda m: m.T, **{k: np.asmatrix(v) for k, v in arrays.items()}}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = eval(compile(code, "<matrix>", "eval"), {"__builtins__": {}}, env)
    except Exception:
        return V.result(False, "NumPy", "NumPy could not recompute this matrix expression.")
    return V.verify_matrix_equal(value, np.asarray(got), "NumPy recomputes the same matrix")


def _pivot_info(A: sp.Matrix):
    R, pivots = A.rref()
    col_basis = [A.col(p) for p in pivots]
    row_basis = [R.row(i) for i in range(len(pivots))]
    null_basis = A.nullspace()
    return R, pivots, col_basis, row_basis, null_basis


def _basis_tex(vecs) -> str:
    return (r"\left\{" + r",\ ".join(tex(v) for v in vecs) + r"\right\}") if vecs else r"\{\mathbf{0}\}"


def _rank_steps_and_props(A: sp.Matrix, steps: Steps):
    R, pivots, cb, rb, nb = _pivot_info(A)
    piv = ", ".join(str(p + 1) for p in pivots) or "none"
    steps.add("Pivot columns", f"Pivots are in column(s) {piv}, so rank = {len(pivots)} and nullity = {A.cols - len(pivots)}.",
              rf"	ext{{rank}} = {len(pivots)},\quad 	ext{{nullity}} = {A.cols - len(pivots)}")
    steps.add("Basis for the column space", "The pivot columns of the ORIGINAL matrix form a basis of Col(A).", rf"\operatorname{{Col}}(A) = \operatorname{{span}}{_basis_tex(cb)}")
    steps.add("Basis for the row space", "The non-zero rows of the RREF form a basis of Row(A).", rf"\operatorname{{Row}}(A) = \operatorname{{span}}{_basis_tex(rb)}")
    steps.add("Basis for the null space", "Solve R·x = 0 with one free variable per non-pivot column.", rf"\operatorname{{Null}}(A) = \operatorname{{span}}{_basis_tex(nb)}")
    props = matrix_props(A) + [
        {"label": "Pivot columns", "latex": piv, "text": piv},
        {"label": "Column-space basis", "latex": _basis_tex(cb), "text": "; ".join(pt(v.tolist()) for v in cb) or "{0}"},
        {"label": "Null-space basis", "latex": _basis_tex(nb), "text": "; ".join(pt(v.tolist()) for v in nb) or "{0}"},
    ]
    return R, pivots, nb, props


def verify_rank_info(A: sp.Matrix, R: sp.Matrix, pivots, null_basis) -> dict:
    base = verify_rref(A, R, pivots)
    an = V._np(A)
    if an is None or not base["verified"]:
        return base
    nr = int(np.linalg.matrix_rank(an))
    null_ok = all(np.allclose(an @ V._np(v), 0, atol=1e-9) for v in null_basis)
    ok = nr == len(pivots) and null_ok and len(null_basis) == A.cols - nr
    return V.result(ok, "NumPy rank + row-space test",
                    f"{base['details']}; numpy.linalg.matrix_rank = {nr}, and A·v = 0 for every null-space basis vector" if ok
                    else "NumPy disagrees with the rank or the null-space basis.")


def matrix_rref(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\operatorname{{rref}}{tex(A)}"
    steps.add("Interpret the input", "Row reduce to reduced row echelon form (RREF).", tex(A))
    R, _ = A.rref()
    steps.add("Gauss–Jordan elimination", "Use row swaps, scaling and row replacement until each pivot is 1 with zeros above and below it.",
              rf"{tex(A)} \sim {tex(R)}")
    R, pivots, nb, props = _rank_steps_and_props(A, steps)
    piv = ", ".join(str(p + 1) for p in pivots) or "none"
    ans_tex = rf"{head} = {tex(R)},\quad \text{{rank}} = {len(pivots)},\quad \text{{pivot columns: }} {piv}"
    steps.add("Final result", "", ans_tex)
    return la_result("RREF", "Reduced row echelon form, rank and pivot columns", head, steps,
                     f"RREF = {pt(R.tolist())}, rank = {len(pivots)}, pivot columns {piv}", ans_tex, props=props,
                     verification=verify_rank_info(A, R, pivots, nb))


def matrix_rank(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\operatorname{{rank}}{tex(A)}"
    steps.add("Interpret the input", "The rank is the number of pivots after row reduction.", tex(A))
    R, _ = A.rref()
    steps.add("Row reduce", "Reduce to reduced row echelon form.", rf"{tex(A)} \sim {tex(R)}")
    R, pivots, nb, props = _rank_steps_and_props(A, steps)
    piv = ", ".join(str(p + 1) for p in pivots) or "none"
    steps.add("Count the pivots", f"There are {len(pivots)} pivot(s).", rf"{head} = {len(pivots)}")
    return la_result("Rank", "Rank of a matrix", head, steps, f"{len(pivots)} (pivot columns {piv})",
                     rf"{head} = {len(pivots)}\quad (\text{{pivot columns: }} {piv})", props=props,
                     verification=verify_rank_info(A, R, pivots, nb))


def matrix_trace(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\operatorname{{tr}}{tex(A)}"
    steps.add("Interpret the input", "The trace is the sum of the main-diagonal entries.", tex(A))
    diag = [A[i, i] for i in range(A.rows)]
    tr = sp.simplify(A.trace())
    steps.add("Add the diagonal", "", " + ".join(f"({tex(d)})" for d in diag) + f" = {tex(tr)}")
    an = V._np(A)
    ver = None
    if an is not None:
        d = abs(complex(np.trace(an)) - complex(sp.N(tr, 20)))
        ver = V.result(d < 1e-9, "numpy.trace", f"Cross-checked with numpy.trace = {np.trace(an).real:.12g} (diff {V.fmt_err(d)})", d)
    return la_result("Trace", "Trace of a matrix", head, steps, pt(tr), f"{head} = {tex(tr)}", props=matrix_props(A), verification=ver)


def _eigen_steps(A: sp.Matrix, steps: Steps):
    lam = sp.Symbol("lambda")
    M = A - lam * sp.eye(A.rows)
    steps.add("Characteristic equation", "Eigenvalues λ solve det(A − λI) = 0.", rf"\det\left({tex(M)}\right) = 0")
    poly = sp.factor(sp.expand(M.det()))
    steps.add("Expand the determinant", "This is the characteristic polynomial.", rf"{tex(sp.expand(M.det()))} = {tex(poly)} = 0")
    vals = sp.roots(sp.Poly(sp.expand(M.det()), lam))
    if not vals or sum(vals.values()) != A.rows:
        vals = A.eigenvals()
    ordered = sorted(vals.items(), key=lambda kv: (-float(sp.re(sp.N(kv[0]))), float(sp.im(sp.N(kv[0])))))
    steps.add("Solve for λ", "Each root is an eigenvalue (repeated roots have algebraic multiplicity > 1).",
              ",\\quad ".join(rf"\lambda = {tex(v)}" + (rf"\ (\times {m})" if m > 1 else "") for v, m in ordered))
    total = sum(v * m for v, m in ordered)
    product = sp.prod([v ** m for v, m in ordered])
    if sp.simplify(total - A.trace()) == 0 and sp.simplify(product - A.det()) == 0:
        steps.add("Check", "The eigenvalues add up to the trace and multiply to the determinant.",
                  rf"\sum \lambda = {tex(sp.simplify(total))} = \operatorname{{tr}}A,\quad \prod \lambda = {tex(sp.simplify(product))} = \det A\ \checkmark")
    return ordered, lam, poly


def matrix_eigenvalues(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\text{{eigenvalues of }} {tex(A)}"
    steps.add("Interpret the input", f"Find the eigenvalues of the {matrix_shape_text(A)} matrix.", tex(A))
    ordered, lam, poly = _eigen_steps(A, steps)
    ans_tex = ",\\quad ".join(rf"\lambda = {tex(v)}" + (rf"\ (\text{{multiplicity }} {m})" if m > 1 else "") for v, m in ordered)
    ans_txt = ", ".join(f"λ = {pt(v)}" + (f" (multiplicity {m})" if m > 1 else "") for v, m in ordered)
    nums = [num_value(v) for v, _ in ordered]
    numeric = ", ".join(n for n in nums if n) if any(not v.is_Integer for v, _ in ordered) else None
    steps.add("Final result", ans_txt, ans_tex)
    forms = [{"label": "Characteristic polynomial", "latex": f"p(\\lambda) = {tex(poly)}", "text": pt(poly)}]
    return la_result("Eigenvalues", "Eigenvalues of a matrix", head, steps, ans_txt, ans_tex, forms, matrix_props(A), numeric,
                     verification=V.verify_eigenvalues(A, ordered))


def matrix_eigenvectors(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\text{{eigenvectors of }} {tex(A)}"
    steps.add("Interpret the input", f"Find the eigenvalues and eigenvectors of the {matrix_shape_text(A)} matrix.", tex(A))
    ordered, lam, poly = _eigen_steps(A, steps)
    parts_tex, parts_txt, pairs = [], [], []
    for v, m in ordered:
        B = A - v * sp.eye(A.rows)
        basis = [sp.simplify(b) for b in B.nullspace()]
        pairs += [(v, b) for b in basis]
        steps.add(f"Null space of A − ({pt(v)})I", "Solve (A − λI)v = 0; the non-zero solutions are the eigenvectors.",
                  rf"{tex(sp.simplify(B))}\,\mathbf{{v}} = \mathbf{{0}} \Rightarrow \mathbf{{v}} \in \operatorname{{span}}\left\{{{', '.join(tex(b) for b in basis)}\right\}}")
        for b in basis:
            if sp.simplify(A * b - v * b) == sp.zeros(A.rows, 1):
                steps.add(f"Check λ = {pt(v)}", "A·v equals λ·v.", rf"A{tex(b)} = {tex(sp.simplify(A * b))} = {tex(v)}{tex(b)}\ \checkmark")
        parts_tex.append(rf"\lambda = {tex(v)}:\ " + ",\\ ".join(tex(b) for b in basis))
        parts_txt.append(f"λ = {pt(v)}: " + ", ".join(pt(list(b)) for b in basis))
    ans_tex = r"\quad ".join(parts_tex)
    steps.add("Final result", "; ".join(parts_txt), ans_tex)
    forms = [{"label": "Characteristic polynomial", "latex": f"p(\\lambda) = {tex(poly)}", "text": pt(poly)}]
    ev = V.verify_eigenvalues(A, ordered)
    vv = V.verify_eigenvectors(A, pairs)
    ver = V.result(ev["verified"] and vv["verified"], "numpy.linalg.eig + A·v = λ·v", f"{vv['details']}; {ev['details']}", vv.get("max_error"))
    return la_result("Eigenvectors", "Eigenvalues and eigenvectors", head, steps, "; ".join(parts_txt), ans_tex, forms, matrix_props(A),
                     verification=ver)


def matrix_nullspace(A: sp.Matrix) -> dict:
    steps = Steps()
    head = rf"\operatorname{{null}}{tex(A)}"
    steps.add("Interpret the input", "Find every vector v with A·v = 0.", tex(A))
    R, pivots = A.rref()
    steps.add("Row reduce", "Free (non-pivot) columns become parameters.", rf"{tex(A)} \sim {tex(R)}")
    basis = A.nullspace()
    if not basis:
        steps.add("Final result", "Only the zero vector: the columns are independent.", r"\operatorname{null}A = \{\mathbf{0}\}")
        an = V._np(A)
        ok = an is not None and int(np.linalg.matrix_rank(an)) == A.cols
        return la_result("Null space", "Null space of a matrix", head, steps, "{0}", r"\operatorname{null}A = \{\mathbf{0}\}", props=matrix_props(A),
                         verification=V.result(ok, "numpy.linalg.matrix_rank", "Verified: NumPy finds full column rank, so only the zero vector maps to 0." if ok else "NumPy rank check failed."))
    ans = r"\operatorname{span}\left\{" + ", ".join(tex(b) for b in basis) + r"\right\}"
    steps.add("Final result", f"Dimension {len(basis)}.", f"{head} = {ans}")
    return la_result("Null space", "Null space of a matrix", head, steps, pt([list(b) for b in basis]), f"{head} = {ans}", props=matrix_props(A),
                     verification=V.verify_nullspace(A, basis) if basis else None)


def matrix_summary(A: sp.Matrix) -> dict:
    steps = Steps()
    head = tex(A)
    steps.add("Interpret the input", f"A {matrix_shape_text(A)} matrix. Ask for a determinant, inverse, eigenvalues and so on, or see its key properties below.", head)
    R, pivots = A.rref()
    steps.add("Row reduce", f"RREF has {len(pivots)} pivot(s), so rank = {len(pivots)}.", rf"{tex(A)} \sim {tex(R)}")
    answer_tex, answer_txt = rf"\operatorname{{rank}} = {len(pivots)}", f"rank {len(pivots)}"
    if A.rows == A.cols:
        det = sp.simplify(A.det())
        steps.add("Determinant", "", rf"\det A = {tex(det)}")
        answer_tex, answer_txt = rf"\det A = {tex(det)},\quad \operatorname{{rank}} = {len(pivots)}", f"det = {pt(det)}, rank {len(pivots)}"
    ver = V.verify_det(A, A.det()) if A.rows == A.cols else None
    return la_result("Matrix", f"{matrix_shape_text(A)} matrix", head, steps, answer_txt, answer_tex, props=matrix_props(A), verification=ver)


def matrix_expression(rest: str, mats: List[sp.Matrix]) -> dict:
    expr_text = re.sub(r"(M\d)\s*\^\s*\(?\s*T\s*\)?", r"transpose(\1)", rest)
    expr_text = expr_text.replace("^", "**")
    if not re.fullmatch(r"[\sM0-9+\-*/().transpose]*", expr_text):
        raise MathInputError("I couldn't tell what to do with the matrix. Try: determinant of [[2, 5], [1, 3]], "
                             "eigenvalues of [[4, 1], [2, 3]] or [[1, 2], [3, 4]] * [[0, 1], [1, 0]].")
    expr_text = re.sub(r"(M\d|\))\s+(?=M\d|\()", r"\1*", expr_text)
    local = {f"M{i}": sp.ImmutableMatrix(m) for i, m in enumerate(mats)}
    local["transpose"] = lambda m: m.T
    try:
        value = parse_expr(expr_text, local_dict=local, transformations=standard_transformations, evaluate=True)
    except sp.ShapeError as exc:
        raise MathInputError(f"The matrix sizes don't match for that operation ({exc}).")
    except Exception:
        raise MathInputError("I couldn't read that matrix expression. Example: [[1, 2], [3, 4]] * [[0, 1], [1, 0]].")
    if not isinstance(value, sp.MatrixBase):
        raise MathInputError("That expression doesn't produce a matrix.")
    value = sp.simplify(sp.Matrix(value))
    shown = expr_text
    for i, m in enumerate(mats):
        shown = shown.replace(f"M{i}", tex(m))
    shown = shown.replace("**", "^").replace("*", r" \cdot ").replace("transpose", r"\operatorname{T}")
    steps = Steps()
    steps.add("Interpret the input", "Matrix arithmetic.", shown)
    if "*" in expr_text and len(mats) >= 2:
        A, B = mats[0], mats[1]
        steps.add("Check the sizes", f"{matrix_shape_text(A)} times {matrix_shape_text(B)}: inner sizes must match ({A.cols} = {B.rows}).",
                  rf"({A.rows}\times{A.cols})({B.rows}\times{B.cols}) \to {A.rows}\times{B.cols}")
        if A.cols == B.rows and A.rows * B.cols <= 9:
            for i in range(A.rows):
                for j in range(B.cols):
                    entry = " + ".join(f"({tex(A[i, k])})({tex(B[k, j])})" for k in range(A.cols))
                    steps.add(f"Entry ({i + 1}, {j + 1})", f"Row {i + 1} of the first matrix · column {j + 1} of the second.",
                              rf"c_{{{i + 1}{j + 1}}} = {entry} = {tex(sp.simplify((A * B)[i, j]))}")
    steps.add("Final result", "", rf"{shown} = {tex(value)}")
    return la_result("Matrix arithmetic", "Matrix expression", shown, steps, pt(value.tolist()), rf"{shown} = {tex(value)}",
                     props=matrix_props(value), verification=verify_matrix_expression(expr_text, mats, value))


# ---------------------------------------------------------------------------
# Taylor / Maclaurin series
# ---------------------------------------------------------------------------

def solve_series(expr: sp.Expr, x: sp.Symbol, a: sp.Expr, n: int) -> dict:
    if n < 1 or n > 12:
        raise MathInputError("Choose a series order between 1 and 12, for example: series of sin(x) around 0 up to 5.")
    steps = Steps()
    head = rf"{tex(expr)}\ \text{{about}}\ {tex(x)} = {tex(a)}"
    kind = "Maclaurin" if a == 0 else "Taylor"
    steps.add("Interpret the input", f"{kind} series of {pt(expr)} about {x} = {pt(a)}, up to (but not including) the {x}^{n} term.", head)
    steps.add(f"{kind} formula", "Each coefficient is the k-th derivative at the centre divided by k!.",
              rf"f({tex(x)}) = \sum_{{k=0}}^{{\infty}} \frac{{f^{{(k)}}({tex(a)})}}{{k!}}" + (f"{tex(x)}^k" if a == 0 else f"({tex(x - a)})^k"))
    d = expr
    poly = sp.Integer(0)
    for k in range(n):
        val = sp.simplify(sp.limit(d, x, a)) if k else sp.simplify(d.subs(x, a))
        if val.has(sp.nan, sp.zoo) or val.is_infinite:
            val = sp.simplify(sp.limit(d, x, a))
        if val.has(sp.nan, sp.zoo) or val.is_infinite or val.has(sp.Limit):
            raise MathInputError(f"{pt(expr)} is not differentiable at {x} = {pt(a)}, so it has no {kind} series there. Try another centre.")
        coeff = sp.simplify(val / sp.factorial(k))
        poly += coeff * (x - a) ** k
        steps.add(f"k = {k}", f"f^({k})({pt(a)}) = {pt(val)}, coefficient {pt(coeff)}.",
                  rf"f^{{({k})}}({tex(a)}) = {tex(val)},\quad \frac{{{tex(val)}}}{{{k}!}} = {tex(coeff)}")
        d = sp.diff(d, x)
    series = sp.series(expr, x, a, n)
    trunc = series.removeO()
    if sp.simplify(sp.expand(trunc - poly)) != 0:
        steps.add("Note", "SymPy's series expansion differs from the term-by-term table; the series below is SymPy's exact expansion.")
    steps.add("Final result", "", rf"{tex(expr)} = {tex(series)}")
    out = result(f"{kind} series", head, steps, pt(series), rf"{tex(expr)} = {tex(series)}",
                 verification=checked(V.verify_series, expr, trunc, x, a, n))
    gx = sp.Symbol("x")
    graph = graph_spec([expr, trunc], [f"f(x) = {pt(expr)}", f"Order {n - 1} polynomial"], x,
                       [float(a)] if a.is_finite else None) if expr.free_symbols == {x} else None
    forms = [form("Polynomial part", trunc)] + ([form("Expanded about 0", sp.expand(trunc))] if a != 0 else [])
    return build_card_response("series", out, None, f"{kind} series of {pt(expr)} about {x} = {pt(a)}", forms, graph,
                               key_properties(expr, x) if gx in expr.free_symbols or x in expr.free_symbols else [])


# ---------------------------------------------------------------------------
# Identities (prove / verify)
# ---------------------------------------------------------------------------

def verify_identity(lhs: sp.Expr, rhs: sp.Expr) -> dict:
    steps = Steps()
    head = f"{tex(lhs)} = {tex(rhs)}"
    steps.add("Interpret the input", "Check whether both sides are equal for every value where they are defined.", head)
    l2, r2 = to_sin_cos(lhs), to_sin_cos(rhs)
    if l2 != lhs or r2 != rhs:
        steps.add("Rewrite in sine and cosine", "Use tan = sin/cos, cot = cos/sin, sec = 1/cos, csc = 1/sin.",
                  f"{tex(l2)} \\overset{{?}}{{=}} {tex(r2)}")
    ls, rs = sp.trigsimp(sp.simplify(l2)), sp.trigsimp(sp.simplify(r2))
    if ls != l2:
        steps.add("Simplify the left side", "Cancel common factors and apply identities such as sin²x + cos²x = 1.", f"{tex(l2)} = {tex(ls)}")
    if rs != r2:
        steps.add("Simplify the right side", "", f"{tex(r2)} = {tex(rs)}")
    diff = sp.simplify(sp.trigsimp(ls - rs))
    syms = sorted((lhs - rhs).free_symbols, key=lambda s: s.name)
    if diff == 0:
        steps.add("Compare", "Both sides reduce to the same expression, so the difference is 0.", rf"{tex(ls)} - {tex(rs)} = 0")
        steps.add("Conclusion", "The identity is true wherever both sides are defined.", rf"{head}\ \checkmark")
        out = result("Identity", head, steps, "Identity verified (true for all values where both sides are defined).",
                     rf"{head}\quad \text{{is an identity}}\ \checkmark")
        verdict = True
    else:
        counter = None
        fn = sp.lambdify(syms, lhs - rhs, modules=["mpmath"]) if syms else None
        for trial in (0.7, 1.3, 2.1, -0.4, 0.37):
            try:
                v = complex(fn(*[trial] * len(syms))) if fn else complex(sp.N(lhs - rhs))
            except Exception:
                continue
            if abs(v) > 1e-9:
                counter = trial
                break
        if counter is None:
            steps.add("Numeric check", "SymPy could not reduce the difference to 0, but both sides agree at several test points. It is very likely an identity.")
            out = result("Identity", head, steps, "Likely an identity (equal at all test points, not proven symbolically).",
                         rf"{head}\quad \text{{(numerically equal)}}")
            verdict = None
        else:
            subs = {s: counter for s in syms}
            lv, rv = sp.N(lhs.subs(subs), 10), sp.N(rhs.subs(subs), 10)
            steps.add("Counterexample", f"At {', '.join(f'{s} = {counter}' for s in syms)} the sides differ: {lv} vs {rv}.",
                      rf"{tex(lhs)}\big|_{{{counter}}} \approx {tex(lv)} \ne {tex(rv)} \approx {tex(rhs)}\big|_{{{counter}}}")
            steps.add("Conclusion", "One counterexample is enough: this is not an identity.", rf"{tex(lhs)} \ne {tex(rhs)}")
            out = result("Identity", head, steps, "Not an identity (see the counterexample).", rf"{tex(lhs)} \not\equiv {tex(rhs)}")
            verdict = False
    if verdict is False:
        out["verification"] = V.result(True, "Counterexample", f"Verified: at {', '.join(f'{s} = {counter}' for s in syms)} the two sides differ numerically ({lv} vs {rv}), so it is not an identity.")
    else:
        out["verification"] = pev_check(lhs, rhs, "the left and right sides")
    x = syms[0] if len(syms) == 1 else None
    graph = graph_spec([lhs, rhs], [f"Left: {pt(lhs)}", f"Right: {pt(rhs)}"], x) if x is not None else None
    card = build_card_response("identity", out, None, f"Verify {pt(lhs)} = {pt(rhs)}", [form("Left side simplified", ls), form("Right side simplified", rs)],
                               graph, [{"label": "Verdict", "latex": r"\text{identity}" if verdict else (r"\text{not an identity}" if verdict is False else r"\text{numerically equal}"),
                                        "text": "identity" if verdict else ("not an identity" if verdict is False else "numerically equal")}])
    return card


# ---------------------------------------------------------------------------
# Partial fractions
# ---------------------------------------------------------------------------

def solve_partial_fractions(expr: sp.Expr, x: sp.Symbol) -> dict:
    if not expr.is_rational_function(x):
        raise MathInputError("Partial fractions need a fraction of polynomials, for example (3x + 5)/(x^2 - 1).")
    steps = Steps()
    head = tex(expr)
    steps.add("Interpret the input", f"Decompose {pt(expr)} into partial fractions.", head)
    num, den = sp.fraction(sp.together(expr))
    fden = sp.factor(den)
    steps.add("Factor the denominator", "Each factor gives one or more simple fractions.", f"{tex(den)} = {tex(fden)}")
    if sp.degree(num, x) >= sp.degree(den, x):
        q, r = sp.div(sp.Poly(num, x), sp.Poly(den, x))
        steps.add("Polynomial division first", "The numerator's degree is not smaller, so divide: quotient + remainder/denominator.",
                  rf"{tex(expr)} = {tex(q.as_expr())} + \frac{{{tex(r.as_expr())}}}{{{tex(fden)}}}")
    parts = sp.apart(expr, x)
    steps.add("Decompose", "Solve for the unknown numerators (cover-up / equating coefficients).", f"{head} = {tex(parts)}")
    if sp.simplify(sp.together(parts) - expr) == 0:
        steps.add("Check", "Recombining the fractions gives back the original expression.", rf"{tex(parts)} = {head}\ \checkmark")
    steps.add("Final result", "", f"{head} = {tex(parts)}")
    out = result("Partial fractions", head, steps, pt(parts), f"{head} = {tex(parts)}",
                 verification=pev_check(expr, parts, "the partial fractions and the original fraction"))
    return build_card_response("partial_fractions", out, None, f"Partial fractions of {pt(expr)}", alternate_forms(expr, x),
                               graph_spec([expr], [f"y = {pt(expr)}"], x), key_properties(expr, x))


# ---------------------------------------------------------------------------
# Differential equations
# ---------------------------------------------------------------------------

ODE_HINT_NAMES = {
    "separable": "Separable equation", "1st_linear": "First-order linear equation (integrating factor)",
    "Bernoulli": "Bernoulli equation", "1st_exact": "Exact equation", "1st_homogeneous_coeff": "Homogeneous coefficients",
    "nth_linear_constant_coeff_homogeneous": "Linear, constant coefficients, homogeneous",
    "nth_linear_constant_coeff_undetermined_coefficients": "Linear, constant coefficients (undetermined coefficients)",
    "nth_linear_constant_coeff_variation_of_parameters": "Linear, constant coefficients (variation of parameters)",
    "nth_linear_euler_eq_homogeneous": "Cauchy–Euler equation", "Riccati_special_minus2": "Riccati equation",
    "nth_order_reducible": "Reducible order", "factorable": "Factorable equation", "Liouville": "Liouville equation",
    "1st_power_series": "Power series", "lie_group": "Lie group method", "almost_linear": "Almost linear equation",
}


def looks_like_ode(text: str) -> bool:
    return bool(re.search(r"[A-Za-z]'|d\s*\^?\s*\d?\s*y\s*/\s*d\s*[a-z]|\by\s*\(\s*[a-z]\s*\)\s*'", text))


def parse_ode(text: str):
    text = re.sub(r"^\s*(?:solve|ode|differential equation|the ode|the differential equation)\s*:?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:solve|ode)\b\s*:?", "", text, flags=re.IGNORECASE).strip()
    var_m = re.search(r"d\s*\^?\s*\d?\s*y\s*/\s*d\s*([a-z])", text)
    xname = var_m.group(1) if var_m else "x"
    m_t = re.search(r"\by\s*\(\s*([a-z])\s*\)", text)
    if m_t and not var_m:
        xname = m_t.group(1)
    x = sp.Symbol(xname)
    y = sp.Function("y")
    parts = split_commas_top(text)
    ode_parts, ics = [], {}
    for p in parts:
        m = re.fullmatch(r"\s*y\s*('*)\s*\(\s*([^)]+?)\s*\)\s*=\s*(.+)", p)
        if m and m.group(2) != xname:
            order = len(m.group(1))
            point = parse_math(normalize_text(m.group(2)), "initial condition point")
            value = parse_math(normalize_text(m.group(3)), "initial condition value")
            key = y(point) if order == 0 else y(x).diff(x, order).subs(x, point)
            ics[key] = value
        else:
            ode_parts.append(p)
    if len(ode_parts) != 1:
        raise MathInputError("Enter one differential equation, optionally followed by conditions like y(0) = 1.")
    s = ode_parts[0]
    s = re.sub(r"(?<![A-Za-z])y\s*\(\s*" + xname + r"\s*\)", "y", s)
    s = re.sub(r"d\s*\^\s*(\d)\s*y\s*/\s*d\s*" + xname + r"\s*\^\s*\d", lambda m: " Y" + "p" * int(m.group(1)) + " ", s)
    s = re.sub(r"d\s*y\s*/\s*d\s*" + xname, " Yp ", s)
    s = re.sub(r"(?<![A-Za-z])y\s*('+)", lambda m: " Y" + "p" * len(m.group(1)) + " ", s)
    if "'" in s:
        raise MathInputError("Use y' and y'' for derivatives of y, for example y'' + y = sin(x).")
    local = dict(LOCAL_DICT)
    for k in range(1, 5):
        local["Y" + "p" * k] = sp.Symbol("Y" + "p" * k)
    sides = s.split("=")
    if len(sides) > 2:
        raise MathInputError("An ODE can only contain one '=' sign.")
    try:
        exprs = [parse_expr(prepare(check_text(side, "equation")), local_dict=local, transformations=TRANSFORMATIONS) for side in sides]
    except MathInputError:
        raise
    except Exception:
        raise MathInputError("I couldn't read that differential equation. Example: y'' + y = sin(x) or dy/dx = x*y.")
    lhs, rhs = exprs[0], (exprs[1] if len(exprs) == 2 else sp.Integer(0))
    reps = {sp.Symbol("y"): y(x)}
    for k in range(1, 5):
        reps[sp.Symbol("Y" + "p" * k)] = y(x).diff(x, k)
    lhs, rhs = lhs.subs(reps), rhs.subs(reps)
    eq = sp.Eq(lhs, rhs)
    if not eq.has(sp.Derivative):
        raise MathInputError("That equation has no derivative of y. Write it with y', y'' or dy/dx.")
    return eq, y, x, ics


def solve_ode(text: str) -> dict:
    eq, y, x, ics = parse_ode(text)
    f = y(x)
    steps = Steps()
    pretty = {f.diff(x, k): sp.Symbol("y" + "'" * k) for k in range(4, 0, -1)}
    shown = sp.Eq(eq.lhs.subs(pretty).subs(f, sp.Symbol("y")), eq.rhs.subs(pretty).subs(f, sp.Symbol("y")), evaluate=False)

    def side(e, as_tex=True):
        render = tex if as_tex else pt
        if not e.is_Add:
            return render(e)
        rank = lambda t: -max([len(str(s_.name)) - 1 for s_ in t.free_symbols if s_.name.startswith("y")] or [-1])
        out = ""
        for i, t in enumerate(sorted(e.args, key=rank)):
            neg = t.could_extract_minus_sign()
            body = render(-t if neg else t)
            out += ("-" if neg else "") + body if i == 0 else (" - " if neg else " + ") + body
        return out

    def ic_tex(k):
        if isinstance(k, sp.Subs):
            return f"y{chr(39) * k.expr.derivative_count}({tex(k.point[0])})"
        return f"y({tex(k.args[0])})"
    head = f"{side(shown.lhs)} = {side(shown.rhs)}"
    shown_txt = f"{side(shown.lhs, False)} = {side(shown.rhs, False)}"
    ics_tex = ",\\ ".join(f"{ic_tex(k)} = {tex(v)}" for k, v in ics.items())
    order = sp.ode_order(eq, f)
    steps.add("Interpret the input", f"Order-{order} ordinary differential equation for y({x})" + (" with initial conditions." if ics else "."),
              head + (r",\quad " + ics_tex if ics else ""))
    hints = sp.classify_ode(eq, f)
    preferred = ["separable", "1st_linear", "nth_linear_constant_coeff_homogeneous",
                 "nth_linear_constant_coeff_undetermined_coefficients", "nth_linear_constant_coeff_variation_of_parameters",
                 "Bernoulli", "1st_exact", "nth_linear_euler_eq_homogeneous"]
    main_hint = next((h for h in preferred if h in hints), None) or \
        next((h for h in hints if not h.endswith("_Integral")), hints[0] if hints else None)
    if main_hint:
        name = next((v for k, v in ODE_HINT_NAMES.items() if main_hint.startswith(k)), main_hint.replace("_", " "))
        steps.add("Classify the equation", f"Type: {name}.", rf"\text{{{name}}}")
    general = sp.dsolve(eq, f)
    if isinstance(general, list):
        general = general[0]
    general_added = False
    expr0 = sp.expand(eq.lhs - eq.rhs)
    if main_hint and main_hint.startswith("nth_linear_constant_coeff"):
        r = sp.Symbol("r")
        coeffs = {k: expr0.coeff(f.diff(x, k)) if k else expr0.coeff(f) for k in range(order + 1)}
        if all(not c.has(x) and not c.has(f) for c in coeffs.values()):
            char = sum(coeffs[k] * r ** k for k in range(order + 1))
            steps.add("Characteristic equation", "Try y = e^(rx): each derivative y^(k) becomes r^k.", f"{tex(char)} = 0")
            roots = sp.roots(sp.Poly(char, r))
            steps.add("Roots", "These roots decide the form of the homogeneous solution.",
                      ",\\quad ".join(f"r = {tex(rt)}" + (rf"\ (\times {m})" if m > 1 else "") for rt, m in roots.items()))
            forcing = sp.simplify(-(expr0 - sum(coeffs[k] * (f.diff(x, k) if k else f) for k in range(order + 1))))
            consts = sorted(general.rhs.free_symbols - {x} - eq.free_symbols, key=lambda s: s.name)
            yp = sp.simplify(general.rhs.subs({c: 0 for c in consts}))
            yh = sp.collect(sp.expand(general.rhs - yp), consts)
            steps.add("Homogeneous solution", "Combine one term per root (complex roots give sines and cosines).", f"y_h = {tex(yh)}")
            if forcing != 0:
                check = sp.simplify(sum(coeffs[k] * sp.diff(yp, x, k) for k in range(order + 1)) - forcing)
                steps.add("Particular solution", f"Guess a solution shaped like the right side {pt(forcing)} and solve for its coefficients.",
                          f"y_p = {tex(yp)}" + (r"\quad \checkmark" if check == 0 else ""))
                general_added = True
                steps.add("General solution", "y = y_h + y_p, where C1, C2, … are arbitrary constants.", f"y = {tex(general.rhs)}")
    elif main_hint and main_hint.startswith("separable"):
        Y = sp.Symbol("Y")
        rhs_d = sp.solve(eq, f.diff(x))
        if rhs_d:
            sep = sp.separatevars(rhs_d[0].subs(f, Y), symbols=[x, Y], dict=True)
            if sep:
                g, h = sp.simplify(sep["coeff"] * sep[x]), sp.simplify(sep[Y])
                steps.add("Separate the variables", "Move every y to the left and every x to the right.",
                          rf"\frac{{dy}}{{{tex(h.subs(Y, sp.Symbol('y')))}}} = {tex(g)}\,d{tex(x)}")
                Gy, Gx = sp.integrate(1 / h, Y), sp.integrate(g, x)
                if not Gy.has(sp.Integral) and not Gx.has(sp.Integral):
                    steps.add("Integrate both sides", "Add one constant C on the right.",
                              rf"{tex(Gy.subs(Y, sp.Symbol('y')))} = {tex(Gx)} + C")
    elif main_hint and main_hint.startswith("1st_linear"):
        dcoef = expr0.coeff(f.diff(x))
        P = sp.simplify(expr0.coeff(f) / dcoef)
        Q = sp.simplify(-(expr0 - dcoef * f.diff(x) - expr0.coeff(f) * f) / dcoef)
        mu = sp.simplify(sp.exp(sp.integrate(P, x)))
        steps.add("Standard form y' + P(x)y = Q(x)", "", rf"y' + \left({tex(P)}\right)y = {tex(Q)}")
        steps.add("Integrating factor", "μ(x) = e^(∫P dx) makes the left side one derivative.", rf"\mu = e^{{\int {tex(P)}\,d{tex(x)}}} = {tex(mu)}")
        steps.add("Multiply and integrate", "(μy)' = μQ, so μy = ∫μQ dx + C.", rf"{tex(mu)}\,y = \int {tex(sp.simplify(mu * Q))}\,d{tex(x)} + C")
    if not general_added:
        steps.add("General solution", "C1, C2, … are arbitrary constants.", f"{tex(general.lhs)} = {tex(general.rhs)}")
    solution = general
    if ics:
        try:
            solution = sp.dsolve(eq, f, ics=ics)
        except Exception:
            raise MathInputError("The initial conditions could not be applied. Check them, e.g. y(0) = 1, y'(0) = 0.")
        if isinstance(solution, list):
            solution = solution[0]
        steps.add("Apply the initial conditions", "Substitute the conditions into the general solution and solve for the constants.", ics_tex)
        steps.add("Particular solution", "", f"{tex(solution.lhs)} = {tex(solution.rhs)}")
    ok, residual = sp.checkodesol(eq, solution)
    if ok:
        steps.add("Check", "Substituting the solution back into the equation leaves 0 = 0.", r"\text{residual} = 0\ \checkmark")
    else:
        steps.add("Check", "SymPy could not confirm the solution by substitution; treat it with care.", tex(residual))
    steps.add("Final result", "", f"{tex(solution.lhs)} = {tex(solution.rhs)}")
    out = result("Differential equation", head + (r",\quad " + ics_tex if ics else ""), steps, f"y({x}) = {pt(solution.rhs)}", f"{tex(solution.lhs)} = {tex(solution.rhs)}")
    sol = solution.rhs
    ode_expr = (eq.lhs - eq.rhs) if isinstance(eq, sp.Eq) else eq
    out["verification"] = checked(V.verify_ode, ode_expr, sol, f, x, timeout=12.0)
    if out["verification"]["verified"] and ics:
        bad = []
        for k, v in ics.items():
            got = k.subs(f, sol).doit() if isinstance(k, sp.Subs) or k.has(sp.Derivative) else sol.subs(x, k.args[0])
            try:
                if abs(complex(sp.N(got - v, 30))) > 1e-9:
                    bad.append(k)
            except (TypeError, ValueError):
                bad.append(k)
        if bad:
            out["verification"] = V.result(False, "Initial conditions", "The solution satisfies the ODE but not every initial condition.")
        else:
            out["verification"]["details"] += "; all initial conditions hold"
    consts = sorted(sol.free_symbols - {x}, key=lambda s: s.name)
    graph = None
    if all(re.fullmatch(r"C\d+", c.name) for c in consts) and len(consts) <= 2:
        if not consts:
            graph = graph_spec([sol], [f"y = {pt(sol)}"], x)
        else:
            curves = [sol.subs({consts[0]: c, **{k: 0 for k in consts[1:]}}) for c in (-1, 0, 1, 2)]
            graph = graph_spec(curves, [f"{consts[0]} = {c}" + (f", {', '.join(k.name for k in consts[1:])} = 0" if consts[1:] else "") for c in (-1, 0, 1, 2)], x)
    props = [{"label": "Order", "latex": str(order), "text": str(order)},
             {"label": "Linear", "latex": r"\text{yes}" if any(h.startswith(("nth_linear", "1st_linear")) for h in hints) else r"\text{no}",
              "text": "yes" if any(h.startswith(("nth_linear", "1st_linear")) for h in hints) else "no"},
             {"label": "Methods SymPy can use", "latex": r"\text{" + ", ".join(h for h in hints if not h.endswith("_Integral"))[:120].replace("_", r"\_") + "}",
              "text": ", ".join(h for h in hints if not h.endswith("_Integral"))}]
    forms = [{"label": "General solution", "latex": f"{tex(general.lhs)} = {tex(general.rhs)}", "text": pt(general.rhs)}] if ics else []
    return build_card_response("ode", out, None, f"Solve the ODE {shown_txt}" + (" with initial conditions" if ics else ""), forms, graph, props)


# ---------------------------------------------------------------------------
# Graphs: extra properties (critical points)
# ---------------------------------------------------------------------------

def critical_points_property(f: sp.Expr, x: sp.Symbol) -> Optional[dict]:
    d1 = sp.diff(f, x)
    crit = aux(lambda: sp.solveset(d1, x, sp.S.Reals), timeout=4.0)
    if not isinstance(crit, sp.FiniteSet) or len(crit) > 8:
        return None
    if not crit:
        return {"label": "Critical points", "latex": r"\text{none}", "text": "none"}
    d2 = sp.diff(f, x, 2)
    items_tex, items_txt = [], []
    for c in sorted(crit, key=lambda v: float(sp.N(v))):
        yv = sp.simplify(f.subs(x, c))
        curv = sp.simplify(d2.subs(x, c))
        kind = "local min" if curv.is_positive else "local max" if curv.is_negative else "stationary"
        items_tex.append(rf"\left({tex(c)},\ {tex(yv)}\right)\ \text{{{kind}}}")
        items_txt.append(f"({pt(c)}, {pt(yv)}) {kind}")
    return {"label": "Critical points", "latex": r",\quad ".join(items_tex), "text": "; ".join(items_txt)}


# ---------------------------------------------------------------------------
# Engineering math: partial derivatives, local extrema, series requests
# ---------------------------------------------------------------------------

def _partial_lhs(expr: sp.Expr, orders: List[Tuple[sp.Symbol, int]]) -> str:
    total = sum(k for _, k in orders)
    den = " ".join(rf"\partial {tex(v)}" + (f"^{{{k}}}" if k > 1 else "") for v, k in reversed(orders))
    num = r"\partial" + (f"^{{{total}}}" if total > 1 else "")
    return rf"\frac{{{num}}}{{{den}}}\left[{tex(expr)}\right]"


def solve_partial(expr: sp.Expr, orders: List[Tuple[sp.Symbol, int]]) -> dict:
    """Partial derivative, applied left to right: [(x, 1), (y, 1)] means ∂/∂y (∂f/∂x) = f_xy."""
    orders = [(v, k) for v, k in orders if k > 0]
    total = sum(k for _, k in orders)
    if total < 1 or total > 6:
        raise MathInputError("The partial derivative order must be between 1 and 6.")
    sequence = [v for v, k in orders for _ in range(k)]
    lhs = _partial_lhs(expr, orders)
    steps = Steps()
    names = " then ".join(f"{v}" + (f" ({k} times)" if k > 1 else "") for v, k in orders)
    steps.add("Interpret the input", f"Partial derivative of {pt(expr)} with respect to {names}.", lhs)
    current = expr
    for v in sequence:
        held = sorted((s.name for s in current.free_symbols if s != v))
        nxt = sp.diff(current, v)
        steps.add(f"Differentiate with respect to {v}",
                  f"Treat {', '.join(held)} as constant{'s' if len(held) > 1 else ''}." if held else f"Only {v} varies.",
                  rf"\frac{{\partial}}{{\partial {tex(v)}}}\left[{tex(current)}\right] = {tex(nxt)}")
        simp = sp.simplify(nxt) if sp.count_ops(nxt) < 60 else nxt
        current = simp if sp.count_ops(simp) <= sp.count_ops(nxt) else nxt
    if len({v for v, _ in orders}) > 1 and total == 2:
        other = sp.simplify(sp.diff(expr, *reversed(sequence)))
        if sp.simplify(other - current) == 0:
            steps.add("Check with Clairaut's theorem", "Differentiating in the opposite order gives the same mixed partial.",
                      rf"f_{{{''.join(str(v) for v in reversed(sequence))}}} = {tex(other)}")
    steps.add("Final result", "", f"{lhs} = {tex(current)}")
    ver = checked(V.verify_partial, current, expr, orders)
    out = result("Partial derivative", lhs, steps, pt(current), f"{lhs} = {tex(current)}", verification=ver)
    sub = "".join(str(v) for v in sequence)
    forms = [form("Expanded", sp.expand(current))] if sp.expand(current) != current else []
    return build_card_response("partial", out, None, f"Partial derivative f_{sub} of {pt(expr)}", forms, None, [])


PARTIAL_WORDS = r"(?:with\s+respect\s+to|w\.?\s*r\.?\s*t\.?|wrt|in)"


def parse_partial_vars(spec: str, expr: sp.Expr) -> List[Tuple[sp.Symbol, int]]:
    """'y' -> [(y,1)]; 'x and y' / 'x then y' / 'x, y' -> [(x,1),(y,1)]; 'x twice' -> [(x,2)]; 'x^2' -> [(x,2)]."""
    spec = spec.strip().lower()
    out: List[Tuple[sp.Symbol, int]] = []
    for part in re.split(r"\s*(?:,|\band\s+then\b|\bthen\b|\band\b|&)\s*", spec):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"([a-z])\s*(?:\^\s*(\d)|\s+(twice|two times|thrice|three times))?", part)
        if not m:
            raise MathInputError(f"I couldn't read the variable list \"{spec}\". Write it like: with respect to x then y.")
        k = int(m.group(2)) if m.group(2) else ({"twice": 2, "two times": 2, "thrice": 3, "three times": 3}.get(m.group(3) or "", 1))
        v = sp.Symbol(m.group(1))
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1] + k)
        else:
            out.append((v, k))
    if not out:
        raise MathInputError("Say which variable to differentiate with respect to, e.g. with respect to y.")
    return out


def route_partial(text: str) -> Optional[dict]:
    """Partial-derivative phrasings: words, ∂ notation, d^2/dxdy and subscripts like f_xy."""
    t = text.replace("∂", "d")
    word = re.match(r"^(?:the\s+)?(?:(first|second|third|mixed|\d)(?:st|nd|rd|th)?[\s-]+(?:order\s+)?)?(?:mixed\s+)?partial\s+(?:derivatives?|differentiation|differential)"
                    r"\s*(?:of\s+)?(?:f\s*(?:\(\s*[a-z](?:\s*,\s*[a-z])*\s*\))?\s*=\s*)?(.+?)(?:\s+" + PARTIAL_WORDS + r"\s+(.+))?$", t, flags=re.IGNORECASE)
    if word:
        expr = parse_math(word.group(2), "function")
        if word.group(3):
            orders = parse_partial_vars(word.group(3), expr)
        else:
            free = sorted(expr.free_symbols, key=lambda s: s.name)
            if len(free) < 2 and not (word.group(1) or "").lower().startswith(("second", "mixed", "2")):
                orders = [(free[0] if free else sp.Symbol("x"), 1)]
            elif len(free) >= 2:
                orders = [(free[0], 1), (free[1], 1)]
            else:
                raise MathInputError("Say which variables to use, e.g. partial derivative of x^2*y with respect to x then y.")
        nth = (word.group(1) or "").lower()
        if nth in ("second", "2") and len(orders) == 1 and orders[0][1] == 1:
            orders = [(orders[0][0], 2)]
        return solve_partial(expr, orders)
    # d/dy (f), d^2/dxdy f, d^2 f/dx dy with f = ...  (only when the expression has several variables or the notation is mixed)
    m = re.match(r"^d\s*(?:\^\s*(\d))?\s*(?:f\s*)?/\s*((?:d\s*[a-z]\s*(?:\^\s*\d)?\s*){1,4})\s*(?:of\s+)?(.+)$", t, flags=re.IGNORECASE)
    if m:
        dens = re.findall(r"d\s*([a-z])\s*(?:\^\s*(\d))?", m.group(2))
        orders_den = [(sp.Symbol(v), int(k) if k else 1) for v, k in dens]
        body = re.sub(r"^(?:,?\s*(?:where|if|for|with|given)\s+)?(?:f\s*(?:\(\s*[a-z](?:\s*,\s*[a-z])*\s*\))?\s*=\s*)", "", m.group(3).strip())
        try:
            expr = parse_math(body, "function")
        except MathInputError:
            return None
        mixed = len({v for v, _ in orders_den}) > 1
        if not mixed and len(expr.free_symbols) < 2 and "d" not in text[:1]:
            return None
        if not mixed and len(expr.free_symbols) < 2:
            return None
        # d^2/dxdy means differentiate by y first then x in some books; f_xy convention (x first) is used and Clairaut is noted.
        return solve_partial(expr, list(reversed(orders_den)))
    m = re.match(r"^f_?\(?\{?([a-z]{1,4})\}?\)?\s*(?:,\s*)?(?:if|where|for|of|given|when|with)\s+(?:f\s*(?:\(\s*[a-z](?:\s*,\s*[a-z])*\s*\))?\s*=\s*)?(.+)$", t, flags=re.IGNORECASE)
    if m:
        expr = parse_math(m.group(2), "function")
        letters = list(m.group(1).lower())
        if not all(sp.Symbol(c) in expr.free_symbols or len(expr.free_symbols) >= 1 for c in letters):
            return None
        orders: List[Tuple[sp.Symbol, int]] = []
        for c in letters:
            v = sp.Symbol(c)
            if orders and orders[-1][0] == v:
                orders[-1] = (v, orders[-1][1] + 1)
            else:
                orders.append((v, 1))
        return solve_partial(expr, orders)
    return None


def _classify_by_sign(d1: sp.Expr, x: sp.Symbol, c: sp.Expr) -> str:
    f1 = sp.lambdify(x, d1, modules=["mpmath"])
    cv = mpmath.mpf(str(sp.N(c, 30)))
    try:
        with mpmath.workdps(30):
            left, right = f1(cv - mpmath.mpf("1e-4")), f1(cv + mpmath.mpf("1e-4"))
            left, right = mpmath.re(left), mpmath.re(right)
    except Exception:
        return "critical point"
    if left > 0 and right < 0:
        return "local maximum"
    if left < 0 and right > 0:
        return "local minimum"
    return "neither (stationary inflection)"


def solve_extrema(expr: sp.Expr, x: Optional[sp.Symbol] = None, interval: Optional[Tuple[sp.Expr, sp.Expr]] = None) -> dict:
    free = sorted(expr.free_symbols, key=lambda s: s.name)
    if len(free) == 2 and interval is None:
        return solve_extrema_2d(expr, free)
    if len(free) > 2:
        raise MathInputError("I can find extrema of functions of one or two variables.")
    x = x or (free[0] if free else sp.Symbol("x"))
    rx = sp.Symbol(x.name, real=True)
    expr, x = expr.subs(x, rx), rx
    steps = Steps()
    where = f" on [{pt(interval[0])}, {pt(interval[1])}]" if interval else ""
    steps.add("Interpret the input", f"Find the local maxima and minima of f({x}) = {pt(expr)}{where}.", f"f({tex(x)}) = {tex(expr)}")
    d1 = sp.simplify(sp.diff(expr, x))
    d2 = sp.simplify(sp.diff(expr, x, 2))
    steps.add("First derivative", "Critical points are where f'(x) = 0 (or f' is undefined).", f"f'({tex(x)}) = {tex(d1)}")
    domain = sp.Interval(interval[0], interval[1]) if interval else sp.S.Reals
    crit = aux(lambda: sp.solveset(d1, x, domain), timeout=6.0)
    periodic, numeric = False, False
    if isinstance(crit, sp.FiniteSet):
        pts = list(crit)
    elif crit is not None and isinstance(crit, (sp.Union, sp.ImageSet)) and not interval:
        periodic = True
        steps.add("Solve f'(x) = 0", "The critical points repeat periodically.", rf"{tex(x)} \in {tex(crit)}")
        one = aux(lambda: sp.solveset(d1, x, sp.Interval.Ropen(0, 2 * sp.pi)), timeout=4.0)
        pts = list(one) if isinstance(one, sp.FiniteSet) else []
    else:
        lo, hi = (float(sp.N(interval[0])), float(sp.N(interval[1]))) if interval else (-50.0, 50.0)
        pts = [sp.Float(r, 15) for r in V.numeric_real_roots(d1, x, lo, hi)]
        numeric = True
    pts = sorted((p for p in pts if p.is_real is not False and abs(complex(sp.N(p)).imag) < 1e-12), key=lambda p: float(sp.N(p)))
    if len(pts) > 20:
        pts = pts[:20]
    if not periodic:
        steps.add("Solve f'(x) = 0", ("Numerical roots (SciPy brentq on sign changes)" if numeric else "Exact solutions") + ":",
                  ",\\ ".join(f"{tex(x)} = {tex(p)}" for p in pts) if pts else r"\text{no real solutions}")
    elif pts:
        steps.add("One period", "Critical points in [0, 2π):", ",\\ ".join(f"{tex(x)} = {tex(p)}" for p in pts))
    steps.add("Second derivative", "f''(c) < 0 means a local maximum, f''(c) > 0 a local minimum, f''(c) = 0 needs the first-derivative test.",
              f"f''({tex(x)}) = {tex(d2)}")
    labelled = []
    rows_tex, rows_txt = [], []
    for c in pts:
        curv = sp.simplify(d2.subs(x, c))
        if curv.is_negative:
            label, why = "local maximum", rf"f''({tex(c)}) = {tex(curv)} < 0"
        elif curv.is_positive:
            label, why = "local minimum", rf"f''({tex(c)}) = {tex(curv)} > 0"
        else:
            label = _classify_by_sign(d1, x, c)
            why = rf"f''({tex(c)}) = {tex(curv)}" + r",\ \text{first-derivative test}"
        val = sp.simplify(expr.subs(x, c))
        val_n = sp.N(val, 10)
        steps.add(f"Classify x = {pt(c)}", f"{label}; f({pt(c)}) = {pt(val)}" + (f" ≈ {val_n}" if not val.is_Rational else ""), why)
        labelled.append((c, label))
        rows_tex.append(rf"\text{{{label} at }} {tex(x)} = {tex(c)}:\ f = {tex(val)}")
        rows_txt.append(f"{label} at {x} = {pt(c)}, f = {pt(val)}")
    if interval:
        a, b = interval
        cand = [(a, sp.simplify(expr.subs(x, a))), (b, sp.simplify(expr.subs(x, b)))] + [(c, sp.simplify(expr.subs(x, c))) for c in pts]
        hi = max(cand, key=lambda t: float(sp.N(t[1])))
        lo = min(cand, key=lambda t: float(sp.N(t[1])))
        steps.add("Compare with the endpoints", "On a closed interval the absolute extremes are among the critical points and the endpoints.",
                  ",\\ ".join(rf"f({tex(c)}) = {tex(v)}" for c, v in cand))
        rows_tex += [rf"\text{{absolute maximum }} {tex(hi[1])} \text{{ at }} {tex(x)} = {tex(hi[0])}",
                     rf"\text{{absolute minimum }} {tex(lo[1])} \text{{ at }} {tex(x)} = {tex(lo[0])}"]
        rows_txt += [f"absolute maximum {pt(hi[1])} at {x} = {pt(hi[0])}", f"absolute minimum {pt(lo[1])} at {x} = {pt(lo[0])}"]
    if not pts:
        rows_tex, rows_txt = [r"\text{no local maxima or minima}"], ["no local maxima or minima"]
    ans_tex = r"\\ ".join(rows_tex)
    if periodic:
        ans_tex = r"\text{in } [0, 2\pi):\ " + ans_tex
    steps.add("Final result", "; ".join(rows_txt), ans_tex)
    checks = [(c, l) for c, l in labelled]
    if pts:
        ver = checked(V.verify_extrema, expr, x, checks)
    else:
        roots = V.numeric_real_roots(d1, x, -50, 50)
        ver = V.result(not roots, "SciPy sign scan", "Verified: f'(x) has no real root on a 4,000-point scan of [-50, 50] with brentq refinement, so f has no local extrema"
                       if not roots else f"A numerical scan found f'(x) = 0 near x = {roots[0]:.6g}, which the symbolic solver missed.")
    out = result("Maxima and minima", f"f({tex(x)}) = {tex(expr)}", steps, "; ".join(rows_txt), ans_tex, verification=ver)
    centers = [float(sp.N(c)) for c in pts]
    graph = graph_spec([expr, d1], [f"f(x) = {pt(expr)}", "f'(x)"], x, centers or None)
    props = [{"label": "Critical points", "latex": ",\\ ".join(tex(c) for c in pts) or r"\text{none}", "text": ", ".join(pt(c) for c in pts) or "none"},
             {"label": "f'(x)", "latex": tex(d1), "text": pt(d1)}, {"label": "f''(x)", "latex": tex(d2), "text": pt(d2)}]
    return build_card_response("extrema", out, None, f"Local maxima and minima of {pt(expr)}{where}", [], graph, props)


def solve_extrema_2d(expr: sp.Expr, xs: List[sp.Symbol]) -> dict:
    rx = [sp.Symbol(v.name, real=True) for v in xs]
    expr = expr.subs(dict(zip(xs, rx)))
    x, y = rx
    steps = Steps()
    steps.add("Interpret the input", f"Find the local maxima, minima and saddle points of f({x}, {y}) = {pt(expr)}.", f"f({tex(x)}, {tex(y)}) = {tex(expr)}")
    fx, fy = sp.diff(expr, x), sp.diff(expr, y)
    fxx, fyy, fxy = sp.diff(expr, x, 2), sp.diff(expr, y, 2), sp.diff(expr, x, y)
    steps.add("Gradient", "Critical points satisfy f_x = 0 and f_y = 0.", rf"f_{{{x}}} = {tex(fx)},\quad f_{{{y}}} = {tex(fy)}")
    sols = aux(lambda: sp.solve([fx, fy], [x, y], dict=True), timeout=8.0)
    if sols is None:
        raise MathInputError("The critical points of this function could not be found in time.")
    sols = [s for s in sols if all(s.get(v) is not None and s[v].is_real is not False and abs(complex(sp.N(s[v])).imag) < 1e-12 for v in (x, y))]
    steps.add("Solve the system", f"{len(sols)} real critical point(s).", ",\\ ".join(rf"({tex(s[x])}, {tex(s[y])})" for s in sols) or r"\text{none}")
    D = sp.simplify(fxx * fyy - fxy ** 2)
    steps.add("Second-derivative test", "D = f_xx·f_yy − f_xy². D > 0 and f_xx > 0: minimum; D > 0 and f_xx < 0: maximum; D < 0: saddle.",
              rf"D = {tex(D)}")
    rows_tex, rows_txt, labelled = [], [], []
    for s in sols:
        dv, fv = sp.simplify(D.subs(s)), sp.simplify(fxx.subs(s))
        label = "saddle point" if dv.is_negative else "local minimum" if dv.is_positive and fv.is_positive else \
            "local maximum" if dv.is_positive and fv.is_negative else "inconclusive (D = 0)"
        val = sp.simplify(expr.subs(s))
        steps.add(f"Classify ({pt(s[x])}, {pt(s[y])})", f"D = {pt(dv)}, f_xx = {pt(fv)}: {label}; f = {pt(val)}.")
        rows_tex.append(rf"\text{{{label} at }} ({tex(s[x])},\ {tex(s[y])}):\ f = {tex(val)}")
        rows_txt.append(f"{label} at ({pt(s[x])}, {pt(s[y])}), f = {pt(val)}")
        if not label.startswith("inconclusive"):
            labelled.append((s, label))
    ans_tex = r"\\ ".join(rows_tex) or r"\text{no critical points}"
    steps.add("Final result", "; ".join(rows_txt) or "no critical points", ans_tex)
    ver = checked(V.verify_extrema_2d, expr, [x, y], labelled) if labelled else V.result(not sols, "symbolic", "No critical points to check." if not sols else "The test was inconclusive, so the classification is not verified.")
    out = result("Maxima, minima and saddle points", f"f({tex(x)}, {tex(y)}) = {tex(expr)}", steps, "; ".join(rows_txt), ans_tex, verification=ver)
    props = [{"label": "f_xx, f_yy, f_xy", "latex": rf"{tex(fxx)},\ {tex(fyy)},\ {tex(fxy)}", "text": f"{pt(fxx)}, {pt(fyy)}, {pt(fxy)}"}]
    return build_card_response("extrema", out, None, f"Extrema of {pt(expr)}", [], None, props)


EXTREMA_PATTERN = re.compile(
    r"^(?:the\s+)?(?:all\s+)?(?:local\s+|relative\s+|absolute\s+|global\s+)?"
    r"(?:max(?:ima|imum|imums)?|min(?:ima|imum|imums)?|extrema|extremum|extreme\s+(?:points|values)|critical\s+points?|stationary\s+points?|turning\s+points?)"
    r"(?:\s*(?:and|&|/|,)\s*(?:local\s+|relative\s+)?(?:max(?:ima|imum)?|min(?:ima|imum)?|saddle\s+points?)){0,2}"
    r"(?:\s+(?:points?|values?))?\s+(?:of|for)\s+(?:the\s+function\s+)?(?:f\s*\(\s*[a-z](?:\s*,\s*[a-z])*\s*\)\s*=\s*|y\s*=\s*|z\s*=\s*)?(.+?)"
    r"(?:\s+(?:on|in|over)\s+(?:the\s+interval\s+)?[\[(]\s*([^,\[\]()]+?)\s*,\s*([^,\[\]()]+?)\s*[\])])?$", flags=re.IGNORECASE)


def route_extrema(text: str) -> Optional[dict]:
    m = EXTREMA_PATTERN.match(text)
    if not m:
        return None
    expr = parse_math(m.group(1), "function")
    interval = (parse_point(m.group(2), "interval start"), parse_point(m.group(3), "interval end")) if m.group(2) else None
    return solve_extrema(expr, None, interval)


ORDER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def route_series(text: str) -> Optional[dict]:
    """Taylor / Maclaurin requests in many phrasings, e.g. 'Taylor expansion of sin(x) around 0 up to x^5'."""
    if not re.search(r"\b(taylor|maclaurin|power\s+series|series)\b", text, flags=re.IGNORECASE):
        return None
    t = text
    kind = re.search(r"\b(taylor|maclaurin)\b", t, flags=re.IGNORECASE)
    centre = None
    m = re.search(r"\s+(?:around|about|at|centered\s+at|centred\s+at|near)\s+(?:the\s+point\s+)?(?:[a-z]\s*=\s*)?(-?[^\s,]+)", t, flags=re.IGNORECASE)
    if m:
        centre, t = m.group(1), t[:m.start()] + " " + t[m.end():]
    n, terms = None, None
    pats = [
        (r"(?:up\s+to|upto|through|till|until|including)\s+(?:the\s+)?(?:[a-z]\s*\^\s*(\d+)|(\d+)(?:st|nd|rd|th)?[\s-]+(?:order|degree|power)|(?:order|degree|power)\s+(\d+))(?:\s+terms?)?", "deg"),
        (r"(?:of|to|with)\s+(?:order|degree)\s+(\d+)", "deg1"),
        (r"(?:the\s+)?(?:first\s+)?(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:non-?zero\s+)?terms?", "terms"),
        (r"(?:up\s+to|upto|to)\s+(\d+)\b", "plain"),
        (r"(?:order|degree)\s+(\d+)", "deg1"),
    ]
    for pat, how in pats:
        mm = re.search(r"\s*(?:,\s*)?" + pat, t, flags=re.IGNORECASE)
        if not mm:
            continue
        val = next(g for g in mm.groups() if g)
        val = ORDER_WORDS.get(val.lower(), None) or int(val)
        if how in ("deg", "deg1"):
            n = val + 1
        elif how == "terms":
            terms = val
        else:
            n = val
        t = t[:mm.start()] + " " + t[mm.end():]
        break
    t = re.sub(r"^(?:of\s+)", "", t.strip(), flags=re.IGNORECASE)
    t = re.sub(r"^(?:the\s+)?(?:first\s+few\s+terms\s+of\s+)?(?:(?:taylor|maclaurin|power)\s+)?(?:series|expansion|polynomial)(?:\s+(?:expansion|series))?\s*(?:of|for)?\s*", "",
               t.strip(), flags=re.IGNORECASE)
    t = re.sub(r"^(?:taylor|maclaurin)\s+(?:of|for)\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^(?:expand)\s+", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+(?:as\s+a\s+)?(?:taylor|maclaurin|power)\s+series$", "", t.strip(), flags=re.IGNORECASE)
    t = re.sub(r"^(?:f\s*\(\s*[a-z]\s*\)|y)\s*=\s*", "", t.strip())
    t = t.strip(" ,")
    if not t or re.search(r"\b(series|taylor|maclaurin|expansion)\b", t, flags=re.IGNORECASE):
        return None
    expr = parse_math(t, "function")
    x = parse_variable(None, expr)
    a = parse_point(centre, "centre") if centre else sp.Integer(0)
    if kind and kind.group(1).lower() == "maclaurin":
        a = sp.Integer(0)
    if terms:
        if terms < 1 or terms > 8:
            raise MathInputError("Ask for between 1 and 8 terms.")
        n = None
        for order in range(terms, 13):
            ser = aux(lambda o=order: sp.series(expr, x, a, o).removeO(), timeout=4.0)
            if ser is not None and len(sp.Add.make_args(sp.expand(ser))) >= terms:
                n = order
                break
        n = n or 12
    return solve_series(expr, x, a, n or 6)


# ---------------------------------------------------------------------------
# Natural-language router (one entry point for every subject)
# ---------------------------------------------------------------------------

SUBJECTS = {
    "calculus": "Calculus", "trigonometry": "Trigonometry", "linear_algebra": "Linear Algebra",
    "graphs": "Graphs & Curves", "algebra": "Algebra & Equations", "differential_equations": "Differential Equations",
}

SUBJECT_EXAMPLES = {
    "calculus": "d/dx (x^3 * sin(x)), integrate x^2 * sin(x) from 0 to 1, or limit of sin(3*x)/x as x -> 0",
    "trigonometry": "simplify sin(x)^2 + cos(x)^2, solve sin(x) = 1/2, or sin(30 deg)",
    "linear_algebra": "determinant of [[2, 5], [1, 3]] or eigenvalues of [[4, 1], [2, 3]]",
    "graphs": "sin(x), x^2 - 2",
    "algebra": "2x^2 + 3x - 5 = 0 or factor x^2 - 9",
    "differential_equations": "y' + 2y = 0 or y'' + y = sin(x)",
}

KNOWN_WORDS = set(n.lower() for n in FUNCTION_NAMES) | {
    "pi", "inf", "infinity", "theta", "alpha", "beta", "gamma", "delta", "phi", "omega", "lambda", "sigma", "tau",
    "exp", "sqrt", "log", "abs", "transpose",
}

LIMIT_PATTERN = re.compile(
    r"^(?:the\s+)?(?:limit|lim)\s*(?:of\s+)?(.+?)\s+as\s+([a-z])\s*(?:->|→|to|approaches|tends to|goes to)\s*(.+?)$",
    flags=re.IGNORECASE)


def _limit_point(raw: str):
    raw = raw.strip()
    direction = "+-"
    m = re.search(r"\s*(?:from the (left|right)|from (above|below))\s*$", raw, flags=re.IGNORECASE)
    if m:
        word = (m.group(1) or m.group(2)).lower()
        direction = "+" if word in ("right", "above") else "-"
        raw = raw[:m.start()]
    m = re.fullmatch(r"(.+?)\s*\^?\s*\(?([+-])\)?", raw)
    if m and m.group(1).strip() not in ("", "-", "+") and not re.fullmatch(r"[+-]?(?:oo|inf|infinity)", raw.strip()):
        raw, direction = m.group(1), m.group(2)
    return raw.strip(), direction


VAR_NAMES = r"(?:theta|phi|alpha|beta|[a-z])"


def guess_variable(body: str, given: str = "") -> str:
    """The variable to differentiate / integrate with respect to: x if present, otherwise the expression's own variable."""
    if given:
        return given
    try:
        e = parse_math(normalize_text(body), "expression")
    except MathInputError:
        return "x"
    names = sorted(s.name for s in e.free_symbols)
    if not names or "x" in names:
        return "x"
    for pref in ("t", "theta", "u", "v", "z", "s", "y", "n", "r"):
        if pref in names:
            return pref
    return names[0]


def rewrite_log_bases(text: str) -> str:
    """log10(x) -> log(x, 10), log_2(x) / log_(2)(x) -> log(x, 2)."""
    pattern = re.compile(r"\blog(?:\s*_\s*\(?\s*(\d+(?:\.\d+)?|e)\s*\)?|(10|2))\s*\(")
    for _ in range(10):
        m = pattern.search(text)
        if not m:
            break
        base = m.group(1) or m.group(2)
        start = m.end() - 1
        end = _matching_paren(text, start)
        if end < 0:
            break
        arg = text[start + 1:end]
        text = text[:m.start()] + (f"log({arg})" if base == "e" else f"log({arg}, {base})") + text[end + 1:]
    return text


# --- Pasted-question clean-up (textbooks, Google, ChatGPT, OCR) -------------------------

BULLET_PATTERN = re.compile(
    r"^\s*(?:[•·▪◦‣*.]+|\(?\d{1,3}\s*[.)]|(?:Q|Question|Problem|Ex|Example)\s*\.?\s*\d+\s*[:.)\-]?|\(?[a-hA-H]\s*[.)]|\(\s*(?:i{1,3}|iv|v|vi{1,3})\s*\))\s+",
    flags=re.IGNORECASE)
ACTION_PREFIX = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?(?:evaluate|find|compute|calculate|determine|work\s+out|what\s+is|what's|whats|give\s+me|show\s+me)\b"
    r"\s*(?:the\s+)?(?:(?:exact\s+)?value\s+of\s+)?:?\s*", flags=re.IGNORECASE)
INT_BOUND = r"(\{[^{}]*\}|-?\d+(?:\.\d+)?|-?(?:pi|oo|π|∞)|[a-z])"


def has_matrix_literal(text: str) -> bool:
    """True for [[1, 2], [3, 4]] or [1, 2; 3, 4], but not for a root index or a bracket used as a parenthesis."""
    if re.search(r"\[\s*\[", text):
        return True
    for m in re.finditer(r"\[", text):
        if text[max(0, m.start() - 5):m.start()] == "\\sqrt":
            continue
        depth, j = 0, m.start()
        for j in range(m.start(), len(text)):
            depth += text[j] == "["
            depth -= text[j] == "]"
            if depth == 0:
                break
        inner, depth2, top_sep = text[m.start() + 1:j], 0, False
        for ch in inner:
            depth2 += ch in "({"
            depth2 -= ch in ")}"
            if depth2 == 0 and ch in ",;":
                top_sep = True
        if top_sep:
            return True
    return False


def clean_question(raw: str) -> str:
    """Strip numbering, 'Evaluate'-style prefixes, LaTeX delimiters and Unicode so the router sees plain math."""
    s = raw.replace("\u00a0", " ").replace("\r", " ").replace("\n", " ").strip()
    # LaTeX math delimiters and spacing commands.
    s = re.sub(r"\$\$(.+?)\$\$", r" \1 ", s)
    s = re.sub(r"\$(.+?)\$", r" \1 ", s)
    s = re.sub(r"\\[()\[\]]", " ", s)
    s = re.sub(r"\\(?:displaystyle|textstyle|qquad|quad)\b", " ", s)
    s = re.sub(r"\\[,;:! ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for _ in range(3):
        before = s
        s = BULLET_PATTERN.sub("", s, count=1).strip()
        s = ACTION_PREFIX.sub("", s, count=1).strip()
        # "Solve" in front of an integral / limit / derivative adds nothing.
        s = re.sub(r"^solve\s*:?\s*(?=\\|lim\b|limit\b|int\b|integra|∫|d\s*/\s*d|deriv|differen)", "", s, flags=re.IGNORECASE).strip()
        if s == before:
            break
    s = re.sub(r"[\s.?!;:,]+$", "", s)
    # Unicode integral with limits: ∫_a^b f(x) dx -> integrate f(x) dx from a to b.
    m = re.match(r"^∫\s*_\s*" + INT_BOUND + r"\s*\^\s*" + INT_BOUND + r"\s*(.+)$", s)
    if m:
        lo, hi = (g[1:-1] if g.startswith("{") else g for g in (m.group(1), m.group(2)))
        s = f"integrate {m.group(3)} from {lo} to {hi}"
    for old, new in UNICODE_REPLACEMENTS:
        s = s.replace(old, new)
    s = re.sub(r"\s+", " ", s).strip()
    # Grouping brackets and braces become parentheses, except in matrices and real LaTeX.
    if "\\" not in s and not has_matrix_literal(s):
        s = s.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
        s = re.sub(r"\|([^|]+)\|", r"Abs(\1)", s)
    return s


def looks_garbled(text: str) -> bool:
    """Catch OCR noise such as 'L114 20' that SymPy would happily read as 2280*L."""
    t = text.strip()
    if re.search(r"\d\s+\d", t):                                   # two numbers with only a space between them
        return True
    if re.search(r"(?<![A-Za-z])[A-Za-z]\d{2,}\b", t):             # L114, x10
        return True
    if not re.search(r"[-+*/^=()|!]", t) and re.search(r"[A-Z]", t) and len(t) > 1:
        return True                                                # '2280L', 'L 114': no operators at all
    return False


GARBLED_MESSAGE = ("\"{text}\" doesn't look like a complete math problem. It may be a misread scan or a typo. "
                   "Please check the expression and edit it, for example by adding the missing operators (+, -, *, /, ^) "
                   "or brackets, then press Solve again.")


def chat_solve(message: str, subject: str) -> dict:
    subject = subject if subject in SUBJECTS else "algebra"
    raw = (message or "").strip()
    if not raw:
        raise MathInputError("Type a math problem first, or pick one of the examples.")
    if len(raw) > 1500:
        raise MathInputError("That message is too long. Please keep a problem under 1,500 characters.")
    # Worded university questions with inline LaTeX ("Find the radius of curvature of ... at $\theta = \pi$")
    # go to the advanced reader first; it returns None for anything it does not recognise.
    advanced_card = advanced.try_solve(raw, subject)
    if advanced_card is not None:
        return advanced_card
    raw = latex_matrices_to_text(raw)
    raw = clean_question(raw)
    if not raw:
        raise MathInputError("Type a math problem first, or pick one of the examples.")
    if "\\" in raw and not has_matrix_literal(raw):
        structure = detect_latex_structure(raw)
        if structure["kind"]:
            return solve_problem(raw, "latex", "auto", None)
        raw = latex_to_text(raw)
    elif looks_like_latex(raw) and not has_matrix_literal(raw):
        raw = raw.replace("{", "(").replace("}", ")")
    text = normalize_text(raw)
    low = text.lower()

    # Extrema on an interval such as [0, 3] must not be mistaken for a matrix.
    if "[" in text and EXTREMA_PATTERN.match(text):
        return route_extrema(text)
    # Linear algebra: anything with a matrix literal.
    if "[" in text:
        return solve_matrix_problem(text)

    # Engineering math with dedicated solvers: partial derivatives, extrema, Taylor / Maclaurin series.
    if re.search(r"partial|∂|^f_?\(?\{?[a-z]{1,4}\}?\)?\s*,?\s*(?:if|where|for|of|given|when|with)\b|^d\s*(?:\^\s*\d)?\s*(?:f\s*)?/\s*d\s*[a-z]", text, flags=re.IGNORECASE):
        out = route_partial(text)
        if out is not None:
            return out
    out = route_extrema(text)
    if out is not None:
        return out
    out = route_series(text)
    if out is not None:
        return out

    # "dy/dx if y = ...", "f'(x) where f(x) = ...", "y = ..., find dy/dx", "f(x) = ..., find f''(x)".
    ask = (r"(?:d\s*(?:\^\s*(\d))?\s*y\s*/\s*d\s*(" + VAR_NAMES + r")(?:\s*\^\s*\d)?|y\s*('{1,3})|f\s*('{1,3})\s*\(\s*(" + VAR_NAMES +
           r")\s*\)|(?:the\s+)?(second\s+|2nd\s+)?derivative)")
    fdef = r"(?:y|f\s*\(\s*" + VAR_NAMES + r"\s*\))\s*=\s*"
    m = re.match(r"^(?:find\s+|compute\s+|calculate\s+|determine\s+|what\s+is\s+)?" + ask +
                 r"\s*(?:,\s*)?(?:if|when|where|for|given(?:\s+that)?|of)\s+" + fdef + r"(.+)$", text, flags=re.IGNORECASE)
    body_g = 7
    if not m:
        m = re.match(r"^" + fdef + r"(.+?)\s*[,;.]\s*(?:then\s+|and\s+)?(?:find|compute|calculate|determine|what\s+is|get)?\s*" + ask + r"\s*\??$",
                     text, flags=re.IGNORECASE)
        body_g = 1
    if m:
        groups = m.groups()
        if body_g == 1:
            body, rest = groups[0], groups[1:]
        else:
            body, rest = groups[6], groups
        dnum, dvar, yp, fp, fvar, second = rest[0], rest[1], rest[2], rest[3], rest[4], rest[5]
        order = int(dnum) if dnum else len(yp or fp or "'") if (yp or fp) else (2 if second else 1)
        var = dvar or fvar or guess_variable(body)
        return solve_problem(f"d^{order}/d{var}^{order} {body}" if order > 1 else f"d/d{var} {body}", "text", "auto", None)

    # Roots / zeros of a function.
    m = re.match(r"^(?:all\s+)?(?:the\s+)?(?:real\s+)?(?:roots?|zeros?|zeroes|x-intercepts?|solutions?)\s+(?:of\s+|to\s+)?(?:the\s+)?(?:equation\s+|function\s+|polynomial\s+)?(.+)$",
                 text, flags=re.IGNORECASE)
    if m:
        body = re.sub(r"^(?:y|f\s*\(\s*[a-z]\s*\))\s*=\s*", "", m.group(1).strip())
        if "=" not in body:
            body += " = 0"
        return solve_problem(body, "text", "solve", None)

    # Differential equations.
    if looks_like_ode(text) or (subject == "differential_equations" and re.search(r"\by\b", text) and "=" in text and re.search(r"\b(ode|differential)\b", low)):
        return solve_ode(text)

    # Systems: "solve system: a, b" or several equations separated by commas / semicolons.
    body = re.sub(r"^(?:solve\s+)?(?:the\s+)?(?:linear\s+)?(?:system(?:\s+of\s+equations)?)\s*:?\s*", "", text, flags=re.IGNORECASE)
    body = re.sub(r"^solve\s+", "", body, flags=re.IGNORECASE)
    eq_parts = split_commas_top(body)
    if len(eq_parts) >= 2 and all("=" in p for p in eq_parts):
        eq_parts = [re.sub(r"^\s*and\s+", "", p, flags=re.IGNORECASE) for p in eq_parts]
        return solve_problem(";".join(eq_parts), "text", "auto", None)
    if " and " in body.lower() and body.count("=") >= 2:
        return solve_problem(";".join(re.split(r"\s+and\s+", body, flags=re.IGNORECASE)), "text", "auto", None)

    # Derivatives in words.
    m = re.match(r"^(?:the\s+)?(?:(first|second|third|fourth|fifth|sixth|\d+(?:st|nd|rd|th)?)\s+)?"
                 r"(?:derivative|differentiate|diff|derive)\s*(?:of\s+)?(.+?)(?:\s+(twice|three times))?$", text, flags=re.IGNORECASE)
    if m and m.group(2):
        word = (m.group(1) or "first").lower()
        order = ORDINALS[word] if word in ORDINALS else int(re.match(r"\d+", word).group(0))
        if m.group(3):
            order = 2 if m.group(3).lower() == "twice" else 3
        body, var = strip_wrt(m.group(2), "")
        body = re.sub(r"^(?:y|f\s*\(\s*[a-z]\s*\))\s*=\s*", "", body)
        var = guess_variable(body, var)
        return solve_problem(f"d^{order}/d{var}^{order} {body}" if order > 1 else f"d/d{var} {body}", "text", "auto", None)

    # Integrals in words.
    m = re.match(r"^(?:the\s+)?(?:(definite|indefinite)\s+)?(?:integrate|integral|antiderivative|anti-derivative|int)\s*(?:of\s+)?(.+)$",
                 text, flags=re.IGNORECASE)
    if m:
        body = m.group(2).strip()
        lower = upper = None
        fm = re.search(r"\s+(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+?)\s*$", body, flags=re.IGNORECASE)
        if fm:
            lower, upper, body = fm.group(1), fm.group(2), body[:fm.start()]
        body, var = strip_wrt(body, "")
        dm = re.search(r"\s*\*?\s*\bd(" + VAR_NAMES + r")\s*$", body)
        if dm:
            var, body = dm.group(1), body[:dm.start()]
        var = guess_variable(body, var)
        if fm is None:
            fm = re.search(r"\s+(?:from|between)\s+(.+?)\s+(?:to|and)\s+(.+?)\s*$", body, flags=re.IGNORECASE)
            if fm:
                lower, upper, body = fm.group(1), fm.group(2), body[:fm.start()]
        if not body.strip():
            raise MathInputError("Write the function to integrate, e.g. integrate x^2 * cos(x).")
        if lower is not None:
            return solve_problem(f"integrate {body} d{var} from {lower.replace(' ', '')} to {upper.replace(' ', '')}", "text", "auto", None)
        if m.group(1) and m.group(1).lower() == "definite":
            raise MathInputError("A definite integral needs limits, e.g. definite integral of e^(-x) from 0 to oo.")
        return solve_problem(f"integrate {body} d{var}", "text", "auto", None)

    # Limits in words.
    m = LIMIT_PATTERN.match(text)
    if m:
        point, direction = _limit_point(m.group(3))
        sign = direction if direction in "+-" and direction != "+-" else ""
        return solve_problem(f"lim {m.group(2)}->{point.replace(' ', '')}{sign} {m.group(1)}", "text", "auto", None)
    # lim x->0 f, lim (x -> 0) [f], lim_{x->0} f, limit x -> 0+ f
    m = re.match(r"^lim(?:it)?\s*_?\s*(\()?\s*([a-z])\s*(?:->|to|approaches|tends to)\s*([^\s()]+(?:\^?\([+-]\))?)\s*(?(1)\))\s*(?:of\s+)?(.+)$",
                 text, flags=re.IGNORECASE)
    if m:
        point, direction = _limit_point(m.group(3))
        sign = direction if direction in ("+", "-") else ""
        return solve_problem(f"lim {m.group(2)}->{point.replace(' ', '')}{sign} {m.group(4)}", "text", "auto", None)

    # Identities.
    m = re.match(r"^(?:prove|verify|show|check|confirm|is it true)(?:\s+that)?\s+(.+?=.+)$", text, flags=re.IGNORECASE)
    if m and m.group(1).count("=") == 1:
        lhs_t, rhs_t = m.group(1).split("=")
        return verify_identity(parse_math(lhs_t, "left side"), parse_math(rhs_t, "right side"))

    # Partial fractions.
    m = re.match(r"^(?:partial\s+fractions?(?:\s+decomposition)?|decompose|apart)\s*(?:of|for)?\s*(.+)$", text, flags=re.IGNORECASE)
    if m:
        expr = parse_math(m.group(1), "expression")
        return solve_partial_fractions(expr, parse_variable(None, expr))

    # Plot / graph.
    m = re.match(r"^(?:plot|graph|sketch|draw)\s*(?:of\s+|the\s+)?(.+)$", text, flags=re.IGNORECASE)
    if m or (subject == "graphs" and "=" not in re.sub(r"^\s*(?:y|f\s*\(\s*x\s*\))\s*=", "", text)):
        body = m.group(1) if m else text
        parts = [q for p in split_commas_top(body) for q in re.split(r"\s+and\s+", p)]
        parts = [re.sub(r"^\s*(?:and\s+)?(?:y|f\s*\(\s*x\s*\))\s*=\s*", "", p) for p in parts]
        parts = [p for p in parts if p]
        return solve_graph_mode(parts, None)

    # Simple command words.
    m = re.match(r"^(simplify|expand|factor|factorise|factorize|evaluate|approximate|numeric value of|decimal value of|solve)\s*(?:of\s+)?:?\s*(.+)$",
                 text, flags=re.IGNORECASE)
    if m:
        verb, body = m.group(1).lower(), m.group(2)
        if looks_garbled(body):
            raise MathInputError(GARBLED_MESSAGE.format(text=body))
        mode = {"factorise": "factor", "factorize": "factor", "approximate": "evaluate", "numeric value of": "evaluate",
                "decimal value of": "evaluate"}.get(verb, verb)
        variable = None
        if verb == "solve":
            body, variable = strip_wrt(body, "")
        parts = split_commas_top(body)
        if len(parts) > 1 and all("=" not in p for p in parts) and verb != "solve":
            raise MathInputError("Please send one expression at a time.")
        return solve_problem(body, "text", mode, variable or None)

    # Words that are not math usually mean a typo or an unsupported request.
    unknown = [w for w in re.findall(r"[A-Za-z]{3,}", text) if w.lower() not in KNOWN_WORDS]
    if unknown:
        raise MathInputError(f"I couldn't understand \"{unknown[0]}\". Write the problem with math notation or one of the "
                             "supported commands (solve, simplify, factor, expand, integrate, derivative, limit, series, plot).")

    if looks_garbled(text):
        raise MathInputError(GARBLED_MESSAGE.format(text=text))

    # Several plain expressions -> plot them together.
    parts = split_commas_top(text)
    if len(parts) > 1 and all("=" not in p for p in parts):
        return solve_graph_mode(parts, None)
    return solve_problem(text, "text", "auto", None)


# ---------------------------------------------------------------------------
# Chat response format
# ---------------------------------------------------------------------------

def compact_floats(values: List[Optional[float]]) -> List[Optional[float]]:
    return [None if v is None else float(f"{v:.6g}") for v in values]


def build_plot_data(graph: Optional[dict]) -> Optional[dict]:
    if not graph:
        return None
    try:
        data = graph_functions(";".join(graph["functions"]), graph["xmin"], graph["xmax"], 600, graph.get("shade"))
    except MathInputError:
        return None
    traces, markers = [], []
    for tr, name in zip(data["traces"], graph["labels"]):
        traces.append({"name": name, "x": compact_floats(tr["x"]), "y": compact_floats(tr["y"])})
    first = data["traces"][0] if data["traces"] else None
    if first and len(data["traces"]) <= 2:
        for r in first["roots"][:12]:
            markers.append({"x": r, "y": 0.0, "label": f"root x ≈ {r:.6g}"})
        if first["y_intercept"] is not None:
            markers.append({"x": 0.0, "y": float(f"{first['y_intercept']:.6g}"), "label": f"y-intercept {first['y_intercept']:.6g}"})
    shade = data.get("shade")
    if shade:
        shade = {"x": compact_floats(shade["x"]), "y": compact_floats(shade["y"])}
    return {"functions": graph["functions"], "labels": graph["labels"], "traces": traces, "markers": markers,
            "xmin": graph["xmin"], "xmax": graph["xmax"], "y_range": data["y_range"], "shade": shade,
            "shade_bounds": graph.get("shade")}


def numeric_for(card: dict) -> Optional[str]:
    if card.get("numeric_value"):
        return card["numeric_value"]
    value = card.get("value")
    if value is not None:
        try:
            v = sp.sympify(value)
        except (sp.SympifyError, TypeError, SyntaxError):
            v = None
        if v is not None and not v.is_Integer:
            return num_value(v)
        return None
    sols = card.get("solutions")
    if sols:
        nums = []
        for s in sols:
            try:
                n = num_value(sp.sympify(s))
            except (sp.SympifyError, TypeError, SyntaxError):
                n = None
            if n:
                nums.append(n)
        if nums and len(nums) == len(sols) and not all(re.fullmatch(r"-?\d+", n) for n in nums):
            return ", ".join(nums)
    return None


def to_chat_response(card: dict, subject: str) -> dict:
    steps = [{"number": s["number"], "title": s["title"], "explanation": s.get("text", ""), "latex": s.get("latex", ""),
              "badge": s.get("badge", "Step")} for s in card.get("steps", [])]
    props = list(card.get("properties") or [])
    graph = card.get("graph")
    if card.get("kind") == "graph" and graph and len(graph["functions"]) >= 1:
        try:
            x = sp.Symbol("x")
            f0 = parse_math(graph["functions"][0], "function")
            cp = aux(critical_points_property, f0, x, timeout=6.0)
            if cp:
                props.append(cp)
        except MathInputError:
            pass
    return {
        "ok": True,
        "subject": subject,
        "kind": card.get("kind"),
        "kind_label": card.get("kind_label") or KIND_LABELS.get(card.get("kind"), ""),
        "interpretation": re.sub(r"(?<=\d)\*(?=[A-Za-z(])", "", card.get("interpretation", {}).get("label", "")),
        "interpreted_latex": card.get("interpretation", {}).get("latex", ""),
        "answer_latex": card.get("answer", {}).get("latex", ""),
        "answer_text": card.get("answer", {}).get("text", ""),
        "general_latex": card.get("general_latex"),
        "numeric_value": numeric_for(card),
        "steps": steps,
        "alternate_forms": card.get("alternate_forms") or [],
        "properties": props,
        "plot_data": build_plot_data(graph),
        "verification": card.get("verification") or V.result(False, "none", "No independent check is available for this kind of answer."),
        "error": None,
    }


def chat_answer(message: str, subject: str) -> dict:
    return to_chat_response(chat_solve(message, subject), subject if subject in SUBJECTS else "algebra")


# ---------------------------------------------------------------------------
# Optional vision OCR (Claude or Gemini) for /api/ocr
# ---------------------------------------------------------------------------
# The user's key arrives in a request header, is used for this one call and is never stored or logged.
# Raw HTTPS (urllib) keeps requirements.txt to the six packages the project specifies.

OCR_PROMPT = (
    "Transcribe ONLY the exact mathematical expression or question in this image into clean LaTeX. "
    "Return ONLY the math/question text, with zero explanation and no markdown code fences."
)
GEMINI_DEFAULT_MODEL = "gemini-3.8-flash"
GEMINI_TIMEOUT = 25.0        # seconds per Gemini request (large phone photos upload slowly)
GEMINI_BUDGET = 75.0         # seconds for all Gemini attempts of one scan
GEMINI_RETRY_WAIT = 2.0      # seconds to wait before retrying a 503 / 429 once
GEMINI_BUSY_MESSAGE = "Google Gemini Vision is temporarily busy (503). Tap Retry in a few seconds, or edit the text below."
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_MODEL = "claude-opus-5-5"
ANTHROPIC_VERSION = "2026-10-21"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
OCR_MAX_BYTES = 8 * 1024 * 1024
OCR_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif"}


class VisionAPIError(MathInputError):
    """A vision provider error that keeps the HTTP status, so callers can react to a 404 (retired model)."""

    def __init__(self, message: str, code: Optional[int] = None, detail: str = "", timeout: bool = False):
        super().__init__(message)
        self.code = code
        self.detail = detail or message
        self.timeout = timeout

    @property
    def transient(self) -> bool:
        """Overload, rate limit or timeout: worth retrying or trying another model."""
        return self.timeout or self.code in (429, 500, 502, 503, 504)


def _http_json(req: urllib.request.Request, timeout: float) -> dict:
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8"))
            msg = (detail.get("error") or {}).get("message") or str(detail)[:200]
        except Exception:
            msg = str(exc.reason)
        if exc.code in (401, 403) or "API key not valid" in msg or "API_KEY_INVALID" in msg:
            raise VisionAPIError("The vision API rejected the key. Check it in Vision API Key settings.", exc.code, msg)
        if exc.code == 429:
            raise VisionAPIError("The vision API is rate-limiting this key. Wait a moment, or remove the key to use built-in OCR.", 429, msg)
        raise VisionAPIError(f"The vision API returned an error ({exc.code}): {msg}", exc.code, f"{exc.code}: {msg}")
    except (TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
            raise VisionAPIError("The vision API took too long to answer. Tap Retry, or edit the text below.",
                                 None, f"timed out after {timeout:g} s", timeout=True)
        raise VisionAPIError("Couldn't reach the vision API. Check your internet connection, or remove the key to use built-in OCR.",
                             None, "could not connect")


def _post_json(url: str, payload: dict, headers: dict, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                 headers={"content-type": "application/json", **headers})
    return _http_json(req, timeout)


def _get_json(url: str, headers: dict, timeout: float = 20.0) -> dict:
    return _http_json(urllib.request.Request(url, method="GET", headers=headers), timeout)


def claude_vision(image_b64: str, media_type: str, key: str) -> str:
    data = _post_json(ANTHROPIC_URL, {
        "model": ANTHROPIC_MODEL,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": image_b64}},
            {"type": "text", "text": OCR_PROMPT},
        ]}],
    }, {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION})
    if data.get("stop_reason") == "refusal":
        raise MathInputError("Claude declined to read this image. Try another screenshot, or remove the key to use built-in OCR.")
    return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


# Model that worked after auto-discovery, keyed by a hash of the API key and the requested model.
# Lives only in memory, so a restart simply discovers again; the key itself is never stored.
_GEMINI_MODEL_CACHE: Dict[Tuple[str, str], str] = {}
_GEMINI_EXCLUDE = ("embedding", "tts", "audio", "image", "live", "aqa", "robotics", "computer-use")


def _gemini_version(name: str) -> Optional[float]:
    m = re.match(r"gemini-(\d+(?:\.\d+)?)-", name.lower())
    return float(m.group(1)) if m else None


def normalize_gemini_model(model: str) -> str:
    """'models/gemini-3.8-flash' -> 'gemini-3.8-flash'; retired (< 3) or invalid names fall back to the default."""
    name = (model or "").strip()
    if name.lower().startswith("models/"):
        name = name[7:]
    version = _gemini_version(name)
    if not re.fullmatch(r"[A-Za-z0-9.\-]{1,60}", name) or (version is not None and version < 3):
        return GEMINI_DEFAULT_MODEL
    return name


def _gemini_rank(name: str) -> Optional[tuple]:
    """Sort key for a usable Flash model (smaller is better), or None to ignore it.

    Order: the default model, then flash-lite models (they rarely hit 503 overload spikes),
    then the other newest gemini-*-flash models, then aliases and previews, then 2.5 models last.
    """
    low = name.lower()
    if not low.startswith("gemini-") or "flash" not in low or any(w in low for w in _GEMINI_EXCLUDE):
        return None
    version = _gemini_version(low)
    if version is None and not low.startswith("gemini-flash"):
        return None
    if version is not None and version < 2.5:
        return None
    preview = any(w in low for w in ("preview", "exp"))
    lite = "lite" in low
    if low == GEMINI_DEFAULT_MODEL:
        tier = 0
    elif version is not None and version < 3:
        tier = 5
    elif preview:
        tier = 4
    elif version is None:
        tier = 3  # e.g. gemini-flash-latest
    elif lite:
        tier = 1
    else:
        tier = 2
    return (tier, -(version or 0.0), not low.endswith(("-flash", "-flash-lite")), len(low))


def discover_gemini_models(key: str) -> List[str]:
    """Flash models this key can call with generateContent, best first."""
    names: List[str] = []
    token = ""
    for _ in range(5):
        url = GEMINI_MODELS_URL + "?pageSize=1000" + (f"&pageToken={urllib.parse.quote(token)}" if token else "")
        data = _get_json(url, {"x-goog-api-key": key}, timeout=15.0)
        for m in data.get("models") or []:
            if "generateContent" in (m.get("supportedGenerationMethods") or []):
                names.append(str(m.get("name", "")).split("/", 1)[-1])
        token = data.get("nextPageToken") or ""
        if not token:
            break
    ranked = [(r, n) for n in dict.fromkeys(names) if (r := _gemini_rank(n)) is not None]
    return [n for _, n in sorted(ranked)]


def _gemini_call(name: str, body: dict, key: str, timeout: float = GEMINI_TIMEOUT) -> str:
    data = _post_json(GEMINI_URL.format(model=name), body, {"x-goog-api-key": key}, timeout=timeout)
    cands = data.get("candidates") or []
    text = "".join(p.get("text", "") for p in (cands[0].get("content") or {}).get("parts", []) if not p.get("thought")) if cands else ""
    if not text.strip():
        raise VisionAPIError("Gemini returned no text.", None, "returned no text")
    return text


def gemini_generate(body: dict, key: str, model: str = "", budget: float = GEMINI_BUDGET, timeout: float = GEMINI_TIMEOUT) -> str:
    """One Gemini generateContent call with automatic fallback (shared by Vision OCR and the intent translator).

    1. Try the requested model (default gemini-3.8-flash), or the model that worked last time for this key.
    2. A 503 / 429 is retried once after 2 s.
    3. On any other failure, list the key's models and try the best candidates (flash-lite first) until one works.
    All attempts share a time budget. If all fail, raise one short message; the per-model log stays in .detail.
    """
    requested = normalize_gemini_model(model)
    cache_key = (hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], requested)
    attempts: List[Tuple[str, VisionAPIError]] = []
    tried = set()
    deadline = time.monotonic() + budget

    def attempt(name: str) -> Optional[str]:
        tried.add(name)
        for retry in (False, True):
            left = deadline - time.monotonic()
            if left < 3:
                return None
            try:
                text = _gemini_call(name, body, key, timeout=min(timeout, left))
            except VisionAPIError as exc:
                if "rejected the key" in str(exc):
                    raise
                if exc.code in (429, 503) and not retry and deadline - time.monotonic() > GEMINI_RETRY_WAIT + 5:
                    time.sleep(GEMINI_RETRY_WAIT)
                    continue
                attempts.append((name, exc))
                return None
            if name != requested:
                _GEMINI_MODEL_CACHE[cache_key] = name
            return text
        return None

    cached = _GEMINI_MODEL_CACHE.get(cache_key)
    for name in ([cached] if cached else []) + [requested]:
        if name not in tried:
            text = attempt(name)
            if text is not None:
                return text
    _GEMINI_MODEL_CACHE.pop(cache_key, None)
    discovered: List[str] = []
    if deadline - time.monotonic() > 5:
        try:
            discovered = discover_gemini_models(key)
        except VisionAPIError as exc:
            if "rejected the key" in str(exc):
                raise
            attempts.append(("model list", exc))
    for name in [n for n in discovered if n not in tried][:4]:
        text = attempt(name)
        if text is not None:
            return text
    raise gemini_failure(attempts)


def gemini_vision(image_b64: str, media_type: str, key: str, model: str = "") -> str:
    """Gemini Vision OCR (see gemini_generate for the retry / fallback rules)."""
    body = {"contents": [{"parts": [{"inline_data": {"mime_type": media_type, "data": image_b64}}, {"text": OCR_PROMPT}]}]}
    return gemini_generate(body, key, model)


def gemini_failure(attempts: List[Tuple[str, "VisionAPIError"]]) -> VisionAPIError:
    """One short, user-facing error for a failed Gemini scan; the full per-model log goes into .detail."""
    log = "; ".join(f"{n}: {e.detail}" for n, e in attempts) or "no usable Gemini Flash model was found for this key"
    model_errors = [e for n, e in attempts if n != "model list"]
    if model_errors and all(e.transient for e in model_errors):
        if all(e.timeout for e in model_errors):
            msg = "Google Gemini Vision took too long to answer. Tap Retry in a few seconds, or edit the text below."
        elif all(e.code == 429 for e in model_errors):
            msg = "Google Gemini Vision is rate-limiting this key (429). Tap Retry in a few seconds, or edit the text below."
        else:
            msg = GEMINI_BUSY_MESSAGE
        err = VisionAPIError(msg, 503, log)
    else:
        first = next((e for e in model_errors if not e.transient), model_errors[0] if model_errors else None)
        reason = first.detail if first else log
        reason = reason if len(reason) <= 160 else reason[:157] + "…"
        err = VisionAPIError(f"Gemini Vision couldn't read this image ({reason}). Edit the text below or try again.", None, log)
    err.retryable = err.code == 503
    return err


def clean_ocr_reply(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text).strip()
    text = re.sub(r"^\$\$|\$\$$", "", text).strip()
    text = re.sub(r"^\$|\$$", "", text).strip()
    text = re.sub(r"\s*\n\s*", " ", text).strip("` ")
    if not text or text.upper() == "NONE":
        raise MathInputError("No math was found in that image. Try a clearer or tighter crop.")
    return text


def server_vision_provider() -> str:
    """Which vision key the server itself holds (from Render / .env environment variables)."""
    if (os.getenv("GEMINI_API_KEY") or "").strip():
        return "gemini"
    if (os.getenv("ANTHROPIC_API_KEY") or "").strip():
        return "anthropic"
    return "none"


def vision_candidates(request: Request) -> List[tuple]:
    """(provider, key) pairs to try: server keys first, then the browser's own key from the request headers."""
    out = []
    for env, provider in (("GEMINI_API_KEY", "gemini"), ("ANTHROPIC_API_KEY", "anthropic")):
        k = (os.getenv(env) or "").strip()
        if k:
            out.append((provider, k))
    for header, provider in (("x-gemini-key", "gemini"), ("x-anthropic-key", "anthropic")):
        k = (request.headers.get(header) or "").strip()
        if k:
            out.append((provider, k))
    legacy = (request.headers.get("x-vision-key") or "").strip()
    if legacy:
        provider = (request.headers.get("x-vision-provider") or "auto").strip().lower()
        if provider not in ("gemini", "anthropic"):
            provider = "gemini" if legacy.startswith("AIza") else "anthropic"
        out.append((provider, legacy))
    seen, unique = set(), []
    for item in out:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


# ---------------------------------------------------------------------------
# Gemini intent translator: natural language -> one JSON command (translation only, never solving)
# ---------------------------------------------------------------------------
# The local deterministic parser always runs first. Only when it cannot read a question is Gemini asked to
# translate the wording into a structured command. SymPy / NumPy / SciPy then solve that command and
# verifier.py checks it, exactly as for typed input. Gemini's output is never shown as an answer.

INTENT_OPERATIONS = (
    "derivative", "partial_derivative", "integral_indef", "integral_def", "limit", "solve", "system", "ode", "taylor",
    "extrema", "simplify", "factor", "expand", "partial_fractions", "matrix_det", "matrix_inv", "matrix_rref",
    "matrix_rank", "matrix_eigen", "graph",
)
TRANSLATOR_BUDGET = 20.0
TRANSLATOR_TIMEOUT = 15.0
INTENT_SAFE = re.compile(r"^[A-Za-z0-9_+\-*/^().,=\[\] ;'<>|!]*$")

INTENT_PROMPT = """You are a TRANSLATOR for a computer-algebra system, not a solver.
Rewrite the user's math question as exactly ONE JSON object and nothing else:
{{"operation": "<op>", "expr": "<expression>", "var": "<variable>", "extra": {{}}}}

Allowed operations: {ops}.
Rules:
- NEVER compute, simplify, evaluate or state the answer. Only copy the problem into SymPy syntax.
- expr uses SymPy syntax: * for multiplication, ^ or ** for powers, exp(x), log(x) (natural log), sqrt(x), Abs(x),
  pi, E, oo for infinity, asin/acos/atan. Matrices are written [[1,2],[3,4]].
- solve: expr is the equation "lhs = rhs" (use "= 0" if there is no right side).
- system: expr is the equations separated by ";".
- ode: expr is the differential equation using y, y', y'' and "="; extra.ics is a list such as ["y(0)=1", "y'(0)=0"].
- derivative: extra.order (integer, default 1).
- partial_derivative: extra.vars is the list of variables in differentiation order, e.g. ["x", "y"].
- integral_def: extra.lower and extra.upper.
- limit: extra.point and extra.direction ("+", "-" or "+-").
- taylor: extra.point (default 0) and extra.order = the highest power to include.
- extrema: optional extra.interval = [a, b].
- graph: expr holds one or more functions separated by ";".
- matrix_*: expr is the matrix literal.
- If the text is not a math problem, return {{"operation": "none"}}.

Question: <<<{question}>>>"""


def _intent_str(value, what: str, limit: int = 400) -> str:
    text = str(value if value is not None else "").strip()
    if len(text) > limit or "__" in text or not INTENT_SAFE.match(text):
        raise MathInputError(f"The translated {what} contains characters that are not allowed.")
    return text


def intent_to_command(intent: dict) -> str:
    """Turn a validated JSON intent into a plain command for the deterministic local parser."""
    if not isinstance(intent, dict):
        raise MathInputError("The translator did not return a JSON object.")
    op = str(intent.get("operation", "")).strip().lower()
    if op == "none":
        raise MathInputError("That doesn't look like a math problem. Try something like: 2x^2 + 3x - 5 = 0.")
    if op not in INTENT_OPERATIONS:
        raise MathInputError(f"The translator returned an unknown operation \"{op[:30]}\".")
    expr = _intent_str(intent.get("expr"), "expression")
    if not expr:
        raise MathInputError("The translator returned an empty expression.")
    var = _intent_str(intent.get("var") or "", "variable", 12)
    if var and not re.fullmatch(r"[A-Za-z]{1,2}", var):
        var = ""
    extra = intent.get("extra") if isinstance(intent.get("extra"), dict) else {}
    get = lambda k, d="": _intent_str(extra.get(k, d), k, 60)
    # Translator, never solver: an answer such as "4" in place of a problem is refused.
    if op not in ("simplify", "factor", "expand", "graph") and not op.startswith("matrix") and not re.search(r"[A-Za-z]", expr):
        raise MathInputError("The translator returned a number instead of the problem, so it was ignored.")
    v = var or "x"
    if op == "derivative":
        k = get("order", "1") or "1"
        k = int(k) if k.isdigit() and 1 <= int(k) <= 10 else 1
        return f"d^{k}/d{v}^{k} {expr}" if k > 1 else f"d/d{v} {expr}"
    if op == "partial_derivative":
        vars_ = extra.get("vars") if isinstance(extra.get("vars"), list) else [v]
        vars_ = [_intent_str(x, "variable", 4) for x in vars_][:6]
        if not vars_ or not all(re.fullmatch(r"[A-Za-z]", x) for x in vars_):
            raise MathInputError("The translator returned invalid partial-derivative variables.")
        return f"partial derivative of {expr} with respect to {' then '.join(vars_)}"
    if op == "integral_indef":
        return f"integrate {expr} d{v}"
    if op == "integral_def":
        lo, hi = get("lower"), get("upper")
        if not lo or not hi:
            raise MathInputError("The translator did not give both integration limits.")
        return f"integrate {expr} d{v} from {lo.replace(' ', '')} to {hi.replace(' ', '')}"
    if op == "limit":
        point = (get("point", "0") or "0").replace(" ", "")
        direction = get("direction", "+-")
        sign = direction if direction in ("+", "-") else ""
        return f"lim {v}->{point}{sign} {expr}"
    if op == "solve":
        eqn = expr if "=" in expr else f"{expr} = 0"
        return f"solve {eqn}" + (f" for {var}" if var else "")
    if op == "system":
        parts = [p.strip() for p in expr.split(";") if p.strip()]
        if len(parts) < 2:
            raise MathInputError("A system needs at least two equations.")
        return ", ".join(parts)
    if op == "ode":
        ics = extra.get("ics") if isinstance(extra.get("ics"), list) else []
        ics = [_intent_str(c, "initial condition", 40) for c in ics][:4]
        return ", ".join([expr] + ics)
    if op == "taylor":
        point = get("point", "0") or "0"
        order = get("order", "5") or "5"
        order = order if order.isdigit() else "5"
        return f"Taylor series of {expr} around {point.replace(' ', '')} up to {v}^{order}"
    if op == "extrema":
        interval = extra.get("interval")
        if isinstance(interval, list) and len(interval) == 2:
            a, b = (_intent_str(t, "interval", 30) for t in interval)
            return f"local maxima and minima of {expr} on ({a}, {b})"
        return f"local maxima and minima of {expr}"
    if op in ("simplify", "factor", "expand"):
        return f"{op} {expr}"
    if op == "partial_fractions":
        return f"partial fractions of {expr}"
    if op.startswith("matrix"):
        if "[" not in expr:
            raise MathInputError("The translator did not return a matrix.")
        word = {"matrix_det": "determinant", "matrix_inv": "inverse", "matrix_rref": "rref", "matrix_rank": "rank",
                "matrix_eigen": "eigenvalues"}[op]
        return f"{word} of {expr}"
    if op == "graph":
        return "plot " + ", ".join(p.strip() for p in expr.split(";") if p.strip())
    raise MathInputError("The translator returned an unsupported operation.")


def parse_intent_json(text: str) -> dict:
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t).strip()
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        raise MathInputError("The translator did not return JSON.")
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        raise MathInputError("The translator returned invalid JSON.")
    return data


def translate_intent(question: str, key: str, model: str = "") -> dict:
    body = {
        "contents": [{"parts": [{"text": INTENT_PROMPT.format(ops=", ".join(INTENT_OPERATIONS), question=question[:1200])}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    return parse_intent_json(gemini_generate(body, key, model, budget=TRANSLATOR_BUDGET, timeout=TRANSLATOR_TIMEOUT))


def translator_key(request: Request) -> Tuple[str, str]:
    """Gemini key for the translator: the server's GEMINI_API_KEY first, then the browser's own Gemini key."""
    key = (os.getenv("GEMINI_API_KEY") or "").strip() or (request.headers.get("x-gemini-key") or "").strip()
    return key, (request.headers.get("x-gemini-model") or "").strip()


def translatable(message: str) -> bool:
    """Worth asking the translator: there are real words in it (garbled OCR such as 'L114 20' is not)."""
    words = re.findall(r"[A-Za-z]{3,}", message or "")
    return len(words) >= 2 and not looks_garbled(message)


def chat_from_intent(message: str, subject: str, intent: dict, model_used: str) -> dict:
    command = intent_to_command(intent)
    out = chat_answer(command, subject)
    shown = {k: intent.get(k) for k in ("operation", "expr", "var", "extra") if intent.get(k) not in (None, "", {})}
    note = {"number": 0, "title": "Translate the wording (Gemini, translation only)",
            "explanation": f"The built-in parser could not read this phrasing, so Gemini translated it into a structured command: "
                           f"{json.dumps(shown, ensure_ascii=False)[:300]}. Gemini does not solve anything: SymPy solved the command "
                           f"\"{command}\" and verifier.py checked the result.",
            "latex": "", "badge": "Translator"}
    out["steps"] = [note] + out.get("steps", [])
    for i, s_ in enumerate(out["steps"], 1):
        s_["number"] = i
    out["translated"] = {"engine": "gemini", "intent": shown, "command": command}
    return out


# ---------------------------------------------------------------------------
# API models and routes
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str = ""
    subject: str = "algebra"


class GraphRequest(BaseModel):
    functions: str = ""
    xmin: float = -10
    xmax: float = 10
    points: int = 800
    shade_from: Optional[float] = None
    shade_to: Optional[float] = None


def error_payload(message: str, subject: str = "") -> dict:
    example = SUBJECT_EXAMPLES.get(subject)
    return {"ok": False, "error": message, "example": example,
            "hint": f"Try something like: {example}" if example else None}


def respond(func: Callable, req, subject: str = "") -> JSONResponse:
    try:
        return JSONResponse(run_limited(func, req))
    except MathInputError as exc:
        return JSONResponse(error_payload(str(exc), subject), status_code=400)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError, IndexError, KeyError,
            sp.PolynomialError, sp.SympifyError, RecursionError):
        return JSONResponse(error_payload("SymPy could not solve this one. Check the input or try a simpler form.", subject),
                            status_code=400)
    except Exception:
        return JSONResponse(error_payload("Something went wrong while solving this problem. Try rewriting it in a simpler form.", subject),
                            status_code=500)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse({"ok": False, "error": "Some fields are missing or have the wrong type."}, status_code=422)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


APP_VERSION = "4.3.0-tough300"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": APP_VERSION}


@app.post("/api/chat")
def api_chat(req: ChatRequest, request: Request):
    """Local deterministic parser first; if it cannot read the wording, Gemini translates it (never solves it)."""
    first = respond(lambda r: chat_answer(r.message, r.subject), req, req.subject)
    if first.status_code != 400:
        return first
    key, model = translator_key(request)
    if not key or not translatable(req.message):
        return first
    try:
        intent = translate_intent(req.message, key, model)
    except MathInputError:
        return first  # translator unavailable or busy: keep the local parser's message
    resp = respond(lambda r: chat_from_intent(r.message, r.subject, intent, model), req, req.subject)
    if resp.status_code != 200:
        return first
    return resp


@app.post("/api/solve")
def api_solve(req: ChatRequest, request: Request):
    return api_chat(req, request)


@app.post("/api/graph")
def api_graph(req: GraphRequest):
    shade = [req.shade_from, req.shade_to] if req.shade_from is not None and req.shade_to is not None else None

    def sample(r):
        data = graph_functions(r.functions, r.xmin, r.xmax, r.points, shade)
        for tr in data["traces"]:
            tr["x"], tr["y"] = compact_floats(tr["x"]), compact_floats(tr["y"])
        return data
    return respond(sample, req)


@app.get("/api/ocr/status")
def api_ocr_status() -> dict:
    provider = server_vision_provider()
    return {"vision_enabled": provider != "none", "provider": provider}


@app.post("/api/ocr")
def api_ocr(request: Request, image: UploadFile = File(...)):
    candidates = vision_candidates(request)
    model = (request.headers.get("x-gemini-model") or "").strip()
    if not candidates:
        return JSONResponse({"ok": True, "engine": "browser", "text": None,
                             "message": "No vision key is set, so the browser's built-in OCR (Tesseract.js) reads the image."})
    media_type = (image.content_type or "").lower()
    if media_type not in OCR_TYPES:
        return JSONResponse(error_payload("Please use a PNG, JPG, WEBP or GIF image."), status_code=400)
    content = image.file.read(OCR_MAX_BYTES + 1)
    if len(content) > OCR_MAX_BYTES:
        return JSONResponse(error_payload("That image is larger than 8 MB. Please crop it or use a smaller screenshot."), status_code=400)
    b64 = base64.b64encode(content).decode("ascii")
    last = None
    for provider, key in candidates:
        try:
            raw = gemini_vision(b64, media_type, key, model) if provider == "gemini" else claude_vision(b64, media_type, key)
            return JSONResponse({"ok": True, "engine": "gemini" if provider == "gemini" else "claude", "text": clean_ocr_reply(raw)})
        except MathInputError as exc:
            last = exc
    payload = error_payload(str(last))
    payload["retryable"] = bool(getattr(last, "retryable", False) or getattr(last, "transient", False))
    if isinstance(last, VisionAPIError) and last.detail != str(last):
        payload["details"] = last.detail[:2000]  # full per-model log for debugging; the UI shows only the short error
    return JSONResponse(payload, status_code=502)


if __name__ == "__main__":
    import uvicorn

    # On Render (PORT is set) listen on all interfaces; locally stay on 127.0.0.1.
    uvicorn.run("app:app", host="0.0.0.0" if "PORT" in os.environ else "127.0.0.1", port=int(os.environ.get("PORT", "8000")))
