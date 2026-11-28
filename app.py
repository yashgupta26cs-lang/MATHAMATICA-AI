"""
MATHEMATICA AI - FastAPI + SymPy backend.

Step-by-step calculus, trigonometry, algebra and graphing with a
Wolfram Alpha-style 4-card answer (interpretation, steps, plot, properties).

Run locally:
    pip install -r requirements.txt
    uvicorn app:app --reload

Deploy on Render:
    Build command: pip install -r requirements.txt
    Start command: uvicorn app:app --host 0.0.0.0 --port $PORT
"""

import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Callable, List, Optional

import mpmath
import sympy as sp
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel
from sympy.integrals.manualintegrate import integral_steps, Rule as IntegralRule
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "templates" / "index.html"

app = FastAPI(title="MATHEMATICA AI", version="2.0.0")

# A small worker pool so a very slow computation cannot block the server forever.
EXECUTOR = ThreadPoolExecutor(max_workers=4)
TIME_LIMIT_SECONDS = 12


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
    future = EXECUTOR.submit(func, *args)
    try:
        return future.result(timeout=TIME_LIMIT_SECONDS)
    except FutureTimeout:
        raise MathInputError("This problem is taking too long to solve. Try a simpler expression.")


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


def solve_indefinite(expr: sp.Expr, x: sp.Symbol) -> dict:
    steps = Steps()
    head = rf"\int {tex(expr)}\,d{tex(x)}"
    steps.add("Interpret the input", f"Find the antiderivative of {pt(expr)} with respect to {x}.", head)
    F = antiderivative_with_steps(expr, x, steps)
    check = sp.simplify(sp.diff(F, x) - expr)
    if check == 0:
        steps.add("Check by differentiating", "Differentiating the answer gives back the original integrand.",
                  f"{d_latex(F, x)} = {tex(expr)}")
    steps.add("Add the constant of integration", "Every antiderivative is only defined up to a constant C.",
              f"{head} = {tex(F)} + C")
    return result("Indefinite integral", head, steps, f"{pt(F)} + C", f"{head} = {tex(F)} + C")


def solve_definite(expr: sp.Expr, x: sp.Symbol, a: sp.Expr, b: sp.Expr) -> dict:
    steps = Steps()
    head = rf"\int_{{{tex(a)}}}^{{{tex(b)}}} {tex(expr)}\,d{tex(x)}"
    steps.add("Interpret the input", f"Integrate {pt(expr)} from {pt(a)} to {pt(b)}.", head)
    F = antiderivative_with_steps(expr, x, steps)
    value = sp.simplify(sp.integrate(expr, (x, a, b)))
    if value.has(sp.Integral) or value is sp.nan:
        raise MathInputError("This definite integral could not be evaluated. It may diverge, for example when the function is undefined inside the interval.")
    if a.is_finite and b.is_finite:
        Fb, Fa = sp.simplify(F.subs(x, b)), sp.simplify(F.subs(x, a))
        steps.add(
            "Fundamental Theorem of Calculus",
            f"Evaluate the antiderivative F({x}) = {pt(F)} at the bounds: F({pt(b)}) − F({pt(a)}).",
            rf"\left[{tex(F)}\right]_{{{tex(a)}}}^{{{tex(b)}}} = F({tex(b)}) - F({tex(a)})",
        )
        if Fb.is_finite and Fa.is_finite and sp.simplify(Fb - Fa - value) == 0:
            steps.add("Substitute the bounds", f"F({pt(b)}) = {pt(Fb)} and F({pt(a)}) = {pt(Fa)}.",
                      rf"\left({tex(Fb)}\right) - \left({tex(Fa)}\right) = {tex(value)}")
        else:
            steps.add("Handle the discontinuity", "The antiderivative is not continuous on the whole interval, so the value is computed with limits.",
                      f"{head} = {tex(value)}")
    else:
        steps.add("Improper integral", "A bound is infinite, so take the limit of F at that bound.",
                  f"{head} = {tex(value)}")
    if value in (sp.oo, -sp.oo, sp.zoo):
        steps.add("Conclusion", "The integral diverges (its value is infinite).", f"{head} = {tex(value)}")
    steps.add("Final result", f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}")
    return result("Definite integral", head, steps, f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}")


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
                          rf"{head}\ \text{{does not exist}}")
        value = right
    else:
        value = sp.limit(expr, x, point, direction)
    if isinstance(value, sp.AccumBounds):
        steps.add("Conclusion", f"The function keeps oscillating between {pt(value.min)} and {pt(value.max)}, so there is no single limit.")
        return result("Limit", head, steps, "The limit does not exist (the function oscillates).", rf"{head}\ \text{{does not exist}}")
    value = sp.simplify(value)
    steps.add("Final result", f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}")
    return result("Limit", head, steps, f"{pt(value)}{approx_text(value)}", f"{head} = {tex(value)}")


# ---------------------------------------------------------------------------
# Trigonometry
# ---------------------------------------------------------------------------

def to_sin_cos(expr: sp.Expr) -> sp.Expr:
    return expr.replace(sp.tan, lambda a: sp.sin(a) / sp.cos(a)) \
               .replace(sp.cot, lambda a: sp.cos(a) / sp.sin(a)) \
               .replace(sp.sec, lambda a: 1 / sp.cos(a)) \
               .replace(sp.csc, lambda a: 1 / sp.sin(a))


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
    if sp.count_ops(expr) < sp.count_ops(current):
        current = expr
        steps.add("Already simple", "The original expression is already in its simplest form.")
    steps.add("Final simplified result", pt(current), f"{tex(expr)} = {tex(current)}")
    return result("Simplify", tex(expr), steps, pt(current), f"{tex(expr)} = {tex(current)}")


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
    return result("Expand", tex(expr), steps, pt(expanded), f"{tex(expr)} = {tex(expanded)}")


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

    general = sp.solveset(expr, x, sp.S.Reals)
    principal = sp.solveset(expr, x, sp.Interval.Ropen(0, 2 * sp.pi))
    if isinstance(general, sp.ConditionSet) or isinstance(principal, sp.ConditionSet):
        roots = numeric_roots_in(expr, x, 0.0, 2 * math.pi)
        if not roots:
            raise MathInputError("SymPy could not solve this equation and no numeric solutions were found in [0, 2π).")
        nums = ", ".join(f"{r:.6g}" for r in roots)
        steps.add("Solve numerically", "There is no neat exact formula, so solve numerically in [0, 2π).",
                  rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.6g}" for r in roots))
        return result("Solve trig equation", head, steps, f"{x} ≈ {nums} (in [0, 2π))", rf"{tex(x)} \approx " + ",\\ ".join(f"{r:.6g}" for r in roots))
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
        return result("Solve trig equation", head, steps, f"{x} = {sol_txt} in [0, 2π)",
                      rf"{tex(x)} = {sol_tex}\quad \text{{in }} [0, 2\pi)",
                      general_latex=rf"{tex(x)} \in {tex(general)}")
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


def algebra_solve(eq: sp.Eq, var: Optional[str]) -> dict:
    steps = Steps()
    expr = eq.lhs - eq.rhs
    x = parse_variable(var, expr)
    head = f"{tex(eq.lhs)} = {tex(eq.rhs)}"
    steps.add("Interpret the input", f"Solve {pt(eq.lhs)} = {pt(eq.rhs)} for {x}.", head)
    if x not in expr.free_symbols:
        if sp.simplify(expr) == 0:
            steps.add("Identity", "Both sides are always equal, so every value is a solution.")
            return result("Solve equation", head, steps, f"All values of {x}", rf"{tex(x)} \in \mathbb{{C}}")
        if not expr.free_symbols:
            steps.add("Contradiction", f"Moving everything to one side leaves {pt(expr)} = 0, which is never true.", f"{tex(expr)} = 0")
            return result("Solve equation", head, steps, "No solution", r"\text{No solution}")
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
                steps.add("Identity", "The equation simplifies to 0 = 0, so every value works.")
                return result("Solve equation", head, steps, f"All values of {x}", rf"{tex(x)} \in \mathbb{{C}}")
            steps.add("Contradiction", f"The equation simplifies to {pt(standard)} = 0, which is never true.")
            return result("Solve equation", head, steps, "No solution", r"\text{No solution}")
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
        if expr.has(sp.Abs):
            xr = sp.Symbol(x.name, real=True)
            steps.add("Split the absolute value", "|u| = c means u = c or u = −c, so solve over the real numbers.")
            sols = [s_.subs(xr, x) for s_ in sp.solve(sp.Eq(eq.lhs.subs(x, xr), eq.rhs.subs(x, xr)), xr)]
        else:
            sols = list(sp.solve(sp.Eq(eq.lhs, eq.rhs), x))
        if not sols:
            raise MathInputError("No solution could be found for this equation.")
    if excluded:
        kept = [s for s in sols if all(sp.simplify(s - e) != 0 for e in excluded)]
        if len(kept) != len(sols):
            steps.add("Reject excluded values", f"{x} cannot make the denominator zero ({', '.join(pt(e) for e in excluded)}).")
        sols = kept
    verify_solutions(eq, x, sols, steps)
    if not sols:
        steps.add("Final result", "No solution.")
        return result("Solve equation", head, steps, "No solution", r"\text{No solution}")
    ans_txt = ", ".join(f"{x} = {pt(s)}" for s in sols)
    ans_tex = ",\\quad ".join(f"{tex(x)} = {tex(s)}" for s in sols)
    steps.add("Final result", ans_txt, ans_tex)
    return result("Solve equation", head, steps, ans_txt, ans_tex, solutions=[str(s) for s in sols])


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
    return result("Factor", tex(expr), steps, pt(factored), f"{tex(expr)} = {tex(factored)}")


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
        return result("System of equations", head, steps, "; ".join(sols_txt), r",\quad ".join(sols_tex))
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
    return result("System of equations", head, steps, ans_txt, ans_tex)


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


def find_roots(f: Callable, lo: float, hi: float, samples: int = 1200) -> List[float]:
    """Find real roots of f in [lo, hi] by sign changes and touching points."""
    xs = [lo + (hi - lo) * i / samples for i in range(samples + 1)]
    ys = [safe_value(f, xv) for xv in xs]
    finite = [abs(y) for y in ys if y is not None]
    scale = max(1.0, sorted(finite)[len(finite) // 2] if finite else 1.0)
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
            for i in range(1, len(ys)):
                a, b = ys[i - 1], ys[i]
                if a is not None and b is not None and a * b < 0 and abs(a - b) > 2 * limit:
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
    m = re.match(r"^d(?:\^(\d+))?\s*/\s*d([a-z])(?:\^\d+)?\s*(.+)$", s, flags=re.IGNORECASE)
    if m:
        return {"kind": "derivative", "body": m.group(3), "var": m.group(2), "order": int(m.group(1) or 1)}
    m = re.match(r"^(?:integrate|integral|int|∫)\s*(.+)$", s, flags=re.IGNORECASE)
    if m:
        body, lower, upper = m.group(1).strip(), None, None
        fm = re.search(r"\s+from\s+(\S+)\s+to\s+(\S+)\s*$", body, flags=re.IGNORECASE)
        if fm:
            lower, upper, body = fm.group(1), fm.group(2), body[:fm.start()]
        var = "x"
        dm = re.search(r"\s*\bd([a-z])\s*$", body)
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


def aux(func: Callable, *args, timeout: float = 4.0, default=None):
    """Run a side computation with its own short time limit; failures return default."""
    future = AUX_EXECUTOR.submit(func, *args)
    try:
        return future.result(timeout=timeout)
    except Exception:
        return default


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
        add("Exact value", aux(sp.nsimplify, expr) if expr.is_Float else aux(sp.simplify, expr))
        num = sp.N(expr, 12)
        if num.is_number and not expr.is_Integer:
            forms.append({"label": "Decimal", "latex": tex(num), "text": str(num)})
        return forms
    add("Simplified", aux(sp.simplify, expr))
    add("Expanded", aux(sp.expand, expr))
    add("Factored", aux(sp.factor, expr))
    if x is not None and expr.is_rational_function(x) and sp.fraction(sp.together(expr))[1].has(x):
        add("Partial fractions", aux(sp.apart, expr, x))
        add("Single fraction", aux(sp.together, expr))
    if has_trig(expr):
        add("Trig identities applied", aux(sp.trigsimp, expr))
        add("Multiple angles expanded", aux(sp.expand_trig, expr))
    return forms


def equation_forms(eq: sp.Eq) -> List[dict]:
    expr = eq.lhs - eq.rhs
    forms = []
    std = aux(sp.expand, expr)
    if std is not None:
        forms.append({"label": "Standard form", "latex": f"{tex(std)} = 0", "text": f"{pt(std)} = 0"})
    fac = aux(sp.factor, std if std is not None else expr)
    if fac is not None and std is not None and fac != std:
        forms.append({"label": "Factored form", "latex": f"{tex(fac)} = 0", "text": f"{pt(fac)} = 0"})
    simp_l, simp_r = aux(sp.simplify, eq.lhs), aux(sp.simplify, eq.rhs)
    if simp_l is not None and simp_r is not None and (simp_l != eq.lhs or simp_r != eq.rhs):
        forms.append({"label": "Simplified", "latex": f"{tex(simp_l)} = {tex(simp_r)}", "text": f"{pt(simp_l)} = {pt(simp_r)}"})
    return forms


def real_roots_property(f: sp.Expr, x: sp.Symbol) -> dict:
    sols = aux(lambda: sp.solveset(f, x, sp.S.Reals), timeout=4.0)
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


def key_properties(f: sp.Expr, x: Optional[sp.Symbol], label: str = "f") -> List[dict]:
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
        roots = aux(real_roots_property, f, x, timeout=6.0)
        if roots:
            props.append(roots)
        y0 = aux(lambda: sp.simplify(f.subs(x, 0)))
        if y0 is not None and y0.is_finite and y0.is_real:
            props.append({"label": "y-intercept", "latex": rf"\left(0,\ {tex(y0)}\right)", "text": f"(0, {pt(y0)})"})
        else:
            props.append({"label": "y-intercept", "latex": r"\text{none (undefined at } x = 0)", "text": "none"})
    d = aux(lambda: sp.simplify(sp.diff(f, x)))
    if d is not None:
        props.append({"label": "First derivative", "latex": rf"{label}'({tex(x)}) = {tex(d)}", "text": pt(d)})
    F = aux(lambda: sp.integrate(f, x), timeout=5.0)
    if F is None or F.has(sp.Integral):
        props.append({"label": "Indefinite integral", "latex": r"\text{no elementary antiderivative}", "text": "no elementary antiderivative"})
    else:
        Fs = aux(sp.simplify, F) or F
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
    "graph": "Plot",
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
            forms = alternate_forms(res, x)
            label = f"Derivative of {pt(expr)} with respect to {x}" + (f" (order {structure.get('order')})" if structure.get("order", 1) > 1 else "")
            graph = graph_spec([expr, res], [f"f({x}) = {pt(expr)}", f"f'({x}) = {pt(res)}"], x)
        elif kind == "integral":
            out = solve_indefinite(expr, x)
            res = aux(lambda: sp.integrate(expr, x), timeout=6.0)
            forms = alternate_forms(res, x) if res is not None else []
            label = f"Indefinite integral of {pt(expr)} with respect to {x}"
            graph = graph_spec([expr, res], [f"f({x}) = {pt(expr)}", f"F({x}) = {pt(res)}"], x)
        elif kind == "definite":
            a, b = parse_point(structure["lower"], "lower limit"), parse_point(structure["upper"], "upper limit")
            out = solve_definite(expr, x, a, b)
            value = sp.simplify(sp.integrate(expr, (x, a, b)))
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
        props = key_properties(expr, x)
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
        return build_card_response("evaluate", out, input_latex, f"Evaluate {pt(parse_math(text, 'expression', evaluate=False))}",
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


def evaluate_numeric(text: str) -> dict:
    shown = parse_math(text, "expression", evaluate=False)
    value = sp.simplify(parse_math(text, "expression"))
    steps = Steps()
    steps.add("Interpret the input", f"Evaluate {pt(shown)}.", tex(shown))
    if value.free_symbols:
        raise MathInputError("This expression contains variables, so it can't be evaluated to a number.")
    steps.add("Evaluate exactly", "Combine fractions, powers and roots exactly.", f"{tex(shown)} = {tex(value)}")
    num = sp.N(value, 12)
    if value != num and num.is_number:
        steps.add("Decimal approximation", f"{pt(value)} ≈ {num}", rf"{tex(value)} \approx {tex(num)}")
    steps.add("Final result", pt(value), f"{tex(shown)} = {tex(value)}")
    return result("Evaluate", tex(shown), steps, pt(value) + approx_text(value), f"{tex(shown)} = {tex(value)}")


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
    out = result("Graph", answer_latex, steps, "; ".join(f"y = {pt(e)}" for e in exprs), answer_latex)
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
    }


# ---------------------------------------------------------------------------
# API models and routes
# ---------------------------------------------------------------------------

class CalculusRequest(BaseModel):
    operation: str = "derivative"
    expression: str = ""
    variable: str = "x"
    order: int = 1
    lower: Optional[str] = None
    upper: Optional[str] = None
    point: Optional[str] = None
    direction: str = "+-"


class TrigRequest(BaseModel):
    operation: str = "simplify"
    expression: str = ""
    variable: str = "x"


class AlgebraRequest(BaseModel):
    operation: str = "solve"
    expression: str = ""
    variable: Optional[str] = None


class GraphRequest(BaseModel):
    functions: str = ""
    xmin: float = -10
    xmax: float = 10
    points: int = 800
    shade_from: Optional[float] = None
    shade_to: Optional[float] = None


class SolveRequest(BaseModel):
    input: str = ""
    format: str = "auto"
    mode: str = "auto"
    variable: Optional[str] = None


def do_calculus(req: CalculusRequest) -> dict:
    op = req.operation
    expr = parse_math(req.expression, "expression")
    x = parse_variable(req.variable, expr)
    if op == "derivative":
        return solve_derivative(expr, x, int(req.order))
    if op == "integral":
        return solve_indefinite(expr, x)
    if op == "definite":
        a = parse_point(req.lower, "lower bound")
        b = parse_point(req.upper, "upper bound")
        return solve_definite(expr, x, a, b)
    if op == "limit":
        point = parse_point(req.point, "point x approaches")
        return solve_limit(expr, x, point, req.direction)
    raise MathInputError("Unknown calculus operation.")


def do_trig(req: TrigRequest) -> dict:
    op = req.operation
    if op == "solve":
        eq = parse_equation(req.expression)
        x = parse_variable(req.variable, eq.lhs - eq.rhs)
        return trig_solve(eq, x)
    expr = parse_math(req.expression, "expression")
    if op == "simplify":
        return trig_simplify(expr)
    if op == "expand":
        return trig_expand(expr)
    raise MathInputError("Unknown trigonometry operation.")


def do_algebra(req: AlgebraRequest) -> dict:
    op = req.operation
    if op == "solve":
        return algebra_solve(parse_equation(req.expression), req.variable)
    if op == "factor":
        return algebra_factor(parse_math(req.expression, "expression"))
    if op == "system":
        return algebra_system(req.expression)
    raise MathInputError("Unknown algebra operation.")


def respond(func: Callable, req) -> JSONResponse:
    try:
        return JSONResponse(run_limited(func, req))
    except MathInputError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except (NotImplementedError, ValueError, TypeError, ZeroDivisionError, AttributeError,
            sp.PolynomialError, sp.SympifyError, RecursionError):
        return JSONResponse(
            {"ok": False, "error": "SymPy could not solve this one. Check the input or try a simpler form."},
            status_code=400,
        )
    except Exception:
        return JSONResponse(
            {"ok": False, "error": "Something went wrong while solving this problem. Try rewriting it in a simpler form."},
            status_code=500,
        )


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse({"ok": False, "error": "Some fields are missing or have the wrong type (numbers expected)."}, status_code=422)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/calculus")
def api_calculus(req: CalculusRequest):
    return respond(do_calculus, req)


@app.post("/api/trig")
def api_trig(req: TrigRequest):
    return respond(do_trig, req)


@app.post("/api/algebra")
def api_algebra(req: AlgebraRequest):
    return respond(do_algebra, req)


@app.post("/api/graph")
def api_graph(req: GraphRequest):
    shade = [req.shade_from, req.shade_to] if req.shade_from is not None and req.shade_to is not None else None
    return respond(lambda r: graph_functions(r.functions, r.xmin, r.xmax, r.points, shade), req)


@app.post("/api/solve")
def api_solve(req: SolveRequest):
    return respond(lambda r: solve_problem(r.input, r.format, r.mode, r.variable), req)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
