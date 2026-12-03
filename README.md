# MATHEMATICA AI

A symbolic math engine with a clean chat interface. Type a problem in plain words or math notation,
paste a screenshot, upload a photo or scan with your camera. You get the interpreted problem, a verified
exact answer with its decimal value, truthful step-by-step working and an interactive graph.

Built with **FastAPI**, **SymPy**, **mpmath**, **NumPy** and **SciPy**. The frontend is a single HTML file using KaTeX, Plotly.js and Tesseract.js.

### Interface

* Swiss architectural design: 0px geometry everywhere, Instrument Serif headings, Plus Jakarta Sans body, JetBrains Mono for telemetry and math tags.
* Three light studio palettes (Alabaster & Cobalt, Swiss Blueprint, Archival Ivory), chosen in the top bar and remembered in
  localStorage. They restyle the whole UI, the hero canvas, the module previews and every Plotly graph.
* The home page has a generative hero with four crossfading modes (3D surface z = sin(r)/r, polar rose r = cos(3θ),
  Riemann integral with a moving tangent, damped phase flow), cursor (x, y) telemetry, and a 3×2 module grid with
  hover-animated previews. Animation pauses off-screen, in the workspace and under `prefers-reduced-motion`.
* The workspace is a 58 / 42 split: the derivation and chat stream on the left, and on the right an inspector with the
  palette-styled Plotly graph or the verification details and metadata. On narrow screens it is a single column.
* A rotating θ loader (Spin or Orbit, remembered) shows the stages while solving and while scanning an image.

## Subjects

| Workspace | Examples |
|---|---|
| Calculus | `d/dx (x^3 * sin(x))`, `integrate x^2 * sin(x) from 0 to 1`, `limit of sin(3x)/x as x -> 0`, `Taylor expansion of sin(x) around 0 up to x^5`, `partial derivative of x^2*y^3 with respect to y`, `d^2/dxdy (x^2 y^3)`, `local maxima and minima of x^3 - 3x^2 + 2`, `absolute maximum of x^3 - 3x on [0, 3]` |
| Trigonometry | `simplify sin(x)^2 + cos(x)^2`, `prove tan(x)*cos(x) = sin(x)`, `solve sin(x) = 1/2`, `sin(30 deg)` |
| Linear Algebra | `determinant of [[2, 5], [1, 3]]`, `eigenvalues of [[4, 1], [2, 3]]`, `inverse of [1, 2; 3, 4]`, `rank and RREF of [[1,2,3],[2,4,6],[1,1,1]]`, `pivot columns of …`, `nullspace of [[1, 2, 3], [2, 4, 6]]`, `solve 2x + y = 5, x - y = 1` |
| Graphs & Curves | `sin(x), x^2 - 2`, `x^3 - 3x`, `plot tan(x)` |
| Algebra & Equations | `2x^2 + 3x - 5 = 0`, `factor x^2 - 9`, `partial fractions of (3x+5)/(x^2-1)`, `e^x = 3x + 2`, `find all roots of sin(x) = 0.2x` |
| Differential Equations | `y' + 2y = 0`, `y'' + y = sin(x)`, `dy/dx = x*y`, `y'' - 3y' + 2y = 0, y(0) = 1, y'(0) = 0` |

### Pasted questions

You can paste a question straight from a textbook, Google or ChatGPT. Numbering (`1.`, `Q1:`, `a)`), words like
*Evaluate*, *Find* or *Compute*, LaTeX delimiters (`\(...\)`, `\[...\]`, `$...$`) and Unicode symbols (`→ − × ÷ ∞ π ² ³ ∫`)
are handled automatically, so all of these work in any tab:

* `Evaluate \(\lim_{x \to 0} \frac{\sin(4x)}{x}\).`, `lim (x → 0) [sin(4x) / x]`, `lim_{x -> 0} sin(4x)/x`, `limit x -> 0+ 1/x`
* `\int_{-2}^{2} \frac{1+x^2}{1+2^x} dx`, `∫_0^1 x^2 dx`, `integrate (1+x^2)/(1+2^x) from -2 to 2`
* `Find \frac{d}{dx} \left(\frac{x^2 + 1}{x - 1}\right)`, `\frac{d^2}{dx^2} \sin^2(x)`

Definite integrals without an elementary antiderivative are solved with odd-function symmetry, then King's Property
(I = ∫ f(a+b−x) dx, so 2I = ∫ [f(x) + f(a+b−x)] dx), then 30-digit numerical integration with exact-form recognition.
Limits show L'Hôpital's rule for 0/0 and ∞/∞ and report when the left and right limits differ.
Garbled scans such as `L114 20` are rejected with a request to check the text instead of being "solved".

### Wordy questions (Gemini as a translator, never a solver)

The built-in parser always runs first. Only when it cannot read a question (for example *"what is the slope of the curve
x cubed plus two x when x equals three"*) and a Gemini key is available (the server's `GEMINI_API_KEY`, or your own key
under **Vision API Key**), Gemini is asked to translate the wording into a JSON intent such as
`{"operation": "derivative", "expr": "x^3 + 2*x", "var": "x", "extra": {}}`.
Supported operations: derivative, partial_derivative, integral_indef, integral_def, limit, solve, system, ode, taylor,
extrema, simplify, factor, expand, partial_fractions, matrix_det, matrix_inv, matrix_rref, matrix_rank, matrix_eigen, graph.

The intent is validated (allowed characters only, no `__`, and a bare number instead of a problem is refused), turned into a
plain command, and solved by SymPy and checked by `verifier.py` exactly like a typed question. The first step of the working
says that Gemini only translated. With no key, or when Gemini is busy, you get the normal friendly parser message.

## Independent verification

Every answer is re-checked by `verifier.py` with a method that does not reuse the solver's own reasoning.
The answer box shows a green **✓ Independently verified** badge with a one-line proof only when that check passes.
Otherwise it shows an amber **⚠ Unverified / numerical fallback** badge and says why.

| Answer type | Independent check |
|---|---|
| Equations | Each root substituted back at 30 digits; extraneous roots (e.g. `x = 1` in `sqrt(x+3) = x-3`) rejected; complex candidates dropped from real answers; a `scipy.optimize.brentq` sign-change scan over [−50, 50] adds any real root SymPy missed (e.g. both LambertW branches of `e^x = 3x + 2`, all three roots of `sin(x) = 0.2x`) |
| Indefinite integrals | PEV: F′(x) compared with f(x); self-healing retries (apart, trigsimp, radsimp, manual integration) if the first antiderivative fails |
| Definite integrals | `scipy.integrate.quad` and 30-digit mpmath quadrature; odd symmetry and King's Property fallbacks; exact-form recognition; divergent integrals (∫₀¹ 1/x) confirmed by truncated quadrature that keeps growing |
| Derivatives | Central finite differences at 12 points (50-digit arithmetic) |
| Partial derivatives | mpmath mixed-order numerical differentiation at 40 digits, plus Clairaut's theorem (f_xy = f_yx) |
| Taylor series | f − Pₙ must shrink like (x − a)ⁿ⁺¹ near the centre |
| Extrema | f′(c) ≈ 0 and neighbourhood values at h = 10⁻³ and 10⁻⁵ confirm max/min; 2-variable critical points use the gradient and a 16-point ring |
| Limits | Numerical sequences from both sides (a ± 10⁻⁴ … 10⁻¹²); detects one-sided disagreement (DNE) |
| Linear algebra | NumPy det, inverse, eigen-decomposition, rank (rank A = rank R = rank [A; R] for RREF), null space (A·v = 0 and rank–nullity) and `Ax = b` residuals |
| ODEs | Solution substituted into the equation with C1 = 1.3, C2 = −0.7 at random points, plus initial conditions |
| Simplification, factoring, identities | PEV: Probabilistic Equivalence Verification on both negative ([−10, −0.2]) and positive ([0.2, 10]) x. The number of points grows with complexity (polynomial at least deg + 3, multivariate polynomial 2·deg + 10, other univariate 20, other multivariate 30 points along lines) |

The API returns this as `verification: {verified, method, details, max_error}`.

## Hybrid neuro-symbolic pipeline (v5, browser side)

Every Gemini call (vision, understanding, reasoning, MCQ matching) runs **directly from the browser** to
`generativelanguage.googleapis.com` with the key saved under **Vision key settings** (localStorage). Nothing Gemini-related
goes through the Render server, so its geo-blocked IP never matters. The Python backend and `/health` (`4.3.0-tough300`) are unchanged.

* **Gemini client:** on first use the browser lists the key's models (`GET /v1beta/models`), keeps the `generateContent`
  Gemini models and ranks them (newest stable Flash first for vision and translation, Pro first for proofs). A 404 (retired
  model), 429 (rate limit), 5xx or timeout moves to the next model; retired models are skipped for the rest of the session.
  **Test key** validates a key from the browser and shows `Connected · Model: <name>`. The model field is optional.
* **Images** (Upload, Camera, Ctrl + V, drag and drop): files up to 3 MB are sent as they are; bigger photos are re-encoded
  on a canvas until they are under 3 MB. Gemini Vision returns JSON: `transcribed_problem`, `problem_type`
  (COMPUTATIONAL, MCQ, THEORETICAL_PROOF, WORD_PROBLEM, GRAPH_ANALYSIS), `target_module`, `canonical_backend_query` and
  `options`. The transcription is shown in the chat, the right tab opens, and solving starts at once. No key: Vision key
  settings opens and is highlighted; there is no offline OCR.
* **Typed text:** clean commands (and worded LaTeX, which `advanced.py` reads) go straight to the backend. English, broken
  English, proofs, pasted MCQs, or any backend failure go to the same JSON classifier, then:
  * **Stage A, symbolic engine:** the canonical query runs on SymPy/mpmath. A verified answer gets the green
    `VERIFIED · SYMBOLIC ENGINE (SymPy/mpmath)` badge. For a computational MCQ each option is evaluated by SymPy and compared
    numerically with the verified answer (Gemini compares symbolic options when no number is available).
  * **Stage B, reasoning engine:** proofs, theory MCQs, word problems that are not one calculation, and anything Stage A
    cannot solve. Gemini returns JSON: `problem_restatement_latex`, `strategy_summary`, `steps[{title, explanation, math_latex}]`,
    `mcq_analysis[{option, verdict: TRUE|FALSE, reason_latex}]`, `final_answer_latex`, `verification_check` and an optional
    `verifiable_subexpression` (+ its claimed value). The card shows the strategy, a collapsible derivation and an MCQ verdict
    table with TRUE / FALSE tags; the Inspector shows the verification check. These answers carry a violet
    `AI REASONING ENGINE · NOT SYMBOLICALLY VERIFIED` badge. When the browser re-runs `verifiable_subexpression` on the backend
    and SymPy confirms the claimed value with its own independent check, the badge becomes `CROSS-VERIFIED · PROOF + SYMBOLIC`;
    a disagreement is flagged. The green `VERIFIED · SYMBOLIC ENGINE` badge stays reserved for Stage A.
* **Rendering and transparency:** KaTeX renders every derivation, step, verdict table and Inspector panel; bare LaTeX in
  prose (`\\frac{a}{b}`, `\\mathbb{R}`) is rendered too, the KaTeX auto-render extension sweeps each finished card, and
  backslashes eaten by JSON (`\\f` in `\\frac`, `\\b` in `\\boxed`, `\\t` in `\\theta`) are restored. While solving, the
  loader lists the live steps (Interpreting with Gemini → Routing module → Verifying with Symbolic Engine → Deriving formal
  proof → Cross-checking with SymPy), and translated input shows an "Interpreted as" line.
* **Follow-ups:** the last solved problem in each tab is kept as context, so "explain step 2 simply" or "why is option D
  false?" goes to Gemini with that solution instead of failing as an unknown command.

## Image input

* **Ctrl + V** a screenshot anywhere in a workspace, use the **Upload** button, drop an image, or use **Scan with camera**.
* By default images are read in the browser by Tesseract.js, which works best on clear printed math.
* Built-in OCR never auto-solves: the text goes into the box with a warning so you can check and edit it first.
* For exact scanning of integrals, fractions and handwriting, use a vision model in either of two ways:
  * **For everyone using the site:** set `GEMINI_API_KEY` (or `ANTHROPIC_API_KEY`) as an environment variable on the server.
    On Render: service → **Environment** → **Add Environment Variable**. A free key comes from aistudio.google.com.
    The key stays on the server and is never sent to the browser.
  * **Just for you:** paste a key under **Vision API Key**. It stays in your browser's localStorage and is sent to the
    server only while scanning (`POST /api/ocr`), which forwards it to the provider and never stores it.
* Gemini uses `gemini-3.8-flash` by default (or the model you set). A busy model (HTTP 503 or 429) is retried once after
  2 seconds. If it still fails, or Google has retired it (404), the server lists the models your key can use and tries
  flash-lite models next (they rarely hit overload spikes), then the newest other Flash models, and remembers the one that works.
  Each request may take up to 25 seconds. If every model is busy you get one short message and a **Retry Vision Scan** button.
* Photos are shrunk in the browser to at most 1400 px and JPEG quality 0.85 before upload, so a 5 MB phone photo
  becomes roughly 150 KB.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open http://localhost:8000.

## Deploy on Render

`render.yaml` is a Render Blueprint. In Render choose **New → Blueprint**, pick this repository and apply it, or create a
Web Service by hand with:

* Build command: `pip install -r requirements.txt`
* Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
* Health check path: `/health`

The free plan sleeps after 15 minutes without traffic, so the first request after a pause takes about a minute.

## Tests

```bash
python test_app.py            # 48 test groups over real HTTP
python benchmark_test.py      # 100 hard questions (16–17 per subject) + 50 randomized stress cases
python benchmark_test.py https://mathematica-ai.onrender.com   # same against the live site
python benchmark_test.py --no-fuzz                              # benchmark only
python build_tough_300.py     # extract + repair the six tough-question PDFs into tough_300_benchmark.json
python run_tough_300.py --isolate --label after   # 300 university questions through the six module boxes
```

`TOUGH_300_REPORT.md` has the before/after scoreboard for the 300-question PDF benchmark, the audit of the PDFs'
answer keys and the list of questions the engine still cannot solve.

The benchmark counts a question as passed only when the answer is correct **and** independently verified, and prints a
per-module table (Passed/Total, Accuracy %, Verified %). The stress test generates 50 fresh problems with a seeded
`random.Random` (polynomials with integer roots, derivatives of random compositions, partial fractions, definite
integrals, trig identities, random 2×2/3×3 determinants and inverses) and compares each answer with an independent
reference (the known construction, `mpmath.diff`/`mpmath.quad`, or NumPy). The script exits with code 0 only when the
benchmark is at least 98% and the stress test is 100%.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/chat` | `{"message": "...", "subject": "calculus"}` + optional headers `X-Gemini-Key`, `X-Gemini-Model` for the wording translator | `interpreted_latex`, `answer_latex`, `numeric_value`, `steps`, `alternate_forms`, `plot_data`, `verification`, `error`, and `translated` when Gemini translated the wording |
| POST | `/api/graph` | `{"functions": "sin(x); x^2", "xmin": -10, "xmax": 10}` | sampled curves, roots, intercepts |
| POST | `/api/ocr` | multipart `image` + optional headers `X-Gemini-Key` or `X-Anthropic-Key` | extracted problem as LaTeX; on failure a short `error`, `retryable` and a `details` log |
| GET | `/api/ocr/status` | | `{"vision_enabled": true/false, "provider": "gemini" / "anthropic" / "none"}` |
| GET | `/health` | | `{"status": "ok", "version": "4.3.0-tough300"}` |

Subjects: `calculus`, `trigonometry`, `linear_algebra`, `graphs`, `algebra`, `differential_equations`.

## Files

```
app.py               FastAPI app and the SymPy solver
advanced.py          Reader for worded questions with inline LaTeX; routes them to the solvers_*.py modules
solvers_*.py         Calculus, vector calculus, linear algebra, algebra/trig, graphs, differential equations
verifier.py          Independent verification (PEV, SciPy, NumPy, mpmath)
templates/index.html Home page and chat workspaces
test_app.py          Automated tests
benchmark_test.py    100-question benchmark + 50-case randomized stress test
build_tough_300.py   PDF extraction, repair and answer-key audit (tough_300_repairs.py holds the repaired text)
run_tough_300.py     Tough-300 runner and grader
tough_300_pdfs/      The six source PDFs
requirements.txt     Unpinned dependencies (Python 3.14 compatible)
render.yaml          Render Blueprint (free web service, Singapore)
```
