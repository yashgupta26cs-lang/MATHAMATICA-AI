# MATHEMATICA AI

A symbolic math engine with a clean chat interface. Type a problem in plain words or math notation,
paste a screenshot, upload a photo or scan with your camera. You get the interpreted problem, a verified
exact answer with its decimal value, truthful step-by-step working and an interactive graph.

Built with **FastAPI**, **SymPy**, **mpmath**, **NumPy** and **SciPy**. The frontend is a single HTML file using KaTeX, Plotly.js and Tesseract.js.

## Subjects

| Workspace | Examples |
|---|---|
| Calculus | `d/dx (x^3 * sin(x))`, `integrate x^2 * sin(x) from 0 to 1`, `limit of sin(3x)/x as x -> 0`, `series of sin(x) around 0 up to 5` |
| Trigonometry | `simplify sin(x)^2 + cos(x)^2`, `prove tan(x)*cos(x) = sin(x)`, `solve sin(x) = 1/2`, `sin(30 deg)` |
| Linear Algebra | `determinant of [[2, 5], [1, 3]]`, `eigenvalues of [[4, 1], [2, 3]]`, `inverse of [1, 2; 3, 4]`, `solve 2x + y = 5, x - y = 1` |
| Graphs & Curves | `sin(x), x^2 - 2`, `x^3 - 3x`, `plot tan(x)` |
| Algebra & Equations | `2x^2 + 3x - 5 = 0`, `factor x^2 - 9`, `partial fractions of (3x+5)/(x^2-1)` |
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

## Independent verification

Every answer is re-checked by `verifier.py` with a method that does not reuse the solver's own reasoning.
The answer box shows a green **✓ Independently verified** badge with a one-line proof only when that check passes.
Otherwise it shows an amber **⚠ Unverified / numerical fallback** badge and says why.

| Answer type | Independent check |
|---|---|
| Equations | Each root substituted back at 30 digits; extraneous roots (e.g. `x = 1` in `sqrt(x+3) = x-3`) rejected; `scipy.optimize.brentq` fallback for transcendental equations such as `cos(x) = x` |
| Indefinite integrals | PEV: F′(x) compared with f(x) at 15 random points; alternate strategies (manual integration, partial fractions, trig rewrites) if the first antiderivative fails |
| Definite integrals | `scipy.integrate.quad` and 30-digit mpmath quadrature; odd symmetry and King's Property fallbacks; exact-form recognition of numeric results |
| Derivatives | Central finite differences at 12 points (50-digit arithmetic) |
| Limits | Numerical sequences from both sides (a ± 10⁻⁴ … 10⁻¹²); detects one-sided disagreement (DNE) |
| Linear algebra | NumPy det, inverse, eigen-decomposition, rank and `Ax = b` residuals |
| ODEs | Solution substituted into the equation with C1 = 1.3, C2 = −0.7 at random points, plus initial conditions |
| Simplification, factoring, identities | PEV: Probabilistic Equivalence Verification at 15 domain-safe random points, tolerance 1e-7 |

The API returns this as `verification: {verified, method, details, max_error}`.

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
python test_app.py            # 33 test groups over real HTTP
python benchmark_test.py      # 36-question accuracy benchmark, 6 per subject
python benchmark_test.py https://mathematica-ai.onrender.com   # same benchmark against the live site
```

The benchmark counts a question as passed only when the answer is correct **and** independently verified,
and prints a per-subject accuracy and verification report.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/chat` | `{"message": "...", "subject": "calculus"}` | `interpreted_latex`, `answer_latex`, `numeric_value`, `steps`, `alternate_forms`, `plot_data`, `verification`, `error` |
| POST | `/api/graph` | `{"functions": "sin(x); x^2", "xmin": -10, "xmax": 10}` | sampled curves, roots, intercepts |
| POST | `/api/ocr` | multipart `image` + optional headers `X-Gemini-Key` or `X-Anthropic-Key` | extracted problem as LaTeX; on failure a short `error`, `retryable` and a `details` log |
| GET | `/api/ocr/status` | | `{"vision_enabled": true/false, "provider": "gemini" / "anthropic" / "none"}` |
| GET | `/health` | | `{"status": "ok", "version": "3.2-mobile-vision-resilient"}` |

Subjects: `calculus`, `trigonometry`, `linear_algebra`, `graphs`, `algebra`, `differential_equations`.

## Files

```
app.py               FastAPI app and the SymPy solver
verifier.py          Independent verification (PEV, SciPy, NumPy, mpmath)
templates/index.html Home page and chat workspaces
test_app.py          Automated tests
benchmark_test.py    36-question accuracy and verification benchmark
requirements.txt     Unpinned dependencies (Python 3.14 compatible)
render.yaml          Render Blueprint (free web service, Singapore)
```
