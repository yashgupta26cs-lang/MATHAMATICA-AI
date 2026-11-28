# MATHEMATICA AI

A symbolic math engine with a clean chat interface. Type a problem in plain words or math notation,
paste a screenshot, upload a photo or scan with your camera. You get the interpreted problem, a verified
exact answer with its decimal value, truthful step-by-step working and an interactive graph.

Built with **FastAPI**, **SymPy** and **mpmath**. The frontend is a single HTML file using KaTeX, Plotly.js and Tesseract.js.

## Subjects

| Workspace | Examples |
|---|---|
| Calculus | `d/dx (x^3 * sin(x))`, `integrate x^2 * sin(x) from 0 to 1`, `limit of sin(3x)/x as x -> 0`, `series of sin(x) around 0 up to 5` |
| Trigonometry | `simplify sin(x)^2 + cos(x)^2`, `prove tan(x)*cos(x) = sin(x)`, `solve sin(x) = 1/2`, `sin(30 deg)` |
| Linear Algebra | `determinant of [[2, 5], [1, 3]]`, `eigenvalues of [[4, 1], [2, 3]]`, `inverse of [1, 2; 3, 4]`, `solve 2x + y = 5, x - y = 1` |
| Graphs & Curves | `sin(x), x^2 - 2`, `x^3 - 3x`, `plot tan(x)` |
| Algebra & Equations | `2x^2 + 3x - 5 = 0`, `factor x^2 - 9`, `partial fractions of (3x+5)/(x^2-1)` |
| Differential Equations | `y' + 2y = 0`, `y'' + y = sin(x)`, `dy/dx = x*y`, `y'' - 3y' + 2y = 0, y(0) = 1, y'(0) = 0` |

Every answer is checked before it is returned: equation roots are substituted back, ODE solutions are
verified with `checkodesol`, inverses are multiplied back to the identity, and eigenvalues are checked against the trace and determinant.

## Image input

* **Ctrl + V** a screenshot anywhere in a workspace, use the **Upload** button, drop an image, or use **Scan with camera**.
* By default images are read in the browser by Tesseract.js, which works best on clear printed math.
* For handwriting, add a Claude or Gemini key under **Vision API Key**. The key stays in your browser's localStorage and is
  sent to your local server only while scanning (`POST /api/ocr`), which forwards it to the provider.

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
python test_app.py
```

The test suite starts the app on a free port and checks problems from all six subjects over real HTTP.

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/api/chat` | `{"message": "...", "subject": "calculus"}` | `interpreted_latex`, `answer_latex`, `numeric_value`, `steps`, `alternate_forms`, `plot_data`, `error` |
| POST | `/api/graph` | `{"functions": "sin(x); x^2", "xmin": -10, "xmax": 10}` | sampled curves, roots, intercepts |
| POST | `/api/ocr` | multipart `image` + headers `X-Vision-Key`, `X-Vision-Provider` | extracted problem text |
| GET | `/health` | | `{"status": "ok"}` |

Subjects: `calculus`, `trigonometry`, `linear_algebra`, `graphs`, `algebra`, `differential_equations`.

## Files

```
app.py               FastAPI app and the SymPy solver
templates/index.html Home page and chat workspaces
test_app.py          Automated verification
requirements.txt     Unpinned dependencies (Python 3.14 compatible)
render.yaml          Render Blueprint (free web service, Singapore)
```
