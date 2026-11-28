# MATHEMATICA AI

A step-by-step math solver that mixes a Photomath-style visual editor with Wolfram Alpha-style answers.
Built with **FastAPI + SymPy** on the backend and a single HTML page (MathLive, KaTeX, Plotly.js, Tesseract.js) on the front end.

## Features

- **Visual math editor** (MathLive): fractions, powers, roots, integrals and limits render as real notation while you type. Plain text such as `2x^2 + 3x - 5 = 0` works too, and there is a plain-text mode.
- **Math symbol toolbar**: a/b, xⁿ, √, ∫, ∫ₐᵇ, d/dx, lim, sin, cos, tan, ln, π, e, ∞ and editing keys.
- **Scan / Upload Problem**:
  - Live laptop camera scanner (Start Camera, Capture & Scan, Stop Camera)
  - Upload or drag and drop PNG / JPG / WEBP images
  - Paste a screenshot anywhere with Ctrl + V
  - Free on-device OCR with Tesseract.js, or an optional Anthropic Claude / Google Gemini vision key (stored only in your browser's localStorage) for handwriting and complex notation
- **4-card answers** for every problem:
  1. Input interpretation and alternate forms (simplified, expanded, factored, partial fractions …)
  2. Numbered step-by-step derivation with rule badges (Power Rule, Integration by Parts, Quadratic Formula …)
  3. Interactive Plotly graph (zoom and pan re-sample the curve, roots and intercepts marked, integral area shaded)
  4. Key properties: real roots, y-intercept, first derivative and indefinite integral
- **Solves**: derivatives (any order), indefinite and definite integrals (including improper), limits (one- and two-sided), trig simplify / expand / solve, linear, quadratic and polynomial equations, absolute values, factoring, linear and nonlinear systems, arithmetic.
- **2D Grapher** tab for plotting several functions at once.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open http://localhost:8000.

## Deploy on Render

- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/solve` | Main solver. Body: `{"input": "...", "format": "latex" \| "text" \| "auto", "mode": "auto"}` |
| `POST /api/graph` | Sampled curves, roots and intercepts for the grapher |
| `POST /api/calculus`, `/api/trig`, `/api/algebra` | Direct access to individual solvers |
| `GET /health` | Health check |

## Project files

```
app.py               FastAPI + SymPy backend
templates/index.html Single-page front end
requirements.txt     Python dependencies
```
