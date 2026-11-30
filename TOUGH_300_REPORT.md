# MATHEMATICA AI: Tough-300 benchmark report (v4.3.0-tough300)

Six PDFs of 50 university-level questions each (calculus, trigonometry, linear algebra, graphs & curves, algebra & equations, differential equations) were extracted, repaired and run through the app exactly the way a student would use it: each question is posted to `/api/chat` with the `subject` of its module box.

## Scoreboard

| Module Box | Before (/50) | After (/50) | Gain | After vs raw PDF key (/50) |
|---|---|---|---|---|
| Calculus | 1/50 | 37/50 | +36 | 34/50 |
| Trigonometry | 0/50 | 31/50 | +31 | 27/50 |
| Linear Algebra | 0/50 | 26/50 | +26 | 25/50 |
| Graphs & Curves | 0/50 | 36/50 | +36 | 34/50 |
| Algebra & Equations | 0/50 | 42/50 | +42 | 33/50 |
| Differential Equations | 0/50 | 40/50 | +40 | 36/50 |
| **Total** | **1/300** | **212/300** | **+211** | **189/300** |

Overall accuracy: 0.3% before, 70.7% after.

Regression suite: `benchmark_test.py` 100/100 benchmark + 50/50 stress = 150/150 (unchanged); `test_app.py` 48/48.

## How the scores were produced

- **Questions** (`build_tough_300.py`, `tough_300_repairs.py`): PyMuPDF text for every question and Final Answer Key entry, cut into numbered items 1-50 (two-column keys are de-interleaved). The raw extraction loses superscripts (`x3`), splits fractions over several lines, drops radicands after `√` and draws some matrices as empty boxes, so each item was re-typeset from the rendered page as prose with inline LaTeX (`\alpha`, `\sqrt{...}`, `\frac{..}{..}`, `\begin{pmatrix}`). The build cross-checks every repaired item against its raw text (wording and numbers) and asserts 300 items, 50 per module.
- **Runner** (`run_tough_300.py --isolate`): FastAPI `TestClient`, `POST /api/chat` with `{message, subject}` as in `templates/index.html`; `GEMINI_API_KEY` removed so only the local engine answers. Each module box runs in its own fresh process (a stuck SymPy thread from one question cannot slow the next box). BEFORE is the untouched v4.2.1 code from `origin/main`, AFTER is this version; both use the same dataset and grader. In the old code four stuck SymPy jobs fill its shared worker pool and every later request then waits out the time limit, so its algebra and graphs boxes crawled; the last 16 BEFORE questions (GRAPH-47..50, ALG-39..50) were therefore run one question per fresh process, which only helps the old code. All 16 were still rejected. BEFORE answer texts were saved from the run logs (first 150 characters).
- **Grader** (no access to app internals, nothing from the key is sent to the app): `simplify(pred - exp) == 0` with a random-point numerical fallback (relative 1e-5); exact set matching for multiple roots (extra or missing roots fail); tuple matching for systems; element-wise matrices; interval endpoints and open/closed ends; curve equations equal up to a non-zero constant factor; general solutions modulo the period; ODE answers are substituted into the stated equation and must carry exactly as many arbitrary constants as the order (and meet the initial conditions); worded answers need the specific keywords (e.g. 'second species', 'hyperbolic'). An unevaluated Integral/Limit/Sum never passes.
- **Wrong answers returned (AFTER):** 2 (LINALG-07, TRIG-34). Every other miss is an explicit 'cannot solve' message.

## Answer-key audit

The PDFs' own answer keys contain errors. An entry is marked **disputed** only when an independent SymPy / mpmath computation in `build_tough_300.py` (`_audits`) confirms the correction; the build stops if any audit fails. The main scoreboard grades against the corrected answer; the last column above grades the same AFTER answers against the raw PDF key.

| Item | PDF key | Corrected | Why |
|---|---|---|---|
| CALC-05 | -1/10 | 1/10 | f = ln(1-x^4) - ln(1-x); 10 is not a multiple of 4, so the coefficient is +1/10 (sympy series confirms). |
| CALC-12 | 9 terms (up to the x^8/8! term) | 8 terms (up to the x^7/7! term) | With 8 terms (through x^7/7!) the Lagrange bound is e^(1/2)(1/2)^8/8! < 1.7e-7 < 1e-6, while 7 terms give > 2.5e-6, so 8 terms suffice. |
| CALC-29 | Min = sqrt(5)/2, Max = sqrt(10) | Min = 3 sqrt(5)/4, Max = sqrt(30) | On the curve x^2 + y^2 = z, so d^2 = z + z^2 with z = (5 - x - 2y)/2; the projection is the circle (x + 1/4)^2 + (y + 1/2)^2 = 45/16, on which x + 2y ranges over [-5, 5/2]. Hence z ranges over [5/4, 5] and d over [3 sqrt(5)/4, sqrt(30)]. |
| CALC-37 | u^2 v | 1/(u^2 v) | u^2 v is the inverse Jacobian d(x,y,z)/d(u,v,w); the question asks for d(u,v,w)/d(x,y,z) = 1/(u^2 v). |
| CALC-47 | -2 pi a^3/sqrt(3) | 0 | curl F = (-2z, -2x, -2y) and the unit normal is (1,1,1)/sqrt(3), so curl F . n = -2(x+y+z)/sqrt(3) = 0 on the plane: the circulation is 0 (a direct line-integral parametrisation agrees). |
| TRIG-13 | sqrt(2)/2^45 | sqrt(90)/2^89 = 3 sqrt(10)/2^89 | prod_{k=1}^{89} cos(k deg) = prod_{k=1}^{89} sin(k pi/180) = sqrt(90)/2^89 (about 1.5e-26); sqrt(2)/2^45 is about 4.0e-14. mpmath confirms sqrt(90)/2^89. |
| TRIG-20 | 2 sqrt(3) | 2(sqrt(3) - 1) | Telescoping with 1/(sin u sin(u+d)) = (cot u - cot(u+d))/sin d gives 2(cot(pi/4) - cot(5pi/12)) = 2(sqrt(3) - 1); mpmath agrees (1.4641), 2 sqrt(3) = 3.4641. |
| TRIG-29 | x = 2n pi + pi/12 or x = 2n pi - 5pi/12 | x = 2n pi + 5pi/12 or x = 2n pi - pi/12 | sqrt(3)cos x + sin x = 2cos(x - pi/6) = sqrt(2) gives x = 2n pi + 5pi/12 or 2n pi - pi/12; x = pi/12 gives 1.932, not sqrt(2). |
| TRIG-33 | 3 roots (x = pi/8, pi/2, 5pi/8) | 3 roots (x = pi/8, 5pi/8, 2pi/3) | The equation factors as (sin 2x - cos 2x)(1 + 2cos x) = 0, so the roots in [0, pi] are pi/8, 5pi/8 and 2pi/3; pi/2 is not a root (LHS 0 vs RHS -1). The count 3 is right, the listed roots are not. |
| TRIG-34 | x in {0, pi/6, pi/2, 5pi/6, pi, 3pi/2, 2pi} | x in {0, pi/6, 5pi/6, pi, 2pi} (x = pi/2 gives 0^0, x = 3pi/2 gives 0) | At x = 3pi/2 the base is 0 and the exponent is 1 + 3/2 + 1/2 = 3, so the left side is 0, not 1; at x = pi/2 it is the undefined form 0^0. The equation holds where the exponent is 0 (sin x = 1/2: pi/6, 5pi/6) or |cos x| = 1 (0, pi, 2pi). |
| TRIG-35 | sqrt(61 + 20 sqrt(3)) | sqrt(70 + 15 sqrt(3)) | f = (3 + 5sqrt(3)/2) sin x + (13/2) cos x, whose amplitude is sqrt(70 + 15 sqrt(3)) = 9.797; sqrt(61 + 20 sqrt(3)) = 9.780. |
| TRIG-40 | pi/2 | 7 pi - 20 | arcsin(sin 10) = 3pi - 10 and arccos(cos 10) = 4pi - 10, so the sum is 7pi - 20 = 1.991 (mpmath agrees); pi/2 = 1.571. |
| LINALG-09 | alpha = 1 (for alpha = -1, system is inconsistent) | alpha in {-1, 0, 1} | For alpha = -1 the third equation repeats the first (x + y + z = 1) and the system has infinitely many solutions; alpha = 0 also gives x = 0, y + z = 1. sympy linsolve confirms alpha in {-1, 0, 1}. |
| LINALG-12 | 1/6048000 | 1/423360000 | Exact rational elimination (sympy Matrix(4, 4, 1/(i+j)).det()) and the Cauchy product formula both give 1/423360000. |
| GRAPH-03 | x + 2y - 1 = 0 and x - y = ±2 | x + 2y - 1 = 0 and x - y = ±2/sqrt(3) | Along y = x - c the curve gives c^2 = lim (3x + y - 7)/(x + 2y - 1) = 4/3, so the parallel asymptotes are x - y = ±2/sqrt(3); x + 2y - 1 = 0 is right. |
| GRAPH-09 | 1 real point, at (-a, -a) | 0 (no real intersection) | Substituting y = -x - a into x^3 + y^3 - 3axy gives the constant -a^3 != 0, so the folium never meets its asymptote; (-a, -a) is not on the curve (-5a^3 != 0). |
| ALG-01 | 25 | -19 | Newton's identities with e1 = 3, e2 = 4, e3 = 1: p2 = 1, p3 = -6, p4 = e1 p3 - e2 p2 + e3 p1 = -19 (sympy agrees). |
| ALG-02 | 203/8 | 49/8 | e1 = 7/2, e2 = 9/2, e3 = 7/2 give p3 = e1^3 - 3 e1 e2 + 3 e3 = 49/8 (roots 2, 1/2, (1 ± i sqrt(3))/2; sympy agrees). |
| ALG-08 | -14/15 | -4/3 | sum 1/(alpha_i - 1) = -P'(1)/P(1) = -20/15 = -4/3 (sympy over the numeric roots agrees). |
| ALG-19 | (2, 1), (-2, -1), (7/sqrt(11), 4/sqrt(11)), (-7/sqrt(11), -4/sqrt(11)) | (2, 1), (-2, -1) | (7/sqrt(11), 4/sqrt(11)) gives 2x^2 - 3xy + y^2 = 30/11, not 3. Eliminating the constants gives (x - 2y)(x + 4y)... sympy solve: only (2, 1) and (-2, -1) are real solutions. |
| ALG-26 | (4, 2, 1) and (1, 2, 4) | (4, 3, 2) and (2, 3, 4) | (4, 2, 1) gives x^2 + y^2 + z^2 = 21, not 29. (x+y+z)^2 = 81 with x - y + z = 3 forces y = 3, x + z = 6, xz = 8. |
| ALG-29 | z = 2i | z = (2 + 4i)/sqrt(5) | |2i - 2 + i| = sqrt(13) != 3. arg((z-2)/(z+2)) = pi/2 puts z on |z| = 2 with Im z > 0; with |z - (2 - i)| = 3 this gives y = 2x, so z = (2 + 4i)/sqrt(5). |
| ALG-40 | 2^17 * 3^3 = 3,538,944 (at x = 4, y = 6, z = 8) | 2^19 * 3^3 = 14,155,776 (at x = 4, y = 6, z = 8) | At (4, 6, 8): 4^2 * 6^3 * 8^4 = 16 * 216 * 4096 = 14,155,776 = 2^19 * 3^3; the key's arithmetic is off by a factor of 4. |
| ALG-45 | C(15, 3) - C(10, 3) = 455 - 120 = 335 | C(16, 3) - C(11, 3) = 395 | With x2' = x2 - 2 the sum is 13: C(16, 3) - C(11, 3) = 560 - 165 = 395 (brute-force count agrees). |
| ALG-46 | x = 2 (mod 11) and x = 6 (mod 11) | x = 4 (mod 11) (double root) | x = 2 gives 15 = 4 (mod 11). The discriminant 9 - 20 = -11 = 0 (mod 11), so there is one double root x = 4 (16 + 12 + 5 = 33 = 0); brute force over 0..10 agrees. |
| ALG-50 | a_n = (1/2) 3^n + (1/2) 2^n - n 2^(n-1) | a_n = 3^n - n 2^(n-1) | The key gives a_1 = 3/2 + 1 - 1 = 3/2, not 2. Solving gives a_n = 3^n - n 2^(n-1) (a_0 = 1, a_1 = 2, a_2 = 5 = 5*2 - 6*1 + 1). |
| DE-07 | y(x) = x + 1 + tan(x) | y(x) = x + 1 | With u = y - x - 1 the equation is u' = u^2 with u(0) = 0, so u = 0 and y = x + 1. The key gives y' = 1 + sec^2 x but (y - x - 1)^2 + 1 = sec^2 x (residual 1). |
| DE-10 | y^2 = x | y = x^2 | The tangent meets the y-axis at (0, y - x y'); the midpoint lies on the x-axis when y - x y'/2 = 0, i.e. y' = 2y/x, so y = x^2. For y^2 = x the midpoint height is 3y/4, not 0. |
| DE-13 | y(pi/2) = 1/sqrt(2) | No real value: the solution blows up at x = pi/6 | With v = y^-2: (v cos^2 x)' = -2cos x, so y^2 = cos^2 x/(1 - 2 sin x), which blows up at x = pi/6; the solution does not reach pi/2 (and y^2 < 0 for sin x > 1/2). |
| DE-20 | y(x) = e^(1 - cos x) | y(x) = 1 | With w = ln y the equation becomes w'' = w with w(0) = w'(0) = 0, so w = 0 and y = 1. y = e^(1-cos x) fails the ODE (and y(0) = 1, y'(0) = 0 hold only at x = 0). |
| DE-21 | 12/35 | 4/35 | P1 = x, P3 = (5x^3 - 3x)/2: the integral is (5*2/7 - 3*2/5)/2 = 4/35 (sympy agrees). |
| DE-35 | alpha = ±2 | No solution exactly when alpha is not an even integer | For alpha = ±2 the particular solution x sin(2x)/4 vanishes at 0 and pi, so a solution exists. For alpha != ±2 the BCs require (cos(alpha pi) - 1)/(4 - alpha^2) = 0, so there is no solution exactly when alpha is not an even integer. |
| DE-39 | y(t) = (1 + t/2) e^-t + (1/2) sin(t) | y(t) = (1 - 3t/2) e^-t + (1/2) sin(t) | Laplace: Y = s/(s+1)^2 + s/((s+1)^2 (s^2+1)) = 1/(s+1) - 3/(2(s+1)^2) + 1/(2(s^2+1)), so y = (1 - 3t/2) e^-t + (1/2) sin t. The equation at t = 0 needs y'(0) = -2; the key gives y'(0) = 0. |
| DE-50 | u(x, t) = e^(x - t)(1 + t) | u(x, t) = e^x | u = e^x satisfies u_tt + 2u_t + u = u_xx (0 + 0 + e^x = e^x) and both initial conditions; the key e^(x-t)(1+t) leaves a residual -2t e^(x-t). Uniqueness of the Cauchy problem gives u = e^x. |

Other notes on the key (graded as described):

- **LINALG-22** (repaired): The PDF draws [D] as a boxed 2x2 grid that extracts as loose numbers; restored as [[1, 1], [-1, 1]] (columns are the coordinates of D(e^x cos x) and D(e^x sin x)).
- **LINALG-30** (ambiguous): rank(A - I) = 2 allows Jordan blocks (2,2) or (3,1), so the degree may be 2 or 3; graded against the key (2).
- **LINALG-34** (repaired): The PDF key shows only the scalar factor e^{2t} followed by three empty matrix rows; the matrix body was restored from the Jordan block (I + tN + t^2 N^2/2).
- **LINALG-43** (repaired): The PDF key prints only the factor 1/3 next to two empty matrix rows; restored as (1/3)[[2, -1, 1], [-1, 2, 1]] = (A^T A)^-1 A^T.
- **GRAPH-06** (ambiguous): y^2 = x^3/(x - a) = x^2 + a x + a^2 + O(1/x), so the curve is asymptotic to y^2 = x^2 + a x + a^2 rather than a parabola; graded against the key.
- **GRAPH-39** (ambiguous): 28 pi^3 a^2/3 is the whole area swept for 2pi <= theta <= 4pi; subtracting the first-turn area (4 pi^3 a^2/3) as the wording asks would give 8 pi^3 a^2. Graded against the key.
- **ALG-35** (repaired): The polar form in the key is right; its 'i.e.' list (0, -2, -1 +/- 2i) is not ((z+1)^4 = -4 gives z = ±i, -2 ± i). Graded against the polar form.
- **DE-02** (ambiguous): y1 = 1/x does not satisfy the stated equation (y1' = -1/x^2, RHS = -2/x^2), and neither does the key. Graded by substitution into the stated ODE.
- **DE-08** (ambiguous): The key x + y + 1 = C e^y solves dy/dx = 1/(x + y), not y y' - y = x. Graded by substitution into the stated ODE.
- **DE-14** (ambiguous): The key's particular part x/3 - 1 is off (x/2 is the particular solution for the x term). Graded by substitution into the stated ODE.
- **DE-31** (ambiguous): The key meets the initial conditions but neither of its functions satisfies the system (residuals t e^t - 9e^t/8 + 3e^-t/8 and t e^t - e^t/8 + e^-t/8); graded by substitution into the stated system and initial conditions.

## Remaining unsolved items (AFTER)

**88 unsolved**: 52 abstract / general-n / proof-style, 35 concrete computations the engine does not cover yet, 1 that hit the 25 s limit.

### Abstract, general-$n$ or proof-style

- CALC-04: general n-th derivative recurrence (Leibniz) at x = 0
- CALC-09: extremal inequality over all admissible functions
- CALC-28: Euler's theorem: express the result as a function of u
- CALC-34: Dirichlet integral with symbolic exponents
- TRIG-01: eliminate two angles from two equations
- TRIG-02: identity under the condition A + B + C = pi
- TRIG-03: constrained maximum over three angles
- TRIG-04: eliminate theta into a polynomial relation
- TRIG-06: all values from a functional condition
- TRIG-08: conditional identity
- TRIG-10: minimum over all acute triangles
- TRIG-14: product for general n
- TRIG-15: sum for general n
- TRIG-18: sum for general n
- TRIG-21: infinite product with a symbolic x
- TRIG-22: sum for general n
- TRIG-25: sum for general n
- TRIG-49: complex condition, solve for theta
- TRIG-50: binomial sum for general n
- LINALG-02: n x n determinant for general n
- LINALG-03: inverse entries for general n
- LINALG-04: n x n determinant for general n
- LINALG-05: n x n matrix for general n
- LINALG-06: all matrices with A^3 + A = 0
- LINALG-07: block-matrix determinant identity
- LINALG-08: existence argument
- LINALG-10: Sherman-Morrison formula (symbolic vectors)
- LINALG-13: every orthogonal matrix with det = -1
- LINALG-14: dimension count on M_n
- LINALG-15: nilpotency index of ad_A
- LINALG-16: kernel of a difference operator on P_4
- LINALG-17: existence / rank argument
- LINALG-19: dimension of a sum of subspaces
- LINALG-20: rank of L_A for general n, r
- LINALG-21: rank inequality (Frobenius)
- LINALG-23: Sylvester rank bound
- LINALG-25: annihilator in the dual space
- LINALG-30: minimal polynomial from rank data
- LINALG-33: AM-GM bound for general n
- LINALG-35: Kronecker product spectra
- LINALG-41: Eckart-Young-Mirsky statement
- LINALG-45: Courant-Fischer statement
- LINALG-49: classification of normal matrices
- ALG-13: sum over roots for general n
- ALG-30: geometric argument on the unit circle
- ALG-34: product over roots of unity for general n
- ALG-39: inequality (AM-GM) proof
- ALG-44: functional equation for polynomials
- DE-06: orthogonal trajectories of a whole family
- DE-10: modelling a curve from a geometric condition
- DE-35: solvability of a BVP for every alpha
- DE-49: membrane eigenfrequency (separation of variables in 2-D)

### Concrete computations not covered yet

- CALC-12: Find the minimum number of terms required in the Maclaurin expansion of $e^x$ to approximate $\sqrt{e}$ with an error strictly less than $10…
- CALC-22: Evaluate the improper integral: $I = \int_0^1 x^m (\ln x)^n\,dx$ ($m > -1$, $n \in \mathbb{Z}^+$)
- CALC-30: Find the maximum volume of a rectangular parallelepiped inscribed in the ellipsoid $\frac{x^2}{a^2} + \frac{y^2}{b^2} + \frac{z^2}{c^2} = 1$…
- CALC-32: Evaluate the double integral over the positive quadrant of the circle $x^2 + y^2 \le a^2$: $I = \iint_R \sqrt{a^2 - x^2 - y^2}\,dx\,dy$
- CALC-33: Evaluate the double integral using a suitable Jacobian transformation: $I = \iint_R \cos\left( \frac{x-y}{x+y} \right) dx\,dy$ where $R$ is …
- CALC-35: Find the volume bounded by the cylinder $x^2 + y^2 = 2ax$ and the paraboloid $x^2 + y^2 = 2az$ ($z \ge 0$).
- CALC-45: Let $F(x, y, z) = \frac{xi + yj + zk}{(x^2+y^2+z^2)^{3/2}}$. Evaluate the outward flux $\iint_S F \cdot dS$ across the closed ellipsoid $4x^…
- CALC-47: Using Stokes' Theorem, evaluate $\oint_C (y^2\,dx + z^2\,dy + x^2\,dz)$, where $C$ is the curve of intersection of the sphere $x^2 + y^2 + z…
- CALC-49: Evaluate $\iint_S (\nabla \times F) \cdot n\,dS$, where $F = (x - z)i + (x^3 + yz)j - 3xy^2k$ and $S$ is the surface of the cone $z = 2 - \s…
- TRIG-13: Evaluate the finite product: $P = \prod_{k=1}^{89} \cos(k^\circ)$.
- TRIG-32: Find all real values of $k$ for which the equation $\cos 2x + k\sin x = 2k - 7$ has at least one real solution.
- TRIG-34: Solve for $x \in [0, 2\pi]$: $|\cos x|^{\sin^2 x - \frac{3}{2}\sin x + \frac{1}{2}} = 1$.
- TRIG-43: Find the domain and range of the real-valued function: $f(x) = \arcsin\left(\log_2\left(\frac{x^2}{2}\right)\right)$.
- GRAPH-06: Find the equation of the parabolic asymptote of the curve $x^3 - xy^2 + ay^2 = 0$ ($a \ne 0$) as $x \to \infty$.
- GRAPH-10: Find the equation of the circle passing through the points of intersection of the cubic curve $x^3 - 2x^2y - xy^2 + 2y^3 + 2x^2 - 3xy + y^2 …
- GRAPH-14: Find the radius of curvature $\rho$ at the origin for the curve $y^2 = \frac{x^2(a + x)}{a - x}$ ($a > 0$) along either branch.
- GRAPH-15: Determine the equation of the evolute of the astroid $x^{2/3} + y^{2/3} = a^{2/3}$ ($a > 0$).
- GRAPH-18: Determine the envelope of circles described on the double ordinates of the parabola $y^2 = 4ax$ as diameters.
- GRAPH-20: Find the chord of curvature through the pole for the equiangular spiral $r = ae^{\theta\cot\alpha}$.
- GRAPH-23: Find the intrinsic equation ($s$ in terms of $\psi$) of the cycloid $x = a(\theta + \sin\theta)$, $y = a(1 - \cos\theta)$ measured from the …
- GRAPH-25: For the pedal curve $p^2 = \frac{r^3}{a}$ (cardioid pedal equation), find the radius of curvature $\rho$ in terms of $r$ and $a$.
- GRAPH-27: Find the angle of intersection $\phi$ between the two cardioids $r = a(1 + \cos\theta)$ and $r = b(1 - \cos\theta)$ at any point of intersec…
- GRAPH-30: Find the pedal equation ($p$-$r$ relation) of the lemniscate of Bernoulli $r^2 = a^2\cos(2\theta)$.
- GRAPH-34: Determine the Cartesian equation of the pedal curve of the ellipse $\frac{x^2}{a^2} + \frac{y^2}{b^2} = 1$ with respect to its center $(0, 0…
- GRAPH-37: Find the polar equation of the asymptote to the hyperbolic spiral $r\theta = a$ ($a > 0$) as $\theta \to 0^+$.
- GRAPH-39: For the Archimedean spiral $r = a\theta$ ($a > 0$), find the area swept out by the radius vector during the second full revolution ($2\pi \l…
- GRAPH-49: Find the area of the region in the first quadrant bounded by $y = x^2$, $y = 2x^2$, $xy = 1$, and $xy = 4$.
- ALG-20: Determine all positive real solutions $(x, y, z)$ of: $xy + yz + zx = 12$ and $xyz = 2 + x + y + z$.
- ALG-29: Find all complex numbers $z$ satisfying $|z - 2 + i| = 3$ and $\arg\left(\frac{z - 2}{z + 2}\right) = \frac{\pi}{2}$ simultaneously, if any …
- ALG-38: Determine the locus of $z \in \mathbb{C}$ satisfying $\frac{|z - 3i|}{|z + 3i|} = 2$.
- DE-08: Find the general solution of the Abel differential equation of the second kind: $y\frac{dy}{dx} - y = x$.
- DE-12: Solve the Bernoulli-reducible equation: $\cos(x)\frac{dy}{dx} + y\sin(x) = \sqrt{y\sec(x)}$.
- DE-14: Solve the Cauchy-Euler equation: $x^3\frac{d^3y}{dx^3} + 3x^2\frac{d^2y}{dx^2} + x\frac{dy}{dx} + y = x + \ln(x)$.
- DE-45: Solve the 1D heat equation on a semi-infinite rod $x > 0$: $u_t = k u_{xx}$, with $u(x, 0) = 0$ and boundary condition $u(0, t) = T_0$ (cons…
- DE-50: Solve the Cauchy problem for the damped telegrapher's PDE: $u_{tt} + 2u_t + u = u_{xx}$ with $u(x, 0) = e^x$ and $u_t(x, 0) = 0$.

### Hit the 25-second time limit

- DE-43

## What changed in the engine

- `advanced.py`: reads prose with inline LaTeX (`\frac`, `\sqrt`, `\sin^2 x`, `^\circ`, `\log_2`, `|x|`, pmatrix, `\sum`/`\prod`, `\lim`, `\cdots` patterns), parses assumptions such as `(a > 0)` or `0 < p < 1`, routes by wording, and returns a card only when the answer passed its own independent check. `app.chat_solve` calls it first and falls back to the original router when it declines.
- `solvers_calculus.py`: limits (incl. `\cdots` sums and limits with unknown parameters), Frullani / improper / iterated integrals with PSLQ identification of high-precision quadrature, series coefficients, curvature, arc length, surfaces of revolution.
- `solvers_vector.py`: directional derivatives, angles between surfaces, irrotational fields, Jacobians, Green / Stokes-type line integrals, divergence theorem, surface area, gradient fields, stationary points, Lagrange multipliers.
- `solvers_linalg.py`: matrix polynomials, e^{tA}, SVD, pseudoinverse, Cholesky, positive-definiteness ranges, least squares, signatures, matrices given by formulas, projections, spectral facts from traces / ranks.
- `solvers_algebra.py`: exact constants (minimal polynomials, PSLQ), sums and products, symmetric functions of roots (Vieta), systems, complex roots, equations and root counts on intervals, inequalities, extrema, recurrences, modular equations, loci.
- `solvers_graphs.py`: asymptotes of algebraic and explicit curves, singular points and cusp species, inflection points, loops of y² = g(x), star-shaped and polar areas, envelopes, volumes, distances.
- `solvers_de.py`: ODEs written in LaTeX (differential form, D-operator, IVPs), integrating factors, reduction of order, normal form, change of variable, variation of parameters, Wronskian, Frobenius, Laplace transforms, systems (incl. Euler), phase plane, Sturm-Liouville, Green's functions, simple PDEs.
- `app.run_limited` now gives each request its own daemon thread. Before, four SymPy calls that never returned filled the shared 4-worker pool and every later request failed with 'taking too long'.
