# Full Smooth-Convex Resolution of Taylor–Hendrickx–Glineur (2017) Conjecture 3

Closed-form Performance Estimation Problem (PEP) proof and standalone zero-float rational verifier resolving the smooth convex ($\mu = 0$) specialization of Conjecture 3 of Taylor, Hendrickx, and Glineur (*Mathematical Programming* 161, 2017, `arXiv:1502.05666v6`, §4.1) for every horizon $N \ge 1$ and every constant normalized stepsize $h \in [0, 2]$.

## Main Result

For every $d \ge 1$, $L > 0$, $f \in \mathcal{F}_{0,L}(\mathbb{R}^d)$ with minimizer $x_*$, $N \ge 1$, and constant stepsize $h \in [0, 2]$, gradient descent $x_{k+1} = x_k - \frac{h}{L}\nabla f(x_k)$ satisfies the exact bound

$$\|\nabla f(x_N)\|_2 \le L \|x_0 - x_*\|_2 \max\!\left(\frac{1}{1 + N h},\ |1 - h|^N\right),$$

attained for every $(N, h) \in \mathbb{Z}_{\ge 1} \times [0, 2]$ by explicit one-dimensional functions (a Huber function on $[0, h_N]$ and $\frac{L}{2}x^2$ on $[h_N, 2]$, where $h_N = 1 + r_N \in [\sqrt{2}, 2)$ solves $(1 + N h_N)(h_N - 1)^N = 1$). Via Moreau envelopes, the same bound completes the full constant-relaxation curve $\alpha \in (0, 2]$ for the relaxed proximal point (RPP) method.

## Prior Partial Resolutions and Scope

Prior work established three disjoint parts of the smooth convex curve $[0, 2]$:

- **Short-step interval $(0, \sqrt{2}]$:** Wang, Ma, Yang, and Zhou (`arXiv:2410.08890`, Remark 3.1 and Eq. (24)) proved the exact RPP bound and terminal potential on $(0, \sqrt{2}]$, which transfers to $L$-smooth convex gradient descent via Moreau envelopes (see also Teboulle & Vaisbourd, *Math. Prog.* 201, 2023, for $h \le 1$).
- **Isolated crossing minimizer $h = h_N$:** Grimmer, Shu, and Wang (`arXiv:2410.16249v2`, Example 2) verified $N = 1, 2$; independently, Zhao (`arXiv:2609.11784v1`, Sept. 10, 2026) and Chikhi (`arXiv:2609.13765v2`, Sept. 12/20, 2026) proved Definition-3 $s$-composability and the sharp bound at $h = h_N$ for all $N \ge 1$ (plus the proximal RPP witnesses in §3.2) and explicitly left the curve away from $h_N$ open.
- **High-step tail $[1 + \sqrt{N/(N+1)}, 2]$:** Lieder (2018 PhD dissertation, Theorem 4.9 and Remark 4.10) proved the oscillation branch on the high-step tail.

This repository closes **both** previously open intermediate intervals—the progress gap $(\sqrt{2}, h_N)$ via an exact Graph-Laplacian convex multiplier blend (extending the terminal potential inequality to all of $(0, h_N]$, with Definition-3 $s$-composability holding at $h_N$) and the oscillation gap $(h_N, 1 + \sqrt{N/(N+1)})$ via a purely rational backward recurrence producing a Rank-1 PEP certificate across all of $[h_N, 2]$. The strongly convex case $\mu > 0$ remains explicitly open.

## Reproduction

Requires Python 3.10+ (standard library only; zero floating-point arithmetic):

```bash
./verify.sh
```

`verify.py` executes 163 exact rational/algebraic checks (AST zero-float audit, 42 pure-`Fraction` path-Laplacian `LDL^T` cases, 24 exact $\mathbb{Q}(r_N)$ blend cases, 38 pure-`Fraction` Rank-1 oscillation `LDL^T` cases, exact multivariate polynomial checks of Lemma O6 in $\mathbb{Q}[v,r,c]$ and $\mathbb{Q}[r,\tilde{h},w]$, and 56 branch-dominance-checked 1D witness cases including all minimizer slacks).

## Contents

- `proof.pdf` — Complete mathematical proof and scope statement.
- `verify.py` — Standalone zero-float Python verifier.
- `prior-art.json` — Literature check and prior-art attribution record.
- `verify.sh` — One-command verification entry point.
- `LICENSE` — MIT License.
