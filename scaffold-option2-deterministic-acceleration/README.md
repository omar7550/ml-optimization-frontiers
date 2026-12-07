# Exact Option I vs. Option II Separation and Deterministic $O(\sqrt{\kappa}\log(1/\varepsilon))$ Acceleration for SCAFFOLD and Periodic-$K$ ProxSkip

This repository contains the complete analytical proof ([`proof.pdf`](proof.pdf)), prior-art record ([`prior-art.json`](prior-art.json)), and zero-dependency exact-rational companion verifier ([`verify.py`](verify.py)) for deterministic full-participation **SCAFFOLD** (Karimireddy et al., *ICML* 2020, PMLR 119:5132–5143) and **Relaxed Periodic-$K$ ProxSkip** (cf. Mishchenko et al., *ICML* 2022, PMLR 162:15750–15769).

## Main Results

1. **Exact Algebraic Equivalence (Proposition 1.1):** Relaxed Periodic-$K$ ProxSkip on consensus-constrained federated objectives coincides identically in exact arithmetic with deterministic full-participation SCAFFOLD Option II (extending Alghunaim's federated round-map identification with FedGATE / VRL-SGD / Local Exact-Diffusion to arbitrary proximal operators $\psi \in \Gamma_0(\mathcal{H})$ in real Hilbert spaces).
2. **Option I vs. Option II Structural Separation (Theorem 1):** Outside the $O(1/(L K \eta_g))$ step-size regime, deterministic SCAFFOLD Option I obeys the parameter-free universal stability law $\eta_g K \eta_l L < 6$ (and $\eta_g(1 - (1 - \eta_l\mu)^K) < \frac{6\kappa - 2}{\kappa(\kappa - 1)}$), forcing an unconditional $\Omega(\kappa\log(1/\varepsilon))$ communication lower bound over all convergent $(\eta_g, \eta_l, K)$.
3. **Universal Nonlinear Hilbert-Space Convergence & Cocoercive Obstruction (Theorem 2):** Periodic-$K$ ProxSkip / SCAFFOLD Option II achieves universal $K$-independent weak Hilbert-space convergence and $O(1/T)$ ergodic gap for all $f \in \mathcal{F}_{0, L}(\mathcal{H}), \psi \in \Gamma_0(\mathcal{H})$ at $\eta \in (0, 1/L]$, whereas potential structure $B = \nabla f$ is strictly necessary for a uniform $K$-independent guarantee over $\mathcal{C}_{1/L}(\mathcal{H})$ (exponential divergence for $Ku \ge 100$ and all $K \ge 10$ at $u = 1$, plus single-round Lyapunov failure for all $K \ge 6$).
4. **Deterministic $O(\sqrt{\kappa}\log(1/\varepsilon))$ Acceleration & 2D Spectral Lower Bounds (Theorem 3):** At $K = \lceil\sqrt{\kappa}\rceil$, $\eta = 1/L$, $\eta_g = 1$, deterministic Periodic-$K$ ProxSkip / SCAFFOLD Option II achieves $O(\sqrt{\kappa}\log(1/\varepsilon))$ communication complexity on nonlinear $\mathcal{F}_{\mu, L}(\mathcal{H}) + \Gamma_0(\mathcal{H})$ with zero randomness, zero momentum, and zero Hessian similarity; sharpened to $1 - \frac{1}{\sqrt{\kappa}} + O(1/\kappa)$ on general quadratics, paired with 2D parity-block critical-damping ($K_{\mathrm{crit}} = (1 + \sqrt{\kappa})/2$) and individually strongly convex spectral-radius lower bounds ($\rho > 1 - \frac{2}{\sqrt{\kappa}} - \frac{1}{\kappa}$).
5. **Super-$1/L$ Nonlinear Range & General-$\eta_g$ Stability Frontier (Theorem 4):** Nonlinear convergence extends strictly beyond $\eta = 1/L$ whenever $P_K(u) > 0$ (all $K \ge 2$), with exact $K = 2$ quartic Lyapunov boundary and general-$\eta_g$ parity stability characterization.

## Reproduction

Requires Python 3.10+ (standard library only, exact `fractions.Fraction` arithmetic, zero floating-point operations, zero `assert` statements):

```bash
./verify.sh
```

Expected output: **6,063 exact rational mathematical checks + 7 AST hygiene checks** passing with exit code `0`.

## License

MIT — see [`LICENSE`](LICENSE).
