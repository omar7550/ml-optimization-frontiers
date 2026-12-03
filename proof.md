# Exact intermediate-iterate errors for the silver stepsize schedule

Research note, 3 December 2026

Let ρ = 1 + √2 and a = 1/ρ = √2 − 1. Use the original infinite sequence hᵢ = 1 + ρ^(ν₂(i)−1), indexed from i = 1. Run xᵢ = xᵢ₋₁ − (hᵢ/L)∇f(xᵢ₋₁). Let τ(n) be the supremum of (f(xₙ)−f⋆)/(L‖x₀−x⋆‖²) over all finite dimensions, convex differentiable functions with L-Lipschitz gradient, minimizers, and initial positions with x₀ ≠ x⋆. Define τ(0) = 1/2. Dividing the function by L, translating its minimizer to zero and subtracting its minimum reduces the proof to L = 1, x⋆ = 0, f⋆ = 0. Write gᵢ = ∇f(xᵢ).

## Theorem 1. Exact errors

| Horizon | Range | Exact τ(n) | One-dimensional extremizer |
|---|---|---|---|
| 2ᵏ | k ≥ 1 | a²/2 | x²/2 |
| 2ᵏ + 2ʲ | k ≥ 3, 1 ≤ j < k | a⁴/2 | x²/2 |
| 2ᵏ + 2ʲ − 1 | j ≥ 1, k ≥ j + 2 | a²/(4ρʲ − 2) | An asymmetric Huber function |

The third row includes 2ᵏ + 1 for every k ≥ 3. The first and third rows admit a rank-one PEP residual. The second row admits rank one if k ≥ j + 2 and rank at most two in the adjacent case. Alternative rank-two and rank-three certificates recovering higher-rank dual structures are given below.

**All-horizon envelope and priority scope.** For every n ≥ 2, τ(n) ≤ a²/2. Consequently sup_{n ≥ 2} τ(n) = limsup τ(n) = a²/2 and liminf τ(n) = 0. The single fixed quadratic x²/2, started at 1, realizes both limiting values (note the n ≥ 2 cutoff is essential since τ(1) = 1/(4√2 + 2) > a²/2). The contribution of this note is specifically the **matching upper PEP certificates** for all three smooth-convex Silver prefix families in Theorem 1 (yielding exact equalities on the stated ranges), the **sharp uniform upper envelope** τ(n) ≤ a²/2 for all n ≥ 2, and the **sufficient binary criterion** in §6. Prior work already established: (i) the exact completed-block rate τ(2ᵏ − 1) = 1/(4ρᵏ − 2) and s-composable prefix potential ([Wang et al., Theorem 5.2](https://arxiv.org/abs/2410.08890); [Grimmer–Shu–Wang, Eq. (5), Proposition 1, Lemmas 6 and 15, Proposition 6, §3.2.1](https://arxiv.org/html/2410.16249v2#S3.SS2.SSS1)); (ii) intermediate nonconvergence, numerical spike patterns, and related post-join excursion bounds for a different anytime schedule ([Kornowski–Shamir, Theorem 2 & Corollary 4](https://proceedings.mlr.press/v247/kornowski24a.html); [Vernimmen, Figure 3.4](https://thesis.dial.uclouvain.be/server/api/core/bitstreams/9c36d7be-3432-44bc-b8ff-a8ff0c121187/content); [Zhang–Lee–Du–Chen, Theorem 1 & Lemma 10](https://arxiv.org/abs/2411.17668v2)); and (iii) the matching lower bounds at both n = 2ᵏ (empty suffix J, m_I = ρᵏ − 1) and n = 2ᵏ + 2ʲ − 1 (m_J = ρʲ − 1) via the asymmetric-Huber construction in [Jeong–Hong, arXiv:2611.30100v1, Proposition 1.5, Eq. (1.13)](https://arxiv.org/html/2611.30100v1#S1.SS4) (note that their 29 November 2026 revision [v2](https://arxiv.org/abs/2611.30100v2) instead states the convex minimax exponent lower bound in Theorem 1.1 and a strongly convex distance lower bound in Theorem 1.2).

## 1. A silver block before its large step

Use the interpolation slacks

    Qᵢⱼ = fᵢ − fⱼ − ⟨gⱼ,xᵢ−xⱼ⟩ − ½‖gᵢ−gⱼ‖² ≥ 0.

The index ⋆ denotes the minimizing datum. Put m = 2ᵏ−1, η = aᵏ, q = 1/η, t = a/η, g = gₘ, p = xₘ−g, e = fₘ−‖g‖²/2, and D = ‖x₀‖. Then e = Qₘ⋆ and Q⋆ₘ = ⟨p,g⟩−e. The next step is 1+t and produces y = xₘ₊₁ = p−tg.

The s-composability theorem for the dyadic silver block gives

    P = D² − ‖xₘ‖² − (q²−q)‖g‖² − 2(q−1)fₘ ≥ 0.
    D² = P + ‖p‖² + q²‖g‖² + 2q e + 2Q⋆ₘ.                    (1)

The second line follows by substituting xₘ = p+g and fₘ = e+‖g‖²/2. The original inequality and the no-remainder interpolation certificate used below follow from GSW; we give the closed-form coefficients so that the final PEP certificate can be reconstructed directly. [Grimmer–Shu–Wang, Eq. (5), Lemmas 6 and 15, and proof of Proposition 6](https://arxiv.org/html/2410.16249v2)

**Closed-form coefficients of P.** Start with 2hᵢ₊₁ on Q⋆ᵢ for 0 ≤ i < m. For each d = 1,…,k and B = 0,…,2^(k−d)−1, set

    l = B 2ᵈ,   u = l + 2^(d−1) − 1,   v = l + 2ᵈ − 1,
    c = 2ρ^(1+2 popcount(B)).

Add c on Qᵤᵥ and cρ^(d−2) on Qᵥᵤ. For every u < i < v, add c hᵢ₊₁ on each of Qᵤᵢ and Qᵥᵢ. Sum overlapping entries. These multipliers give P exactly, with no remaining quadratic form. To see the formula, start at the empty GSW certificate. In their proof of Lemma 15 the two half-block rates coincide, the bridge has excess a/η_half, and their σ becomes (1+a)/(1−a) = ρ. The left and right certificate weights are 1 and 1+2ρ = ρ². Equations (31) and (32) add precisely the four types of internal edges above. A node with block number B has popcount(B) right ancestors. The proof of their Proposition 6 supplies the ⋆ edges. Their Q is twice the slack used here, giving the displayed factor of two. This derives the expansion for every k by induction.

## 2. Transferring an arbitrary suffix certificate

Suppose a length-r schedule has an identity, in centered coordinates,

    τ‖z₀‖² − fᵣ = Σ λᵢⱼ Qᵢⱼ + Σ dₛ ‖ℓₛ(z₀,g₀,…,gᵣ)‖²,

with nonnegative multipliers and square weights. The ℓₛ are scalar linear combinations of the listed vectors. All identities are coefficient identities in free initial-point, gradient and function-value variables; the iterates are substituted via gradient descent. Let M = Σᵢ λᵢ⋆ and H = 1+M. Place this suffix after the large step, starting at y. In applications r < 2ᵏ, so its steps are the first r silver steps since ν₂(2ᵏ+i) = ν₂(i) for 1 ≤ i < 2ᵏ.

Set K = a²τ. Choose b ∈ [0,a] and let

    C = 2Kq + 2τbt − H(1−b).                                   (2)

If C ≥ 0, the full schedule has rate K. The following explicit additions give its multipliers. Write i′ = 2ᵏ+i.

1. Add K times the coefficients of P from §1.
2. Copy every suffix edge with two ordinary endpoints to its shifted endpoints. Split each suffix edge ⋆→j in proportions 1−b and b onto m→j′ and ⋆→j′. Copy each edge i→⋆ to i′→⋆.
3. Add 2(K+τbt) to ⋆→m and C to m→⋆.

The entire residual is

    (K−τb²)‖p‖² + Σ dₛ ‖ℓₛ(bp−tg,g₀′,…,gᵣ′)‖².                (3)

All coefficients are nonnegative. In the standard PEP Gram basis, each term d‖ℓ‖² gives the matrix d ℓℓᵀ.

**Proof.** In the suffix polynomial identity formally substitute a comparison point v = (1−b)p, assigned zero gradient and value (1−b)e. The relative initial vector is y−v = bp−tg. The resulting formal slacks obey

    Qᵥⱼ′ = (1−b) Qₘⱼ′ + b Q⋆ⱼ′,
    Qᵢ′ᵥ = Qᵢ′⋆ − (1−b)e.

Indeed Qₘⱼ′ = e−fⱼ′ + ⟨gⱼ′,xⱼ′−p⟩−‖gⱼ′‖²/2. The substitution is an algebraic identity and requires no minimizer or interpolating function at v. Moving the comparison value across the identity leaves H(1−b)e in the bound for fₘ₊₁₊ᵣ. Subtract τ‖bp−tg‖² + H(1−b)e from K times (1). The ‖g‖² coefficient vanishes since Kq² = τt². Replacing ⟨p,g⟩ by Q⋆ₘ+e leaves KP, the first square in (3), 2(K+τbt)Q⋆ₘ, and C Qₘ⋆. This proves every term and sign.

**Parameter choices.** A suitable b exists exactly when

    4Kq ≥ (1−a)H.                                               (4)

This equivalence concerns this certificate construction. It follows because C increases with b and C(a) = 4Kq−(1−a)H. The choice b = a preserves the number of squares. The choice

    b₀ = max(0, H−2Kq)/(H+2τt)

minimizes the new incoming ⋆ mass. For this choice the new H equals max(H,2Kq), since the only incoming mass added is C = max(0,2Kq−H). For any b in this construction, substitution preserves linear independence of the old square rows: p and g are independent formal vectors in the Gram basis and the suffix gradients are new variables. The map taking z₀ to bp−tg is injective and, since t>0, p is independent of its image and the suffix gradients. A positive coefficient on ‖p‖² therefore adds exactly one to the rank.

## 3. Powers of two and the exact envelope

For the empty suffix, τ = 1/2, H = 1, λ⋆₀ = 1, and the sole square is ½‖z₀−g₀‖². Condition (4) reads 2a²q ≥ 1−a. It holds already at k = 1 since 2a ≥ 1−a, and its left side grows with k. With b = a the residual is

    ½‖a p − t g − gₘ₊₁‖².

The multipliers beyond KP are 1−a on m→m+1, a on ⋆→m+1, a²+at on ⋆→m, and 2a²q−(1−a) on m→⋆. This is rank one, the minimum possible for a certificate with positive rate in this Gram basis: interpolation slacks have zero ‖x₀‖² coefficient.

For the requested rank-two version at every k ≥ 2, take b = 0. Beyond KP the only edges are m→m+1 with weight 1, ⋆→m with weight a², and m→⋆ with weight a²q−1 ≥ 0. The residual is

    (a²/2)‖xₘ−gₘ‖² + ½‖t gₘ+gₘ₊₁‖².                           (5)

The two forms are independent and both expand identically to the exact rate a²/2 for every k ≥ 2.

**Lower bound for every n.** On f(x)=x²/2 with x₀=1, the signed product of all 1−hᵢ is (−1)ⁿ a^popcount(n). Indeed Σᵢ₌₁ⁿ ν₂(i) = Σⱼ≥₁ ⌊n/2ʲ⌋ = n−popcount(n), by the binary expansion. This attains a²/2 at every power of two and a⁴/2 at every two-bit horizon.

**Envelope proof.** Subtract ‖y‖² from (1) and use y = p−tg to obtain

    D²−‖y‖² = P + (q²−t²)‖g‖² + 2q e + 2Q⋆ₘ + 2t⟨p,g⟩ ≥ 0.

Here ⟨p,g⟩ = Q⋆ₘ+e ≥ 0. Thus each full block of 2ᵏ steps, k ≥ 1, preserves or reduces distance to any minimizer relative to its starting distance. In the descending binary decomposition of an even n, each aligned block repeats the initial block, including its final large step. Apply the distance bound to all but the last block, then the first row of Theorem 1 to the last. At an odd n ≥ 3 the last step has length √2 < 2, so the descent lemma bounds fₙ by fₙ₋₁. The limsup follows from the quadratic witness, and the liminf from the known sharp dyadic-minus-one bound and nonnegativity. The quadratic also tends to zero at those horizons.

## 4. Two set bits

Use the length-2ʲ certificate from §3 obtained with b₀. Its rate is τ = a²/2 and its H is max(1,a²ρʲ). Prepending the longer block requires

    2a⁴ρᵏ ≥ (1−a) max(1,a²ρʲ).

For the first term of the maximum this holds at k = 3 since 2a ≥ 1−a. For the second it holds at k = j+1 by the same inequality. Both left-to-right ratios increase with k. Thus every k ≥ 3, 1 ≤ j < k works. The quadratic attains the result. The outer choice b = a keeps at most two squares. The two b₀ choices give the alternative three-square constructions, including n = 10,12.

For the rank-one version when k ≥ j+2 choose b = a also in the inner block. Its H is 2a²ρʲ+a. At k = j+2 condition (4) becomes 2a²ρʲ ≥ (1−a)(2a²ρʲ+a), equivalent to 2a²ρʲ ≥ 1−a, already true for j ≥ 1. The lone square therefore survives both substitutions.

The exception (k,j) = (2,1) is essential. A Huber function with slope δ = 1/(1+2T₆), T₆ = Σᵢ₌₁⁶hᵢ, initialized at 1 stays on its linear branch and gives (13−8√2)/82 > a⁴/2. The unrestricted even-popcount equality is false.

## 5. Dyadic-minus-one suffixes and asymmetric Huber witnesses

Let r = 2ʲ−1, Q = ρʲ and τ = 1/(4Q−2). The known sharp gap bound for this suffix has a one-square certificate with H = 1. In its own local variables (1) gives the identity

    ‖z₀‖² − (4Q−2) fᵣ = Pⱼ + ‖xᵣ−Q gᵣ‖² + 2Q Q⋆ᵣ.

Here xᵣ is relative to the suffix comparator. Multiply by τ to obtain the base certificate. Every ⋆ edge is outgoing. Condition (4) for a prepended 2ᵏ block is a²ρᵏ ≥ (1−a)(ρʲ−1/2), which holds if k ≥ j+2. Choosing b = a gives one square in the complete certificate.

For a matching witness take x₀ = q = ρᵏ, δ = t/(1+2Tᵣ), and choose f(0)=0 and f′(x) = min(1,max(−δ,x)). This derivative is nondecreasing and 1-Lipschitz. For the first 2ᵏ−1 steps it stays equal to 1, because those steps sum to q−1 and are positive. The large step sends 1 to −t. For every partial suffix sum s ≤ Tᵣ, the point −t+δs is at most −δ. Hence the remaining gradients equal −δ. At the endpoint,

    f(xₙ)/q² = [δt − (Tᵣ+1/2)δ²]/q² = a²/(4Tᵣ+2).

Since Tᵣ=ρʲ−1, this gives precisely the third row. [Jeong–Hong, arXiv:2611.30100v1, Proposition 1.5, Eq. (1.13)](https://arxiv.org/html/2611.30100v1#S1.SS4) already supply this lower-bound witness construction for both the n = 2ᵏ and n = 2ᵏ + 2ʲ − 1 families; §2 supplies the matching upper PEP certificates.

In particular, at r = 1 a rank-three version can be recovered by using the standard one-step certificate with all three weights 1/2 on ⋆→0, ⋆→1 and 0→1. For h=√2 its residual is τ‖z₀−(h+1/2)(g₀+g₁)‖² + (3/2−h)‖g₀−g₁‖²/4, where τ=1/(4h+2). This identity follows by expansion. Applying b₀ adds one square, whereas the dyadic base and b=a give the rank-one alternative.

## 6. A binary criterion for unbounded Hamming weight

Let n = Σᵢ₌₁ʷ 2^kᵢ with 1 ≤ k₁ < … < k_w. Set E₀ = 0 and Eᵢ = 2i−kᵢ. If

    Eᵢ ≤ 1 + min(E₀,…,Eᵢ₋₁)    for every 1 ≤ i ≤ w,

then τ(n) = a^(2w)/2. The number w is unbounded, for example kᵢ = 2i works for all w.

Starting with the empty certificate, prepend the blocks in increasing exponent order, choosing b₀ each time. After i−1 successful transfers, the rate is a^(2i−2)/2 and H = max₀≤ₗ<ᵢ a^Eₗ. The next condition (4) is 2a^Eᵢ ≥ (1−a) max₀≤ₗ<ᵢ a^Eₗ. The exponents are integers and 2a ≥ 1−a > 2a². Thus (4) is equivalent to the displayed test. The update of H in §2 gives the induction and the fixed quadratic attains equality. This is a sufficient horizon criterion; its failure leaves the exact rate undecided by this argument.

## 7. Verification and scope

The general all-k theorems above are proved algebraically in §§1–6. The accompanying standalone script `verify.py` (using only Python's standard library and exact `sympy` algebraic-number arithmetic in Q(√2), with zero floating-point arithmetic and explicit `RuntimeError` checks unaffected by `python -O`) performs finite exact replay of every claimed Gram coefficient, free function-value coefficient, multiplier nonnegativity, independent Gaussian-elimination rank, and one-dimensional witness simulation. Run it with:

    uv run --no-project --python 3.12 --with sympy python -I verify.py

It requires no numerical solver or external repository. It expands and verifies 76 exact PEP certificates in Q(√2): higher-rank and reduced-rank variants for exponents k ≤ 5, every permitted two-bit pair in that range, higher-weight examples up to n = 52, Huber tails through n = 39, an exhaustive sweep over all 63 nonempty binary masks on positions 1..6 (32 accepted masks—every one fully expanded and witness-checked up to n = 104—and 31 rejected masks verified to fail transfer), an explicit rank-five replay at n = 170 = 2 + 8 + 32 + 128 for τ(170) = a⁸/2, and the n = 6 strict Huber counterexample gap.

At horizons not covered by Theorem 1 or §6 (for example n = 14, where a symmetric Huber witness matches numerical PEP), this note does not certify an upper bound. No exact expression for every individual n is claimed.
