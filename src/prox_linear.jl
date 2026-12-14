# prox_linear.jl — competitor: the prox-linear method on a scalarization of G
#
# Drusvyatskiy–Paquette (Math. Program. 178, 2019), Algorithm 1 (p. 514, (3.6)), applied to
#   F_γ = m + γ w = λ f₋ + (1 − λ) f₊,   λ = (1 − γ)/2,   0 ≤ γ ≤ 1,
# with γ = 1 (F = f₊) by default and γ = 1/2 as the sensitivity run.
# In their notation g ≡ 0, the outer function is H(u) = u₀ + γ Σ_k r_k |u_k| and the inner map is
# (m, φ₁, …, φ_K). Each iteration solves
#   x⁺ = x + d,   d = argmin_d  aᵀd + γ Σ_k r_k |b_k + g_kᵀd| + (1/2t)‖d‖²,
# with a = ∇m(x), b_k = φ_k(x), g_k = ∇φ_k(x). F_γ is Clarke regular, and for 0 ≤ γ ≤ 1 a
# Clarke-stationary point of F_γ is LU d-stationary: aᵀd + |w'(x; d)| ≥ aᵀd + γ w'(x; d) ≥ 0
# (the introduction of the paper).
#
# Choices that the paper leaves open, stated here:
#   - Step t = 1/B. The paper asks t ≤ 1/(Lβ), so that the model is an upper model of F (its
#     Lemma 3.2), which is all the proof of its Proposition 3.3 uses. Along a segment [x, x + d]
#     on which the gradient bounds L_h and L_k hold,
#     m(x+d) ≤ m(x) + aᵀd + (L_h + Σ|c_k|L_k)‖d‖²/2 and |φ_k(x+d)| ≤ |b_k + g_kᵀd| + L_k‖d‖²/2,
#     so for γ ≤ 1 the model with t = 1/B is an upper model there, with B as in assumption (c)
#     of the method (Section 5). That assumption gives the bounds only on the sublevel set L₀ of
#     f₊ at x⁰.
#       - γ = 1: that suffices for exact steps. The model decreases strictly along a nonzero
#         step, so f₊ cannot leave L₀ before the step ends.
#       - γ < 1: the iterates can leave L₀, and then F_γ can rise. Example: h = −3x + 4(x − 1)₊²,
#         φ = x, r = 4, x⁰ = 1, γ = 1/2, where B = 1 is valid on L₀ = [−1/7, 1], and the exact
#         step goes to x = 2, from F = −1 to F = 2. For γ < 1, B must therefore
#         bound the curvature on every step segment. A global bound does, and the constants of the
#         applications are global (`ranking_curvature_bound`, `response_surface_bound`).
#     Both methods then use the same constant B.
#   - Stopping: ‖G_t(x)‖ ≤ eps·N, with the prox-gradient G_t(x) = (x − x⁺)/t = −B d and
#     N = ‖∇m(x⁰)‖₂ (1 if that is 0). G_t(x) = 0 iff x is stationary for F (p. 514), and
#     Proposition 3.3 bounds min_j ‖G_t(x_j)‖. The run stops at x, without taking the last step.
#     In floating point ‖G_t(x)‖/N is replaced by the upper bound described below. N is computed
#     by `norm`, as the common referee computes it, so that both use the same number.
#   - Closed form. Let d be the step that keeps every kink on its current side,
#     d = −(a + γ Σ_k sign(b_k) r_k g_k)/B. When it crosses no kink it is the exact minimizer, and
#     no QP is solved (`_pl_smooth`). So at a point without kinks nearby the method's stop does not
#     depend on a solver.
#   - Otherwise the subproblem is solved as a convex QP by the QP policy of the check
#     (`_policy_qp`): the active-set solver of HiGHS with regularization 10⁻¹², capped, then HiPO,
#     both to HiGHS's tolerances, where the paper assumes exact solves. No safeguard is added:
#     function values are never evaluated, so in floating point F can rise by the solver error.
#     The referee records what happened.
#   - A small step from the solver does not show that the exact step is small. So the stopping value
#     after a QP is the larger of the upper bound described below and the residual at x itself,
#     ‖a + γ Σ_k y_k r_k g_k‖/N, where y_k is the solver's multiplier for the kinks within the
#     larger of the activity distance of the check and the step length eps·N/B that the stop
#     accepts, and sign(b_k) for the others (`_pl_residual`). Both are 0 at a stationary point for
#     exact solves. Without multipliers the value is Inf. The residual is a safeguard, not a
#     certificate: it treats the kinks within that distance as active, which is a slightly larger
#     model than that of the check, and no bound on the error of the solver enters it. The common
#     check judges every final point in any case.
#   - Refinement. The active-set solver can suppress a small correction: it ends optimal with a step
#     that is essentially zero while the exact step is not. In the units below this was seen for
#     steps up to about 3·10⁻⁵, far above eps = 10⁻⁸, and the same steps were found in smaller
#     units. So when its step is within the stop, or does not move x, while the residual is above
#     eps, the subproblem is solved once more with N replaced by the residual (times N) in the
#     choice of δ. At a point without kinks nearby the step sought is then of unit size. Next to a
#     kink it is not: the residual can be of size 1 while the kink, and the minimizer on it, is at
#     distance 10⁻⁴. So while the two still disagree, the subproblem is solved again in smaller
#     units, each 2⁻⁷ times the last, at most `_PL_REFINE` = 4 refinements in all. The unit only
#     scales the variables, so each is the same subproblem. If the first refinement does not end
#     optimal, its status counts as for any subproblem. A later one that does not leaves the last
#     result in place. This is a heuristic, with no guarantee that the step found is accurate.
#
# The QP is solved in scaled variables.
# HiGHS treats a cost or bound of size 10²⁰ or more as infinite and a
# matrix entry of size `small_matrix_value` or less as zero. That option is set to its least
# allowed value, 10⁻¹². HiGHS also adds λ = `qp_regularization_value` to every diagonal entry of
# the Hessian, after writing an explicit zero on the diagonal of each variable that has none,
# here the epigraph variables z below. So it solves the subproblem with (1 + λ)‖u‖²/2 + λ‖z‖²/2
# in place of ‖u‖²/2. λ is 10⁻¹² in the active-set attempt, as in the check. Its effect is
# bounded below (step 1), and the bound also holds for HiPO, which solves the QP without it.
#   - The step is written d = δu, with δ the power of two in (N/(2B), N/B], where N is the scale
#     of the stopping rule. Then B‖d‖/N = (Bδ/N)‖u‖ with Bδ/N ∈ (1/2, 1], so u is measured in the
#     units of the stopping test.
#   - Row k is divided by σ_k, the power of two with the largest entry of ĝ_k = g_k/σ_k in
#     [1, 2). With β_k = b_k/(δσ_k), ω_k = γ r_k σ_k/(Bδ) and c = a/(Bδ), the subproblem divided
#     by Bδ² is, over the reals,
#       min_u  cᵀu + Σ_k ω_k (|β_k + ĝ_kᵀu| − |β_k|) + ‖u‖²/2.
#   - A row with r_k = 0 or g_k = 0, and every row when γ = 0, is left out: its term is constant.
#   - A row whose kink is out of reach is merged into c. The optimality condition gives
#     ‖u‖ ≤ D = ‖c‖ + Σ_k ω_k ‖ĝ_k‖ at the minimizer, and D is computed with an upward margin
#     for its rounding. A row with |β_k| > 2‖ĝ_k‖D has a constant sign on the ball ‖u‖ ≤ D, where
#     it equals its linear term ω_k s_k ĝ_kᵀu, s_k = sign(b_k) (+1 at 0). The bound D holds for
#     the problem with and without the replacement, so both minimizers lie in that ball, where the
#     objectives agree, and by strict convexity they coincide. The factor 2 absorbs the rounding
#     in the norms. The test compares significands and exponents, so it forms no quotient out of
#     range.
#   - Every other row keeps the epigraph z_k ≥ |β_k + ĝ_kᵀu| − |β_k|, written as
#     z_k − s_k ĝ_kᵀu ≥ 0 and z_k + s_k ĝ_kᵀu ≥ −2|β_k|. This is the form of `lp_step`: a large
#     offset does not swamp the change.
#   - The costs c and ω_k and the bounds 2|β_k| passed to HiGHS must be below 10¹⁵. Otherwise the
#     step returns `:out_of_range` without a solve. Every nonzero matrix entry passed lies in
#     (10⁻¹², 2).
#
# The stopping value returned is an upper bound on B‖d‖/N for the exact minimizer d of the
# subproblem with the given Float64 data, when HiGHS returns the exact minimizer of the
# regularized QP it solves, and (n + K + 8)·2⁻⁵³ ≤ 1/100. It is built in four steps, from t = ‖u‖
# for the u returned.
#   1. Regularization. Let Ĝ be the matrix of the kept rows as passed, and
#      h_k(u) = |β_k + ĝ_kᵀu| − |β_k|. Minimized over z, the regularized QP and the QP stated are
#      1-strongly convex functions of u that differ by p(u) = λ‖u‖²/2 + Σ_k e_k(h_k(u)), with
#      e_k(h) = min_{z ≥ h} (ω_k z + λz²/2) − ω_k h. e_k is C¹ with |e_k′(h)| ≤ λ|h|, and
#      |h_k(u)| ≤ |ĝ_kᵀu|, so p is Lipschitz near u with constant at most μ‖u‖, where
#      μ = λ(1 + ‖Ĝ‖₂²). The code bounds ‖Ĝ‖₂² by ‖Ĝ‖₁‖Ĝ‖∞. Adding the
#      strong-convexity inequalities at the two minimizers v_λ and v gives
#      ‖v − v_λ‖ ≤ μ·max(‖v‖, ‖v_λ‖), so ‖v‖ ≤ ‖v_λ‖/(1 − μ). For μ > 1/2 the value is Inf.
#   2. Rounding of c, ω_k and β_k. The slopes of the merged rows are added to c with the exact
#      error of each product (from fma) and Neumaier summation, so that the step is accurate when
#      slopes cancel. The plain sum cr of the same rounded products is formed too. Each term has
#      at most three roundings, and the sum m more, so entrywise |cr − c_exact| is at most
#      γ_{m+4} Σ|rounded terms| plus the underflow errors below, with γ_j = j·2⁻⁵³/(1 − j·2⁻⁵³)
#      and m the number of products. The code uses 2(m + 4)·2⁻⁵³ times the computed sum of the
#      moduli. Then |c − c_exact| ≤ |c − cr| + |cr − c_exact|.
#      The minimizer is 1-Lipschitz in c, since it is the proximal point of −c. The computed ω_k
#      is within 3·2⁻⁵³ω_k + 2⁻¹⁰⁷⁴ of the exact one, and that change is Lipschitz with constant
#      |Δω_k|‖ĝ_k‖. β_k is exact unless it is below 2⁻¹⁰²², and then off by at most 2⁻¹⁰⁷⁵, which
#      changes the objective by at most ω_k 2⁻¹⁰⁷⁴ and the minimizer by at most the square root of
#      twice the sum of these. Underflow in c costs at most 2⁻¹⁰⁷⁴(2 + ω_k) per product and 2⁻¹⁰⁷⁵
#      per entry, and the code doubles both. The sum ρ of these bounds the distance to the
#      minimizer with the exact coefficients and the matrix as passed, and t/(1 − μ) + ρ bounds
#      its norm.
#   3. Dropped entries. Entries of ĝ_k of size 10⁻¹² or less are set to zero here, as HiGHS would.
#      With L = Σ_k ω_k ‖dropped entries of ĝ_k‖₁ (plus 2⁻¹⁰⁷⁴ per entry), the two objectives
#      differ pointwise by at most L‖u‖. Both are 1-strongly convex, so their minimizers w and u*
#      satisfy ‖u* − w‖² ≤ L(‖u*‖ + ‖w‖). For ‖w‖ ≤ t′ this gives
#      ‖u*‖ ≤ t′ + (L + √(L² + 8Lt′))/2 ≤ t′ + L + √(2L)√t′, and the code uses the last form, which
#      cannot underflow to below the bound. Here t′ = t/(1 − μ) + ρ.
#   4. Norms. ‖u‖ and the norm of the entrywise bound on |c − c_exact| in ρ are computed by
#      `_scaled_norm`, on the vector divided by its largest entry. The sum of the squares is then
#      at least 1, so a square that underflows costs a negligible relative error, and 2⁻¹⁰⁷⁴ is
#      added for a subnormal result. An infinite entry gives an infinite bound. Their rounding is
#      then relative. Below 32 entries LinearAlgebra sums the squares in order, an
#      error of at most about (n/2 + 3)·2⁻⁵³ with the division and the product. From 32 entries
#      it calls BLAS `nrm2`, whose relative error is assumed to be at most 2n·2⁻⁵³ on such a
#      vector. μ is formed from sums of at most max(n, K) moduli, in any order, and for μ ≤ 1/2
#      its rounding moves 1/(1 − μ) by a relative error of order (n + K)·2⁻⁵³. The result is
#      multiplied by Bδ/N and by 1 + 8(n + K + 8)·2⁻⁵³, which covers this rounding and the
#      rounding in computing the other bounds.
# δ, D, c, ω_k and β_k are formed from significands and exponents, so none of them leaves the
# range of Float64 on the way. A bound that overflows is infinite, which only refuses a pass. What
# remains is the accuracy of the QP solve to HiGHS's tolerances. The common referee checks every
# returned point.

const PROX_LINEAR_VERSION  = "1.8.0"   # 1.8.0: refinement in smaller units next to a kink.
                                       # 1.7.0: the QP policy of the check, the residual from the
                                       # multipliers, the closed form when no kink is crossed
const PROX_LINEAR_DEFAULTS = (gamma = 1.0, eps_act = 1e-6)

const _PL_REFINE = 4    # the refinements of one subproblem, at most
const _QP_CAP   = 1e15    # costs and bounds passed to HiGHS stay below this (its limit: 10²⁰)
const _QP_SMALL = 1e-12   # HiGHS's small_matrix_value, set to its least allowed value
const _QP_REG   = _RES_REG  # HiGHS's qp_regularization_value λ of the first attempt (step 1)
const _U        = eps(Float64) / 2    # the unit roundoff 2⁻⁵³
const _TINY     = nextfloat(0.0)      # 2⁻¹⁰⁷⁴

# x·y/z = f·2^e for finite nonzero x, y, z. The significands, each of size in [1/2, 1), are
# combined into f, of size in (1/4, 2), and the exponents are added once.
function _split_prodquot(x::Float64, y::Float64, z::Float64)
    fx, ex = frexp(x)
    fy, ey = frexp(y)
    fz, ez = frexp(z)
    return (fx * fy / fz, ex + ey - ez)
end

# x·y/z·2^e for finite x, y and finite z ≠ 0. The only range loss is in the final result, which
# is 0 or ±Inf only when x·y/z·2^e itself is out of range.
function _scaled_prodquot(x::Float64, y::Float64, z::Float64, e::Int = 0)
    (x == 0 || y == 0) && return 0.0
    f, ef = _split_prodquot(x, y, z)
    return ldexp(f, ef + e)
end

# Rows `ks` of J, with row j multiplied by 2^(−e_j), and the nonzero entries of size _QP_SMALL or
# less then set to zero. Also returns, for each row, a bound on the ℓ₁ norm of the exact entries
# set to zero: the computed moduli plus 2⁻¹⁰⁷⁴ each, for the rounding of a subnormal result. The
# scaling is exact otherwise.
function _scaled_rows(J::SparseMatrixCSC, ks, e)
    A = SparseMatrixCSC{Float64,Int}(J[ks, :])
    rv, nz = rowvals(A), nonzeros(A)
    drop = zeros(length(ks))
    for p in eachindex(nz)
        nz[p] == 0 && continue
        v = ldexp(nz[p], -e[rv[p]])
        if abs(v) <= _QP_SMALL
            drop[rv[p]] += abs(v) + _TINY
            v = 0.0
        end
        nz[p] = v
    end
    return (dropzeros!(A), drop)
end
function _scaled_rows(J::AbstractMatrix, ks, e)
    A = Matrix{Float64}(J[ks, :])
    drop = zeros(length(ks))
    for j in axes(A, 1), i in axes(A, 2)
        A[j, i] == 0 && continue
        v = ldexp(A[j, i], -e[j])
        if abs(v) <= _QP_SMALL
            drop[j] += abs(v) + _TINY
            v = 0.0
        end
        A[j, i] = v
    end
    return (A, drop)
end

# c[i] += t with Neumaier's compensated summation, the compensation kept in comp[i].
@inline function _neumaier!(c, comp, i, t)
    s = c[i]
    u = s + t
    comp[i] += abs(s) >= abs(t) ? (s - u) + t : (t - u) + s
    c[i] = u
    return nothing
end

# c[i] += t·x three ways: compensated, with the exact error of the product from fma (c, comp);
# plain, with the rounded product (cr); and the sum of the moduli of the rounded products (ca),
# with the number of terms (cm). Returns 1 if a product was formed, 0 for x = 0.
@inline function _comp_add!(c, comp, cr, ca, cm, i, t, x)
    x == 0 && return 0
    p = t * x
    _neumaier!(c, comp, i, p)
    _neumaier!(c, comp, i, fma(t, x, -p))
    cr[i] += p
    ca[i] += abs(p)
    cm[i] += 1
    return 1
end

# c += t·v by `_comp_add!`. Returns the number of products formed.
function _comp_axpy!(c, comp, cr, ca, cm, t, v::SparseVector)
    I, V = findnz(v)
    q = 0
    for (i, x) in zip(I, V)
        q += _comp_add!(c, comp, cr, ca, cm, i, t, x)
    end
    return q
end
function _comp_axpy!(c, comp, cr, ca, cm, t, v::AbstractVector)
    q = 0
    for i in eachindex(v)
        q += _comp_add!(c, comp, cr, ca, cm, i, t, v[i])
    end
    return q
end

# Whether |b|·2^(−e) > 2 n D̃, the test for a kink out of reach. The quotient is f·2^k with
# f ∈ (1/4, 1), so it is formed only when k is 0 or 1, and no intermediate leaves the range.
function _out_of_reach(b::Float64, n::Float64, D̃::Float64, e::Int)
    b == 0 && return false
    f, ef = _split_prodquot(abs(b), 1.0, 2 * n * D̃)
    k = ef - e
    k >= 2 && return true
    k <= -1 && return false
    return ldexp(f, k) > 1
end

# μ = λ(1 + ‖Ĝ‖₂²) for the regularization λ, with ‖Ĝ‖₂² bounded by ‖Ĝ‖₁‖Ĝ‖∞ (step 1 of the
# header). The entries of Ĝ lie in (10⁻¹², 2), so no sum leaves the range.
_reg_mu(G) = _QP_REG * (1 + opnorm(G, 1) * opnorm(G, Inf))

# ‖v‖₂ for v with entries that are finite or +Inf, up to relative rounding (step 4 of the header):
# `_scaled_norm`, which divides by the largest entry, plus 2⁻¹⁰⁷⁴ for a subnormal result. An
# infinite entry gives Inf, where `_scaled_norm` would give NaN.
_bound_norm(v) = all(isfinite, v) ? _scaled_norm(v) + _TINY : Inf

# The stopping value from the step u of the regularized scaled QP, the regularization factor μ,
# the bound ρ on the coefficient rounding, the bound L for the dropped entries and ratio = Bδ/N
# (steps 1–4 of the header). It is nondecreasing in μ, ρ and L, also in floating point, since
# rounding is monotone.
function _value_bound(uv, μ, ρ, L, ratio, n, K)
    μ <= 0.5 || return Inf             # refuses a pass (step 1)
    t1 = _bound_norm(uv) / (1 - μ) + ρ   # bounds ‖u‖: no regularization, exact coefficients
    sh = L == 0 ? 0.0 : L + sqrt(2 * L) * sqrt(t1) + _TINY    # the effect of the dropped entries
    return ratio * (t1 + sh) * (1 + 8 * (n + K + 8) * _U)
end

# Whether every nonzero entry has a size in [10⁻¹⁰⁰, 10¹⁰⁰], so that no product of three of them
# leaves the range of Float64.
_ordinary(x) = all(v -> v == 0 || 1e-100 <= abs(v) <= 1e100, x)
_ordinary(J::SparseMatrixCSC) = _ordinary(nonzeros(J))

# The step that crosses no kink. With σ_k = sign(b_k), let g = a + γ Σ_k σ_k r_k g_k and d = −g/B.
# If σ_k(b_k + g_kᵀd) ≥ 0 for every row with r_k > 0 and g_k ≠ 0, and no such row has b_k = 0, then
# 0 ∈ g + Bd is the optimality condition of the subproblem, so d is its exact minimizer and
# B‖d‖/N = ‖g‖/N. The test includes a bound on its rounding, and the value returned includes the
# rounding of g. Returns (d, value), or `nothing` when the test fails or the data are not ordinary
# (`_ordinary`), and then the QP is solved.
function _pl_smooth(a, b, J, Jt, r, γ, B, N)
    (_ordinary(a) && _ordinary(b) && _ordinary(J) && _ordinary(r) &&
     _ordinary((γ, B, N))) || return nothing
    n, K = length(a), length(b)
    w = γ .* r .* sign.(b)
    g = a .+ transpose(J) * w
    d = .-g ./ B
    aJ = abs.(J)
    Jd, eJ = J * d, aJ * abs.(d)
    δu = 4 * (n + K + 8) * _U
    for k in 1:K
        (γ > 0 && r[k] > 0 && eJ[k] + _maxabs(_col(Jt, k)) > 0) || continue
        b[k] != 0 && abs(b[k]) + sign(b[k]) * Jd[k] >= δu * (abs(b[k]) + eJ[k]) || return nothing
    end
    v = _bound_norm(abs.(g) .+ δu .* (abs.(a) .+ transpose(aJ) * abs.(w))) / N
    return (d, v * (1 + δu))
end

# ‖a + γ Σ_k r_k y_k g_k‖₂/N, the residual of the optimality condition of the subproblem at d = 0,
# for the multipliers y of the solve: y_k is the solver's multiplier clamped to [−1, 1] for a kink
# within the distance ρ = max(eps_act·‖a‖, eps·N)/B of x, that is |b_k| ≤ ρ‖g_k‖, and sign(b_k) for
# the others. eps_act·‖a‖/B is the activity distance of the check, and eps·N/B is the longest step
# that the stopping rule accepts, so a kink that such a step can cross may be crossed.
# `ykeep[j]` is the multiplier of row `kept[j]`. It is computed with the data as
# given. With the near-active kinks taken as active it is never below the distance of 0 to
# ∂_C F_γ(x), as ρ₊ of the check is the residual of a feasible point.
function _pl_residual(a, b, J, Jt, r, γ, B, N, eps_act, stop_eps, kept, ykeep)
    ρ = max(eps_act * norm(a), stop_eps * N) / B
    y = sign.(b)
    if isfinite(ρ)
        yk = Dict(zip(kept, ykeep))
        for k in near_active(b, J, 1.0, ρ; Jt = Jt)
            haskey(yk, k) && (y[k] = clamp(yk[k], -1.0, 1.0))
        end
    end
    g = a .+ transpose(J) * (γ .* r .* y)
    v = all(isfinite, g) ? _scaled_norm(g) / N : Inf
    return isnan(v) ? Inf : v
end

"""
    prox_linear_step(a, b, J, r, γ, B; scale = ‖a‖ (1 if 0), deadline = Inf, eps_act = 1e-6,
                     stop_eps = 0.0, unit = scale, counter = nothing)
        -> (d, status, value, residual)

The prox-linear subproblem with t = 1/B: the minimizer d of
aᵀd + γ Σ_k r_k |b_k + g_kᵀd| + (B/2)‖d‖², with g_k the rows of `J`, in closed form when the step
crosses no kink, and otherwise solved in the scaled form described at the top of this file, with
N = `scale`. The data, all real, are first converted to
Float64, and the checks, the subproblem and the bound use the converted values: a value out of
the Float64 range becomes ±Inf, 0 or a subnormal number there. `value` is the upper bound on
B‖d‖/N described there, for the exact minimizer d, and `residual` is the residual at x described
there, with the activity level `eps_act` and the tolerance `stop_eps` of the stop. Both are NaN
unless `status` is `:ok`. `unit` replaces N in the choice of the step unit δ only (the refinement
described at the top of this file). `counter`, if given, has its
field `qp` raised by one for each solve started.
`status` is `:ok`, `:invalid_data` (after the conversion: non-finite data, a negative r_k, or B,
γ or `scale` out of range), `:out_of_range` (a scaled cost or bound of size 10¹⁵ or more, no
solve started), `:no_time` (no solve started), `:time_limit`, `:step_overflow` (the solve ended
optimal, but d = δu is not finite), or another solver status. `deadline` is an absolute `time()`
value.
"""
prox_linear_step(a::AbstractVector{<:Real}, b::AbstractVector{<:Real}, J::AbstractMatrix{<:Real},
                 r::AbstractVector{<:Real}, γ::Real, B::Real;
                 scale::Union{Nothing,Real} = nothing, deadline::Real = Inf,
                 eps_act::Real = PROX_LINEAR_DEFAULTS.eps_act, stop_eps::Real = 0.0,
                 unit::Union{Nothing,Real} = nothing, counter = nothing) =
    _prox_linear_step(Vector{Float64}(a), Vector{Float64}(b), _float64_matrix(J),
                      Vector{Float64}(r), γ, B, scale, deadline, Float64(eps_act),
                      Float64(stop_eps), unit, counter)

# The body of `prox_linear_step`, on the data converted to Float64.
function _prox_linear_step(a::Vector{Float64}, b::Vector{Float64},
                           J::Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}},
                           r::Vector{Float64}, γ::Real, B::Real, scale, deadline::Real,
                           eps_act::Float64, stop_eps::Float64, unit, counter)
    n, K = length(a), length(b)
    Bf, γf = Float64(B), Float64(γ)
    bad = (zeros(n), :invalid_data, NaN, NaN)
    (all(isfinite, a) && all(isfinite, b) && _allfinite(J) && all(isfinite, r) &&
     all(>=(0), r) && Bf > 0 && isfinite(Bf) && 0 <= γf <= 1) || return bad
    Nf = scale === nothing ? _scaled_norm(a) : Float64(scale)
    scale === nothing && Nf == 0 && (Nf = 1.0)
    (Nf > 0 && isfinite(Nf)) || return bad
    Uf = unit === nothing ? Nf : Float64(unit)
    (Uf > 0 && isfinite(Uf)) || return bad
    fq, eq = _split_prodquot(Uf, 1.0, Bf)                  # U/B = fq·2^eq, U = N by default
    eδ = exponent(fq) + eq                                  # δ = 2^eδ ∈ (U/(2B), U/B]
    ratio = ldexp(1 / fq, eδ - eq) * (Uf / Nf)              # Bδ/N, in (1/2, 1] for U = N
    Jt = _transpose(J)
    smooth = _expired(deadline) ? nothing : _pl_smooth(a, b, J, Jt, r, γf, Bf, Nf)
    smooth === nothing || return (smooth[1], :ok, smooth[2], smooth[2])
    # D = Σ_i f_i 2^(e_i): the term ‖c‖ = ‖a‖/(Bδ), then ω_k ‖ĝ_k‖ = γ r_k ‖g_k‖/(Bδ) for each
    # row whose term depends on u.
    fs, es = Float64[], Int[]
    ma = _maxabs(a)
    if ma > 0
        f, e = _split_prodquot(ma, norm(a ./ ma), Bf)
        push!(fs, f)
        push!(es, e - eδ)
    end
    rows, eσ, ng = Int[], Int[], Float64[]
    if γf > 0
        for k in 1:K
            r[k] > 0 || continue
            gk = _col(Jt, k)
            mg = _maxabs(gk)
            mg > 0 || continue
            ek = exponent(mg)                        # σ_k = 2^ek
            nk = norm(ldexp.(gk, -ek))               # ‖ĝ_k‖ ∈ [1, 2√n)
            f, e = _split_prodquot(γf, Float64(r[k]), Bf)
            push!(rows, k)
            push!(eσ, ek)
            push!(ng, nk)
            push!(fs, f * nk)
            push!(es, e + ek - eδ)
        end
    end
    E = isempty(es) ? 0 : maximum(es)
    D̃ = sum(ldexp(fs[i], es[i] - E) for i in eachindex(fs); init = 0.0) *
         (1 + 4 * (n + K + 4) * eps(Float64))                               # D/2^E, rounded up
    # c = a/(Bδ) plus the merged slopes, formed three ways: compensated, with the exact error of
    # each product (c, passed to HiGHS); plain (cr, which has a standard error bound); and the
    # sum of the moduli (ca), with the number of terms (cm).
    c = [_scaled_prodquot(Float64(a[i]), 1.0, Bf, -eδ) for i in 1:n]       # a/(Bδ)
    cr, ca, cm, comp = copy(c), abs.(c), ones(Int, n), zeros(n)
    slop = Float64(n)                    # underflow errors, in units of 2⁻¹⁰⁷⁴ (see the header)
    keep, s, ω, lo = Int[], Float64[], Float64[], Float64[]
    ρω, ωsub = 0.0, 0.0                  # the bound for the rounding of ω, and Σ ω_k over tiny β_k
    for (j, k) in enumerate(rows)
        sk = b[k] >= 0 ? 1.0 : -1.0
        ωk = _scaled_prodquot(γf, Float64(r[k]), Bf, eσ[j] - eδ)           # γ r_k σ_k/(Bδ)
        bk = Float64(b[k])
        if _out_of_reach(bk, ng[j], D̃, eσ[j] + eδ + E)   # |β_k| > 2‖ĝ_k‖D: merged into c
            q = _comp_axpy!(c, comp, cr, ca, cm, ωk * sk, ldexp.(_col(Jt, k), -eσ[j]))
            slop += (4 + 2ωk) * q
        else
            βk = ldexp(bk, -eσ[j] - eδ)                    # b_k/(δσ_k)
            push!(keep, j)
            push!(s, sk)
            push!(ω, ωk)
            push!(lo, -2 * abs(βk))
            ρω += (3 * _U * ωk + _TINY) * ng[j]
            abs(βk) < floatmin(Float64) && (ωsub += ωk)
        end
    end
    c .+= comp
    fits = x -> abs(x) < _QP_CAP                           # false for NaN and ±Inf
    (all(fits, c) && all(fits, ω) && all(fits, lo)) || return (zeros(n), :out_of_range, NaN, NaN)
    # ρ bounds the distance between the minimizers with the computed and the exact c, ω_k and
    # β_k, for the rows as passed (see the header).
    ρc = _bound_norm(abs.(c .- cr) .+ 2 .* (cm .+ 3) .* _U .* ca) + slop * _TINY
    ρ = ρc + ρω + sqrt(2 * (ωsub + length(keep))) * ldexp(1.0, -537)
    m = length(keep)
    L = 0.0                       # Σ_k ω_k ‖entries of ĝ_k set to zero‖, for the exact ω_k
    μ = _QP_REG                   # the regularization factor of step 1, for Ĝ empty
    Ĝ = nothing
    if m > 0
        Ĝ, drop = _scaled_rows(J, rows[keep], eσ[keep])
        L = sum((ω[j] * (1 + 3 * _U) + _TINY) * drop[j] for j in 1:m)
        μ = _reg_mu(Ĝ)
    end
    model, refs, st = _policy_qp(deadline; small = _QP_SMALL, counter = counter) do model
        @variable(model, u[1:n])
        @variable(model, z[1:m])
        r1, r2 = nothing, nothing
        if m > 0
            Gu = Ĝ * u
            r1 = @constraint(model, z .- s .* Gu .>= 0)
            r2 = @constraint(model, z .+ s .* Gu .>= lo)
        end
        @objective(model, Min, sum(c[i] * u[i] for i in 1:n) +
                               sum(ω[j] * z[j] for j in 1:m; init = 0.0) +
                               0.5 * sum(u[i]^2 for i in 1:n))
        (u = u, r1 = r1, r2 = r2)
    end
    st == :ok || return (zeros(n), st, NaN, NaN)
    uv = value.(refs.u)
    d = ldexp.(uv, eδ)
    all(isfinite, d) || return (zeros(n), :step_overflow, NaN, NaN)
    value_bound = _value_bound(uv, μ, ρ, L, ratio, n, K)
    # The multiplier of kept row j is s_j(μ₁ − μ₂)/ω_j, with μ₁ and μ₂ those of its inequalities.
    y = Float64[]
    if m > 0
        has_duals(model) || return (d, :ok, value_bound, Inf)
        y = [ω[j] > 0 ? s[j] * (dual(refs.r1[j]) - dual(refs.r2[j])) / ω[j] : 0.0 for j in 1:m]
        all(isfinite, y) || return (d, :ok, value_bound, Inf)
    end
    resid = _pl_residual(a, b, J, Jt, r, γf, Bf, Nf, eps_act, stop_eps, rows[keep], y)
    return (d, :ok, value_bound, resid)
end

"""
    prox_linear(p, x0; B, gamma = 1.0, eps_act = 1e-6, eps = 1e-8, maxiter = 1000, time_limit = Inf,
                track = false, callback = nothing) -> SolverResult

The prox-linear method (Drusvyatskiy–Paquette, Algorithm 1) on F = m + γw, with t = 1/B and the
stopping rule ‖G_t(x)‖/N ≤ eps described at the top of this file. `0 ≤ gamma ≤ 1`. `B` must
bound the curvature on every step segment: for γ = 1 the constant of assumption (c) of the method
(Section 5) suffices, and for γ < 1 a global bound is needed (see the top of this file). B, gamma
and eps are converted to Float64 first, then checked and used as converted.

Flags:
- `:passed`: the stopping value is at most eps at the returned point: the larger of the upper
  bound on ‖G_t(x)‖/N and, after a QP, the residual at the point;
- `:numerical_failure`: non-finite data or ‖∇m(x⁰)‖, or a subproblem that was out of range, did
  not end optimal, or gave a step that is not finite;
- `:stagnation`: a step rounds to no change of the point in floating point;
- `:maxiter`, `:time_limit`.

`stop_value` is the stopping value at the last subproblem solved, described at the
top of this file. The method uses no function values, so
`f_evals = 0`. The endpoints in the result and the history are for reporting only. Budget: as in
`radius_repair`, no first-order evaluation or QP starts once `time_limit` has elapsed, a call that
started may finish, and the final endpoints are outside the budget.
"""
function prox_linear(p::IntervalCoefficientProblem, x0::AbstractVector;
                     B::Real, gamma::Real = PROX_LINEAR_DEFAULTS.gamma,
                     eps_act::Real = PROX_LINEAR_DEFAULTS.eps_act, eps::Real = 1e-8,
                     maxiter::Int = 1000, time_limit::Real = Inf, track::Bool = false,
                     callback = nothing)
    Bf, γ, ϵ, εa = Float64(B), Float64(gamma), Float64(eps), Float64(eps_act)
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    0 <= γ <= 1 || throw(ArgumentError("need 0 ≤ γ ≤ 1"))
    0 <= εa <= 1 || throw(ArgumentError("need 0 ≤ eps_act ≤ 1 in Float64"))
    (ϵ >= 0 && isfinite(ϵ)) || throw(ArgumentError("need finite eps ≥ 0 in Float64"))
    maxiter >= 0 || throw(ArgumentError("need maxiter ≥ 0"))
    time_limit >= 0 || throw(ArgumentError("need time_limit ≥ 0"))
    t0, c0 = time(), time_ns()                       # the deadline, and the measured time
    deadline = isfinite(time_limit) ? t0 + time_limit : Inf
    x = Vector{Float64}(x0)
    history = IterRecord[]
    cnt = RRCounters()
    grad_evals, k = 0, 0
    flag, value = :maxiter, NaN
    scale = 1.0
    while true
        if _expired(deadline)                        # no oracle call starts after the deadline
            flag = :time_limit
            break
        end
        a, b, J = model_data(p, x)
        grad_evals += 1
        if !(all(isfinite, a) && all(isfinite, b) && _allfinite(J))
            flag = :numerical_failure
            break
        end
        if k == 0
            N = norm(a)
            if !isfinite(N)                          # an Inf scale would pass every value
                flag = :numerical_failure
                break
            end
            scale = N > 0 ? N : 1.0
        end
        d, st, v, vr = prox_linear_step(a, b, J, p.r, γ, Bf; scale = scale, deadline = deadline,
                                        eps_act = εa, stop_eps = ϵ, counter = cnt)
        unit = vr * scale
        for j in 1:_PL_REFINE
            # The solver's step says stop, the residual does not: refine (header).
            (st == :ok && ϵ < vr < Inf && (v <= ϵ || x .+ d == x)) || break
            new = prox_linear_step(a, b, J, p.r, γ, Bf; scale = scale, deadline = deadline,
                                   eps_act = εa, stop_eps = ϵ, unit = unit, counter = cnt)
            (j == 1 || new[2] == :ok) || break
            d, st, v, vr = new
            unit *= 2.0^-7
        end
        if st == :no_time || st == :time_limit
            flag = :time_limit
            break
        end
        if st != :ok
            cnt.fail += 1
            flag = :numerical_failure
            break
        end
        value = max(v, vr)                # the bound on ‖G_t(x)‖/N, t = 1/B, and the residual
        if value <= ϵ
            flag = :passed
            break
        end
        if k >= maxiter
            flag = :maxiter
            break
        end
        xn = x .+ d
        if !all(isfinite, xn)
            flag = :numerical_failure
            break
        end
        if xn == x
            flag = :stagnation
            break
        end
        x = xn
        k += 1
        if track
            fl, fu = endpoints(p, x)
            push!(history, IterRecord(k, 0, elapsed_since(c0), fl, fu, -1, false, 0, cnt.qp, 0,
                                      copy(x)))
        end
        callback === nothing || callback(k, value, maxiter)
    end
    fl, fu = endpoints(p, x)
    return make_result(converged = flag == :passed, iterations = k, f_evals = 0,
                       cpu_time = elapsed_since(c0), x = x, flag = flag, history = history,
                       f_lower = fl, f_upper = fu, grad_evals = grad_evals, lp_calls = 0,
                       qp_calls = cnt.qp, scan_calls = 0, solver_failures = cnt.fail,
                       stop_value = value, qp_fallbacks = cnt.hipo)
end
