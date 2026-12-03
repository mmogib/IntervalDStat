# gebken_peitz.jl — competitor: the descent method of Gebken–Peitz on the pair (f₋, f₊)
#
# Gebken–Peitz (J. Optim. Theory Appl. 188, 2021, pp. 696–723), Algorithms 1–4, for the two
# objectives f₋ and f₊ (k = 2 in their notation). A Pareto optimal point of (f₋, f₊) is an LU
# efficient point of G. Their ε, the radius of the Goldstein ε-subdifferential, is ε here (one of
# `radii`). Their δ is eps·N (see Stopping), so that `eps` means what it means in the other
# methods.
#   - Subgradients. The Clarke subdifferentials of f₋ and f₊ (Section 3 of the paper) are
#     ∂_C f_±(y) = a ± s + Z_y. The oracle returns ξ_± = a ± s, the element whose multipliers in
#     Z_y are all 0, computed as a ± Jᵀ(r ∘ sgn(φ(y))) with sgn(0) = 0 from one call of
#     `model_data`. Away from kinks it is ∇f_±(y).
#   - Algorithm 2 (p. 709), a direction at x. W₁ = {ξ₋(x), ξ₊(x)}. For l = 1, 2, …:
#     v_l = argmin{‖v‖ : v ∈ −conv(W_l)}; stop if ‖v_l‖ ≤ δ; with τ = ε/‖v_l‖ let
#       I_l = {i : f_i(x + τv_l) > f_i(x) − cε‖v_l‖};
#     stop if I_l = ∅, when v_l is acceptable (their (8), p. 704); otherwise Algorithm 1 gives,
#     for each i ∈ I_l, some ξ^i ∈ ∂f_i(x + tv_l), t ∈ ]0, τ], with ⟨v_l, ξ^i⟩ > −c‖v_l‖² (their
#     (9)), and W_{l+1} = W_l ∪ {ξ^i : i ∈ I_l}.
#   - Algorithm 1 (p. 707), a new subgradient for i along v. With
#     h_i(t) = f_i(x + tv) − f_i(x) + ct‖v‖²: a = 0, b = τ, t = (a + b)/2; compute
#     ξ' ∈ ∂f_i(x + tv), and stop if ⟨v, ξ'⟩ > −c‖v‖²; else a = t if h_i(b) > h_i(t), and b = t
#     otherwise; t = (a + b)/2, and repeat.
#   - Algorithm 3 (p. 711), the method. Stop if ‖v‖ ≤ δ. Otherwise s̄ is the least s ≥ 0 with
#     f_i(x + 2^−s t₀v) ≤ f_i(x) − 2^−s t₀c‖v‖² for both i, t̄ = max(2^−s̄ t₀, τ), and x ← x + t̄v.
#   - Algorithm 4 (p. 715). Algorithm 3 is run for radii ε₁ > ε₂ > … > ε_K in turn, each run
#     from the final point of the one before. With one radius this is Algorithm 3.
#   - Target. With exact data and solves, a pass at the last radius ε means
#     min{‖v‖ : v ∈ −F_ε(x)} ≤ δ, their (ε, δ)-criticality (Definition 3.2 and the proof of
#     Theorem 3.2, pp. 712–713), since W ⊆ F_ε(x) and v ∈ −conv(W): every point where a
#     subgradient is taken lies within ε of x. This relaxes the endpoint-Clarke condition
#     0 ∈ conv(∂_C f₋(x) ∪ ∂_C f₊(x)), which some points that are not LU d-stationary satisfy.
#     The referee judges the final point.
#
# Stopping. Their test ‖v‖ ≤ δ, with δ = eps·N and N = ‖∇m(x⁰)‖₂ (1 if that is 0), as in
# `gh_steepest_descent`. With eps = 0 the test is v = 0. The run stops at x, without the step.
#
# Choices of ours. The defaults are the values of their §4.2 (pp. 715–716): Algorithm 4 with
# ε₁ = 10⁻¹, ε₂ = 10⁻², ε₃ = 10⁻³, c = 0.25, t₀ = max(1/‖v‖, 1), and
# eps = 10⁻³ in place of their δ = 10⁻³, so δ = 10⁻³·N. Their Algorithm 3 with ε = 10⁻³ is
# `radii = [0.001]`. A positive `t0` fixes t₀ (their §4.1 uses t₀ = 1). The paper leaves open
# what follows:
#   - The subgradient at an exact kink is the one with multipliers 0.
#   - Algorithm 1 computes at most `max_bisect` subgradients. The paper assumes that it ends
#     (p. 708), and its Lemma 3.4 proves less. If none of them satisfies (9), the run stops at x
#     with `:subgradient_cap`.
#   - Algorithm 2 solves at most `max_inner` QPs, 1000 by default. If the last
#     neither passes nor gives an acceptable direction, the run stops at x with `:direction_cap`,
#     and Algorithm 1 is not run for that QP. Their Theorem 3.1 proves that Algorithm 2 ends,
#     with no usable bound.
#   - Step 4 of Algorithm 3 tries s = 0, 1, … only while 2^−s t₀ > τ. At the first s with
#     2^−s t₀ ≤ τ the max gives t̄ = τ, whatever the test gives at that s or later, and x + τv is
#     the point of the last test of Algorithm 2, whose endpoints are kept: no evaluation. So t̄
#     is that of their formula. If 1/‖v‖ overflows, t₀ = floatmax(Float64).
#   - The first-order data and the endpoints at x are computed once and reused by every QP of
#     Algorithm 2, by the line search and by the next radius of Algorithm 4.
#
# Floating point and HiGHS. `model_data` and `endpoints` return Float64 values (problems.jl).
# The first-order data, the subgradients and the endpoints that the method uses are checked:
# one that is not finite stops the run with `:numerical_failure`, except at a trial point of the
# line search, which is then rejected (also one with an entry that is not finite, without an
# evaluation). Endpoints evaluated only for reporting are not checked and do not change the flag.
#   - The QP of step 2 is passed to HiGHS as
#       min ‖û‖²/2  subject to  û + Ξ̂λ = 0,  Σ_j λ_j = 1,  λ ≥ 0,
#     where the columns of Ξ are the elements of W and Ξ̂ = Ξ/2^e, 2^e ≤ max|Ξ_ij| < 2^(e+1).
#     Every matrix entry passed is below 2 in size, the right sides are 0 and 1, and the only
#     bounds are λ ≥ 0, so HiGHS never refuses the model for its input limits. Entries of size
#     10⁻¹² or less are set to zero (`small_matrix_value`), and HiGHS adds 10⁻⁷ to every diagonal
#     entry of the Hessian, λ included, and solves to its tolerances. v is not HiGHS's û: it is
#     −Ξλ̃, recomputed from the returned weights clamped at 0 and divided by their sum, so v lies
#     in −conv(W) up to rounding. It approximates the least-norm element of −conv(W), subject to
#     the deleted entries, the regularization, the solver's tolerances and rounding, and no
#     error bound is claimed. If Ξ = 0, v = 0 without a QP.
#   - A QP stopped by the time limit ends the run with `:time_limit`. It counts in `qp_calls`,
#     not as a solver failure, as in `sign_cell_descent`. Any other QP that
#     does not end optimal, and one whose clamped weights do not have a positive finite sum,
#     counts as a solver failure and stops the run with `:numerical_failure`.
#   - ‖v‖ = 2^e ‖v̂‖ with v̂ = −Ξ̂λ̃, computed by `_scaled_norm`. Test (9) is evaluated on v and ξ
#     divided by the powers of two of their largest entries, so no product leaves the range.
#     cε‖v‖ and ct‖v‖² are at least 0, possibly Inf, never NaN, so the right sides of the tests
#     never exceed f_i(x). The endpoints computed along the run therefore never increase.
#   - h_i(t) is computed as (f_i(x + tv) − f_i(x)) + (ct‖v‖)‖v‖. Where this overflows, Algorithm 1
#     compares the rounded values, and a NaN compares false, so that b = t.
#   - A point x + τv equal to x stops the run with `:stagnation`. Then no trial point of the line
#     search equals x, since t > τ there and rounding is monotone.
#
# Counts. `grad_evals` counts the calls of `model_data`: one per point x, and one per bisection
# step of Algorithm 1, which uses only the ξ_i it needs, as in the paper. `scan_calls` counts the
# bisection steps. `f_evals` counts the evaluations of the pair (f₋, f₊): at x⁰ when Algorithm 2
# first needs it, at every point x + τv, at every bisection step whose test (9) fails, except
# the last allowed, and at every trial point of the line search. Their count (p. 716) is per
# objective, twice ours. `qp_calls` counts the QPs started, `lp_calls` is 0.
#
# Budget: as in `gh_steepest_descent`. The deadline is checked before every first-order
# evaluation, before every QP (HiGHS receives the time left), before every endpoint evaluation,
# and at the start of every trial of the line search. A call that started may finish, and its
# result is used. Endpoints evaluated only for reporting are outside the budget.

const GEBKEN_PEITZ_VERSION  = "1.0.1"
const GEBKEN_PEITZ_DEFAULTS = (radii = (0.1, 0.01, 0.001), c = 0.25, t0 = nothing,
                               max_bisect = 64, max_inner = 1000)

# The subgradients ξ₋ = a − s and ξ₊ = a + s at y (header). Returns (a, ξ₋, ξ₊, ok), where ok
# says that a, φ(y), Jφ(y), ξ₋ and ξ₊ are all finite.
function _gp_subgradients(p::IntervalCoefficientProblem, y::Vector{Float64})
    a, b, J = model_data(p, y)
    (length(a) == p.n && length(b) == p.K && size(J) == (p.K, p.n)) ||
        throw(DimensionMismatch("model_data returned data of the wrong size"))
    (all(isfinite, a) && all(isfinite, b) && _allfinite(J)) || return (a, a, a, false)
    s = transpose(J) * (p.r .* sign.(b))
    ξm, ξp = a .- s, a .+ s
    return (a, ξm, ξp, all(isfinite, ξm) && all(isfinite, ξp))
end

# The QP of Algorithm 2, step 2, for the columns of Ξ (header). Returns (status, v̂, e) with
# v = 2^e v̂. status is :ok; :zero for Ξ = 0, with v̂ = 0 and no solve; :no_time when no solve
# started; :bad_weights; or the solver status (`_status`).
function _gp_minnorm(Ξ::Matrix{Float64}, deadline::Real)
    n, m = size(Ξ)
    mx = _maxabs(Ξ)
    mx == 0 && return (:zero, zeros(n), 0)
    e = exponent(mx)
    Ξh = ldexp.(Ξ, -e)                       # entries in (−2, 2), exact unless one underflows
    H = [abs(c) <= _QP_SMALL ? 0.0 : c for c in Ξh]
    _expired(deadline) && return (:no_time, zeros(n), e)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    set_attribute(model, "small_matrix_value", _QP_SMALL)
    set_attribute(model, "qp_regularization_value", _QP_REG)
    @variable(model, uh[1:n])
    @variable(model, λ[1:m] >= 0)
    @constraint(model, uh .+ H * λ .== 0)
    @constraint(model, sum(λ) == 1)
    @objective(model, Min, 0.5 * sum(uh[i]^2 for i in 1:n))
    _set_deadline!(model, deadline) || return (:no_time, zeros(n), e)
    optimize!(model)
    st = termination_status(model)
    st == MOI.OPTIMAL || return (_status(st), zeros(n), e)
    w = max.(value.(λ), 0.0)
    sw = sum(w)
    (isfinite(sw) && sw > 0) || return (:bad_weights, zeros(n), e)
    return (:ok, -(Ξh * (w ./ sw)), e)
end

# Test (9), ⟨v, ξ⟩ > −c‖v‖², for v ≠ 0. With v = 2^ev v̂ and ξ = 2^eξ ξ̂, the powers of two of
# their largest entries, it reads 2^(eξ − ev)⟨v̂, ξ̂⟩ > −c‖v̂‖², where ⟨v̂, ξ̂⟩ and ‖v̂‖² are
# finite.
function _gp_test9(v::Vector{Float64}, ξ::Vector{Float64}, c::Float64)
    mξ = _maxabs(ξ)
    mξ == 0 && return true                       # ⟨v, 0⟩ = 0 > −c‖v‖², as v ≠ 0
    ev, eξ = exponent(_maxabs(v)), exponent(mξ)
    vh, ξh = ldexp.(v, -ev), ldexp.(ξ, -eξ)
    return ldexp(dot(vh, ξh), eξ - ev) > -c * dot(vh, vh)
end

# Algorithm 1 for objective i (1 for f₋, 2 for f₊) at x along v, with nv = ‖v‖, τ = ε/‖v‖, the
# value fi = f_i(x) and gτ = f_i(x + τv). Returns (status, ξ, grad_evals, f_evals): status :ok
# with ξ satisfying (9) as computed; :cap after max_bisect subgradients without one;
# :time_limit; or :numerical_failure. Counts the bisection steps in cnt.scan.
function _gp_bisect(p::IntervalCoefficientProblem, x::Vector{Float64}, v::Vector{Float64},
                    nv::Float64, i::Int, τ::Float64, fi::Float64, gτ::Float64, c::Float64,
                    max_bisect::Int, deadline::Real, cnt::RRCounters)
    a, b = 0.0, τ
    hb = (gτ - fi) + (c * τ * nv) * nv           # h_i(b)
    t = (a + b) / 2
    ng, nf = 0, 0
    for j in 1:max_bisect
        _expired(deadline) && return (:time_limit, Float64[], ng, nf)
        y = x .+ t .* v
        all(isfinite, y) || return (:numerical_failure, Float64[], ng, nf)
        _expired(deadline) && return (:time_limit, Float64[], ng, nf)
        _, ξm, ξp, ok = _gp_subgradients(p, y)
        ng += 1
        cnt.scan += 1
        ok || return (:numerical_failure, Float64[], ng, nf)
        ξ = i == 1 ? ξm : ξp
        _gp_test9(v, ξ, c) && return (:ok, ξ, ng, nf)
        j == max_bisect && break                 # h_i(t) would not be used
        _expired(deadline) && return (:time_limit, Float64[], ng, nf)
        g = Float64.(endpoints(p, y))[i]
        nf += 1
        isfinite(g) || return (:numerical_failure, Float64[], ng, nf)
        ht = (g - fi) + (c * t * nv) * nv
        if hb > ht
            a = t
        else
            b, hb = t, ht
        end
        t = (a + b) / 2
    end
    return (:cap, Float64[], ng, nf)
end

"""
    gebken_peitz_descent(p, x0; eps = 1e-3, radii = (0.1, 0.01, 0.001), c = 0.25,
                         t0 = nothing, max_bisect = 64, max_inner = 1000, maxiter = 1000,
                         time_limit = Inf, track = false, callback = nothing) -> SolverResult

Algorithms 1–4 of Gebken–Peitz for the pair (f₋, f₊), as described at the top of this file.
`radii` is the decreasing sequence of radii ε of Algorithm 4 (one radius: Algorithm 3). eps, the
radii, c and t0 are converted to Float64 first, then checked and used as converted: eps finite
and at least 0, the radii finite, positive and strictly decreasing, at least one, `0 < c < 1`,
and t0 either `nothing` (t₀ = max(1/‖v‖, 1) at each step) or finite and positive. `max_bisect`
and `max_inner` must be at least 1. `x0` must have length `p.n` and be finite in Float64.

Flags:
- `:passed`: at the last radius, the computed ‖v‖/N is at most eps at the returned point (for
  eps = 0: v = 0);
- `:numerical_failure`: first-order data, a subgradient, ‖∇m(x⁰)‖, v or ‖v‖, a point x + τv or
  x + tv of Algorithm 1, or endpoints that Algorithm 2 or 1 uses, not finite; or a failed QP
  (one stopped by the time limit gives `:time_limit`);
- `:subgradient_cap`: Algorithm 1 found no subgradient satisfying (9) in `max_bisect` steps;
- `:direction_cap`: Algorithm 2 found no acceptable direction in `max_inner` QPs;
- `:stagnation`: a point x + τv equals x in floating point;
- `:maxiter`, `:time_limit`.

`stop_value` is the computed ‖v‖/N of the last v of step 2, and NaN if none was computed. It is
not a certified bound. `qp_calls` counts the QPs started, `scan_calls` the bisection steps of
Algorithm 1, `solver_failures` the failed QPs, but not a QP stopped by the time limit.
`grad_evals` counts the calls of `model_data`, and `f_evals` the evaluations of the pair
(f₋, f₊) by the method (see the top of this file). The endpoints of an accepted point are kept,
so it is not evaluated again. The endpoints in the
result are the method's own values when it has them, and are otherwise evaluated for reporting,
outside the count and the budget. Endpoints evaluated for reporting are not checked and do not
change the flag. The history records, per step, the accepted s of the line search (−1 for
t̄ = τ) and the cumulative QP and bisection counts.

Budget: as in `gh_steepest_descent`, with a deadline check before every QP. No first-order or
endpoint evaluation, QP or new trial starts once `time_limit` has elapsed, and a zero budget
starts none. One that started before may finish, and its result is used.
"""
function gebken_peitz_descent(p::IntervalCoefficientProblem, x0::AbstractVector;
                              eps::Real = 1e-3, radii = GEBKEN_PEITZ_DEFAULTS.radii,
                              c::Real = GEBKEN_PEITZ_DEFAULTS.c,
                              t0::Union{Nothing,Real} = GEBKEN_PEITZ_DEFAULTS.t0,
                              max_bisect::Integer = GEBKEN_PEITZ_DEFAULTS.max_bisect,
                              max_inner::Integer = GEBKEN_PEITZ_DEFAULTS.max_inner,
                              maxiter::Int = 1000, time_limit::Real = Inf, track::Bool = false,
                              callback = nothing)
    ϵ, cf = Float64(eps), Float64(c)
    εs = Float64[Float64(r) for r in radii]
    tf = t0 === nothing ? nothing : Float64(t0)
    (ϵ >= 0 && isfinite(ϵ)) || throw(ArgumentError("need finite eps ≥ 0 in Float64"))
    (!isempty(εs) && all(r -> r > 0 && isfinite(r), εs) &&
     all(j -> εs[j] > εs[j + 1], 1:length(εs) - 1)) ||
        throw(ArgumentError("need finite radii > 0, strictly decreasing, in Float64"))
    0 < cf < 1 || throw(ArgumentError("need 0 < c < 1 in Float64"))
    (tf === nothing || (tf > 0 && isfinite(tf))) ||
        throw(ArgumentError("need t0 = nothing or finite t0 > 0 in Float64"))
    1 <= max_bisect <= typemax(Int) || throw(ArgumentError("need 1 ≤ max_bisect ≤ typemax(Int)"))
    1 <= max_inner <= typemax(Int) || throw(ArgumentError("need 1 ≤ max_inner ≤ typemax(Int)"))
    maxiter >= 0 || throw(ArgumentError("need maxiter ≥ 0"))
    time_limit >= 0 || throw(ArgumentError("need time_limit ≥ 0"))
    length(x0) == p.n || throw(DimensionMismatch("length(x0) must equal p.n"))
    x = Vector{Float64}(x0)
    all(isfinite, x) || throw(ArgumentError("need finite x0 in Float64"))
    mb, mi = Int(max_bisect), Int(max_inner)
    t_start, c0 = time(), time_ns()                  # the deadline, and the measured time
    deadline = isfinite(time_limit) ? t_start + time_limit : Inf
    history = IterRecord[]
    cnt = RRCounters()
    grad_evals, f_evals, k, stage = 0, 0, 0, 1
    flag, value = :maxiter, NaN
    scale = NaN                                      # N, or 1 if N = 0, once computed at x⁰
    W1 = nothing                                     # [ξ₋ ξ₊] at x, once computed
    fx = nothing                                     # (f₋, f₊) at x, once the method has them
    while true
        ε = εs[stage]
        if W1 === nothing
            if _expired(deadline)                    # no oracle call starts after the deadline
                flag = :time_limit
                break
            end
            a, ξm, ξp, ok = _gp_subgradients(p, x)
            grad_evals += 1
            if !ok
                flag = :numerical_failure
                break
            end
            if isnan(scale)
                N = norm(a)
                if !isfinite(N)                      # an Inf scale would pass every value
                    flag = :numerical_failure
                    break
                end
                scale = N > 0 ? N : 1.0
            end
            W1 = hcat(ξm, ξp)
        end
        # Algorithm 2 at x with radius ε.
        W = W1
        outcome = :none
        v, nv, τ, xε, gε = Float64[], 0.0, 0.0, x, (0.0, 0.0)
        for l in 1:mi
            st, vh, e = _gp_minnorm(W, deadline)
            if st == :no_time
                outcome = :time_limit
                break
            end
            st == :zero || (cnt.qp += 1)
            if st == :time_limit
                outcome = :time_limit
                break
            end
            if st != :ok && st != :zero
                cnt.fail += 1
                outcome = :numerical_failure
                break
            end
            v = ldexp.(vh, e)
            nv = st == :zero ? 0.0 : ldexp(_scaled_norm(vh), e)
            if !(all(isfinite, v) && isfinite(nv))
                outcome = :numerical_failure
                break
            end
            value = nv / scale
            if (ϵ > 0 ? value <= ϵ : nv == 0)
                outcome = :small
                break
            end
            τ = ε / nv
            xε = x .+ τ .* v
            if !all(isfinite, xε)
                outcome = :numerical_failure
                break
            end
            if xε == x
                outcome = :stagnation
                break
            end
            if fx === nothing
                if _expired(deadline)
                    outcome = :time_limit
                    break
                end
                fx = Float64.(endpoints(p, x))
                f_evals += 1
                if !(isfinite(fx[1]) && isfinite(fx[2]))
                    outcome = :numerical_failure
                    break
                end
            end
            if _expired(deadline)
                outcome = :time_limit
                break
            end
            gε = Float64.(endpoints(p, xε))
            f_evals += 1
            if !(isfinite(gε[1]) && isfinite(gε[2]))
                outcome = :numerical_failure
                break
            end
            dε = cf * ε * nv                         # cε‖v‖, a number ≥ 0 or Inf
            Il = Int[i for i in 1:2 if gε[i] > fx[i] - dε]
            if isempty(Il)
                outcome = :acceptable
                break
            end
            if l == mi
                outcome = :direction_cap
                break
            end
            new = Vector{Float64}[]
            for i in Il
                st1, ξ, ng, nf = _gp_bisect(p, x, v, nv, i, τ, fx[i], gε[i], cf, mb, deadline,
                                            cnt)
                grad_evals += ng
                f_evals += nf
                if st1 != :ok
                    outcome = st1 == :cap ? :subgradient_cap : st1
                    break
                end
                push!(new, ξ)
            end
            outcome == :none || break
            W = hcat(W, new...)
        end
        if outcome == :small
            if stage < length(εs)                    # Algorithm 4: the next radius, from x
                stage += 1
                continue
            end
            flag = :passed
            break
        end
        if outcome != :acceptable
            flag = outcome
            break
        end
        if k >= maxiter
            flag = :maxiter
            break
        end
        # Step 4 of Algorithm 3: halve from t₀ while t > τ; t̄ = τ if no such t passes.
        t = tf === nothing ? max(min(1 / nv, floatmax(Float64)), 1.0) : tf
        s = 0
        xn, fln, fun, jacc = xε, gε[1], gε[2], -1
        lsout = :accepted
        while t > τ
            if _expired(deadline)                    # no new trial starts after the deadline
                lsout = :time_limit
                break
            end
            xt = x .+ t .* v
            if all(isfinite, xt)                     # else rejected without an evaluation
                if _expired(deadline)
                    lsout = :time_limit
                    break
                end
                gl, gu = Float64.(endpoints(p, xt))
                f_evals += 1
                dec = cf * t * nv * nv               # ct‖v‖², a number ≥ 0 or Inf
                if isfinite(gl) && isfinite(gu) && gl <= fx[1] - dec && gu <= fx[2] - dec
                    xn, fln, fun, jacc = xt, gl, gu, s
                    break
                end
            end
            t /= 2
            s += 1
        end
        if lsout != :accepted
            flag = lsout
            break
        end
        x, fx, W1 = xn, (fln, fun), nothing
        k += 1
        if track
            push!(history, IterRecord(k, f_evals, elapsed_since(c0), fln, fun, jacc, false, 0,
                                      cnt.qp, cnt.scan, copy(x)))
        end
        callback === nothing || callback(k, value, maxiter)
    end
    fl_end, fu_end = fx === nothing ? Float64.(endpoints(p, x)) : fx
    return make_result(converged = flag == :passed, iterations = k, f_evals = f_evals,
                       cpu_time = elapsed_since(c0), x = x, flag = flag, history = history,
                       f_lower = fl_end, f_upper = fu_end, grad_evals = grad_evals,
                       lp_calls = 0, qp_calls = cnt.qp, scan_calls = cnt.scan,
                       solver_failures = cnt.fail, stop_value = value)
end
