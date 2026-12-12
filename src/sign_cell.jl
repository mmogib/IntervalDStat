# sign_cell.jl — competitor: sign-cell enumeration with subproblems of Fliege–Svaiter type
#
# The method one would use without the LP test of LU d-stationarity (Section 4.1). At x, with
# a = ∇m(x), b_k = φ_k(x) and g_k = ∇φ_k(x):
#   - A = {k : |b_k| ≤ ε ℓ ‖g_k‖₂, g_k ≠ 0} with ℓ = ‖a‖₂/B. This is the ε-active set of the
#     stopping rule of `radius_repair` (`near_active`), less the kinks with g_k = 0, whose terms
#     do not change to first order. A kink in A with b_k ≠ 0 is modelled as active, as there.
#   - s = Σ_{k∉A} r_k sgn(b_k) g_k and q_k = r_k g_k (k ∈ A). On the closed cone
#     C_σ = {d : σ_k g_kᵀd ≥ 0, k ∈ A} of a sign pattern σ ∈ {±1}^A, the model of f_± is linear
#     with the slope c_± = a ± v_σ, where v_σ = s + Σ_{k∈A} σ_k q_k.
#   - Each cell solves problem (3) of Fliege–Svaiter (Math. Methods Oper. Res. 51, 2000, p. 481)
#     for the two slopes, with the cell constraints added:
#       min_{d,u}  u + ‖d‖²/2   subject to   c_+ᵀd ≤ u,  c_−ᵀd ≤ u,  d ∈ C_σ.
#     The cell constraints are our addition. With A = ∅ there is one cell, and the problem is
#     their problem (3) for the pair (f₋, f₊).
#   - C_σ is a cone, so at the solution d_σ the optimal value is −‖d_σ‖²/2, and
#     c_±ᵀd_σ ≤ −‖d_σ‖². So the smallest value belongs to the largest ‖d_σ‖.
#   - Cells. By default only the realizable patterns are solved: those whose open
#     cell {d : σ_k g_kᵀd > 0, k ∈ A} is not empty. Nothing is lost: every d lies in the closure
#     of some open cell σ', and if d ∈ C_σ as well, then g_kᵀd = 0 wherever σ_k ≠ σ'_k, so the two
#     models agree at d. With `prune = false` all 2^|A| patterns are solved (a labelled
#     diagnostic).
#   - The step length is given by their Armijo rule (7) with their halving (Algorithm 1, step 4,
#     p. 485), with the slopes of the chosen cell: the largest t = 2^{−j} with
#       f_±(x + td) ≤ f_±(x) + βt c_±ᵀd.
#   - Stopping: their practical stop (§7, p. 488) is −τ < α_k, with α_k the value of the
#     subproblem at the computed direction. The code stops when the largest computed ‖d_σ‖ over
#     the cells solved is at most eps·N, with N = ‖∇m(x⁰)‖₂ (1 if that is 0), as in
#     `gh_steepest_descent`. At exact solutions this is their stop with τ = (eps·N)²/2 and ≤ in
#     place of <. The run stops at x, without taking the step.
#
# Choices of ours (the paper recommends no parameter values):
#   - ε = `eps_act` and the scale ℓ = ‖a‖/B are those of the stopping rule.
#   - β = 10⁻³, the line-search parameter σ of `gh_steepest_descent`.
#   - Realizable patterns are built one kink at a time, in the order of A. A pattern on the first
#     j kinks is extended only if it was kept, since an empty open cell has empty extensions. Both
#     signs of the first kink are kept without a test, since g_k ≠ 0. A pattern on j ≥ 2 kinks is
#     kept if the LP  max z  subject to  σ_i ĝ_iᵀd ≥ z (i ≤ j), −1 ≤ d ≤ 1  returns a d with
#     min_i σ_i ĝ_iᵀd > `tol_cell`, recomputed from the returned d. The rows ĝ_i are those of the
#     QP below. An empty open cell has value 0, so a pattern is dropped only if its open cell is
#     empty or too thin for `tol_cell` and the solver tolerances, a numerical limitation. If no
#     pattern is kept, no cell is solved, and the run stops with `:numerical_failure`.
#   - At most `max_cells` patterns are kept at any stage, else the run stops with `:cell_cap`
#     before any QP of that iteration. Without pruning the test is 2^|A| > max_cells, before any
#     LP or QP.
#   - Choice of the cell. Every cell solved gives ‖d_σ‖ and the computed value
#     α_σ = max(c₊ᵀd_σ, c₋ᵀd_σ) + ‖d_σ‖²/2. A cell with ‖d_σ‖/N > eps (for eps = 0: d_σ ≠ 0) is a
#     candidate if α_σ < 0, which implies that both slopes are negative. Otherwise it is rejected.
#     The step uses the candidate with the smallest α_σ. At exact solutions this is the cell with
#     the largest ‖d_σ‖. The values α_σ = 4^e α̂_σ (see below) are compared by their exponents and
#     significands, so none is formed out of range.
#   - At most `max_backtracks` halvings (`:linesearch_failed`). The default 1075 never binds
#     before t = 2^−1075 rounds to 0, where the trial point equals x. A trial point
#     with an entry that is not finite is rejected without an evaluation, and one whose endpoints
#     are not both finite is rejected. A trial point equal to x stops the run with
#     `:stagnation`. Every smaller t gives x as well, since rounding is monotone.
#
# Floating point and HiGHS. The first-order data and the endpoints are converted to Float64
# first. The first-order data and the endpoints that the line search uses are then checked and
# used as converted. Endpoints evaluated only for reporting are not checked and do not change the
# flag, as in the other solvers.
#   - The QP of a cell is passed to HiGHS in the variables d = 2^e d̂ and u = 4^e û, where
#     2^e ≤ max|c_±| < 2^(e+1). Divided by 4^e it reads: min û + ‖d̂‖²/2 subject to ĉ_±ᵀd̂ ≤ û,
#     with ĉ_± = c_±/2^e, and the cell rows σ_k ĝ_kᵀd̂ ≥ 0, with ĝ_k = g_k divided by the power of
#     two of its largest entry (`_scaled_rows`). Every matrix entry passed is below 2 in size,
#     every right side is 0, and no variable has a bound, so HiGHS never refuses the model for
#     its input limits. The LP of the pruning has the same rows, a coefficient −1 for z, bounds
#     ±1 on d, and right sides 0. Entries of size 10⁻¹² or less are set to zero (HiGHS's
#     `small_matrix_value`, set to that value), a numerical limitation for data far out of scale.
#   - Solver. Each QP follows the QP policy of the check (`_policy_qp`): the active-set solver with
#     regularization 10⁻¹², capped, then HiPO. Both solve to HiGHS's tolerances.
#   - Stopping norm. A small ‖d̂‖ from the solver does not show that ‖d_σ‖ is small: HiGHS can end
#     at d̂ = 0 when the slopes are below its tolerance. So ‖d_σ‖ is not taken from d̂. By duality
#     d_σ is minus the least-norm point of {π₊c₊ + π₋c₋ − Σ_k ν_k σ_k g_k : π_± ≥ 0, π₊ + π₋ = 1,
#     ν ≥ 0}. The multipliers that the solver returns are projected onto these constraints, and
#     the norm of the resulting point is computed with the slopes and gradients as given. Up to
#     rounding it is never below ‖d_σ‖, so inaccurate multipliers can delay a stop but not cause
#     one. Without multipliers it is Inf. Minus this point is not used as a step, since for
#     inaccurate multipliers it can lie outside C_σ, where the slopes c_± are not those of the
#     model. The step is the solver's d̂, which meets the cell rows up to HiGHS's feasibility
#     tolerance. The line search tests the endpoints themselves, so an error there can cost
#     halvings but cannot raise an endpoint.
#   - Refinement. The active-set solver returns d̂ = 0 for solutions up to about 10⁻⁵, since the
#     objective gains too little. So when the stopping norm v̂ of a cell, in the scaled variables,
#     is below `_SC_REFINE` but above the stop, its QP is solved once more with d̂ and û divided
#     by ρ, the power of two with ρ ≤ v̂ < 2ρ, that is, with the cost 1/ρ on û. The smaller
#     of the two norms is used, and the better of the two directions d̂.
#   - With A = ∅ no QP is solved: d = −(a + β*s), with β* = clip(−aᵀs/‖s‖², −1, 1), and d = −a for
#     s = 0 (`_sc_smooth`).
#   - A cell whose QP does not end optimal, or returns a d̂ that is not finite, and a rejected
#     candidate, count as solver failures and are left out of the choice. An iteration with such
#     a cell never passes: where it would, the run stops with `:numerical_failure`. So it does
#     where no candidate remains although some ‖d_σ‖/N > eps.
#   - A pruning LP that does not end optimal keeps its pattern, which loses nothing, and counts as
#     a solver failure. It does not block a pass.
#   - An LP or QP stopped by the time limit ends the run with `:time_limit`. It counts in
#     `lp_calls` or `qp_calls`, not as a solver failure, as in `prox_linear`.
#   - v_σ, c_±, ℓ, ‖∇m(x⁰)‖ or the step d = 2^e d̂ not finite stops the run with
#     `:numerical_failure`. For the chosen cell βt c_±ᵀd is at most 0, the right side of the test
#     never exceeds f_±(x), and the endpoints computed along the run never increase. The slopes
#     are computed as 4^e ĉ_±ᵀd̂ with the exact ĉ_±, before any entry is set to zero.
#
# Budget: as in `gh_steepest_descent`. The deadline is checked before every first-order
# evaluation, before every LP and QP (HiGHS receives the time left), before the endpoints at x⁰
# are evaluated, at the start of every trial of the line search, and again just before its
# evaluation. A call that started may finish, and its result is used. Endpoints evaluated only for
# reporting are outside the budget.

const SIGN_CELL_VERSION  = "1.2.1"    # 1.2.1: the step is always the solver's direction.
                                      # 1.2.0: the QP policy of the check, the stopping norm from
                                      # the multipliers, the closed form without active kinks
const SIGN_CELL_DEFAULTS = (eps_act = 1e-6, beta = 1e-3, prune = true, tol_cell = 1e-9,
                            max_cells = 65536, max_backtracks = 1075)
const _SC_REFINE = 2.0^-7                    # the stopping norm below which a cell is refined

# The subproblem with no near-active kink, for the slopes c_± = a ± v: d = −(a + β*v), with β* the
# minimizer of ‖a + βv‖ over [−1, 1], the closed form that the check uses for ρ₊ (`_min_residual`).
# For v = 0, d = −a. Returns the tuple of `_sc_cell`, with status :closed, or :zero for d = 0.
function _sc_smooth(a::Vector{Float64}, v::Vector{Float64})
    cp, cm = a .+ v, a .- v
    β = all(iszero, v) ? 0.0 : clamp(-_ratio(a, v), -1.0, 1.0)
    d = .-(a .+ β .* v)
    m = _maxabs(d)
    m == 0 && return (:zero, zeros(length(a)), 0, 0.0, 0.0, 0.0)
    e = exponent(max(_maxabs(cp), _maxabs(cm), m))
    d̂ = ldexp.(d, -e)
    return (:closed, d̂, e, dot(ldexp.(cp, -e), d̂), dot(ldexp.(cm, -e), d̂), _scaled_norm(d̂))
end

# The QP of one cell in the scaled variables of the header, from the slopes c₊ = cp and c₋ = cm,
# the scaled cell rows Ĝ, the same rows as the columns of Gt without any entry set to zero, and the
# signs σ. Returns (status, d̂, e, p₊, p₋, v̂) with d = 2^e d̂ and c_±ᵀd = 4^e p_±. 2^e v̂ is the
# stopping norm of the cell, recomputed from the multipliers of the solve (header): up to rounding
# it is never below ‖d_σ‖, and it is Inf when the solver gives no usable multipliers. status is
# :ok; :zero for c₊ = c₋ = 0, with d̂ = 0 and no solve; :no_time when no solve started; :not_finite
# for a d̂ that is not finite; or the status of `_policy_qp`. A stopping norm 2^e v̂ ≤ `done` is not
# refined.
function _sc_cell(cp::Vector{Float64}, cm::Vector{Float64}, Ĝ, Gt, σ::Vector{Float64},
                  deadline::Real, counter = nothing; done::Real = 0.0)
    n = length(cp)
    mc = max(_maxabs(cp), _maxabs(cm))
    mc == 0 && return (:zero, zeros(n), 0, 0.0, 0.0, 0.0)
    e = exponent(mc)
    sp, sm = ldexp.(cp, -e), ldexp.(cm, -e)           # exact, entries in (−2, 2)
    hp = [abs(c) <= _QP_SMALL ? 0.0 : c for c in sp]
    hm = [abs(c) <= _QP_SMALL ? 0.0 : c for c in sm]
    # The QP with the cost ω on uh: for ω = 1/ρ its solution is d̂/ρ, with the multipliers of the
    # two slopes summing to ω.
    solve(ω) = _policy_qp(deadline; small = _QP_SMALL, counter = counter) do model
        @variable(model, dh[1:n])
        @variable(model, uh)
        rp = @constraint(model, uh - sum(hp[i] * dh[i] for i in 1:n) >= 0)
        rm = @constraint(model, uh - sum(hm[i] * dh[i] for i in 1:n) >= 0)
        Gd = Ĝ * dh
        rc = @constraint(model, σ .* Gd .>= 0)
        @objective(model, Min, ω * uh + 0.5 * sum(dh[i]^2 for i in 1:n))
        (dh = dh, rp = rp, rm = rm, rc = rc)
    end
    αval(t) = max(t[2], t[3]) + dot(t[1], t[1]) / 2
    best, v̂, ω = nothing, Inf, 1.0
    for pass in 1:2                                  # the second pass is the refinement (header)
        model, refs, st = solve(ω)
        if st != :ok
            pass == 1 && return (st, zeros(n), e, 0.0, 0.0, Inf)
            break
        end
        dv = value.(refs.dh) ./ ω
        if all(isfinite, dv)
            t = (dv, dot(sp, dv), dot(sm, dv))
            (best === nothing || αval(t) < αval(best)) && (best = t)
        end
        has_duals(model) || break
        πp, πm = max(dual(refs.rp), 0.0), max(dual(refs.rm), 0.0)
        sπ = πp + πm
        ν = max.(dual.(refs.rc), 0.0) ./ sπ
        (sπ > 0 && isfinite(sπ) && all(isfinite, ν)) || break
        d̃ = Gt * (σ .* ν) .- (πp / sπ) .* sp .- (πm / sπ) .* sm
        v̂ = min(v̂, _scaled_norm(d̃))                 # for the stop only (header)
        (v̂ < _SC_REFINE && ldexp(v̂, e) > done) || break
        ω = ldexp(1.0, -exponent(v̂))
    end
    best === nothing && return (:not_finite, zeros(n), e, 0.0, 0.0, Inf)
    return (:ok, best[1], e, best[2], best[3], v̂)
end

# The pruning LP of the header for the pattern σ on the first rows of Ĝ (`Gj`, one row per sign).
# Returns (status, z), with z = min_i σ_i ĝ_iᵀd recomputed from the returned d, clamped to the box.
# status is :ok; :no_time when no solve started; or the solver status (`_status`).
function _sc_open(Gj, σ::Vector{Float64}, deadline::Real)
    n = size(Gj, 2)
    _expired(deadline) && return (:no_time, NaN)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    set_attribute(model, "small_matrix_value", _QP_SMALL)
    @variable(model, -1 <= dv[1:n] <= 1)
    @variable(model, z)
    Gd = Gj * dv
    @constraint(model, σ .* Gd .- z .>= 0)
    @objective(model, Max, z)
    _set_deadline!(model, deadline) || return (:no_time, NaN)
    optimize!(model)
    st = termination_status(model)
    st == MOI.OPTIMAL || return (_status(st), NaN)
    d = clamp.(value.(dv), -1.0, 1.0)
    return (:ok, minimum(σ .* (Gj * d)))
end

# The sign patterns to solve, for m = |A| kinks with scaled rows Ĝ (header, choices). Returns
# (patterns, status), status :ok, :cell_cap, :time_limit, or :numerical_failure when the
# pruning keeps no pattern. Counts LPs and failed LPs in `cnt`.
function _sc_patterns(Ĝ, m::Int, prune::Bool, tol::Float64, max_cells::Int, deadline::Real,
                      cnt::RRCounters)
    m == 0 && return ([Float64[]], :ok)
    if !prune
        # Exactly 2^m > max_cells: for m ≥ W − 1, with W = Sys.WORD_SIZE,
        # 2^m > typemax(Int) ≥ max_cells, and for m ≤ W − 2 the shift is exact.
        (m >= Sys.WORD_SIZE - 1 || (1 << m) > max_cells) &&
            return (Vector{Float64}[], :cell_cap)
        pats = [Float64[((code >> (j - 1)) & 1) == 1 ? 1.0 : -1.0 for j in 1:m]
                for code in 0:((1 << m) - 1)]
        return (pats, :ok)
    end
    pats = [[-1.0], [1.0]]
    length(pats) > max_cells && return (Vector{Float64}[], :cell_cap)
    for j in 2:m
        Gj = Ĝ[1:j, :]
        new = Vector{Float64}[]
        for τ in pats, sg in (-1.0, 1.0)
            σ = [τ; sg]
            st, z = _sc_open(Gj, σ, deadline)
            st == :no_time && return (Vector{Float64}[], :time_limit)
            cnt.lp += 1
            st == :time_limit && return (Vector{Float64}[], :time_limit)
            if st != :ok
                cnt.fail += 1                        # kept: an extra QP at worst
                push!(new, σ)
            elseif z > tol
                push!(new, σ)
            end
            length(new) > max_cells && return (Vector{Float64}[], :cell_cap)
        end
        pats = new
    end
    isempty(pats) && return (pats, :numerical_failure)
    return (pats, :ok)
end

# A key for comparing the negative values α = 4^e α̂: a larger key is a smaller α. With
# α̂ = f·2^g, f ∈ (−1, −1/2], the key is (g + 2e, −f), compared lexicographically.
function _sc_key(α̂::Float64, e::Int)
    f, g = frexp(α̂)
    return (g + 2e, -f)
end

"""
    sign_cell_descent(p, x0; B, eps = 1e-8, eps_act = 1e-6, beta = 1e-3, prune = true,
                      tol_cell = 1e-9, max_cells = 65536, max_backtracks = 1075,
                      maxiter = 1000, time_limit = Inf, track = false, callback = nothing)
        -> SolverResult

Sign-cell enumeration with subproblems of Fliege–Svaiter type, as described at the top of this
file. `B` is the curvature constant of `radius_repair`, used here only for the scale ℓ = ‖a‖/B of
the ε-active set. B, eps, eps_act, beta and tol_cell are converted to Float64 first, then checked
and used as converted: B positive and finite, eps and tol_cell finite and at least 0,
`0 ≤ eps_act ≤ 1` and `0 < beta < 1`. `max_cells` must be at least 1. `x0` must have length `p.n`
and be finite in Float64. With `prune = false` every sign pattern is solved, a diagnostic.

Flags:
- `:passed`: the largest computed ‖d_σ‖/N over the cells solved is at most eps (for eps = 0:
  every d_σ = 0), and no cell failed or was rejected;
- `:numerical_failure`: first-order data, ‖∇m(x⁰)‖, ℓ, some v_σ or c_±, or the step not finite;
  no sign pattern kept by the pruning; a failed or rejected cell in an iteration that would
  otherwise pass; no candidate cell although some ‖d_σ‖/N exceeds eps; or endpoints at x⁰,
  evaluated for the line search, that are not both finite;
- `:cell_cap`: more than `max_cells` sign patterns kept at some stage;
- `:linesearch_failed`: test (7) failed at every t = 1, 1/2, …, 2^−max_backtracks;
- `:stagnation`: a trial point x + td equals x in floating point;
- `:maxiter`, `:time_limit`.

`stop_value` is the largest computed ‖d_σ‖/N at the last point where the cells were solved, and
NaN if they never were. It is not a certified bound. `lp_calls` counts the pruning LPs started
and `qp_calls` the QPs started. `solver_failures` counts the failed QPs, the rejected candidates
and the failed LPs, but not an LP or QP stopped by the time limit. `f_evals` counts the endpoint
evaluations of the method: one at x⁰ when the first line search starts, and one per trial point
evaluated. The endpoints of an
accepted point are kept, so it is not evaluated again. The endpoints in the result are the
method's own values when it has them, and are otherwise evaluated for reporting, outside the
count and the budget. Endpoints evaluated for reporting are not checked and do not change the
flag. The history records the cumulative LP and QP counts, so the work of each iteration can be
read from it.

Budget: as in `gh_steepest_descent`, with a deadline check before every LP and QP. No first-order
or endpoint evaluation, LP, QP or new trial starts once `time_limit` has elapsed, and a zero
budget starts none. One that started before may finish, and its result is used.
"""
function sign_cell_descent(p::IntervalCoefficientProblem, x0::AbstractVector;
                           B::Real, eps::Real = 1e-8,
                           eps_act::Real = SIGN_CELL_DEFAULTS.eps_act,
                           beta::Real = SIGN_CELL_DEFAULTS.beta,
                           prune::Bool = SIGN_CELL_DEFAULTS.prune,
                           tol_cell::Real = SIGN_CELL_DEFAULTS.tol_cell,
                           max_cells::Integer = SIGN_CELL_DEFAULTS.max_cells,
                           max_backtracks::Integer = SIGN_CELL_DEFAULTS.max_backtracks,
                           maxiter::Int = 1000, time_limit::Real = Inf, track::Bool = false,
                           callback = nothing)
    Bf, ϵ, εa, β = Float64(B), Float64(eps), Float64(eps_act), Float64(beta)
    tolc = Float64(tol_cell)
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    (ϵ >= 0 && isfinite(ϵ)) || throw(ArgumentError("need finite eps ≥ 0 in Float64"))
    0 <= εa <= 1 || throw(ArgumentError("need 0 ≤ eps_act ≤ 1 in Float64"))
    0 < β < 1 || throw(ArgumentError("need 0 < beta < 1 in Float64"))
    (tolc >= 0 && isfinite(tolc)) || throw(ArgumentError("need finite tol_cell ≥ 0 in Float64"))
    1 <= max_cells <= typemax(Int) || throw(ArgumentError("need 1 ≤ max_cells ≤ typemax(Int)"))
    max_backtracks >= 0 || throw(ArgumentError("need max_backtracks ≥ 0"))
    maxiter >= 0 || throw(ArgumentError("need maxiter ≥ 0"))
    time_limit >= 0 || throw(ArgumentError("need time_limit ≥ 0"))
    length(x0) == p.n || throw(DimensionMismatch("length(x0) must equal p.n"))
    x = Vector{Float64}(x0)
    all(isfinite, x) || throw(ArgumentError("need finite x0 in Float64"))
    mcells = Int(max_cells)
    t0, c0 = time(), time_ns()                       # the deadline, and the measured time
    deadline = isfinite(time_limit) ? t0 + time_limit : Inf
    history = IterRecord[]
    cnt = RRCounters()
    grad_evals, f_evals, k = 0, 0, 0
    flag, value = :maxiter, NaN
    scale = 1.0
    fx = nothing                                     # (f₋, f₊) at x, once the method has them
    while true
        if _expired(deadline)                        # no oracle call starts after the deadline
            flag = :time_limit
            break
        end
        a0, b0, J0 = model_data(p, x)
        grad_evals += 1
        a, b, J = Vector{Float64}(a0), Vector{Float64}(b0), _float64_matrix(J0)
        (length(a) == p.n && length(b) == p.K && size(J) == (p.K, p.n)) ||
            throw(DimensionMismatch("model_data returned data of the wrong size"))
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
        ℓ = norm(a) / Bf
        if !isfinite(ℓ)
            flag = :numerical_failure
            break
        end
        Jt = _transpose(J)
        A = Int[kk for kk in near_active(b, J, εa, ℓ; Jt = Jt) if _maxabs(_col(Jt, kk)) > 0]
        mA = length(A)
        ws = p.r .* sign.(b)
        ws[A] .= 0.0
        Ĝ, Gt = nothing, nothing
        if mA > 0
            ek = [exponent(_maxabs(_col(Jt, kk))) for kk in A]
            Ĝ = _scaled_rows(J, A, ek)[1]
            Gt = zeros(p.n, mA)                      # the same rows, as columns, none set to zero
            for j in 1:mA
                Gt[:, j] .= ldexp.(_col(Jt, A[j]), -ek[j])
            end
        end
        pats, pst = _sc_patterns(Ĝ, mA, prune, tolc, mcells, deadline, cnt)
        if pst != :ok
            flag = pst
            break
        end
        D = 0.0                                      # the largest ‖d_σ‖ over the cells solved
        best, bestkey = nothing, nothing             # (d̂, e, p₊, p₋) of the chosen candidate
        cell_failed, outcome = false, :ok
        for σ in pats
            w = copy(ws)
            for j in 1:mA
                w[A[j]] = σ[j] * p.r[A[j]]
            end
            v = transpose(J) * w                     # v_σ = s + Σ σ_k q_k
            cp, cm = a .+ v, a .- v
            if !(all(isfinite, cp) && all(isfinite, cm))
                outcome = :numerical_failure
                break
            end
            st, d̂, e, pp, pm, v̂ = mA == 0 ? _sc_smooth(a, v) :
                                  _sc_cell(cp, cm, Ĝ, Gt, σ, deadline, cnt; done = ϵ * scale)
            if st == :no_time || st == :time_limit
                outcome = :time_limit
                break
            end
            if st != :ok && st != :zero && st != :closed
                cnt.fail += 1
                cell_failed = true
                continue
            end
            nd = ldexp(v̂, e)                         # the stopping norm of the cell (header)
            D = max(D, nd)
            (ϵ > 0 ? nd / scale <= ϵ : nd == 0) && continue    # small: not a candidate
            α̂ = max(pp, pm) + dot(d̂, d̂) / 2
            if !(α̂ < 0)                              # rejected candidate
                cnt.fail += 1
                cell_failed = true
                continue
            end
            key = _sc_key(α̂, e)
            if best === nothing || key > bestkey
                best, bestkey = (d̂, e, pp, pm), key
            end
        end
        if outcome != :ok
            flag = outcome
            break
        end
        value = D / scale
        if (ϵ > 0 ? value <= ϵ : D == 0)
            flag = cell_failed ? :numerical_failure : :passed
            break
        end
        if k >= maxiter
            flag = :maxiter
            break
        end
        if best === nothing                          # every large cell failed or was rejected
            flag = :numerical_failure
            break
        end
        d̂, e, pp, pm = best
        d = ldexp.(d̂, e)
        if !all(isfinite, d)
            flag = :numerical_failure
            break
        end
        if fx === nothing
            if _expired(deadline)
                flag = :time_limit
                break
            end
            fx = Float64.(endpoints(p, x))
            f_evals += 1
            if !(isfinite(fx[1]) && isfinite(fx[2]))
                flag = :numerical_failure
                break
            end
        end
        fl, fu = fx
        t = 1.0
        outcome, jacc = :linesearch_failed, -1
        xn, fln, fun = x, fl, fu
        for j in 0:max_backtracks
            if _expired(deadline)                    # no new trial starts after the deadline
                outcome = :time_limit
                break
            end
            if j > 0
                t /= 2
            end
            xt = x .+ t .* d
            all(isfinite, xt) || continue            # rejected without an evaluation
            if xt == x
                outcome = :stagnation
                break
            end
            if _expired(deadline)
                outcome = :time_limit
                break
            end
            gl, gu = Float64.(endpoints(p, xt))
            f_evals += 1
            # βt c_±ᵀd = 4^e βt p_±, at most 0 since p_± < 0
            if isfinite(gl) && isfinite(gu) && gl <= fl + ldexp(β * t * pm, 2e) &&
               gu <= fu + ldexp(β * t * pp, 2e)
                outcome, jacc = :accepted, j
                xn, fln, fun = xt, gl, gu
                break
            end
        end
        if outcome != :accepted
            flag = outcome
            break
        end
        x, fx = xn, (fln, fun)
        k += 1
        if track
            push!(history, IterRecord(k, f_evals, elapsed_since(c0), fln, fun, jacc, false, cnt.lp,
                                      cnt.qp, 0, copy(x)))
        end
        callback === nothing || callback(k, value, maxiter)
    end
    fl_end, fu_end = fx === nothing ? Float64.(endpoints(p, x)) : fx
    return make_result(converged = flag == :passed, iterations = k, f_evals = f_evals,
                       cpu_time = elapsed_since(c0), x = x, flag = flag, history = history,
                       f_lower = fl_end, f_upper = fu_end, grad_evals = grad_evals,
                       lp_calls = cnt.lp, qp_calls = cnt.qp, scan_calls = 0,
                       solver_failures = cnt.fail, stop_value = value, qp_fallbacks = cnt.hipo)
end
