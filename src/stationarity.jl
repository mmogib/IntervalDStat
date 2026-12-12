# stationarity.jl — LU d-stationarity of one interval objective at a point
#
# Notation of the paper (the first-order data at x, Section 2.3): a = ∇m(x), b_k = φ_k(x),
# g_k = ∇φ_k(x), an active set A,
#   s = Σ_{k∉A} r_k sgn(b_k) g_k,   q_k = r_k g_k (k ∈ A),   V(d) = sᵀd + Σ_{k∈A} |q_kᵀd|.
# x is LU d-stationary iff aᵀd + |V(d)| ≥ 0 for every d (the definition of LU d-stationarity,
# Section 2.3).
#
# Contents
#   point_data, near_active   first-order data, with an exact or ε-relaxed active set
#   collinear_eta, lp_test    the LP test of LU d-stationarity (Section 4.1), with the margin
#                             ϖ = inf_H |V|
#   rho_plus, rho_minus       the residuals of the stopping rule (the dual form of the LP test,
#                             Section 4.1)
#   clarke_residual           distance of 0 to conv(∂f₋ ∪ ∂f₊) = a + [−1,1]s + Z
#   nonstat_value             first-order non-stationarity check with sign-unknown kinks
#   sign_cell_reference       exact reference by enumeration of the 2^|A| sign cells
#
# Numerics:
#   - Data are rescaled by powers of two, which is exact, so no squared norm overflows or
#     underflows, and the rounding of the plain formulas is unchanged in the normal range. A dot
#     product of two such vectors can still underflow; see `_ratio` for why every use is
#     conservative.
#   - Each subproblem is solved on rescaled data, and its value is recomputed in the original data
#     at a feasible point, so a residual is never below the objective at that point.
#   - Non-finite data give NaN or an `:invalid` status, never a pass.
#   - Case (ii) of the LP test is used only on exact collinearity by default, because approximate
#     collinearity does not control the margin when large components cancel.
#   - Deadlines are absolute `time()` values. No solve starts when none is left (status
#     `:no_time`), and the solver receives the time left just before it starts. Every function
#     here that solves an LP or a QP takes one. The referee also caps each solve
#     (`_solve_deadline`). Solver limits are cooperative: HiGHS checks its timer between steps,
#     so a solve can end somewhat after its deadline.
#   - A residual QP of `_min_residual` is tried first by the active-set QP solver of HiGHS, with
#     regularization 10⁻¹², at most 10,000 iterations and 1 s. If that attempt does not end
#     optimal and time is left, a fresh model goes to HiGHS's interior-point QP solver (HiPO,
#     augmented Newton system) with the time left. The active-set solver alone stalls on
#     dependent active columns (over 10⁶ iterations in 5 s at the SUSHI start x = 0,
#     45 columns of rank 9). HiPO alone leaves about 10⁻⁵ in a zero residual, since its
#     tolerance applies to the squared norm, and it can end with an unknown status.
#     Only an attempt that ends optimal gives a value. A small residual is then refined by solving
#     again in its own unit (`_min_residual`).

# ============================================================================
# Helpers
# ============================================================================

# Rows of J as the columns of a matrix, so that row access is cheap for sparse J.
_transpose(J::SparseMatrixCSC) = sparse(transpose(J))
_transpose(J::AbstractMatrix) = Matrix(transpose(J))

_col(Jt::SparseMatrixCSC, k) = Jt[:, k]
_col(Jt::AbstractMatrix, k) = view(Jt, :, k)

_allfinite(J::SparseMatrixCSC) = all(isfinite, nonzeros(J))
_allfinite(x) = all(isfinite, x)

# max_i |x_i|, with each entry converted to floating point before `abs`, since abs(typemin(T)) is
# typemin(T) < 0 for a signed integer type T.
_maxabs(x) = maximum(y -> abs(float(y)), x; init = 0.0)

# v · 2^(−e), with e the binary exponent of max|v_i|. The scaling is exact, and afterwards the
# largest entry lies in [1, 2). A zero vector is returned unchanged.
function _pow2(v)
    u = Vector{Float64}(v)
    m = _maxabs(u)
    m == 0 && return u
    return ldexp.(u, -exponent(m))
end

# ⟨u, v⟩/⟨u, u⟩, evaluated on power-of-two-scaled copies. The scaling keeps ⟨u, u⟩ in [1, 4n] and
# prevents overflow. It does not prevent underflow of ⟨u, v⟩ when the large entries of u and v sit
# in different coordinates, and the ratio is then returned as 0 or too small.
# Every use is conservative under this error:
#   - in `_offspan` an underflow makes v look farther from span{a}, never closer;
#   - `collinear_eta` uses the ratio only for vectors within `tol_col` < 1 of span{a}, and then
#     |⟨u, v⟩| ≥ ‖u‖‖v‖(1 − tol_col²)^{1/2} ≥ (1 − tol_col²)^{1/2} after scaling, so no
#     underflow occurs;
#   - in `_min_residual` it only gives a candidate multiplier, and the residual is evaluated in
#     the original data;
#   - in `_repair_ray` it only gives a candidate ray, and the step is validated in the original
#     model.
function _ratio(v, u)
    mu, mv = _maxabs(u), _maxabs(v)
    mu > 0 || throw(ArgumentError("_ratio needs u ≠ 0"))
    mv == 0 && return 0.0
    u2, v2 = _pow2(u), _pow2(v)
    return ldexp(dot(u2, v2) / dot(u2, u2), exponent(mv) - exponent(mu))
end

# A common power-of-two scale for a, s and the columns of Q: the binary order of the largest
# entry. Dividing by it is exact (barring underflow of small entries) and leaves every entry in
# (−2, 2). It is 1 if all entries vanish, and NaN if some entry is not finite.
function _scale(a, s, Q)
    m = max(_maxabs(a), _maxabs(s), _maxabs(Q))
    isfinite(m) || return NaN
    return m > 0 ? ldexp(1.0, exponent(m)) : 1.0
end

_status(st) = st == MOI.OPTIMAL ? :ok : st == MOI.TIME_LIMIT ? :time_limit : Symbol(st)

# True when no time is left before the absolute deadline `deadline` (a `time()` value). "No time
# left" includes the deadline itself, so a zero budget never starts work. Never true for Inf.
_expired(deadline::Real) = time() >= deadline

# Time left before `deadline`, set as the solver's limit. Returns false if none is left.
function _set_deadline!(model, deadline::Real)
    isfinite(deadline) || return true
    rem = deadline - time()
    rem > 0 || return false
    set_time_limit_sec(model, rem)
    return true
end

# The deadline of one solve that starts now: the overall `deadline`, or `cap` seconds from now if
# that is sooner. `cap = Inf` gives `deadline`.
_solve_deadline(deadline::Real, cap::Real) = min(Float64(deadline), time() + cap)

# ============================================================================
# First-order data
# ============================================================================

"""
    PointData

First-order data at a point for a chosen active set: `a = ∇m(x)`, the inactive slope `s`, the
matrix `Q` whose columns are the `q_k = r_k g_k` of the active indices, and those indices.
"""
struct PointData
    a::Vector{Float64}
    s::Vector{Float64}
    Q::Matrix{Float64}
    active::Vector{Int}
end

_finite(pd::PointData) = all(isfinite, pd.a) && all(isfinite, pd.s) && all(isfinite, pd.Q)

# Whether |b| ≤ x₁x₂⋯x_q for finite b and finite x_i ≥ 0, without forming the product or any
# intermediate that could leave the range. Each number is split by `frexp`
# into a significand of size in [1/2, 1) and an exponent. The q significands are multiplied, a
# number in [2^−q, 1), and the exponents are added. The comparison is then exact up to the
# rounding of that product. b is converted to floating point before `abs`.
function _abs_le_prod(b::Real, xs::Real...)
    iszero(b) && return true
    any(iszero, xs) && return false
    fb, eb = frexp(abs(float(b)))
    f, e = one(fb), 0
    for x in xs
        fx, ex = frexp(float(x))
        f *= fx
        e += ex
    end
    k = e - eb                         # |b| ≤ f·2^e  iff  fb ≤ f·2^k
    k >= length(xs) && return true     # f·2^k ≥ 2^(k − q) ≥ 1 > fb
    k <= -1 && return false            # f·2^k < 1/2 ≤ fb
    return fb <= ldexp(f, k)
end

# Whether |b| ≤ ε ℓ ‖g‖₂ for ε, ℓ > 0. The norm is written ‖g‖ = p ν, with p the power of two
# p ≤ max|g_i| < 2p and ν = ‖g/p‖ in [1, 2√n), so neither the norm nor the product is formed.
function _near(b::Real, ε::Real, ℓ::Real, g::AbstractVector)
    m = _maxabs(g)
    m == 0 && return iszero(b)
    p = ldexp(one(m), exponent(m))
    return _abs_le_prod(b, ε, ℓ, p, norm(g ./ p))
end

"""
    near_active(b, J, ε, ℓ; Jt) -> Vector{Int}

Indices with `|b_k| ≤ ε ℓ ‖g_k‖₂`, where `g_k` is row k of `J`. `ε` and `ℓ` must be finite and at
least 0. When `ε = 0` or `ℓ = 0` this is the exact test `b_k = 0`. An index with `g_k = 0` is
active only if `b_k = 0`. The comparison forms neither ‖g_k‖ nor the product, so it is exact up
to rounding even where either is out of the Float64 range.
"""
function near_active(b::AbstractVector, J::AbstractMatrix, ε::Real, ℓ::Real;
                     Jt = _transpose(J))
    (ε >= 0 && ℓ >= 0 && isfinite(ε) && isfinite(ℓ)) ||
        throw(ArgumentError("need finite ε ≥ 0 and ℓ ≥ 0"))
    (ε == 0 || ℓ == 0) && return [k for k in eachindex(b) if b[k] == 0]
    return [k for k in eachindex(b) if _near(b[k], ε, ℓ, _col(Jt, k))]
end

"""
    point_data(a, b, J, r, active; Jt) -> PointData

Split the radius data into the inactive slope `s` and the active columns `q_k`.
"""
function point_data(a::AbstractVector, b::AbstractVector, J::AbstractMatrix,
                    r::AbstractVector, active::AbstractVector{Int}; Jt = _transpose(J))
    n, K = length(a), length(b)
    (size(J) == (K, n) && length(r) == K) || throw(DimensionMismatch("bad data sizes"))
    w = r .* sign.(b)
    w[active] .= 0.0
    s = Vector{Float64}(Jt * w)
    Q = zeros(n, length(active))
    for (j, k) in enumerate(active)
        Q[:, j] .= r[k] .* _col(Jt, k)
    end
    return PointData(Vector{Float64}(a), s, Q, collect(active))
end

"""
    point_data(p, x; ε = 0.0, B = nothing) -> PointData

Data of problem `p` at `x`. With `ε > 0`, the active set is the ε-relaxed set of the stopping rule,
`|φ_k(x)| ≤ ε ℓ(x) ‖∇φ_k(x)‖₂` with `ℓ(x) = ‖∇m(x)‖₂ / B`, and `B` must be given.
"""
function point_data(p::IntervalCoefficientProblem, x; ε::Real = 0.0, B = nothing)
    a, b, J = model_data(p, x)
    Jt = _transpose(J)
    if ε == 0
        active = near_active(b, J, 0.0, 0.0; Jt = Jt)
    else
        B === nothing && throw(ArgumentError("ε > 0 needs the constant B"))
        active = near_active(b, J, ε, norm(a) / B; Jt = Jt)
    end
    return point_data(a, b, J, p.r, active; Jt = Jt)
end

# ============================================================================
# The LP test of LU d-stationarity (Section 4.1)
# ============================================================================

"""
    LPTestResult

Outcome of `lp_test`.
- `case`: `:zero_gradient` (case (i)), `:collinear` (case (ii)), `:lp` (case (iii)), or
  `:invalid` (non-finite data, never stationary).
- `value`: η in case (ii), the LP value ω in case (iii) (`-Inf` if unbounded), `NaN` in case (i).
- `margin`: ϖ = inf over {aᵀd = −1} of |V(d)|, that is `Inf`, `|η|` or `max(ω, 0)`.
- `stationary`: `margin ≥ 1 - tol`, and in case (iii) a clean solver status.
- `status`: `:ok`, or the solver status when the LP did not end optimal or unbounded.
"""
struct LPTestResult
    case::Symbol
    value::Float64
    margin::Float64
    stationary::Bool
    status::Symbol
end

# Relative distance of v from span{a}, ‖P v‖ / ‖v‖ with P the projector onto a⊥. The ratio is
# invariant under scaling v and a, so it is evaluated on power-of-two-scaled copies.
function _offspan(v::AbstractVector, a::AbstractVector)
    v2 = _pow2(v)
    nv = norm(v2)
    nv == 0 && return 0.0
    a2 = _pow2(a)
    return norm(v2 .- (dot(a2, v2) / dot(a2, a2)) .* a2) / nv
end

"""
    collinear_eta(pd; tol_col = 0.0) -> η or nothing

If `a ≠ 0` and `s` and every `q_k` lie in span{a} (relative distance at most `tol_col`), return
η = −α + Σ|β_k| of case (ii) of the LP test of LU d-stationarity (Section 4.1), with s = α a and
q_k = β_k a. Otherwise return `nothing`. With the default `tol_col = 0`, only exact collinearity
counts. Non-finite data give `nothing`.
"""
function collinear_eta(pd::PointData; tol_col::Real = 0.0)
    a, s, Q = pd.a, pd.s, pd.Q
    _finite(pd) || return nothing
    all(iszero, a) && return nothing
    (_offspan(s, a) <= tol_col && all(_offspan(q, a) <= tol_col for q in eachcol(Q))) ||
        return nothing
    return -_ratio(s, a) + sum(abs(_ratio(q, a)) for q in eachcol(Q); init = 0.0)
end

"""
    lp_value(a, s, Q; extra = nothing, deadline = Inf, counter = nothing) -> (value, status)

Optimal value of the LP of the test of LU d-stationarity (Section 4.1): min sᵀd + Σ z_k subject
to aᵀd = −1 and |q_kᵀd| ≤ z_k.
`extra = c` adds the constraint cᵀd ≤ 0 (used for triangular fuzzy coefficients). The data are
divided by ‖a‖ first, which leaves the value unchanged. Returns `(-Inf, :ok)` when the LP is
unbounded below, and `(NaN, :invalid)` when the data, or the data divided by ‖a‖, are not finite.
`counter`, if given, has its field `lp` raised by one when the solve starts.
"""
function lp_value(a::AbstractVector, s::AbstractVector, Q::AbstractMatrix; extra = nothing,
                  deadline::Real = Inf, counter = nothing)
    n, m = size(Q)
    (all(isfinite, a) && all(isfinite, s) && all(isfinite, Q)) || return (NaN, :invalid)
    na = norm(a)
    na > 0 || throw(ArgumentError("lp_value needs a ≠ 0"))
    â, ŝ, Q̂ = a ./ na, s ./ na, Q ./ na
    (all(isfinite, ŝ) && all(isfinite, Q̂)) || return (NaN, :invalid)
    _expired(deadline) && return (NaN, :no_time)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, d[1:n])
    @variable(model, z[1:m] >= 0)
    @constraint(model, sum(â[i] * d[i] for i in 1:n) == -1)
    if m > 0
        Qd = Q̂' * d
        @constraint(model, Qd .<= z)
        @constraint(model, -Qd .<= z)
    end
    extra === nothing || @constraint(model, sum(extra[i] * d[i] for i in 1:n) <= 0)
    @objective(model, Min, sum(ŝ[i] * d[i] for i in 1:n) + sum(z; init = 0.0))
    _set_deadline!(model, deadline) || return (NaN, :no_time)
    counter === nothing || (counter.lp += 1)
    optimize!(model)
    st = termination_status(model)
    st == MOI.OPTIMAL && return (objective_value(model), :ok)
    st == MOI.DUAL_INFEASIBLE && return (-Inf, :ok)
    # The LP is feasible whenever a ≠ 0, so INFEASIBLE_OR_UNBOUNDED means unbounded. It is
    # reported with its own status so that it never counts as a clean pass.
    st == MOI.INFEASIBLE_OR_UNBOUNDED && return (-Inf, :infeasible_or_unbounded)
    return (NaN, _status(st))
end

"""
    lp_test(pd::PointData; tol = 0.0, tol_col = 0.0, deadline = Inf, counter = nothing)
        -> LPTestResult

The LP test of LU d-stationarity (Section 4.1) on the data `pd`. Case (ii) is used only when
`collinear_eta` detects it, by default on exact collinearity. The point is declared stationary
when the margin is at least `1 - tol`. `deadline` and `counter` go to the LP of case (iii)
(`lp_value`).
"""
function lp_test(pd::PointData; tol::Real = 0.0, tol_col::Real = 0.0, deadline::Real = Inf,
                 counter = nothing)
    a, s, Q = pd.a, pd.s, pd.Q
    _finite(pd) || return LPTestResult(:invalid, NaN, NaN, false, :invalid)
    all(iszero, a) && return LPTestResult(:zero_gradient, NaN, Inf, true, :ok)
    η = collinear_eta(pd; tol_col = tol_col)
    η === nothing ||
        return LPTestResult(:collinear, η, abs(η), abs(η) >= 1 - tol, :ok)
    ω, status = lp_value(a, s, Q; deadline = deadline, counter = counter)
    margin = isnan(ω) ? NaN : max(ω, 0.0)
    passed = status == :ok && margin >= 1 - tol
    return LPTestResult(:lp, ω, margin, passed, status)
end

# ============================================================================
# Residuals of the stopping rule and the Clarke residual
# ============================================================================

# The first attempt at a residual QP: the active-set regularization, the iteration
# cap and the time cap in seconds.
const _RES_REG  = 1e-12
const _RES_ITER = 10_000
const _RES_TIME = 1.0

# One more QP solve started on `counter` (an object with a field `qp`, or `nothing`). A solve by
# the fallback solver, HiPO, is also counted in the field `hipo` where the object has one.
function _count_qp!(counter, solver::String)
    counter === nothing && return nothing
    counter.qp += 1
    solver == "hipo" && hasproperty(counter, :hipo) && (counter.hipo += 1)
    return nothing
end

# The QP policy of the check, for the QPs of the competitors: the active-set solver with
# regularization _RES_REG, within _RES_ITER iterations and _RES_TIME seconds, then, if it does not
# end optimal and time is left, a fresh model with HiPO and the time left before `deadline`. The
# feasibility and optimality tolerances are HiGHS's defaults (10⁻⁷, and 10⁻⁸ for the
# interior-point method), as in the check. `build(model)` adds the variables, the constraints and
# the objective, and returns the references that the caller reads. `small`, if given, is
# HiGHS's `small_matrix_value`. Returns (model, refs, status), with status `:ok`, `:no_time` (no
# solve started), `:time_limit` (the deadline passed during or after an attempt), or the solver
# status of the last attempt. The model and the references are `nothing` unless the status is :ok.
function _policy_qp(build, deadline::Real; small = nothing, counter = nothing)
    st, started = :no_time, false
    for solver in ("qpasm", "hipo")
        _expired(deadline) && return (nothing, nothing, started ? :time_limit : :no_time)
        model = Model(HiGHS.Optimizer)
        set_silent(model)
        set_attribute(model, "solver", solver)
        small === nothing || set_attribute(model, "small_matrix_value", small)
        if solver == "qpasm"
            set_attribute(model, "qp_regularization_value", _RES_REG)
            set_attribute(model, "qp_iteration_limit", _RES_ITER)
        else
            set_attribute(model, "hipo_system", "augmented")
        end
        refs = build(model)
        limit = solver == "qpasm" ? min(deadline, time() + _RES_TIME) : deadline
        _set_deadline!(model, limit) ||
            return (nothing, nothing, started ? :time_limit : :no_time)
        _count_qp!(counter, solver)
        started = true
        optimize!(model)
        ts = termination_status(model)
        ts == MOI.OPTIMAL && return (model, refs, :ok)
        st = _status(ts)
    end
    return (nothing, nothing, st)
end

# One attempt at the residual QP of `_min_residual`, on scaled data, with the HiGHS solver
# `solver`: "qpasm", the active-set solver, within _RES_ITER iterations and _RES_TIME seconds even
# for deadline = Inf, or "hipo", the interior-point solver, within the time left before
# `deadline`, and within _RES_TIME seconds in a refinement (ω ≠ 1). `counter.qp` is raised just
# before the solver starts. The QP is posed around the feasible point (t0, u0) in the unit ω: the
# variables are (t − t0)/ω and (u − u0)/ω, and the residual is divided by ω. With (0, 0) and ω = 1
# it is the problem itself. Returns (t, u, :ok), projected onto the feasible set, after an optimal
# end, and (nothing, nothing, status) otherwise.
function _residual_qp(â, ŝ, Q̂, tlo, thi, coupled, solver, deadline, counter;
                      t0 = 0.0, u0 = zeros(size(Q̂, 2)), ω = 1.0)
    n, m = size(Q̂)
    _expired(deadline) && return (nothing, nothing, :no_time)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    set_attribute(model, "solver", solver)
    if solver == "qpasm"
        set_attribute(model, "qp_regularization_value", _RES_REG)
        set_attribute(model, "qp_iteration_limit", _RES_ITER)
    else
        set_attribute(model, "hipo_system", "augmented")
    end
    e0 = ω == 1 && t0 == 0 && all(iszero, u0) ? â : (â .+ t0 .* ŝ .+ Q̂ * u0) ./ ω
    @variable(model, (tlo - t0) / ω <= t <= (thi - t0) / ω)
    if coupled
        @variable(model, u[1:m])
        @constraint(model, u .<= t .+ (t0 .- u0) ./ ω)
        @constraint(model, -u .<= t .+ (t0 .+ u0) ./ ω)
    else
        @variable(model, (-1 - u0[k]) / ω <= u[k = 1:m] <= (1 - u0[k]) / ω)
    end
    @variable(model, e[1:n])
    @constraint(model, e .== e0 .+ ŝ .* t .+ Q̂ * u)
    @objective(model, Min, sum(e[i]^2 for i in 1:n))
    limit = solver == "qpasm" || ω != 1 ? min(deadline, time() + _RES_TIME) : deadline
    _set_deadline!(model, limit) || return (nothing, nothing, :no_time)
    _count_qp!(counter, solver)
    optimize!(model)
    st = termination_status(model)
    st == MOI.OPTIMAL || return (nothing, nothing, _status(st))
    tv = clamp(t0 + ω * value(t), tlo, thi)
    bound = coupled ? tv : 1.0
    uv = clamp.(u0 .+ ω .* value.(u), -bound, bound)
    return (tv, uv, :ok)
end

# min ‖a + t s + Q u‖₂ over t ∈ [tlo, thi] and u with |u_k| ≤ t (coupled) or |u_k| ≤ 1.
# Solved on the data divided by a common power-of-two scale, by at most two attempts of
# `_residual_qp`: the active-set solver, then, if it does not end optimal and time is left, HiPO.
# The returned value is recomputed in the original data from the (t, u) of an attempt that ended
# optimal, projected onto the feasible set, so it is the residual of a feasible point. Returns
# (value, status), with status `:ok`, `:invalid` (non-finite data), `:no_time` (no solve
# started), `:time_limit` (the deadline passed during or after an attempt), or the solver status
# of the last attempt. `counter`, if given, is an object with an integer field `qp`, raised by
# one for each solve started (untyped, since `RRCounters` is defined later).
#
# Refinement. HiGHS stops when the objective, here the squared residual, gains too little, so a
# small minimum comes out too large: 4·10⁻⁶ in place of 7·10⁻⁹ on one synthetic problem. While the
# residual v of the scaled data is below _RES_REFINE and above _RES_FLOOR, where rounding takes
# over, the QP is posed again around the point found, in the unit ω with ω ≤ v < 2ω, at most
# _RES_PASSES times, and as long as the residual at least halves. The refinement uses the
# solver that ended the first solve, within _RES_TIME seconds each time, since HiPO can fail to end
# on these data. A solve that does not end optimal, or that finds no smaller residual, changes
# nothing. The status is that of the first solve. A refinement that is cut thus leaves the residual
# of a feasible point, which can be too large but not too small.
const _RES_REFINE = 2.0^-7
const _RES_FLOOR  = 2.0^-40
const _RES_PASSES = 4
function _min_residual(a, s, Q; tlo::Real, thi::Real, coupled::Bool, deadline::Real = Inf,
                       counter = nothing)
    n, m = size(Q)
    (all(isfinite, a) && all(isfinite, s) && all(isfinite, Q)) || return (NaN, :invalid)
    if m == 0
        # The minimizer of ‖a + t s‖ over ℝ is −⟨s, a⟩/⟨s, s⟩ (0 if s = 0), then clamped.
        t = all(iszero, s) ? 0.0 : -_ratio(a, s)
        t = clamp(t, tlo, thi)
        return (norm(a .+ t .* s), :ok)
    end
    σ = _scale(a, s, Q)
    â, ŝ, Q̂ = a ./ σ, s ./ σ, Q ./ σ
    _expired(deadline) && return (NaN, :no_time)
    attempt(solver; kw...) = _residual_qp(â, ŝ, Q̂, tlo, thi, coupled, solver, deadline, counter;
                                          kw...)
    solver = "qpasm"
    tv, uv, st = attempt(solver)
    st == :no_time && return (NaN, :no_time)
    if st != :ok
        _expired(deadline) && return (NaN, :time_limit)
        solver = "hipo"
        tv, uv, st = attempt(solver)
        st == :no_time && return (NaN, :time_limit)
        st == :ok || return (NaN, st)
    end
    resid(t, u) = norm(â .+ t .* ŝ .+ Q̂ * u)
    v = resid(tv, uv)
    for _ in 1:_RES_PASSES
        _RES_FLOOR < v < _RES_REFINE || break
        ω = ldexp(1.0, exponent(v))
        t1, u1, st = attempt(solver; t0 = tv, u0 = uv, ω = ω)
        st == :ok || break
        v1 = resid(t1, u1)
        v1 < v || break
        done = v1 > v / 2
        tv, uv, v = t1, u1, v1
        done && break
    end
    return (norm(a .+ tv .* s .+ Q * uv), :ok)
end

"""
    rho_plus(pd; deadline = Inf, counter = nothing) -> (value, status)

ρ₊ = min ‖a + γ s + Σ u_k q_k‖₂ over 0 ≤ γ ≤ 1 and |u_k| ≤ γ. It is zero exactly when
0 ∈ a + γ(s + Z) for some γ ∈ [0, 1], the first condition of part (b) of the dual form of the LP
test (Section 4.1). A convex QP when there are active indices, and a closed form otherwise.
`deadline` is an absolute `time()` value.
`counter`, if given, has its field `qp` raised by one for each QP solve started: one or two, and one
more for each refinement of a small residual (`_min_residual`).
"""
rho_plus(pd::PointData; deadline::Real = Inf, counter = nothing) =
    _min_residual(pd.a, pd.s, pd.Q; tlo = 0.0, thi = 1.0, coupled = true, deadline = deadline,
                  counter = counter)

"""
    clarke_residual(pd; deadline = Inf, counter = nothing) -> (value, status)

min ‖a + t s + Σ u_k q_k‖₂ over t ∈ [−1, 1] and |u_k| ≤ 1: the distance of 0 to
conv(∂_C f₋ ∪ ∂_C f₊) = a + [−s, s] + Z (the Clarke subdifferentials of f₋ and f₊, Section 3).
Zero exactly when the Clarke-type condition holds. A convex QP. `deadline` and `counter` as in
`rho_plus`.
"""
clarke_residual(pd::PointData; deadline::Real = Inf, counter = nothing) =
    _min_residual(pd.a, pd.s, pd.Q; tlo = -1.0, thi = 1.0, coupled = false, deadline = deadline,
                  counter = counter)

"""
    rho_minus(pd) -> Float64

ρ₋ = min over β ∈ [−1, 0] of f(β) = ‖a + β s‖₂ + |β| c, with c = Σ_k ‖q_k‖₂. NaN if the data are
not finite.

f is convex. If c ≥ ‖s‖ the minimum is f(0) = ‖a‖, by the reverse triangle inequality. Otherwise
it is attained at an endpoint, at the minimizer of ‖a + βs‖, or at a stationary point, which solves
a quadratic equation. The candidates are computed on the data divided by a common power-of-two
scale. Each is evaluated in the original data, the norm term and the penalty |β| c alike, with
c = Σ‖q_k‖ summed from the original columns and f(0) = ‖a‖ exactly. The value returned is
therefore f at a feasible β: up to rounding in that evaluation, it is never below the true minimum.
"""
function rho_minus(pd::PointData)
    _finite(pd) || return NaN
    a, s, Q = pd.a, pd.s, pd.Q
    na = norm(a)
    na == 0 && return 0.0
    # Each norm is computed without overflow or underflow. The sum overflows only if Σ‖q_k‖
    # exceeds the largest Float64, and then c ≥ ‖s‖.
    c = sum(norm, eachcol(Q); init = 0.0)
    c >= norm(s) && return na
    f(β) = β == 0 ? na : norm(a .+ β .* s) - β * c
    # Candidates from the scaled data. Underflow there can only move a candidate, and every
    # candidate is evaluated by f.
    σ = _scale(a, s, Q)
    â, ŝ, ĉ = a ./ σ, s ./ σ, c / σ
    cands = [-1.0, 0.0]
    ss = dot(ŝ, ŝ)
    if ss > 0
        sa, aa = dot(ŝ, â), dot(â, â)
        push!(cands, clamp(-sa / ss, -1.0, 0.0))
        A2, A1, A0 = ss * (ss - ĉ^2), 2 * sa * (ss - ĉ^2), sa^2 - ĉ^2 * aa
        if A2 != 0
            disc = A1^2 - 4 * A2 * A0
            if disc >= 0
                for β in ((-A1 + sqrt(disc)) / (2A2), (-A1 - sqrt(disc)) / (2A2))
                    -1 <= β <= 0 && push!(cands, β)
                end
            end
        elseif A1 != 0
            β = -A0 / A1
            -1 <= β <= 0 && push!(cands, β)
        end
    end
    return minimum(f, filter(isfinite, cands))
end

# ============================================================================
# Referee checks
# ============================================================================

"""
    nonstat_value(pd; deadline = Inf, counter = nothing) -> (value, status)

min aᵀd + |sᵀd| + Σ_k |q_kᵀd| over ‖d‖∞ ≤ 1, one LP. Here the columns of `Q` are the kinks whose
sign is unknown, charged with +|q_kᵀd| on both endpoints, and `s` is the slope of the kinks with
known sign. A negative value with exact data proves that the point is not LU d-stationary. A
nonnegative value proves nothing. Solved on rescaled data, and the value is recomputed in the
original data at the returned d. Non-finite data give `(NaN, :invalid)`. `deadline` is an
absolute `time()` value (`(NaN, :no_time)` when none is left), and `counter`, if given, has its
field `lp` raised by one when the solve starts.
"""
function nonstat_value(pd::PointData; deadline::Real = Inf, counter = nothing)
    _finite(pd) || return (NaN, :invalid)
    _expired(deadline) && return (NaN, :no_time)
    σ = _scale(pd.a, pd.s, pd.Q)
    a, s, Q = pd.a ./ σ, pd.s ./ σ, pd.Q ./ σ
    n, m = size(Q)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    @variable(model, -1 <= d[1:n] <= 1)
    @variable(model, e >= 0)
    @variable(model, z[1:m] >= 0)
    sd = sum(s[i] * d[i] for i in 1:n)
    @constraint(model, sd <= e)
    @constraint(model, -sd <= e)
    if m > 0
        Qd = Q' * d
        @constraint(model, Qd .<= z)
        @constraint(model, -Qd .<= z)
    end
    @objective(model, Min, sum(a[i] * d[i] for i in 1:n) + e + sum(z; init = 0.0))
    _set_deadline!(model, deadline) || return (NaN, :no_time)
    counter === nothing || (counter.lp += 1)
    optimize!(model)
    st = termination_status(model)
    st == MOI.OPTIMAL || return (NaN, _status(st))
    # Recompute the objective in the original data at the returned d.
    dv = clamp.(value.(d), -1.0, 1.0)
    val = dot(pd.a, dv) + abs(dot(pd.s, dv)) + sum(abs, pd.Q' * dv; init = 0.0)
    return (val, :ok)
end

"""
    sign_cell_reference(pd; max_active = 16, tol = 1e-9) -> (stationary, best, cells)

Reference test by enumeration. In the sign cell σ ∈ {±1}^|A|, defined by σ_k q_kᵀd ≥ 0, the model
is linear: V(d) = v_σᵀd with v_σ = s + Σ σ_k q_k. Each cell needs one LP:
min τ subject to aᵀd ± v_σᵀd ≤ τ, the cell constraints and ‖d‖∞ ≤ 1. The point is LU d-stationary
iff every cell has optimal τ = 0. Returns the decision (τ ≥ −tol in every cell, on the rescaled
data), the smallest τ in the original scale, and the number of cells. With HiGHS this is a
numerical reference, not an exact-arithmetic certificate. Non-finite data throw. At most 30
active kinks are enumerated, whatever `max_active`, so that the cell count 2^|A| fits in a
machine integer on 32- and 64-bit systems.
"""
function sign_cell_reference(pd::PointData; max_active::Int = 16, tol::Real = 1e-9)
    st, ok, best, cells, detail = _sign_cells(pd; max_active = max_active, tol = tol)
    st == :ok || error(detail)
    return (ok, best, cells)
end

# The enumeration of `sign_cell_reference`, within a budget. `deadline` is an absolute `time()`
# value, each cell LP is capped at `solve_limit` seconds, and `counter`, if given, has its field
# `lp` raised by one for each cell LP started. Returns (status, stationary, best, cells, detail):
#   - :ok, every cell LP ended optimal: the decision, the smallest τ in the original scale, 2^|A|;
#   - :no_time, no cell LP started, or :time_limit, the budget ran out after some started;
#   - :failed, a cell LP ended with another status, described in `detail`.
# Unless :ok, `stationary` is false, `best` is NaN and `cells` counts the cell LPs that ended
# optimal: a partial enumeration decides nothing. Non-finite data and too many kinks throw.
function _sign_cells(pd::PointData; max_active::Int, tol::Real, deadline::Real = Inf,
                     solve_limit::Real = Inf, counter = nothing)
    _finite(pd) || throw(ArgumentError("sign_cell_reference needs finite data"))
    σs = _scale(pd.a, pd.s, pd.Q)
    a, s, Q = pd.a ./ σs, pd.s ./ σs, pd.Q ./ σs
    n, m = size(Q)
    m <= max_active || throw(ArgumentError("|A| = $m exceeds max_active = $max_active"))
    m <= 30 || throw(ArgumentError("|A| = $m: at most 30 kinks can be enumerated"))
    best = 0.0
    for code in 0:(2^m - 1)
        stop = code == 0 ? :no_time : :time_limit
        _expired(deadline) && return (stop, false, NaN, code, "")
        σ = [((code >> (k - 1)) & 1) == 1 ? 1.0 : -1.0 for k in 1:m]
        v = s .+ Q * σ
        model = Model(HiGHS.Optimizer)
        set_silent(model)
        @variable(model, -1 <= d[1:n] <= 1)
        @variable(model, τ)
        ad = sum(a[i] * d[i] for i in 1:n)
        vd = sum(v[i] * d[i] for i in 1:n)
        @constraint(model, ad + vd <= τ)
        @constraint(model, ad - vd <= τ)
        for k in 1:m
            @constraint(model, σ[k] * sum(Q[i, k] * d[i] for i in 1:n) >= 0)
        end
        @objective(model, Min, τ)
        _set_deadline!(model, _solve_deadline(deadline, solve_limit)) ||
            return (stop, false, NaN, code, "")
        counter === nothing || (counter.lp += 1)
        optimize!(model)
        st = termination_status(model)
        st == MOI.TIME_LIMIT && return (:time_limit, false, NaN, code, "")
        st == MOI.OPTIMAL ||
            return (:failed, false, NaN, code, "sign cell $code: solver status $st")
        best = min(best, objective_value(model))
    end
    return (:ok, best >= -tol, σs * best, 2^m, "")
end
