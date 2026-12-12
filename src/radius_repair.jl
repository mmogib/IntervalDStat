# radius_repair.jl — Algorithm 1 of the paper (radius repair) for one interval objective
#
# At x, with a = ∇m(x), b_k = φ_k(x), g_k = ∇φ_k(x) and w_x = Σ r_k|b_k|, the trials are the
# pairs (i, ℓ) with 0 ≤ i ≤ ℓ, taken level by level, ℓ = 0, 1, …, and within a level in the order
# i = 0, 1, …, ℓ (tight band first). Trial (i, ℓ) uses
#   δ_i = 2^{-(i+1)},  θ_i = 1 - δ_i,  τ_ℓ = λ(x) 2^{-ℓ}                     (Section 5.2)
# with λ(x) = ‖a‖²/B by default (Section 5.2), or a constant. A trial
#   1. solves the step LP (Section 5.2): min ‖d‖∞ s.t. aᵀd = -τ, W_x(d) ≤ w_x + θτ;
#   2. if W_x(d⁰) - w_x < -θτ, repairs: first along the aggregate repair ray p_0 (Section 5.2), the
#      projection of a subgradient of W_x at d⁰, whose candidate is tested at once; if it is not
#      accepted, along ±P_a g_k with the repair LP (Section 5.2), keeping the candidate of smallest
#      ‖·‖∞;
#   3. is accepted if B‖d‖² ≤ q(d) = τ - |W_x(d) - w_x|, the smaller of the two modeled
#      decreases (the acceptance test, Section 5.2).
# A level with Bτ_ℓ > ‖a‖² cannot be accepted and is skipped without an LP (Section 5.2). Under
# the default scale no level is skipped.
#
# LP reuse within a level (Section 5.2, the paragraph after Algorithm 1). If the LP solution d⁰ of
# band i leaves the band row slack, W_x(d⁰) - w_x < θ_iτ, then d⁰ solves the LP of every later band
# of the level, and the repair of d⁰ does not depend on the band. The later bands of the level
# reuse d⁰ without an LP: each of its two branches, d⁰ itself and its repair (the aggregate
# candidate, then the single-ray one), is built and tested at most once, and its outcome holds
# for every band that uses it. In floating point the row counts as slack when
# (W_x(d⁰) - w_x)/τ ≤ θ_i - 10⁻⁶. This is one choice of optimal solutions, so the iterates are
# those of the full grid for that choice (no accepted pair or iterate changed in 20
# comparisons).
#
# LP model reuse at a point. The matrix and the objective of the step LP, in the rescaled
# form of `lp_step`, do not depend on θ or τ. So the trials of one outer iteration share one
# model, and only the bounds of the second rows and the right side of the width row change
# between them, which lets the solver start from its previous basis. The model is built again
# when the set of rows left out (see the HiGHS limits below) changes. At a degenerate LP the
# solver may then return another optimal solution than a fresh model would, which is again one
# choice of optimal solutions.
#
# Caps, which the method of the paper does not have (its trial loop is unbounded):
#   - levels ℓ ≤ lmax, by default 64 = 2⌈log₂(1/eps)⌉ + 10 at the default eps = 1e-8. Near the
#     tolerance the target needed is about λ(ρ/N)², so a smaller eps needs a
#     larger lmax. No accepted trial up to lmax gives `:trial_cap`;
#   - bands i ≤ min(ℓ, 52): beyond, 1 - 2^{-(i+1)} rounds to 1 in Float64.
#
# The stopping rule is a floating-point rule: with the ε-relaxed active set, stop when
# min(ρ₊, ρ₋)/‖∇m(x⁰)‖ ≤ eps, or when case (ii) of the LP test of LU d-stationarity (Section 4.1)
# holds exactly with |η| ≥ 1 - eps. The step construction itself uses no activity threshold.
#
# Floating-point safeguards, with the HiGHS input limits. Apart
# from the numerical limitations stated in the last bullet, none changes the method in exact
# arithmetic:
#   - λ(x) is computed as ‖a‖ (‖a‖/B), and the skip test as (τ/‖a‖) B > ‖a‖, so no squared norm
#     underflows. τ_ℓ = λ2^{-ℓ} is computed by `ldexp`. λ and every τ must be positive and finite.
#     B‖d‖² in the acceptance test and the validation is computed by `_curv`, on d and B split
#     into powers of two, so no square of an entry of d underflows or overflows.
#     B is converted to Float64 once, at the start, and refused unless it is positive and finite
#     there, so a B outside the Float64 range cannot turn into 0 or Inf later.
#   - The radius change is computed term by term as |b_k + t_k| - |b_k| (`_dabs`), and the step LP
#     is solved in that form on rescaled variables d = (τ/‖a‖) d̂, so large offsets do not swamp it.
#   - HiGHS refuses the whole LP if a matrix entry has size 10¹⁵ or more
#     (`large_matrix_value`). It treats a lower bound of −10²⁰ or less as −∞ and an upper bound
#     of 10²⁰ or more as +∞, and refuses a lower bound of 10²⁰ or more and an upper bound of
#     −10²⁰ or less (`infinite_bound`). It ignores a matrix entry of size `small_matrix_value` or
#     less, set here to its least allowed value 10⁻¹². So the rows of the step LP for the radius
#     change of φ_k are divided by 2^(e_k)/‖a‖, with 2^(e_k) ≤ max|g_k| < 2^(e_k + 1) (see
#     `lp_step`), and every matrix entry passed is below 2 in size. Rows with r_k = 0 or g_k = 0
#     are left out, since their radius change is 0. `lp_step` converts its data to Float64
#     first, and checks and uses only the converted values.
#   - Every nonzero projected gradient is a repair ray, normalized to unit length. Rays are
#     generated one at a time when a repair is needed, not cached, so memory stays O(K + n). The
#     aggregate ray is normalized too, and projected twice, which lowers the cancellation when
#     the subgradient is nearly parallel to a. A displacement along it that rounds to zero,
#     like any other rejection, passes on to the single rays.
#   - The repair LP is solved exactly by a breakpoint scan.
#   - A candidate that passes B‖d‖² ≤ q is formed as x_new = x + d in floating point, and the
#     actual displacement x_new - x is validated in the original model: finite, nonzero, and
#     max(E₊, E₋) + B‖d‖²/2 ≤ -q/4, with q of the candidate. In exact arithmetic the left side is
#     at most -q/2, so the check never rejects there. If x_new = x the run stops with
#     `:stagnation`, except along the aggregate ray, whose rejections all pass on to the single
#     rays (above). These are ordinary floating-point checks, not a certified inexact version of
#     the convergence theorem (Section 5.3). In particular the bound q ≥ δτ of the acceptance test
#     needs exact LP feasibility: within the LP's tolerances q can fall below δτ, and the
#     acceptance and the validation use the computed q only. Computed endpoint values can stay
#     equal, or rise by one unit in the last place, at a step whose exact decrease is positive.
#   - Deadlines are absolute `time()` values, and `_expired` counts the deadline itself as expired.
#     They are checked before every first-order evaluation, before every solve, before each repair
#     ray and each signed scan, between trials, and before a step is validated. The solver
#     receives the time left just before it starts. A call that started in time may overrun, and
#     its result is used, but no new one starts after the deadline. The endpoint evaluations for
#     reporting are outside the budget.
#   - The bounds −2|b_k|/(τσ_k) of the second rows are at most 0, and the right side θ/2^E of
#     the width row is at least 0, since θ ≥ 0 is required (see `lp_step`). One of size 10²⁰ or
#     more, or one that overflows, is left out, which is what HiGHS does with it. For the bound of
#     the second row of φ_k this keeps only the linear piece of |b_k + g_kᵀd| − |b_k|, which
#     agrees with it at every step that does not cross that kink. For the width row it drops the
#     row. A bound or right side that underflows becomes a subnormal number or 0. HiGHS also
#     ignores a computed width weight r_kσ_k/2^E of size 10⁻¹² or less, and a computed entry of
#     a/‖a‖ of size 10⁻¹² or less. Entries of ĝ_k = g_k/2^(e_k) of size 10⁻¹² or less are set to
#     zero likewise. These are numerical limitations for data far out of scale, not part of the
#     exact reformulation. The width F, the acceptance test and the validation after the LP use
#     the original model, so a step that the LP gets wrong is rejected, or else passes the
#     validation.

const RADIUS_REPAIR_VERSION  = "3.0.2"   # 3.0.2: a small residual of the stopping test is
                                         # refined (`_min_residual`), the steps unchanged.
                                         # 3.0.1: an overflowing aggregate sum falls back, and
                                         # no aggregate scan starts after the deadline.
                                         # 3.0.0: the aggregate repair ray, one LP model per
                                         # point. 2.0.2: B checked in Float64.
                                         # 2.0.1: B‖d‖² with scaling. 2.0.0: trials (i, ℓ),
                                         # acceptance by q, LP reuse.
const RADIUS_REPAIR_DEFAULTS = (eps_act = 1e-6, lmax = 64, lambda_const = 0.0)

const _LP_INF = 1e20    # HiGHS's infinite_bound: a bound or right side of this size is infinite
const _BAND_MAX = 52    # bands i ≤ 52: beyond, 1 - 2^{-(i+1)} rounds to 1 in Float64
const _REUSE_SLACK = 1e-6   # the band row counts as slack when (W_x(d⁰) - w_x)/τ ≤ θ - this

"""
    RRCounters

Work counters of one run: backend LP solves, backend QP solves, analytic repair scans, and
subproblems that failed or did not validate. One ρ₊ can take several QP solves (`_min_residual`),
and all count in `qp`. A first attempt that hands over to the second is not a failure.
"""
mutable struct RRCounters
    lp::Int
    qp::Int
    scan::Int
    fail::Int
    hipo::Int             # the QP solves started by the fallback solver, included in `qp`
end
RRCounters() = RRCounters(0, 0, 0, 0, 0)

"""
    _LPCache()

The step LP of one point, shared by its trials: the data of its rows, the model with
the set of rows it holds, and `builds`, the number of models built.
"""
mutable struct _LPCache
    rows::Any
    lp::Any
    builds::Int
end
_LPCache() = _LPCache(nothing, nothing, 0)

# |b + t| - |b|, computed without cancellation when b + t keeps the sign of b.
@inline function _dabs(b::Real, t::Real)
    b > 0 && b + t >= 0 && return t
    b < 0 && b + t <= 0 && return -t
    return abs(b + t) - abs(b)
end

# W_x(d) - w_x = Σ r_k (|b_k + (Jd)_k| - |b_k|).
_dW(b, Jd, r) = sum(r[k] * _dabs(b[k], Jd[k]) for k in eachindex(b); init = 0.0)

# ============================================================================
# Subproblems
# ============================================================================

"""
    lp_step(a, b, J, r, θ, τ; deadline = Inf) -> (d⁰, status)

The step LP in an equivalent rescaled form. The data, all real, are first converted to Float64,
and the checks and the LP use the converted values: a value out of the Float64 range becomes
±Inf, 0 or a subnormal number there. With d = (τ/‖a‖) d̂ it reads: min ‖d̂‖∞ subject to
(a/‖a‖)ᵀd̂ = −1 and Σ_k r_k (|b_k + g_kᵀd| − |b_k|)/τ ≤ θ. Only the rows with r_k > 0 and
g_k ≠ 0 enter the sum. Row k is divided by σ_k = 2^(e_k)/‖a‖, with
2^(e_k) ≤ max|g_k| < 2^(e_k + 1). With ĝ_k = g_k/2^(e_k) and s_k = sign(b_k) (+1 at 0), its term
is σ_k y_k with y_k ≥ s_k ĝ_kᵀd̂ and y_k ≥ −2|b_k|/(τσ_k) − s_k ĝ_kᵀd̂. The width row
Σ_k r_k σ_k y_k ≤ θ is divided by 2^E, with 2^E ≤ max_k r_k σ_k < 2^(E + 1), as computed. A bound
or right side of size 10²⁰ or more, or one that overflows, is left out (see the header). `status`
is `:ok`, `:infeasible`, `:invalid_data` (after the conversion: a = 0, τ not positive and finite,
θ or some r_k negative, or non-finite a, b, J, r or θ), `:no_time` (no solve started),
`:time_limit`, or another solver status. With `:ok`, d⁰ = (τ/‖a‖) d̂ is formed in floating point
and may overflow. `_rr_trials` checks every step in the original model. `deadline` is an absolute
`time()` value.

With `cache = _LPCache()`, calls on the same a, b, J and r share one model, and only the right
sides that depend on θ and τ change (see the header). The caller must not change the data
between such calls.
"""
lp_step(a::AbstractVector{<:Real}, b::AbstractVector{<:Real}, J::AbstractMatrix{<:Real},
        r::AbstractVector{<:Real}, θ::Real, τ::Real; deadline::Real = Inf,
        cache::Union{Nothing,_LPCache} = nothing) =
    _lp_step(Vector{Float64}(a), Vector{Float64}(b), _float64_matrix(J), Vector{Float64}(r),
             Float64(θ), Float64(τ), deadline, cache)

# The data of the step LP that depend on neither θ nor τ: the rows with r_k > 0 and g_k ≠ 0, their
# exponents e_k, their signs, the scaled width weights ŵ with their exponent E, a/‖a‖, and the
# scaled rows ĝ_k (entries of size 10⁻¹² or less set to 0).
function _lp_rows(a, b, J, r, na)
    Jt = _transpose(J)
    keep, e, fw, ew = Int[], Int[], Float64[], Int[]
    for k in eachindex(b)
        r[k] > 0 || continue
        mg = _maxabs(_col(Jt, k))
        mg > 0 || continue
        ek = exponent(mg)
        f, ef = _split_prodquot(r[k], 1.0, na)                 # r_k/‖a‖ = f·2^ef
        push!(keep, k)
        push!(e, ek)
        push!(fw, f)
        push!(ew, ef + ek)
    end
    m = length(keep)
    E = m > 0 ? maximum(exponent(fw[j]) + ew[j] for j in 1:m) : 0
    ŵ = [ldexp(fw[j], ew[j] - E) for j in 1:m]              # r_k σ_k/2^E, the largest in [1, 2)
    s = [b[k] >= 0 ? 1.0 : -1.0 for k in keep]
    Ĝ = m > 0 ? first(_scaled_rows(J, keep, e)) : nothing
    return (â = a ./ na, keep = keep, e = e, ŵ = ŵ, E = E, s = s, Ĝ = Ĝ)
end

# The model of the step LP with the second rows `inc` and the width row if `winc`, at the right
# sides lo and θ̂.
function _lp_build(R0, n, lo, θ̂, inc, winc)
    m = length(R0.keep)
    model = Model(HiGHS.Optimizer)
    set_silent(model)
    set_attribute(model, "small_matrix_value", _QP_SMALL)    # 10⁻¹², defined in prox_linear.jl
    @variable(model, dh[1:n])
    @variable(model, y[1:m])
    @variable(model, R)
    @constraint(model, sum(R0.â[i] * dh[i] for i in 1:n) == -1)
    lower = Vector{Any}(nothing, m)
    width = nothing
    if m > 0
        Gd = R0.Ĝ * dh
        @constraint(model, y .- R0.s .* Gd .>= 0)
        for j in 1:m
            inc[j] && (lower[j] = @constraint(model, y[j] + R0.s[j] * Gd[j] >= lo[j]))
        end
        winc && (width = @constraint(model, sum(R0.ŵ[j] * y[j] for j in 1:m) <= θ̂))
    end
    @constraint(model, dh .<= R)
    @constraint(model, -R .<= dh)
    @objective(model, Min, R)
    return (model = model, dh = dh, lower = lower, width = width, inc = inc, winc = winc)
end

# The body of `lp_step`, on the data converted to Float64.
function _lp_step(a::Vector{Float64}, b::Vector{Float64},
                  J::Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}}, r::Vector{Float64},
                  θ::Float64, τ::Float64, deadline::Real, cache::Union{Nothing,_LPCache} = nothing)
    n = length(a)
    na = norm(a)
    (na > 0 && isfinite(na) && τ > 0 && isfinite(τ) && isfinite(θ) && θ >= 0 &&
     all(isfinite, b) && _allfinite(J) && all(isfinite, r) && all(>=(0), r)) ||
        return (zeros(n), :invalid_data)
    R0 = cache === nothing || cache.rows === nothing ? _lp_rows(a, b, J, r, na) : cache.rows
    cache === nothing || (cache.rows = R0)
    m = length(R0.keep)
    θ̂ = ldexp(θ, -R0.E)
    # The bounds −2|b_k|/(τσ_k) = −2|b_k|‖a‖/(τ 2^(e_k)), which may overflow to −Inf.
    lo = [-_scaled_prodquot(abs(b[R0.keep[j]]), na, τ, 1 - R0.e[j]) for j in 1:m]
    inc = [abs(l) < _LP_INF for l in lo]            # a bound of size 10²⁰ or more is left out
    winc = m > 0 && θ̂ < _LP_INF
    _expired(deadline) && return (zeros(n), :no_time)
    P = cache === nothing ? nothing : cache.lp
    if P === nothing || P.inc != inc || P.winc != winc
        P = _lp_build(R0, n, lo, θ̂, inc, winc)
        if cache !== nothing
            cache.lp = P
            cache.builds += 1
        end
    else
        for j in 1:m
            inc[j] && set_normalized_rhs(P.lower[j], lo[j])
        end
        winc && set_normalized_rhs(P.width, θ̂)
    end
    _set_deadline!(P.model, deadline) || return (zeros(n), :no_time)
    optimize!(P.model)
    st = termination_status(P.model)
    st == MOI.OPTIMAL && return ((τ / na) .* value.(P.dh), :ok)
    st == MOI.INFEASIBLE && return (zeros(n), :infeasible)
    return (zeros(n), _status(st))
end

# The breakpoint scan of the repair LP, with the base b + Jd⁰ and F = G(0) precomputed and a
# reusable breakpoint buffer.
function _lp_repair!(bps::Vector{Tuple{Float64,Float64}}, base::AbstractVector, F::Real,
                     slope::AbstractVector, r::AbstractVector)
    F <= 0 || return (NaN, :infeasible)
    empty!(bps)
    # Right derivative of G at 0, and the breakpoints in (0, ∞). Crossing a breakpoint raises the
    # slope by 2 r_k |slope_k|.
    σ = 0.0
    for k in eachindex(base)
        slope[k] == 0 && continue
        sgn = base[k] != 0 ? sign(base[k]) : sign(slope[k])
        σ += r[k] * slope[k] * sgn
        tb = -base[k] / slope[k]
        tb > 0 && push!(bps, (tb, 2 * r[k] * abs(slope[k])))
    end
    sort!(bps; by = first)
    tprev = 0.0
    for (tb, jump) in bps
        Fb = F + σ * (tb - tprev)
        Fb > 0 && return (tprev - F / σ, :ok)
        F, tprev = Fb, tb
        σ += jump
    end
    σ > 0 || return (Inf, :unbounded)
    return (tprev - F / σ, :ok)
end

"""
    lp_repair(b, Jd0, slope, r) -> (T, status)

The repair LP: the largest t ≥ 0 with G(t) = Σ_k r_k (|b_k + (Jd⁰)_k + t slope_k| − |b_k|) ≤ 0,
that is W_x(d⁰ + t v) ≤ w_x with `slope = J v`. G is convex and piecewise linear, so the LP is
solved exactly by scanning its breakpoints in increasing order, in O(K log K) operations.
Returns `(T, :ok)`, `(NaN, :infeasible)` if G(0) > 0, or `(Inf, :unbounded)`.
"""
lp_repair(b::AbstractVector, Jd0::AbstractVector, slope::AbstractVector, r::AbstractVector) =
    _lp_repair!(Tuple{Float64,Float64}[], b .+ Jd0, _dW(b, Jd0, r), slope, r)

# The unit repair ray v_k = P_a g_k / ‖P_a g_k‖, or `nothing` if P_a g_k = 0. `a2` is a scaled
# by a power of two (`_pow2`), and g_k is scaled the same way, which leaves the ray unchanged.
function _repair_ray(a2, Jt, k)
    g2 = _pow2(_col(Jt, k))
    p = g2 .- (dot(a2, g2) / dot(a2, a2)) .* a2
    np = norm(p)
    np > 0 || return nothing
    return p ./ np
end

# The unit aggregate ray v = p_0/‖p_0‖ of Section 5.2, with p_0 = P_a z, z = Σ_k r_k σ_k g_k
# and σ_k = sign(b_k + g_kᵀd⁰) (sign 0 = 0), or `nothing` if p_0 = 0 or is not finite. z is a
# subgradient of W_x at d⁰. It is scaled by a power of two like the single rays, and projected
# twice (see the header). `base = b + Jd⁰`.
function _aggregate_ray(a2, J, r, base)
    z = J' * (r .* sign.(base))
    all(isfinite, z) || return nothing    # before `_pow2`, which throws on Inf
    z = _pow2(z)
    p = z .- (dot(a2, z) / dot(a2, a2)) .* a2
    p .-= (dot(a2, p) / dot(a2, a2)) .* a2
    np = norm(p)
    (np > 0 && isfinite(np)) || return nothing
    return p ./ np
end

# The repair of one trial: among d⁰ ± T v over the unit rays v of `_repair_ray`, with T from the
# repair LP, the candidate of smallest ‖·‖∞. `base = b + Jd⁰` and `F = G(0)`. `expired()` is
# called before each ray and before each signed scan. Returns (status, d) with status `:ok`,
# `:none` (no candidate) or `:time_limit`.
function _repair_candidate(d0, base, F, a2, J, Jt, r, cnt::RRCounters,
                           bps::Vector{Tuple{Float64,Float64}}, slope::AbstractVector, expired)
    best, bestnorm = nothing, Inf
    for k in 1:size(J, 1)
        expired() && return (:time_limit, d0)
        v = _repair_ray(a2, Jt, k)
        v === nothing && continue
        Jv = J * v
        for sgn in (1.0, -1.0)
            expired() && return (:time_limit, d0)
            slope .= sgn .* Jv
            T, stB = _lp_repair!(bps, base, F, slope, r)
            cnt.scan += 1
            if stB != :ok
                cnt.fail += 1
                continue
            end
            dv = d0 .+ (sgn * T) .* v
            nv = norm(dv, Inf)
            if nv < bestnorm
                best, bestnorm = dv, nv
            end
        end
    end
    best === nothing && return (:none, d0)
    return (:ok, best)
end

# B‖d‖₂², with d and B split into powers of two before anything is squared or multiplied, so
# that only a true overflow or underflow of the result is lost (B dot(d, d) can underflow or
# overflow in dot(d, d) alone). A non-finite d gives Inf. B is the Float64 value checked by
# `radius_repair` (a conversion here would lose the range of a BigFloat B).
function _curv(B::Float64, d::AbstractVector)
    all(isfinite, d) || return Inf
    m = maximum(abs, d; init = 0.0)
    m == 0 && return 0.0
    e = exponent(m)
    s2 = sum(di -> abs2(ldexp(Float64(di), -e)), d)    # ‖d‖²/4^e, in [1, 4n)
    fB, eB = frexp(B)                                  # B = fB 2^eB with fB in [1/2, 1)
    return ldexp(fB * s2, eB + 2e)
end

# Validation of a displacement in the original model, with q the smaller modeled decrease of the
# candidate. In exact arithmetic max(E₊, E₋) = -q and B‖d‖² ≤ q, so the left side is at most -q/2.
function _validate_step(a, b, J, r, B, d, q)
    (all(isfinite, d) && any(!iszero, d)) || return false
    Emax = dot(a, d) + abs(_dW(b, J * d, r))
    return Emax + _curv(B, d) / 2 <= -q / 4
end

# The position ℓ(ℓ+1)/2 + i of the pair (i, ℓ) in the trial order, stored as `trial_j`.
_trial_index(i::Integer, ℓ::Integer) = (ℓ * (ℓ + 1)) ÷ 2 + i

"""
    trial_pair(t) -> (i, ℓ)

The pair (band i, level ℓ) of the radius-repair trial with index t = ℓ(ℓ+1)/2 + i, the
`trial_j` recorded in the history of `radius_repair`.
"""
function trial_pair(t::Integer)
    t >= 0 || throw(ArgumentError("need t ≥ 0"))
    T = BigInt(t)                      # 8t + 1 overflows Int for t ≥ 2⁶⁰
    ℓ = (isqrt(8 * T + 1) - 1) ÷ 2
    return (oftype(t, T - _trial_index(0, ℓ)), oftype(t, ℓ))
end

# The test of one candidate d with radius change F at target τ: B‖d‖² ≤ q, then x + d is formed
# and its displacement validated. Returns (outcome, x_new), with outcome :accepted, :reject,
# :stagnation or :time_limit.
function _rr_test(x, a, b, J, r, B, d, F, τ, cnt::RRCounters, deadline)
    _expired(deadline) && return (:time_limit, x)
    q = τ - abs(F)
    (q > 0 && isfinite(q) && _curv(B, d) <= q) || return (:reject, x)
    xn = x .+ d
    if all(isfinite, xn)
        dact = xn .- x
        all(iszero, dact) && return (:stagnation, x)
        _validate_step(a, b, J, r, B, dact, q) && return (:accepted, xn)
    end
    cnt.fail += 1
    return (:reject, x)
end

# The candidates built from the LP solution d0 of target τ, with base = b + Jd⁰ and F0 the radius
# change of d0. If `repaired`, the candidate along the aggregate ray is tested first, and if it is
# not accepted, for whatever reason, the candidate of the single rays; else d0 itself. The outcome
# does not depend on the band. Returns (outcome, x_new), with outcome :accepted, :reject,
# :stagnation or :time_limit.
function _rr_candidate(x, a, b, J, Jt, r, B, a2, d0, base, F0, τ, repaired, cnt::RRCounters,
                       bps, slope, deadline)
    repaired || return _rr_test(x, a, b, J, r, B, d0, F0, τ, cnt, deadline)
    _expired(deadline) && return (:time_limit, x)
    v = _aggregate_ray(a2, J, r, base)
    if v !== nothing
        slope .= J * v
        _expired(deadline) && return (:time_limit, x)  # no scan starts after it
        T, stB = _lp_repair!(bps, base, F0, slope, r)
        cnt.scan += 1
        if stB == :ok
            d = d0 .+ T .* v
            out = _rr_test(x, a, b, J, r, B, d, _dW(b, J * d, r), τ, cnt, deadline)
            out[1] in (:accepted, :time_limit) && return out
        else
            cnt.fail += 1
        end
    end
    stR, d = _repair_candidate(d0, base, F0, a2, J, Jt, r, cnt, bps, slope,
                               () -> _expired(deadline))
    stR == :time_limit && return (:time_limit, x)
    stR == :none && return (:reject, x)
    return _rr_test(x, a, b, J, r, B, d, _dW(b, J * d, r), τ, cnt, deadline)
end

# One outer iteration's trial loop from x. Returns (outcome, x_new, t, repaired), with outcome
# :accepted, :trial_cap, :time_limit or :stagnation, and t the trial index (`trial_pair`). Only
# :accepted changes the point.
function _rr_trials(x, a, b, J, Jt, r, B, λ, lmax, cnt::RRCounters, deadline::Float64)
    K = length(b)
    na = norm(a)
    a2 = _pow2(a)
    bps = Tuple{Float64,Float64}[]
    slope = zeros(K)
    lpc = _LPCache()                              # one LP model for the trials at x
    for ℓ in 0:lmax
        _expired(deadline) && return (:time_limit, x, -1, false)
        τ = ldexp(λ, -ℓ)
        if !(τ > 0 && isfinite(τ))
            cnt.fail += 1
            break
        end
        (τ / na) * B > na && continue               # Bτ > ‖a‖²: cannot pass B‖d‖² ≤ q ≤ τ
        # LP reuse: once the band row is slack at d0, d0 solves the LP of every later band of
        # this level, and each of its two branches, d0 and its repair, is tested at most once.
        reuse, rej_raw, rej_rep = false, false, false
        d0, base, F0 = Float64[], Float64[], NaN
        for i in 0:min(ℓ, _BAND_MAX)
            _expired(deadline) && return (:time_limit, x, -1, false)
            δ = 2.0^(-(i + 1))
            θ = 1 - δ
            if !reuse
                d0, st = lp_step(a, b, J, r, θ, τ; deadline = deadline, cache = lpc)
                st == :no_time && return (:time_limit, x, -1, false)
                st == :invalid_data || (cnt.lp += 1)
                st == :time_limit && return (:time_limit, x, -1, false)
                if st != :ok
                    st == :infeasible || (cnt.fail += 1)
                    continue
                end
                Jd0 = J * d0
                base = b .+ Jd0
                F0 = _dW(b, Jd0, r)
                rej_raw, rej_rep = false, false
                reuse = F0 / τ <= θ - _REUSE_SLACK
            end
            repaired = F0 < -θ * τ
            (repaired ? rej_rep : rej_raw) && continue  # same candidate, already rejected
            outcome, xn = _rr_candidate(x, a, b, J, Jt, r, B, a2, d0, base, F0, τ, repaired,
                                        cnt, bps, slope, deadline)
            outcome == :time_limit && return (:time_limit, x, -1, false)
            t = _trial_index(i, ℓ)
            outcome == :stagnation && return (:stagnation, x, t, repaired)
            outcome == :accepted && return (:accepted, xn, t, repaired)
            repaired ? (rej_rep = true) : (rej_raw = true)
            # Under reuse, every later band of the level uses d0 itself, which was just rejected.
            (reuse && !repaired) && break
        end
    end
    return (:trial_cap, x, -1, false)
end

# ============================================================================
# Stopping test
# ============================================================================

"""
    stop_test(a, b, J, r, B, N; eps, eps_act, cnt = RRCounters(), Jt, deadline = Inf)
        -> (outcome, value)

The run-time stopping rule. `outcome` is
- `:passed`: `value ≤ eps`, or case (ii) of the LP test of LU d-stationarity (Section 4.1) holds
  exactly with |η| ≥ 1 − eps;
- `:continue`;
- `:invalid`: non-finite or out-of-range data (a, b, J, r, B, N, the activity scale ‖a‖/B, or the
  derived s and Q), never a pass;
- `:time_limit`: the deadline (an absolute `time()` value) passed before the residual QP finished.

ρ₋ is computed first, in closed form, and the QP for ρ₊ only when ρ₋/N > eps. So `value` is the
smaller of the normalized residuals actually computed, ρ₋/N and, when computed, ρ₊/N. It is an
upper bound on min(ρ₊, ρ₋)/N. When both residuals are evaluated, it is the smaller of the two
computed values. Equality with the mathematical minimum requires exact minimization and
evaluation. A failed QP never counts as a pass.
"""
function stop_test(a, b, J, r, B, N; eps::Real, eps_act::Real, cnt::RRCounters = RRCounters(),
                   Jt = _transpose(J), deadline::Real = Inf)
    (isfinite(N) && N >= 0 && isfinite(B) && B > 0 && all(isfinite, a) && all(isfinite, b) &&
     _allfinite(J) && all(isfinite, r) && all(>=(0), r)) || return (:invalid, NaN)
    N == 0 && return (:passed, 0.0)                  # ∇m(x⁰) = 0: case (i) at the start
    ℓ = norm(a) / B
    isfinite(ℓ) || return (:invalid, NaN)
    pd = point_data(a, b, J, r, near_active(b, J, eps_act, ℓ; Jt = Jt); Jt = Jt)
    _finite(pd) || return (:invalid, NaN)
    ρm = rho_minus(pd)
    isnan(ρm) && return (:invalid, NaN)
    value = ρm / N
    value <= eps && return (:passed, value)
    if size(pd.Q, 2) > 0
        _expired(deadline) && return (:time_limit, value)
        ρp, stp = rho_plus(pd; deadline = deadline, counter = cnt)   # counts each solve started
        stp == :no_time && return (:time_limit, value)
        stp == :time_limit && return (:time_limit, value)
        if stp == :ok && !isnan(ρp)
            value = min(value, ρp / N)
        else
            cnt.fail += 1
        end
    else
        ρp, _ = rho_plus(pd)                         # closed form, no solver
        isnan(ρp) || (value = min(value, ρp / N))
    end
    value <= eps && return (:passed, value)
    η = collinear_eta(pd)
    (η !== nothing && abs(η) >= 1 - eps) && return (:passed, value)
    return (:continue, value)
end

# ============================================================================
# The method
# ============================================================================

"""
    radius_repair(p, x0; B, eps = 1e-8, maxiter = 1000, eps_act = 1e-6, lmax = 64,
                  lambda_const = 0.0, time_limit = Inf, track = false, callback = nothing)
        -> SolverResult

Algorithm 1 of the paper on problem `p` from `x0`, with the curvature constant `B` of
assumption (c) of the method (Section 5), converted to Float64 at the start and refused unless it
is positive and finite after conversion. `lambda_const = 0` selects the default scale
λ(x) = ‖∇m(x)‖²/B, and a positive value selects the constant rule λ ≡ lambda_const. `lmax ≥ 0`
caps the trial level (see the file header). `time_limit` is in seconds.

Flags:
- `:passed`: the stopping rule is met;
- `:trial_cap`: no trial accepted up to level `lmax`;
- `:numerical_failure`: non-finite data, a scale λ that is not positive and finite, or no trial
  accepted while some subproblem failed or did not validate;
- `:stagnation`: an accepted step rounds to no change of the point in floating point;
- `:maxiter`, `:time_limit`.

`stop_value` is the value of the last stopping test (see `stop_test`): an upper bound on
min(ρ₊, ρ₋)/‖∇m(x⁰)‖ there.

The method uses no function values, so `f_evals = 0`. The endpoints in the result and the history
are evaluated for reporting only. With `track = true` their cost is included in `cpu_time`. The
`trial_j` of a history record is the index ℓ(ℓ+1)/2 + i of the accepted pair (i, ℓ), which
`trial_pair` decodes.

Budget: no first-order evaluation, LP, QP, repair ray or scan starts once `time_limit` has
elapsed, and a zero budget starts none. One that started before may finish, and its result is
used. The endpoint evaluations for reporting are outside the budget: the final pair is always
computed.
"""
function radius_repair(p::IntervalCoefficientProblem, x0::AbstractVector;
                       B::Real, eps::Real = 1e-8, maxiter::Int = 1000,
                       eps_act::Real = RADIUS_REPAIR_DEFAULTS.eps_act,
                       lmax::Integer = RADIUS_REPAIR_DEFAULTS.lmax,
                       lambda_const::Real = RADIUS_REPAIR_DEFAULTS.lambda_const,
                       time_limit::Real = Inf, track::Bool = false, callback = nothing)
    Bf = Float64(B)          # converted once, then checked and used as converted
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    lmax >= 0 || throw(ArgumentError("need lmax ≥ 0"))
    t0, c0 = time(), time_ns()                       # the deadline, and the measured time
    deadline = isfinite(time_limit) ? t0 + time_limit : Inf
    x = Vector{Float64}(x0)
    history = IterRecord[]
    cnt = RRCounters()
    grad_evals, k = 0, 0
    flag, value = :maxiter, NaN
    N = NaN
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
        k == 0 && (N = norm(a))
        Jt = _transpose(J)
        outcome, value = stop_test(a, b, J, p.r, Bf, N; eps = eps, eps_act = eps_act, cnt = cnt,
                                   Jt = Jt, deadline = deadline)
        if outcome == :passed
            flag = :passed
            break
        elseif outcome == :invalid
            flag = :numerical_failure
            break
        elseif outcome == :time_limit
            flag = :time_limit
            break
        end
        if k >= maxiter
            flag = :maxiter
            break
        end
        if _expired(deadline)
            flag = :time_limit
            break
        end
        na = norm(a)
        λ = lambda_const > 0 ? Float64(lambda_const) : na * (na / Bf)
        if !(λ > 0 && isfinite(λ))
            flag = :numerical_failure
            break
        end
        fails_before = cnt.fail
        outcome, xnew, j, repaired = _rr_trials(x, a, b, J, Jt, p.r, Bf, λ, Int(lmax), cnt,
                                                deadline)
        if outcome == :time_limit
            flag = :time_limit
            break
        elseif outcome == :stagnation
            flag = :stagnation
            break
        elseif outcome == :trial_cap
            flag = cnt.fail > fails_before ? :numerical_failure : :trial_cap
            break
        end
        x = xnew
        k += 1
        if track
            fl, fu = endpoints(p, x)
            push!(history, IterRecord(k, 0, elapsed_since(c0), fl, fu, j, repaired,
                                      cnt.lp, cnt.qp, cnt.scan, copy(x)))
        end
        callback === nothing || callback(k, value, maxiter)
    end
    fl, fu = endpoints(p, x)
    return make_result(converged = flag == :passed, iterations = k, f_evals = 0,
                       cpu_time = elapsed_since(c0), x = x, flag = flag, history = history,
                       f_lower = fl, f_upper = fu, grad_evals = grad_evals,
                       lp_calls = cnt.lp, qp_calls = cnt.qp, scan_calls = cnt.scan,
                       solver_failures = cnt.fail, stop_value = value, qp_fallbacks = cnt.hipo)
end
