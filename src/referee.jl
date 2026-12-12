# referee.jl — the common referee: offline checks at the final point of any method
#
# Every method keeps its own stopping rule. Afterwards its final point x̂ is judged by the same
# checks, computed from first-order data at x̂, the start x⁰ and the problem constant B.
#
# Per activity level ε, with A_ε = {k : |φ_k(x̂)| ≤ ε ℓ ‖∇φ_k(x̂)‖₂} and ℓ = ‖∇m(x̂)‖₂/B (ε = 0 is
# the exact test φ_k(x̂) = 0, as in `near_active`):
#   - ρ₋ and ρ₊ divided by N = ‖∇m(x⁰)‖₂, and the pass decision of the stopping rule;
#   - the case of the LP test of LU d-stationarity (Section 4.1) and the margin ϖ_ε;
#   - |A_ε| and the numerical rank of the near-active gradients;
#   - the Clarke residual;
#   - the non-stationarity LP, with the kinks of A_ε charged as sign-unknown;
#   - the sign-cell reference, when |A_ε| is small.
# Once per run:
#   - LU improvement over the start: f₋(x̂) − f₋(x⁰), f₊(x̂) − f₊(x⁰), a dominance flag, and the
#     largest rise of f₋ along the run;
#   - optionally, when the caller knows that f₊ is κ-strongly convex (the ranking application),
#     the distance bound dist(0, ∂f₊(x̂))/κ;
#   - the referee time, apart from the solve time, the number of solves, and whether the budget
#     sufficed.
#
# Budget. One call has one deadline, and each solve
# has its own cap within it, so that no solve can take the whole budget. The work runs in order of
# priority, the quantities that need no solver first and the sign cells last, and levels with the
# same active set share one evaluation. A quantity the budget did not reach has status `:no_time`
# or `:time_limit`. It is neither a pass nor a failure, and the report is marked incomplete.
#
# Labels for tables: values at ε > 0 describe the enlarged model in which the kinks of A_ε are
# treated as active. Every value comes from floating-point data and floating-point solvers. None is
# a certificate in exact arithmetic.

const REFEREE_VERSION  = "1.4.0"         # 1.4.0: small residuals refined (`_min_residual`).
                                         # 1.3.0: the rises of f₊. 1.2.0: time limits, reuse of
                                         # identical levels.
                                         # 1.1.2: residual QPs by active set, then HiPO.
const REFEREE_DEFAULTS = (eps_list = (0.0, 1e-6, 1e-4, 1e-2), tol = 1e-8, max_cells = 10,
                          max_entries = 4_000_000, time_limit = 30.0, solve_limit = 5.0)
const _MAX_CELLS_CAP = 20            # at most 2^20 sign-cell LPs per level
const _CELL_TOL = 1e-9               # the tolerance of the sign-cell decision
const _BUDGET_STATUSES = (:no_time, :time_limit)    # a quantity that the budget did not reach

# ============================================================================
# Types
# ============================================================================

"""
    RefereeLevel

The checks at one activity level `eps`. Residuals and LP values are divided by the report's
`scale`, so they are invariant under the rescalings of the remark on the scale rule
(Section 5.3).
- `nactive`: |A_ε|, or −1 when the data at x̂ do not allow the classification.
- `rank`: the numerical rank of the gradients ∇φ_k(x̂), k ∈ A_ε, each scaled to unit length, with
  relative tolerance max(rows, n)·eps(). It is −1 when the level was not evaluated.
- `rho_minus`, `rho_plus`: ρ₋/scale and ρ₊/scale. `rho_plus_status` is the status of the QP.
- `lp_case`, `margin`, `lp_status`: the LP test of LU d-stationarity (`lp_test`, exact
  collinearity only).
- `passed`: the pass decision of the stopping rule at tolerance `tol`. Either
  min(ρ₋, ρ₊)/scale ≤ tol, where ρ₊ counts only with a clean status, or case (ii) holds exactly
  with |η| ≥ 1 − tol. Non-finite data never pass.
- `clarke`, `clarke_status`: the Clarke residual divided by scale.
- `nonstat`, `nonstat_status`: the value, divided by scale, of
  min aᵀd + |sᵀd| + Σ_{k∈A_ε} |q_kᵀd| over ‖d‖∞ ≤ 1 (`nonstat_value`). A negative value says that
  some such d lowers both endpoints to first order whatever the activity and the signs of the
  kinks of A_ε, so x̂ is not LU d-stationary. That is rigorous only with exact data. The LP is
  conservative: it can be nonnegative at a point that is not LU d-stationary.
- `cell_decision`: 1 stationary, 0 not, −1 not decided. `cell_value` is the smallest cell value
  divided by scale. `cell_status` is `:ok`, `:skipped` (|A_ε| > max_cells), `:failed` (a cell
  LP did not end optimal), or a budget status.

The budget statuses `:no_time` (no solve started) and `:time_limit` (the solve, or the sign-cell
enumeration, was cut) come with the value NaN, and with `cell_decision = −1` for the cells.

Two kinds of level are not evaluated, and never pass:
- every status `:invalid`: the data at x̂ (∇m, φ or the Jacobian) are not finite, or ε > 0 and
  the activity scale ℓ is not finite, or the derived s or Q are not finite;
- every status `:too_large`: the dense data would exceed `max_entries` entries.
"""
struct RefereeLevel
    eps::Float64
    nactive::Int
    rank::Int
    rho_minus::Float64
    rho_plus::Float64
    rho_plus_status::Symbol
    lp_case::Symbol
    margin::Float64
    lp_status::Symbol
    passed::Bool
    clarke::Float64
    clarke_status::Symbol
    nonstat::Float64
    nonstat_status::Symbol
    cell_decision::Int
    cell_value::Float64
    cell_status::Symbol
end

"""
    RefereeReport

The referee's report on one run.
- `version`: `REFEREE_VERSION`. `tol`, `kappa` (NaN if not given), `max_cells`, `time_limit`
  and `solve_limit` (Inf for none) are the settings used.
- `N`: ‖∇m(x⁰)‖₂. `scale` is N when N > 0, and 1 otherwise, in which case the values are not
  normalized.
- `levels`: one `RefereeLevel` per ε, in the order given.
- `f_lower`, `f_upper`: f₋(x̂) and f₊(x̂), evaluated by the referee.
- `df_lower`, `df_upper`: f₋(x̂) − f₋(x⁰) and f₊(x̂) − f₊(x⁰).
- `lu_improves`: f₋(x̂) ≤ f₋(x⁰) and f₊(x̂) ≤ f₊(x⁰), with one of them strict.
- `rise_lower_step`: the largest increase of f₋ from one iterate to the next, along
  x⁰, x¹, …, x̂. `rise_lower_start`: the largest f₋(x^k) − f₋(x⁰) along the same sequence. Both
  are at least 0, and NaN when the run made iterations but kept no history.
- `rise_upper_step`, `rise_upper_start`: the same for f₊.
- `dist_bound`, `dist_status`: dist(0, ∂f₊(x̂))/κ with the exact active set, or NaN and
  `:not_requested` without κ, or NaN and `:invalid` when the data at x̂ are not finite, or NaN and
  a budget status. Valid only when f₊ is κ-strongly convex.
- `time`: the referee's wall-clock time in seconds.
- `solves`: the LP and QP solves started.
- `complete`: no quantity of the report has a budget status (`:no_time`, `:time_limit`).
"""
struct RefereeReport
    version::String
    tol::Float64
    kappa::Float64
    max_cells::Int
    time_limit::Float64
    solve_limit::Float64
    N::Float64
    scale::Float64
    levels::Vector{RefereeLevel}
    f_lower::Float64
    f_upper::Float64
    df_lower::Float64
    df_upper::Float64
    lu_improves::Bool
    rise_lower_step::Float64
    rise_lower_start::Float64
    rise_upper_step::Float64
    rise_upper_start::Float64
    dist_bound::Float64
    dist_status::Symbol
    time::Float64
    solves::Int
    complete::Bool
end

# ============================================================================
# Helpers
# ============================================================================

# The numerical rank of the gradients ∇φ_k (k ∈ active), that is, the columns k of Jt, each scaled
# to unit length. A zero gradient adds nothing. −1 if some gradient is not finite.
function _active_rank(Jt, active::AbstractVector{Int}, n::Int)
    isempty(active) && return 0
    M = zeros(length(active), n)
    rows = 0
    for k in active
        g = _col(Jt, k)
        all(isfinite, g) || return -1
        g2 = _pow2(g)
        ng = norm(g2)
        ng > 0 || continue
        rows += 1
        M[rows, :] .= g2 ./ ng
    end
    rows == 0 && return 0
    return rank(M[1:rows, :]; rtol = max(rows, n) * eps())
end

# The largest one-step rise of an endpoint along x⁰, x¹, …, x̂, and its largest rise above the
# value at x⁰, for the history field `field` (:f_lower or :f_upper). Both are
# at least 0 (NaN propagates). NaN when the run made iterations but kept no history.
function _endpoint_rises(f0::Real, f_end::Real, res::SolverResult, field::Symbol)
    seq = Float64[f0]
    if res.iterations > 0
        isempty(res.history) && return (NaN, NaN)
        append!(seq, (getfield(h, field) for h in res.history))
    end
    push!(seq, f_end)
    step = maximum(seq[i+1] - seq[i] for i in 1:length(seq)-1)
    start = maximum(seq) - f0
    return (max(step, 0.0), max(start, 0.0))
end

# A level that was not evaluated, with every status `st` (:invalid or :too_large). It never passes.
_unevaluated(ε, m, st) = RefereeLevel(ε, m, -1, NaN, NaN, st, st, NaN, st, false, NaN, st, NaN,
                                      st, -1, NaN, st)

# The three stages of the checks on one active set, with data `pd`. `D` is the deadline of the
# call, `cap` the cap of one solve, and `cnt` counts the solves started (fields `lp` and `qp`).
# Stage 1, the pass quantities: the rank, ρ₋, ρ₊, the LP test and the pass decision. ρ₋ and
# η need no solver, so a pass by either stands whatever the budget.
function _stage_pass(pd, Jt, n, scale, tol, D, cap, cnt)
    rk = _active_rank(Jt, pd.active, n)
    ρm = rho_minus(pd)
    ρp, stp = rho_plus(pd; deadline = _solve_deadline(D, cap), counter = cnt)
    lt = lp_test(pd; deadline = _solve_deadline(D, cap), counter = cnt)
    η = collinear_eta(pd)
    passed = (!isnan(ρm) && ρm / scale <= tol) ||
             (stp == :ok && !isnan(ρp) && ρp / scale <= tol) ||
             (η !== nothing && abs(η) >= 1 - tol)
    return (rank = rk, ρm = ρm, ρp = ρp, stp = stp, lt = lt, passed = passed)
end

# Stage 2: the Clarke residual and the non-stationarity LP.
function _stage_extra(pd, D, cap, cnt)
    cr, stc = clarke_residual(pd; deadline = _solve_deadline(D, cap), counter = cnt)
    nv, stn = nonstat_value(pd; deadline = _solve_deadline(D, cap), counter = cnt)
    return (cr = cr, stc = stc, nv = nv, stn = stn)
end

# Stage 3: the sign-cell reference, when |A| ≤ max_cells.
function _stage_cells(pd, max_cells, scale, D, cap, cnt)
    length(pd.active) <= max_cells || return (cd = -1, cv = NaN, st = :skipped)
    st, ok, best, _, _ = _sign_cells(pd; max_active = max_cells, tol = _CELL_TOL, deadline = D,
                                     solve_limit = cap, counter = cnt)
    st == :ok || return (cd = -1, cv = NaN, st = st)
    return (cd = Int(ok), cv = best / scale, st = :ok)
end

_budget(st::Symbol) = st in _BUDGET_STATUSES

# ============================================================================
# The referee
# ============================================================================

"""
    referee(p, x0, res; B, kappa = nothing, eps_list, tol, max_cells, max_entries, time_limit,
            solve_limit) -> RefereeReport

The common referee at the final point `res.x` of a run of any method on `p` from `x0`. `B` is the
problem constant of assumption (c) of the method (Section 5), used only for the activity scale
ℓ = ‖∇m(x̂)‖/B. Give `kappa` only when f₊ is known to be κ-strongly convex, as in the ranking
application. The defaults are
`REFEREE_DEFAULTS`: ε ∈ {0, 10⁻⁶, 10⁻⁴, 10⁻²}, `tol = 1e-8` (the default `eps` of
`radius_repair`), sign cells for |A_ε| ≤ 10, dense data up to 4·10⁶ entries per level, 30 s per
call and 5 s per solve. `max_cells` is at most 20. The settings are converted to Float64 first,
then checked, and the converted values are the ones used and reported (−0.0 becomes 0.0).

At ε equal to the `eps_act` of `radius_repair`, with `tol` equal to its `eps`, the decision
`passed` of an evaluated level agrees with `stop_test`, with three differences: the referee always
computes ρ₊, when ∇m(x⁰) = 0 it judges the unnormalized values, where `stop_test` passes at
once, and its time limits differ. Data that `stop_test` calls invalid give levels that are not
evaluated (`:invalid`), with one exception: the level ε = 0 is evaluated whenever the data at x̂
are finite, since the exact test φ_k(x̂) = 0 needs no activity scale. A level above `max_entries`
is not evaluated and does not pass, whatever `stop_test` says. The rises of f₋ need the history of
the run (`track = true`) and its per-iteration `f_lower`. The referee counts no evaluations
against the method.

Budget. Every solve of one call ends by one deadline, `time_limit ≥ 0` seconds after the call
starts, and each solve is also capped at `solve_limit > 0` seconds. All the solves of one
residual QP (`rho_plus`) share one cap. `Inf` means no limit, and a zero `time_limit` starts no
solve. The work runs in this order: the quantities without a solver (endpoints, rises, ρ₋, η,
ranks), then ρ₊ and the LP test at every level, the distance bound, the Clarke residual and
the non-stationarity LP at every level, and the sign cells. A level whose active set is that of
an earlier level reuses its values, so no solve is repeated. A quantity the budget did not reach
has a budget status (`:no_time` or `:time_limit`) and the value NaN. It is neither a pass nor a
failure, and `complete` is then false. The limits are cooperative: HiGHS checks its timer between
its steps, so a call can end somewhat after `time_limit`.
"""
function referee(p::IntervalCoefficientProblem, x0::AbstractVector, res::SolverResult;
                 B::Real, kappa = nothing,
                 eps_list = REFEREE_DEFAULTS.eps_list,
                 tol::Real = REFEREE_DEFAULTS.tol,
                 max_cells::Integer = REFEREE_DEFAULTS.max_cells,
                 max_entries::Integer = REFEREE_DEFAULTS.max_entries,
                 time_limit::Real = REFEREE_DEFAULTS.time_limit,
                 solve_limit::Real = REFEREE_DEFAULTS.solve_limit)
    # Settings: converted to Float64 first, then checked and used as converted.
    Bf = Float64(B)
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    epsv = Float64[Float64(ε) + 0.0 for ε in eps_list]      # + 0.0 turns −0.0 into 0.0
    (!isempty(epsv) && all(ε -> ε >= 0 && isfinite(ε), epsv) && allunique(epsv)) ||
        throw(ArgumentError("need distinct finite ε ≥ 0 in Float64"))
    tolf = Float64(tol)
    (tolf >= 0 && isfinite(tolf)) || throw(ArgumentError("need finite tol ≥ 0 in Float64"))
    κf = kappa === nothing ? NaN : Float64(kappa)
    kappa === nothing || (κf > 0 && isfinite(κf)) ||
        throw(ArgumentError("need finite κ > 0 in Float64"))
    0 <= max_cells <= _MAX_CELLS_CAP ||
        throw(ArgumentError("need 0 ≤ max_cells ≤ $_MAX_CELLS_CAP"))
    0 <= max_entries <= typemax(Int) ||
        throw(ArgumentError("need 0 ≤ max_entries ≤ typemax(Int)"))
    tl = Float64(time_limit) + 0.0
    tl >= 0 || throw(ArgumentError("need time_limit ≥ 0 in Float64 (Inf for none)"))
    sl = Float64(solve_limit)
    sl > 0 || throw(ArgumentError("need solve_limit > 0 in Float64 (Inf for none)"))
    mc, me = Int(max_cells), Int(max_entries)
    (length(x0) == p.n && length(res.x) == p.n) ||
        throw(DimensionMismatch("x0 and res.x must have length n"))
    t0, c0 = time(), time_ns()                   # the deadline, and the measured time
    D = t0 + tl                                  # the deadline of the call (Inf for none)
    cnt = RRCounters()

    a0, _, _ = model_data(p, x0)
    N = norm(a0)
    isfinite(N) || throw(ArgumentError("∇m(x⁰) is not finite"))
    scale = N > 0 ? N : 1.0

    # The data at x̂ are checked before any kink is classified, as in `stop_test`.
    x = res.x
    a, b, J = model_data(p, x)
    Jt = _transpose(J)
    n = length(a)
    valid = all(isfinite, a) && all(isfinite, b) && _allfinite(J)
    ℓ = valid ? norm(a) / Bf : NaN

    # The run-level quantities that need no solver.
    fl0, fu0 = endpoints(p, x0)
    fl, fu = endpoints(p, x)
    improves = fl <= fl0 && fu <= fu0 && (fl < fl0 || fu < fu0)
    rstep, rstart = _endpoint_rises(fl0, fl, res, :f_lower)
    ustep, ustart = _endpoint_rises(fu0, fu, res, :f_upper)

    # The active set of each level. `slot[j]` is the index of its set among the distinct ones in
    # `pds`, or 0 when level j is not evaluated (then `skipped[j]` is its record).
    slot = zeros(Int, length(epsv))
    skipped = Dict{Int,RefereeLevel}()
    pds = PointData[]
    for (j, ε) in enumerate(epsv)
        if !valid || (ε > 0 && !isfinite(ℓ))
            skipped[j] = _unevaluated(ε, -1, :invalid)
            continue
        end
        active = ε == 0 ? near_active(b, J, 0.0, 0.0; Jt = Jt) :
                          near_active(b, J, ε, ℓ; Jt = Jt)
        m = length(active)
        if m * n > me
            skipped[j] = _unevaluated(ε, m, :too_large)
            continue
        end
        i = findfirst(pd -> pd.active == active, pds)
        if i === nothing
            pd = point_data(a, b, J, p.r, active; Jt = Jt)
            if !_finite(pd)                                      # s or Q overflowed
                skipped[j] = _unevaluated(ε, m, :invalid)
                continue
            end
            push!(pds, pd)
            i = length(pds)
        end
        slot[j] = i
    end

    # The stages, in order of priority. Each comprehension runs over every distinct set before the
    # next stage starts.
    pass = [_stage_pass(pd, Jt, n, scale, tolf, D, sl, cnt) for pd in pds]
    dist, std = NaN, :not_requested
    if kappa !== nothing
        if valid
            pd0 = point_data(a, b, J, p.r, near_active(b, J, 0.0, 0.0; Jt = Jt); Jt = Jt)
            g, std = _min_residual(pd0.a, pd0.s, pd0.Q; tlo = 1.0, thi = 1.0, coupled = false,
                                   deadline = _solve_deadline(D, sl), counter = cnt)
            dist = std == :ok ? g / κf : NaN
        else
            std = :invalid
        end
    end
    extra = [_stage_extra(pd, D, sl, cnt) for pd in pds]
    cells = [_stage_cells(pd, mc, scale, D, sl, cnt) for pd in pds]

    levels = RefereeLevel[]
    for (j, ε) in enumerate(epsv)
        i = slot[j]
        if i == 0
            push!(levels, skipped[j])
            continue
        end
        P, E, C = pass[i], extra[i], cells[i]
        push!(levels, RefereeLevel(ε, length(pds[i].active), P.rank, P.ρm / scale, P.ρp / scale,
                                   P.stp, P.lt.case, P.lt.margin, P.lt.status, P.passed,
                                   E.cr / scale, E.stc, E.nv / scale, E.stn, C.cd, C.cv, C.st))
    end
    complete = !_budget(std) &&
               !any(L -> _budget(L.rho_plus_status) || _budget(L.lp_status) ||
                         _budget(L.clarke_status) || _budget(L.nonstat_status) ||
                         _budget(L.cell_status), levels)

    return RefereeReport(REFEREE_VERSION, tolf, κf, mc, tl, sl, N, scale, levels, fl, fu,
                         fl - fl0, fu - fu0, improves, rstep, rstart, ustep, ustart, dist, std,
                         elapsed_since(c0),
                         cnt.lp + cnt.qp, complete)
end

# ============================================================================
# The residual along a run
# ============================================================================

# The activity levels of the checkpoints, and the last iterate up to which every iterate is taken.
const CHECKPOINT_LEVELS = (0.0, 1e-6)
const CHECKPOINT_DENSE  = 64

"""
    CheckpointRow

The residual of the common check at one iterate and one activity level ε: the iterate k (0 is the
start), ε, the time at which the method reached the iterate (0 at the start), |A_ε|, the residual
min(ρ₊, ρ₋)/N, whether the point passes the check at this level, and the status: `:ok`;
`:invalid` or `:too_large` as in `RefereeLevel`; or a status of ρ₊ that is not `:ok`, in which
case the residual is ρ₋/N, an upper bound on the value.
"""
struct CheckpointRow
    k::Int
    eps::Float64
    elapsed::Float64
    nactive::Int
    residual::Float64
    passed::Bool
    status::Symbol
end

"""
    checkpoint_iterates(K) -> Vector{Int}

The iterates of a run of K iterations at which the residual is computed: 0 to
min(K, $CHECKPOINT_DENSE), then 2^j < K, then K.
"""
function checkpoint_iterates(K::Integer)
    K >= 0 || throw(ArgumentError("need K ≥ 0"))
    ks = collect(0:min(Int(K), CHECKPOINT_DENSE))
    j = 2 * CHECKPOINT_DENSE
    while j < K
        push!(ks, j)
        j *= 2
    end
    K > CHECKPOINT_DENSE && push!(ks, Int(K))
    return ks
end

"""
    checkpoints(p, x0, res; B, tol, time_limit = 60.0, solve_limit, max_entries)
        -> Vector{CheckpointRow}

The residual of the common check at the iterates `checkpoint_iterates(res.iterations)` of a tracked
run, at the levels `CHECKPOINT_LEVELS`, with the pass rule of `referee` (its LP test is not used).
It is computed after the run and is not part of the method's time. The first iterate at which a
residual is small is the first one observed, not the first one reached: iterates between two
checkpoints are not examined. `time_limit` covers the whole call, and the rows it does not reach
have the status `:no_time`. A run that made iterations but kept no iterates is refused.
"""
function checkpoints(p::IntervalCoefficientProblem, x0::AbstractVector, res::SolverResult;
                     B::Real, tol::Real = REFEREE_DEFAULTS.tol, time_limit::Real = 60.0,
                     solve_limit::Real = REFEREE_DEFAULTS.solve_limit,
                     max_entries::Integer = REFEREE_DEFAULTS.max_entries)
    Bf = Float64(B)
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    K = res.iterations
    (length(res.history) == K && all(h -> length(h.x) == p.n, res.history)) ||
        throw(ArgumentError("the run kept no iterates: run it with track = true"))
    D = time() + Float64(time_limit)
    N = norm(model_data(p, x0)[1])
    isfinite(N) || throw(ArgumentError("∇m(x⁰) is not finite"))
    scale = N > 0 ? N : 1.0
    rows = CheckpointRow[]
    for k in checkpoint_iterates(K)
        x = k == 0 ? Vector{Float64}(x0) : res.history[k].x
        el = k == 0 ? 0.0 : res.history[k].elapsed
        a, b, J = model_data(p, x)
        Jt = _transpose(J)
        valid = all(isfinite, a) && all(isfinite, b) && _allfinite(J)
        ℓ = valid ? norm(a) / Bf : NaN
        seen, last = nothing, nothing                # the active set and the values of level 0
        for ε in CHECKPOINT_LEVELS
            if !valid || (ε > 0 && !isfinite(ℓ))
                push!(rows, CheckpointRow(k, ε, el, -1, NaN, false, :invalid))
                continue
            end
            active = ε == 0 ? near_active(b, J, 0.0, 0.0; Jt = Jt) :
                              near_active(b, J, ε, ℓ; Jt = Jt)
            if active != seen
                last = _checkpoint_value(a, b, J, p, active, Jt, scale, Float64(tol), D,
                                         solve_limit, max_entries)
                seen = active
            end
            push!(rows, CheckpointRow(k, ε, el, length(active), last...))
        end
    end
    return rows
end

# (residual, passed, status) of one checkpoint and one active set.
function _checkpoint_value(a, b, J, p, active, Jt, scale, tol, D, cap, max_entries)
    length(active) * length(a) <= max_entries || return (NaN, false, :too_large)
    pd = point_data(a, b, J, p.r, active; Jt = Jt)
    _finite(pd) || return (NaN, false, :invalid)
    ρm = rho_minus(pd)
    ρp, st = rho_plus(pd; deadline = _solve_deadline(D, cap))
    v = (st == :ok ? min(ρm, ρp) : ρm) / scale
    η = collinear_eta(pd)
    return (v, v <= tol || (η !== nothing && abs(η) >= 1 - tol), st)
end
