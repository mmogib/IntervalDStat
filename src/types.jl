# types.jl — Core types for solver results and history tracking
#
# Defines the data structures that ALL solvers return and that the DB/CSV
# layer reads and writes. Keep types.jl and benchmark.jl in sync: if you
# add a field to SolverResult, add the corresponding DB column too.

# The seconds since `c0 = time_ns()`, on the monotonic clock. Every stored duration uses it:
# `time()` records nothing below about a millisecond here. The deadlines stay
# absolute `time()` values.
elapsed_since(c0::UInt64) = (time_ns() - c0) / 1e9

# ============================================================================
# Iteration Record (for per-iteration history tracking)
# ============================================================================
# Defined before SolverResult, whose `history` field refers to it.

"""
    IterRecord

One row of per-iteration convergence data. Stored in `SolverResult.history`
and bulk-inserted into the `history` DB table when `track=true`.

Common fields are required; add project-specific tracking columns below.
"""
struct IterRecord
    # ── Common fields ────────────────────────────────────────────────────
    k::Int                      # iteration number
    f_evals::Int                # cumulative function evaluations
    elapsed::Float64            # cumulative wall-clock time (seconds, `elapsed_since`)

    # ── Project-specific fields ──────────────────────────────────────────
    f_lower::Float64            # f₋(x_k)
    f_upper::Float64            # f₊(x_k)
    trial_j::Int                # accepted trial index j (-1 if not applicable); radius_repair:
                                # ℓ(ℓ+1)/2 + i for the pair (i, ℓ), see `trial_pair`
    repaired::Bool              # radius repair used at this step
    lp_calls::Int               # cumulative backend LP solves
    qp_calls::Int               # cumulative backend QP solves
    scan_calls::Int             # cumulative analytic repair scans (the repair LP of
                                # Algorithm 1); Gebken–Peitz: cumulative bisection steps
    x::Vector{Float64}          # the iterate x_k, a copy. Not stored in the `history` table: the
                                # paths of s20 go to the table `paths` (benchmark.jl)
end

# Without the iterate, x = Float64[] (records built by hand, for example in the tests).
IterRecord(k, f_evals, elapsed, f_lower, f_upper, trial_j, repaired, lp_calls, qp_calls,
           scan_calls) = IterRecord(k, f_evals, elapsed, f_lower, f_upper, trial_j, repaired,
                                    lp_calls, qp_calls, scan_calls, Float64[])

# ============================================================================
# Solver Result
# ============================================================================

"""
    SolverResult

Returned by every solver. Common fields are required; add project-specific
fields below the marked line.

## Solver contract
Every solver function must:
  1. Return a `SolverResult`
  2. Accept `track::Bool=false` keyword (enable per-iteration history)
  3. Accept `callback=nothing` keyword (live progress updates)
     Callback signature: `callback(k::Int, metric::Float64, maxiter::Int)`
"""
struct SolverResult
    # ── Common fields (do not remove) ────────────────────────────────────
    converged::Bool
    iterations::Int
    f_evals::Int
    cpu_time::Float64
    x::Vector{Float64}          # final iterate
    flag::Symbol                # :converged, :maxiter, :linesearch_failed, :error, ...
    history::Vector{IterRecord} # empty if track=false

    # ── Project-specific fields ──────────────────────────────────────────
    f_lower::Float64            # f₋ at the final iterate
    f_upper::Float64            # f₊ at the final iterate
    grad_evals::Int             # evaluations of first-order data (∇h, φ, Jφ)
    lp_calls::Int               # backend LP solves, stopping test included
    qp_calls::Int               # backend QP solves, stopping test included
    scan_calls::Int             # analytic repair scans (the repair LP of Algorithm 1);
                                # Gebken–Peitz: bisection steps
    solver_failures::Int        # subproblems that failed or did not validate
    stop_value::Float64         # last stopping test. radius_repair: the smaller of ρ₋/N and,
                                # when computed, ρ₊/N, N = ‖∇m(x⁰)‖; an upper bound on
                                # min(ρ₊, ρ₋)/N. Other solvers state theirs in their docstrings.
    qp_fallbacks::Int           # QP solves by the fallback solver (HiPO), included in qp_calls
end

# ============================================================================
# Constructors
# ============================================================================

"""
    make_result(; converged, iterations, f_evals, cpu_time, x, flag, history=[])

Keyword constructor for `SolverResult`. Use in error/catch paths to create
a failed result without running the solver:

    catch ex
        result = make_result(converged=false, iterations=0, f_evals=0,
                             cpu_time=0.0, x=copy(x0), flag=:error)
    end
"""
function make_result(;
        converged::Bool,
        iterations::Int,
        f_evals::Int,
        cpu_time::Float64,
        x::Vector{Float64},
        flag::Symbol,
        history::Vector{IterRecord} = IterRecord[],
        # ── Project-specific keyword args ────────────────────────────────
        f_lower::Float64 = NaN,
        f_upper::Float64 = NaN,
        grad_evals::Int = 0,
        lp_calls::Int = 0,
        qp_calls::Int = 0,
        scan_calls::Int = 0,
        solver_failures::Int = 0,
        stop_value::Float64 = NaN,
        qp_fallbacks::Int = 0,
    )
    return SolverResult(
        converged, iterations, f_evals, cpu_time, x, flag, history,
        f_lower, f_upper, grad_evals, lp_calls, qp_calls, scan_calls, solver_failures,
        stop_value, qp_fallbacks,
    )
end

# ============================================================================
# Solver Version Constants (declare in each solver file)
# ============================================================================
#
# Every solver file must declare these two constants:
#
#   const {SOLVER}_VERSION  = "1.0.0"
#   const {SOLVER}_DEFAULTS = (param1=val1, param2=val2, ...)
#
# VERSION follows semver: bug fix → PATCH, logic change → MINOR.
# DEFAULTS is the NamedTuple that is both hashed AND splatted to the solver.
# Changing defaults does NOT require a version bump (params are in the hash).
#
# Example:
#   const MYALGO_VERSION  = "1.0.0"
#   const MYALGO_DEFAULTS = (alpha=0.5, beta=0.1, gamma=1.8)
