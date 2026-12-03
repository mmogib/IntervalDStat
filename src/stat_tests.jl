# stat_tests.jl — random first-order data for the test of stationarity (s10, Section 6.2)
#
# Study A of s10 asks how often an endpoint-Clarke-critical point fails to be LU d-stationary
# (the theorem on Clarke criticality, Section 3), and study B what the single LP of the LP test
# of LU d-stationarity (Section 4.1) costs against the sign-cell enumeration. Both use first-order
# data (a, s, Q) at a point, with m active kinks, drawn here without any problem functions:
#   - Q = M Y, with M = Π[I_ρ; R] (n × ρ) and Y (ρ × m), as for the active gradients of
#     `synthetic_problem`. R has entries in {j/4 : j = −4, …, 4}, and Π is a random permutation of
#     the rows. The columns of Y at ρ random positions are e_1, …, e_ρ, and the others are drawn
#     from {−2, …, 2}^ρ \ {0}. So rank Q = ρ exactly, and no q_k is zero;
#   - s = σ v, with v drawn by `_gridvec!` (entries j/4, j = −4, …, 4, not all zero), or, with
#     `s_in_range = true`, v = M z with z drawn by `_gridvec!` in ℝ^ρ, so that s ∈ range(Q);
#   - a = −(t s + Q u), with t and the u_k in {j/8 : j = −7, …, 7}.
# The draws come from the SplitMix64 stream of synthetic.jl, seeded by `seed`, in a fixed order:
# R, Π, the positions of the unit columns, the other columns of Y, v (or z), t, u. So two calls
# that differ only in σ share every draw, and their data differ only in s and a: the cells of
# study A with the same (n, m, ρ, seed) and the same choice of v are paired across σ. With σ = 0,
# s = 0 and part (b) of the theorem on Clarke criticality (Section 3) applies.
#
# Why the second choice of v. When v ∉ range(Q), some invertible T fixes
# range(Q) and sends v to σv for a given σ > 0. Then the data at σ are (T a, T s, Q) with (a, s, Q)
# the data at σ = 1, and d ↦ Tᵀd carries the directions of one onto those of the other, so the
# decision is the same for every σ > 0. With rank Q < n a free v lies outside range(Q) for most
# draws of this grid, though not for all, since the draws are dyadic. So only
# v ∈ range(Q) lets the size of s matter there.
#
# Exactness. σ is a multiple of 2⁻¹⁰ with 0 ≤ σ ≤ 2¹⁰. The entries of Q are multiples of 1/4 of
# size at most 2ρ. Those of v are multiples of 1/4 of size at most 1, or, for v = M z, multiples
# of 1/16 of size at most ρ. So those of t s are multiples of 2⁻¹⁷ of size at most 2²², and those
# of Q u multiples of 2⁻⁵ of size below 2²⁵. With n, m ≤ 4096 every entry and partial sum of a has
# size below 2²⁶, so a is exact in Float64, in any order of summation. Hence 0 = a + t s + Q u
# with |t|, |u_k| < 1 holds exactly for the stored data: the point is endpoint-Clarke-critical
# (the Clarke subdifferentials of f₋ and f₊, and the theorem on Clarke criticality, Section 3).
# Whether it is LU d-stationary is what the LP of the LP test decides.
#
# The decision. The LP test compares a margin with
# 1, and floating-point rounding can put an exact margin of 1 on either side. So `stat_test`
# decides:
#   - case (i), a = 0, and case (ii), exact collinearity, exactly: the stored data are exact
#     rationals, and on every row collinearity and η are checked in rational arithmetic
#     (`_exact_eta`), whatever case the floating-point test found, since its check of
#     collinearity can miss exact collinearity through rounding;
#   - case (iii) by the LP value, except that a margin within `STAT_TIE` of 1 is undecided, since
#     no exact LP solve is available. Undecided rows are left out of the rates and counted apart.
# The decision is made after the timed test, so `lp_time` is the cost of the LP test alone.
#
# The checks of s10 on such data are `stat_test`. Their rows go to the table `stat_tests`
# (benchmark.jl).

const STAT_TESTS_VERSION = "1.3.0"   # 1.3.0: exact collinearity checked on every row, and the
                                     # decision outside `lp_time`. 1.2.0: exact
                                     # decision in case (ii), ties undecided. 1.1.0: s
                                     # in range(Q) as an option, and times by `time_ns`.
                                     # 1.0.0: first version.
const STAT_TIE = 1e-9                # an LP margin within this of 1 is undecided

"""
    clarke_critical_data(; n, m, rank = min(n, m), s_scale = 1.0, s_in_range = false, seed = 1)
        -> (data, info)

First-order data at an endpoint-Clarke-critical point, as described at the top of this file.
`data` is a `PointData` with all m kinks active. With `s_in_range`, s lies in range(Q). `info`
holds `t`, `u`, `s_in_range`, `s_ratio` (‖s‖₂ over the mean of the ‖q_k‖₂), `hash` (a
10-character fingerprint of a, s, Q and the version) and `version`.

Arguments: 1 ≤ n ≤ 4096, 1 ≤ m ≤ 4096, 1 ≤ rank ≤ min(n, m), s_scale in [0, 2¹⁰] and a multiple
of 2⁻¹⁰, and 0 ≤ seed ≤ typemax(UInt64). s_scale is converted to Float64 first, then checked and
used as converted.
"""
function clarke_critical_data(; n::Integer, m::Integer, rank::Integer = min(n, m),
                              s_scale::Real = 1.0, s_in_range::Bool = false, seed::Integer = 1)
    σ = Float64(s_scale) + 0.0
    1 <= n <= 4096 || throw(ArgumentError("need 1 ≤ n ≤ 4096"))
    1 <= m <= 4096 || throw(ArgumentError("need 1 ≤ m ≤ 4096"))
    1 <= rank <= min(n, m) || throw(ArgumentError("need 1 ≤ rank ≤ min(n, m)"))
    (0 <= σ <= 1024 && isinteger(ldexp(σ, 10))) ||
        throw(ArgumentError("need s_scale in [0, 2¹⁰], a multiple of 2⁻¹⁰"))
    0 <= seed <= typemax(UInt64) || throw(ArgumentError("need 0 ≤ seed ≤ typemax(UInt64)"))
    n, m, ρ = Int(n), Int(m), Int(rank)
    g = _SplitMix64(UInt64(seed))

    # M = Π[I_ρ; R], with Π a random permutation of the rows (Fisher–Yates).
    M = zeros(n, ρ)
    for j in 1:ρ
        M[j, j] = 1.0
    end
    for i in ρ+1:n, j in 1:ρ
        M[i, j] = _grid!(g, -4, 4, 4)
    end
    perm = collect(1:n)
    for i in n:-1:2
        j = _randint!(g, 1, i)
        perm[i], perm[j] = perm[j], perm[i]
    end
    M = M[perm, :]
    # Y: the columns at the first ρ positions of a partial Fisher–Yates shuffle are e_1, …, e_ρ.
    pos = collect(1:m)
    for i in 1:ρ
        j = _randint!(g, i, m)
        pos[i], pos[j] = pos[j], pos[i]
    end
    Y = zeros(ρ, m)
    unit = falses(m)
    for j in 1:ρ
        Y[j, pos[j]] = 1.0
        unit[pos[j]] = true
    end
    for k in 1:m
        unit[k] && continue
        y = [Float64(_randint!(g, -2, 2)) for _ in 1:ρ]
        if all(iszero, y)
            i = _randint!(g, 1, ρ)
            y[i] = _sign!(g)
        end
        Y[:, k] .= y
    end
    Q = M * Y                                     # exact: multiples of 1/4, size at most 2ρ
    v = s_in_range ? M * _gridvec!(g, ρ) : _gridvec!(g, n)   # exact, and v ≠ 0 either way
    t = _grid!(g, -7, 7, 8)
    u = [_grid!(g, -7, 7, 8) for _ in 1:m]
    s = σ .* v
    a = -(t .* s .+ Q * u)                        # exact (see the top of this file)

    ratio = norm(s) / mean(norm(q) for q in eachcol(Q))
    tag = Vector{UInt8}(codeunits(STAT_TESTS_VERSION))
    hash = bytes2hex(sha256(vcat(tag, reinterpret(UInt8, vcat(a, s, vec(Q))))))[1:10]
    info = (t = t, u = u, s_in_range = s_in_range, s_ratio = ratio, hash = hash,
            version = STAT_TESTS_VERSION)
    return (data = PointData(a, s, Q, collect(1:m)), info = info)
end

# η of case (ii) of the LP test in rational arithmetic, from the stored Float64 data, which are
# exact rationals: −⟨s, a⟩/⟨a, a⟩ + Σ_k |⟨q_k, a⟩|/⟨a, a⟩. `nothing` when a = 0, or when s or some
# q_k is not exactly a multiple of a, which is checked in the same arithmetic.
function _exact_eta(pd::PointData)
    R(x) = Rational{BigInt}.(x)
    A = R(pd.a)
    aa = sum(abs2, A)
    aa == 0 && return nothing
    onspan(v) = (c = sum(v .* A); v .* aa == c .* A)
    S = R(pd.s)
    onspan(S) || return nothing
    η = -sum(S .* A) / aa
    for q in eachcol(pd.Q)
        Qk = R(q)
        onspan(Qk) || return nothing
        η += abs(sum(Qk .* A)) / aa
    end
    return η
end

# The decision of s10 from the LP test `lt` on `pd`: (decision, basis), with decision 1
# (LU d-stationary), 0 (not) or −1 (undecided), and basis
#   - :exact, for case (i), and for case (ii) with |η| ≥ 1 decided in rational arithmetic. Cases
#     (i) and (ii) are read from the data `pd`, whatever `lt.case` is, since the floating-point
#     check of collinearity can miss exact collinearity through rounding;
#   - :lp, for case (iii) decided by the LP value;
#   - :tie, for case (iii) with |margin − 1| ≤ STAT_TIE;
#   - :inexact, when the floating-point test found collinearity that the exact check does not;
#   - :failed, when the data are not finite, or the LP did not end ok.
function _decide(pd::PointData, lt::LPTestResult)
    _finite(pd) || return (-1, :failed)           # before any conversion to rationals
    all(iszero, pd.a) && return (1, :exact)
    η = _exact_eta(pd)
    η === nothing || return (Int(abs(η) >= 1), :exact)
    lt.case == :collinear && return (-1, :inexact)
    (lt.case == :lp && lt.status == :ok && !isnan(lt.margin)) || return (-1, :failed)
    abs(lt.margin - 1) <= STAT_TIE && return (-1, :tie)
    return (Int(lt.margin >= 1), :lp)
end

"""
    stat_test(pd; cells = true, cell_time = 30.0) -> NamedTuple

The checks of s10 on the data `pd`, each timed by the monotonic clock `time_ns`, in seconds, the
building of its model included (`time()` is too coarse for checks of a millisecond):
- `clarke`, `clarke_status`, `clarke_time`: the Clarke residual (`clarke_residual`);
- `lp_case`, `lp_value`, `margin`, `lp_status`, `lp_stationary`: the LP test (`lp_test`,
  exact collinearity only, stationary when the floating-point margin is at least 1);
- `decision` (1 LU d-stationary, 0 not, −1 undecided) and `decision_basis` (`_decide`): the
  decision of s10, exact in cases (i) and (ii), and undecided for an LP margin within
  `STAT_TIE` of 1. `lp_time` covers the test only, and the decision is not timed;
- `cell_status`, `cell_decision` (1 stationary, 0 not, −1 not decided), `cell_value`,
  `cell_done`, `cell_time`: the sign-cell reference within `cell_time` seconds when `cells` is
  true (at most 30 kinks), and `:skipped` otherwise. `cell_done` counts the cell LPs that ended
  optimal, 2^|A| for a complete enumeration. A cut enumeration decides nothing (`_sign_cells`).
No time limit applies to the Clarke residual or the LP.
"""
function stat_test(pd::PointData; cells::Bool = true, cell_time::Real = 30.0)
    ct = Float64(cell_time)
    ct > 0 || throw(ArgumentError("need cell_time > 0 in Float64"))
    secs(a, b) = (b - a) / 1e9                    # two `time_ns` readings, in seconds
    t0 = time_ns()
    cr, stc = clarke_residual(pd)
    t1 = time_ns()
    lt = lp_test(pd)
    t2 = time_ns()
    dec, basis = _decide(pd, lt)                  # not timed
    if cells
        t3 = time_ns()
        # The deadline of `_sign_cells` is an absolute `time()` value, apart from the timing.
        st, ok, best, done, _ = _sign_cells(pd; max_active = 30, tol = _CELL_TOL,
                                            deadline = time() + ct)
        cd, cv = st == :ok ? (Int(ok), best) : (-1, NaN)
        tc = secs(t3, time_ns())
    else
        st, cd, cv, done, tc = :skipped, -1, NaN, 0, NaN
    end
    return (clarke = cr, clarke_status = stc, clarke_time = secs(t0, t1), lp_case = lt.case,
            lp_value = lt.value, margin = lt.margin, lp_status = lt.status,
            lp_stationary = lt.stationary, decision = dec, decision_basis = basis,
            lp_time = secs(t1, t2), cell_status = st,
            cell_decision = cd, cell_value = cv, cell_done = done, cell_time = tc)
end
