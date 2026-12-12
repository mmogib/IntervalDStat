# spurious.jl — problems with a known point that is Clarke-critical and not LU d-stationary
#
# The point is x* = 0. The problem has the first-order data (a, s, Q) there, and nothing else that
# matters near it:
#   h(x) = aᵀx + ‖x‖²/2,  φ₀(x) = 1 + sᵀx,  φ_k(x) = q_kᵀx (k = 1, …, m),  c = 0,  r = 1.
# At 0 the kinks 1, …, m are active and φ₀ = 1 is not, so ∇m(0) = a, and s and the q_k are the
# data of Section 2. ∇h has the Lipschitz constant 1 and the φ_k are affine, so B = 1 is a global
# curvature bound. f₊ = h + w is 1-strongly convex, so its sublevel sets are bounded.
#
# Two kinds of data.
#
# Planted (`spurious_problem`), m < n. Q has rank m, and s ∉ range(Q). With t ∈ {4/16, …, 8/16} and
# u such that one |u_k| is t(1 + δ) ≤ 1 and the others are at most t, let a = −(t s + Q u). Then:
#   - 0 = a + t s + Q u with |t|, |u_k| ≤ 1, so 0 is endpoint-Clarke-critical (Section 3);
#   - 0 is not LU d-stationary. By part (b) of the dual form of the LP test (Section 4.1) it would
#     need a + γ s + Q v = 0 with γ ∈ [0, 1] and |v_k| ≤ γ, or s and every q_k collinear with a.
#     [Q s] has rank m + 1, so the representation is unique: γ = t and v = u, where max|u_k| > t.
#     The second case would give it rank 1.
#   - So the value of the LP is −∞, and δ measures how far the multipliers are from a
#     stationary point: at δ = 0 the point would be LU d-stationary.
# Q and s are those of `clarke_critical_data` (stat_tests.jl) with rank m and s_scale = 1. If
# s ∈ range(Q), the next data seed is used, at most `_SPURIOUS_CAP` of them. t, u and the place and
# sign of the large multiplier come from a stream of their own and do not depend on δ, so the
# instances with one (n, m, seed) are paired across δ, which must be a multiple of 1/8 in (0, 1].
# The entries of Q and s are multiples of 1/4 of size at most 2m, those of u multiples of 2⁻⁷, so a
# is exact in Float64. The equation, the rank and max|u_k| > t are checked in rational arithmetic
# for every instance.
#
# Dependent (`spurious_dependent_problem`), m > n. The first data of `clarke_critical_data`, with
# rank n, that the LP test decides are not LU d-stationary (`_decide`, stat_tests.jl), at most
# `_SPURIOUS_CAP` draws. Here 0 is Clarke-critical by construction, exactly. That it is not LU
# d-stationary is the floating-point decision of the LP, at least `STAT_TIE` from the threshold,
# and not an exact proof as for the planted data. The number of draws is returned, so the
# acceptance rate can be reported. The value ω of the LP measures the distance from stationarity.
#
# What such a problem can show. A method whose stopping test is of Clarke type can stop at 0. The
# problem says nothing about kinks at a minimizer, since 0 is not one. Two structural facts: with
# B = 1 the prox-linear model is the objective itself, so the prox-linear method and the weighted
# sum reach their minimizer in one exact step from any start; and
# |a_j| ≤ |s_j| + Σ_k |q_kj| for every j, so the step of the gH steepest descent method is 0 at 0.

const SPURIOUS_VERSION = "1.0.0"
const _SPURIOUS_CAP = 1000

# The rank of a matrix of Float64 entries, in rational arithmetic.
function _exact_rank(A::AbstractMatrix{Float64})
    M = Rational{BigInt}.(A)
    r = 0
    for j in axes(M, 2)
        i = findfirst(!iszero, view(M, r+1:size(M, 1), j))
        i === nothing && continue
        r += 1
        i += r - 1
        i == r || (M[[r, i], :] = M[[i, r], :])
        for l in r+1:size(M, 1)
            iszero(M[l, j]) || (M[l, :] .-= (M[l, j] / M[r, j]) .* M[r, :])
        end
        r == size(M, 1) && break
    end
    return r
end

# The data seed of the j-th draw: seeds of different draws differ in their high bits.
_draw_seed(seed::UInt64, j::Int) = seed ⊻ (UInt64(j) << 40)

# The problem on the data pd = (a, s, Q), with its name, and x* = 0.
function _spurious_instance(pd::PointData, label::String, extra)
    a, s, Q = pd.a, pd.s, pd.Q
    n, m = size(Q)
    J = Matrix(transpose(hcat(s, Q)))
    off = [1.0; zeros(m)]
    tag = Vector{UInt8}(codeunits(SPURIOUS_VERSION))
    hash = bytes2hex(sha256(vcat(tag, reinterpret(UInt8, vcat(a, s, vec(Q))))))[1:10]
    p = IntervalCoefficientProblem("$(label)_$hash", n, m + 1, x -> dot(a, x) + dot(x, x) / 2,
                                   x -> a .+ x, x -> off .+ J * x, x -> J, zeros(m + 1),
                                   ones(m + 1), zeros(n))
    return (problem = p, B = 1.0, xstar = zeros(n), data = pd,
            info = merge((hash = hash, version = SPURIOUS_VERSION), extra))
end

_check_spurious_seed(seed) = 0 <= seed < 2^40 || throw(ArgumentError("need 0 ≤ seed < 2⁴⁰"))

"""
    spurious_problem(; n, m, delta, seed) -> (problem, B, xstar, data, info)

A problem whose point x* = 0 is endpoint-Clarke-critical and not LU d-stationary, with m < n
active kinks with independent gradients, as described at the top of this file. `delta` is the
excess of the largest multiplier: a multiple of 1/8 in (0, 1]. `info` holds `t`, `u`, `delta`,
`omega` (the LP value, −Inf), `draws` (the data drawn until s ∉ range(Q)), `hash` and `version`.
"""
function spurious_problem(; n::Integer, m::Integer, delta::Real, seed::Integer)
    1 <= m < n <= 1024 || throw(ArgumentError("need 1 ≤ m < n ≤ 1024"))
    δ = Float64(delta)
    (0 < δ <= 1 && isinteger(8δ)) ||
        throw(ArgumentError("need delta in (0, 1], a multiple of 1/8"))
    _check_spurious_seed(seed)
    draws, pd = 0, nothing
    while pd === nothing
        draws < _SPURIOUS_CAP || error("no data with s ∉ range(Q) in $_SPURIOUS_CAP draws")
        c = clarke_critical_data(n = n, m = m, rank = m, seed = _draw_seed(UInt64(seed), draws))
        draws += 1
        _exact_rank(hcat(c.data.Q, c.data.s)) == m + 1 && (pd = c.data)
    end
    g = _SplitMix64(UInt64(seed) ⊻ 0x5350555249000000)   # a stream apart from the data's
    t = _randint!(g, 4, 8) / 16
    u = [t * _randint!(g, -8, 8) / 8 for _ in 1:m]
    k, sg = _randint!(g, 1, m), _sign!(g)
    u[k] = sg * t * (1 + δ)
    s, Q = pd.s, pd.Q
    a = -(t .* s .+ Q * u)
    R = x -> Rational{BigInt}.(x)
    (all(iszero, R(a) .+ R([t])[1] .* R(s) .+ R(Q) * R(u)) && t < maximum(abs, u) <= 1) ||
        error("the planted point failed its exact check")
    return _spurious_instance(PointData(a, s, Q, collect(1:m)), "spurious_n$(n)_m$(m)",
                              (t = t, u = u, delta = δ, omega = -Inf, draws = draws))
end

"""
    spurious_dependent_problem(; n, m, seed) -> (problem, B, xstar, data, info)

A problem whose point x* = 0 is endpoint-Clarke-critical and, by the LP test in floating point, not
LU d-stationary, with m > n active kinks whose gradients have rank n, by rejection as described at
the top of this file. `info` holds `omega` (the LP value), `draws` (the data drawn until one was
accepted), `hash` and `version`.
"""
function spurious_dependent_problem(; n::Integer, m::Integer, seed::Integer)
    1 <= n < m <= 1024 || throw(ArgumentError("need 1 ≤ n < m ≤ 1024"))
    _check_spurious_seed(seed)
    for j in 0:_SPURIOUS_CAP-1
        pd = clarke_critical_data(n = n, m = m, rank = n,
                                  seed = _draw_seed(UInt64(seed), j)).data
        lt = lp_test(pd)
        _decide(pd, lt)[1] == 0 || continue
        return _spurious_instance(pd, "spurious_dep_n$(n)_m$(m)",
                                  (omega = lt.value, draws = j + 1))
    end
    error("no data that are not LU d-stationary in $_SPURIOUS_CAP draws")
end

"""
    spurious_starts(sp, seed; radii = (1e-7, 1e-4, 1e-1)) -> Vector{Tuple{String,Vector{Float64}}}

The starts of an instance: x* itself, labelled "xstar", and x* + ρe, labelled by ρ, with e a unit
vector in the 2-norm in a direction drawn from the grid of synthetic.jl by a stream of its own.
"""
function spurious_starts(sp, seed::Integer; radii = (1e-7, 1e-4, 1e-1))
    _check_spurious_seed(seed)
    e = _gridvec!(_SplitMix64(UInt64(seed) ⊻ 0x5354415254000000), sp.problem.n)
    e = e ./ norm(e)
    return vcat([("xstar", copy(sp.xstar))],
                [(@sprintf("rho%.0e", ρ), sp.xstar .+ ρ .* e) for ρ in radii])
end
