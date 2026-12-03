# synthetic.jl — Synthetic problems with a planted LU d-stationary point
#
# The synthetic benchmark of the numerical experiments (Section 6.4): nonlinear φ_k with a
# controlled number |A| of kinks active at a planted LU d-stationary point x*, including |A| > n,
# where the kink qualification fails. With d = x − x*,
#   φ_k(x) = ½σ_kκ_k(v_kᵀd)² + g_kᵀd + b_k  (k = 1, …, K),     h(x) = pᵀd + (μ/2)‖d‖²,
# with σ_k = ±1 and κ_k ≥ 0. The active set at x* is A = {1, …, nA}: b_k = 0 for k ∈ A, and
# b_k ≠ 0 otherwise. So φ_k(x*) = b_k and ∇φ_k(x*) = g_k, and ∇φ_k(x) − ∇φ_k(y) = P_k(x − y) with
# P_k = σ_kκ_k v_kv_kᵀ, whose norm is L_k = κ_k‖v_k‖².
#
# The plant. With s = Σ_{k∉A} r_k sgn(b_k)g_k, q_k = r_kg_k, a weight γ ∈ [0, 1] and
# u ∈ (−1, 1)^A, the gradient of the midpoint at x* is set to
#   a = −γ(s + Σ_{k∈A} u_kq_k),   by   p = a − Σ_k c_kg_k.
# Then 0 ∈ a + γ(s + Z), so x* is LU d-stationary by part (b) of the dual form of the LP test
# (Section 4.1). More holds. Let
#   μ ≥ μ₀ + Σ_k (|c_k| + γr_k)L_k,   μ₀ > 0.
# Then every x satisfies, with d = x − x*,
#   m(x) + γw(x) ≥ m(x*) + γw(x*) + (μ₀/2)‖d‖².                                         (G)
# Proof. m(x) = m(x*) + aᵀd + ½dᵀ(μI + Σ_k c_kP_k)d, and the matrix is ⪰ (μ − Σ_k |c_k|L_k)I.
# For each k, |φ_k(x)| ≥ |b_k + g_kᵀd| − ½L_k‖d‖², and |b_k + g_kᵀd| ≥ |b_k| + sgn(b_k)g_kᵀd when
# b_k ≠ 0. So w(x) ≥ w(x*) + sᵀd + Σ_{k∈A}|q_kᵀd| − ½Σ_k r_kL_k‖d‖². The first-order part is
# aᵀd + γ(sᵀd + Σ_{k∈A}|q_kᵀd|) ≥ (a + γ(s + Σ_{k∈A} u_kq_k))ᵀd = 0.
# Consequences:
#   - x* is the unique global minimizer of m + γw = λf₋ + (1 − λ)f₊, λ = (1 − γ)/2. Since
#     1 − λ > 0, no x has f₋(x) < f₋(x*) and f₊(x) < f₊(x*): x* is weakly LU-efficient.
#   - f₊ ≥ m + γw, since w ≥ 0, so every sublevel set of f₊ is bounded: assumption (a) of the
#     method (Section 5) holds from every starting point.
#   - With γ = 1, x* is the unique global minimizer of f₊. With γ = 0, a = 0 (case (i) of the LP
#     test of LU d-stationarity, Section 4.1).
# B = μ + Σ_k (|c_k| + r_k)L_k satisfies assumptions (b)–(c) of the method (Section 5) on all of
# ℝⁿ: ∇h has the Lipschitz constant μ, and ∇φ_k has L_k. Without the option below, m + γw is in
# fact μ₀-strongly convex: each |φ_k| + (L_k/2)‖d‖² is convex, as the larger of two convex
# quadratics, and the rest of m + γw has a Hessian ⪰ (μ − Σ_k (|c_k| + γr_k)L_k)I ⪰ μ₀I.
#
# The nonconvex option. With `nonconvex = true`, h gains the term
# A_w Σ_j (1 − cos d_j), with A_w = 2B₀ and B₀ the B above. The term is at least 0, and its value
# and gradient vanish at x*, so (G), its consequences and the exact data at x* are kept. Its
# gradient has the Lipschitz constant A_w, so B = B₀ + A_w, rounded up. The midpoint is then not
# convex: at d = (π, …, π) its Hessian is H − A_wI, with H = μI + Σ_k c_kP_k, and
# λ_max(H) ≤ μ + Σ_k |c_k|L_k ≤ B₀ < A_w.
#
# The data. The active gradients are g_k = My_k (k ∈ A), where M = Π[I_ρ; R], with ρ = `rank_A`
# and Π a permutation of the rows, has full column rank ρ. For ρ of the active indices, chosen at
# random, y_k is a unit vector e_j, j = 1, …, ρ, and the other y_k are drawn from
# {−2, …, 2}^ρ \ {0}. So g_k ≠ 0, and span{g_k : k ∈ A} = range M has dimension exactly ρ, which
# needs ρ ≤ nA. x*, R, the inactive g_k and the v_k have entries in
# {j/4 : j = −4, …, 4}. A zero draw of y_k, v_k or w is replaced by ±e_i, with i and the sign
# drawn. r_k = j/8 with j ∈ 4:16, c_k = j/8 with j ∈ −16:16, u_k = j/8 with j ∈ −7:7,
# b_k = ±j/8 with j ∈ 4:16 for k ∉ A, and σ_k = ±1. κ_k = C/‖v_k‖², so L_k = C up to the rounding
# of κ_k, with C = `curvature`. The start is x* + δ·dir, with δ = `start_dist`, dir = w/‖w‖ and
# w drawn like v_k. dir is returned, so that experiments can use the pair x* ± δ·dir.
#
# The null direction (version 1.2.0). With ρ < n, after every other draw, z is drawn
# like v_k in ℝ^(n−ρ), so z ≠ 0, and w̃ = Π[−Rᵀz; z]. Then Mᵀw̃ = −Rᵀz + Rᵀz = 0, so w̃ is
# orthogonal to every active gradient g_k. `null_dir` is w = 2^(−e)w̃, with e the exponent of
# ‖w̃‖_∞, so that its largest entry lies in [1, 2). It is `nothing` when ρ = n. With curvature
# C = 0, every active φ_k vanishes at x* ± w. With C > 0 it does not in general, since then
# φ_k(x* ± w) = ½σ_kκ_k(v_kᵀw)².
#
# Exactness of the null direction. The entries of w̃ are multiples of 1/16 of size at most
# n − ρ < 2¹⁰, and ‖w̃‖_∞ ≥ 1/4, so e ∈ [−2, 9] and the entries of w are multiples of 2⁻¹³ of
# size below 2. Those of the active g_k are multiples of 1/4 of size at most 2ρ ≤ 2¹¹. So every
# product g_kiw_i and every partial sum of g_kᵀw is a multiple of 2⁻¹⁵ of size below 2²², with a
# numerator below 2³⁷: g_kᵀw = 0 in Float64, in any order of summation. x* ± w is exact, its
# entries being multiples of 2⁻¹³ of size below 3, and so is its difference with x*.
#
# Exactness. γ must be a multiple of 2⁻¹⁰. Then the g_k are multiples of 1/4, s + Σ_{k∈A} u_kq_k
# a multiple of 2⁻⁸, and a, p and Σ_k c_kg_k multiples of 2⁻¹⁸. Their entries, and those of every
# partial sum, have size at most 8ρ·nA + 4K < 2²⁸ for n ≤ 2¹⁰ and K ≤ 2¹⁴. So all of them are
# exact in Float64, in any order of summation. At x*, d = 0 exactly, so `model_data` returns a, b
# and J = G exactly, and the plant holds for the computed data, not only up to rounding. μ and B
# are computed in rational arithmetic from the stored data and rounded up, so the inequalities
# above hold for the stored values.
#
# Random draws. A SplitMix64 generator of our own, with the constants of Vigna's reference
# splitmix64.c (prng.di.unimi.it), checked against published outputs in the tests. It is seeded
# by `seed`. Integers in a range are drawn by rejection, without bias. So the stream and the grid
# values drawn do not depend on the Julia version, while a new version may change the streams of
# `Random`. The rest is ordinary floating-point computation (norms, κ_k, dir). The name ends
# with a 10-character hash of the data and of `SYNTHETIC_VERSION`, a fingerprint: two different
# problems share a name only by a hash collision. The version changes whenever
# the draws or the construction change.

const SYNTHETIC_VERSION = "1.2.0"     # 1.2.0: the null direction, drawn last. The data
                                      # are those of 1.1.0, the names are not.

# SplitMix64: state increment and output mix of the reference implementation.
mutable struct _SplitMix64
    s::UInt64
end

function _next!(g::_SplitMix64)
    g.s += 0x9e3779b97f4a7c15
    z = g.s
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

# A uniform integer in lo:hi (hi − lo < 2⁶³), by rejection: the accepted values [0, bound) are a
# whole number of copies of the range.
function _randint!(g::_SplitMix64, lo::Int, hi::Int)
    span = UInt64(hi - lo + 1)
    bound = (typemax(UInt64) ÷ span) * span
    while true
        z = _next!(g)
        z < bound && return lo + Int(z % span)
    end
end

_grid!(g::_SplitMix64, lo::Int, hi::Int, den::Int) = _randint!(g, lo, hi) / den
_sign!(g::_SplitMix64) = _randint!(g, 0, 1) == 1 ? 1.0 : -1.0

# A vector with entries j/4, j ∈ −4:4, with a zero draw replaced by ±e_i, i and the sign drawn.
function _gridvec!(g::_SplitMix64, n::Int)
    v = [_grid!(g, -4, 4, 4) for _ in 1:n]
    if all(iszero, v)
        i = _randint!(g, 1, n)
        v[i] = _sign!(g)
    end
    return v
end

# The least Float64 that is at least the rational q, for 0 < q < floatmax(Float64). The first
# guess is computed at the fixed BigFloat precision 128, not the ambient one, and is then corrected
# by exact comparisons in both directions.
function _round_up(q::Rational{BigInt})
    f = setprecision(BigFloat, 128) do
        Float64(BigFloat(numerator(q)) / BigFloat(denominator(q)))
    end
    while Rational{BigInt}(f) < q
        f = nextfloat(f)
    end
    while Rational{BigInt}(prevfloat(f)) >= q
        f = prevfloat(f)
    end
    return f
end

"""
    synthetic_problem(; n, K, nA, rank_A = min(max(nA, 1), n), gamma = 0.5, curvature = 1.0,
                      mu0 = 1.0, nonconvex = false, start_dist = 1.0, seed = 1)
        -> (problem, B, plant)

A synthetic problem with K quadratic φ_k, of which the first `nA` are active at the planted point
x*, as described at the top of this file. `plant` holds `x` (= x*), `active` (= 1:nA), `gamma`,
`u`, `a` (= ∇m(x*)), `mu`, `mu0`, `rank` (the dimension of span{g_k : k ∈ A}, exactly `rank_A`,
or 0 if nA = 0), `dir` (the unit direction of the start), `null_dir` (a direction orthogonal to
the active gradients, `nothing` if rank_A = n), `nonconvex` and `version`. `B` is the
constant of assumption (c) of the method (Section 5), valid on all of ℝⁿ. The problem name ends
with a hash of the data, a fingerprint (see the top of this file).

Arguments: 1 ≤ n ≤ 1024, 0 ≤ nA ≤ K, 1 ≤ K ≤ 16384, 1 ≤ rank_A ≤ n and rank_A ≤ nA if nA ≥ 1,
gamma in [0, 1] and a multiple of 2⁻¹⁰, 0 ≤ curvature ≤ 2²⁰, 0 < mu0 ≤ 2²⁰,
0 ≤ start_dist ≤ 2²⁰, and 0 ≤ seed ≤ typemax(UInt64). The reals are converted to Float64 first,
then checked and used as converted.
"""
function synthetic_problem(; n::Integer, K::Integer, nA::Integer,
                           rank_A::Integer = min(max(nA, 1), n), gamma::Real = 0.5,
                           curvature::Real = 1.0, mu0::Real = 1.0, nonconvex::Bool = false,
                           start_dist::Real = 1.0, seed::Integer = 1)
    γ, C, μ0, δ = Float64(gamma), Float64(curvature), Float64(mu0), Float64(start_dist)
    1 <= n <= 1024 || throw(ArgumentError("need 1 ≤ n ≤ 1024"))
    1 <= K <= 16384 || throw(ArgumentError("need 1 ≤ K ≤ 16384"))
    0 <= nA <= K || throw(ArgumentError("need 0 ≤ nA ≤ K"))
    (1 <= rank_A <= n && (nA == 0 || rank_A <= nA)) ||
        throw(ArgumentError("need 1 ≤ rank_A ≤ n, and rank_A ≤ nA if nA ≥ 1"))
    (0 <= γ <= 1 && isinteger(ldexp(γ, 10))) ||
        throw(ArgumentError("need gamma in [0, 1], a multiple of 2⁻¹⁰"))
    0 <= C <= 2.0^20 || throw(ArgumentError("need 0 ≤ curvature ≤ 2²⁰"))
    0 < μ0 <= 2.0^20 || throw(ArgumentError("need 0 < mu0 ≤ 2²⁰"))
    0 <= δ <= 2.0^20 || throw(ArgumentError("need 0 ≤ start_dist ≤ 2²⁰"))
    0 <= seed <= typemax(UInt64) || throw(ArgumentError("need 0 ≤ seed ≤ typemax(UInt64)"))
    n, K, nA, ρ = Int(n), Int(K), Int(nA), Int(rank_A)
    g = _SplitMix64(UInt64(seed))

    xs = [_grid!(g, -4, 4, 4) for _ in 1:n]
    # M = Π[I_ρ; R], with Π a random permutation of the rows (Fisher–Yates).
    M = zeros(n, ρ)
    for j in 1:ρ
        M[j, j] = 1.0
    end
    for i in ρ+1:n, j in 1:ρ
        M[i, j] = _grid!(g, -4, 4, 4)
    end
    R = M[ρ+1:n, :]                                       # for the null direction, below
    perm = collect(1:n)
    for i in n:-1:2
        j = _randint!(g, 1, i)
        perm[i], perm[j] = perm[j], perm[i]
    end
    M = M[perm, :]
    # The active indices that get y_k = e_j: the first ρ entries of a partial Fisher–Yates shuffle.
    pos = collect(1:nA)
    for i in 1:min(ρ, nA)
        j = _randint!(g, i, nA)
        pos[i], pos[j] = pos[j], pos[i]
    end
    unit = zeros(Int, nA)
    for j in 1:min(ρ, nA)
        unit[pos[j]] = j
    end
    G = zeros(K, n)
    for k in 1:nA
        y = zeros(ρ)
        if unit[k] > 0
            y[unit[k]] = 1.0
        else
            y .= [Float64(_randint!(g, -2, 2)) for _ in 1:ρ]
            if all(iszero, y)
                i = _randint!(g, 1, ρ)
                y[i] = _sign!(g)
            end
        end
        G[k, :] .= M * y
    end
    for k in nA+1:K, i in 1:n
        G[k, i] = _grid!(g, -4, 4, 4)
    end
    V = zeros(K, n)
    for k in 1:K
        V[k, :] .= _gridvec!(g, n)
    end
    σ = [_sign!(g) for _ in 1:K]
    r = [_grid!(g, 4, 16, 8) for _ in 1:K]
    c = [_grid!(g, -16, 16, 8) for _ in 1:K]
    b = zeros(K)
    for k in nA+1:K
        b[k] = _sign!(g) * _grid!(g, 4, 16, 8)
    end
    u = [_grid!(g, -7, 7, 8) for _ in 1:nA]
    w0 = _gridvec!(g, n)
    # The null direction, drawn after every other draw (see the top of this file), all exact.
    null_dir = nothing
    if ρ < n
        z = _gridvec!(g, n - ρ)
        wt = vcat(-(transpose(R) * z), z)[perm]
        null_dir = ldexp.(wt, -exponent(maximum(abs, wt)))
    end

    # The plant: a = −γ(s + Σ_{k∈A} u_k q_k), then p = a − Σ_k c_k g_k, all exact.
    t = zeros(n)
    for k in nA+1:K
        t .+= (r[k] * sign(b[k])) .* G[k, :]
    end
    for k in 1:nA
        t .+= (u[k] * r[k]) .* G[k, :]
    end
    a = -γ .* t
    p = a .- transpose(G) * c

    # Curvature, μ and B, exactly from the stored data, rounded up.
    nv2 = [sum(abs2, V[k, :]) for k in 1:K]               # multiples of 1/16, exact
    κ = C ./ nv2
    wc = σ .* κ                                           # the factors σ_k κ_k
    L = [Rational{BigInt}(κ[k]) * Rational{BigInt}(nv2[k]) for k in 1:K]
    Sγ = sum((abs(Rational{BigInt}(c[k])) + Rational{BigInt}(γ) * Rational{BigInt}(r[k])) * L[k]
             for k in 1:K)
    μ = _round_up(Rational{BigInt}(μ0) + Sγ)
    S1 = sum((abs(Rational{BigInt}(c[k])) + Rational{BigInt}(r[k])) * L[k] for k in 1:K)
    B0 = _round_up(Rational{BigInt}(μ) + S1)
    Aw = nonconvex ? 2 * B0 : 0.0                         # exact
    B = nonconvex ? _round_up(Rational{BigInt}(B0) + Rational{BigInt}(Aw)) : B0

    φ(x) = (d = x .- xs; vd = V * d; 0.5 .* wc .* vd .^ 2 .+ G * d .+ b)
    Jφ(x) = (d = x .- xs; vd = V * d; (wc .* vd) .* V .+ G)
    if nonconvex
        h = x -> (d = x .- xs; dot(p, d) + μ / 2 * dot(d, d) + Aw * sum(1 .- cos.(d)))
        ∇h = x -> (d = x .- xs; p .+ μ .* d .+ Aw .* sin.(d))
    else
        h = x -> (d = x .- xs; dot(p, d) + μ / 2 * dot(d, d))
        ∇h = x -> p .+ μ .* (x .- xs)
    end
    dir = w0 ./ norm(w0)                                  # normalized first
    x0 = xs .+ δ .* dir

    data = vcat(xs, vec(G), vec(V), wc, b, c, r, p, [μ, Aw])
    tag = Vector{UInt8}(codeunits(SYNTHETIC_VERSION))
    hash = bytes2hex(sha256(vcat(tag, reinterpret(UInt8, data))))[1:10]
    name = "synthetic_n$(n)_K$(K)_A$(nA)_rho$(ρ)_" * (nonconvex ? "nc_" : "") * hash
    problem = IntervalCoefficientProblem(name, n, K, h, ∇h, φ, Jφ, c, r, x0)
    plant = (x = xs, active = collect(1:nA), gamma = γ, u = u, a = a, mu = μ, mu0 = μ0,
             rank = nA == 0 ? 0 : ρ, dir = dir, null_dir = null_dir, nonconvex = nonconvex,
             version = SYNTHETIC_VERSION)
    return (problem = problem, B = B, plant = plant)
end
