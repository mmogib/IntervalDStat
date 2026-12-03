# ranking.jl — Ranking from pairwise comparisons with interval win probabilities
#
# Model. Objects 1..N with scores x. Pair e = (i, j):
#
#   φ_e(x) = x_i − x_j,
#   h(x)   = (κ/2)‖x‖² + Σ_e ω_e sp(φ_e(x)),        sp(z) = log(1 + eᶻ),
#   C_e    = [−ω_e u_e, −ω_e ℓ_e],                   [ℓ_e, u_e] ∋ P(i beats j),
#
# with weights ω_e > 0 summing to one. For a fixed probability p_e the objective is the
# ridge-penalized Bradley–Terry loss Σ_e ω_e (sp(φ_e) − p_e φ_e). The midpoint and radius are
#   c_e = −ω_e (ℓ_e + u_e)/2,   r_e = ω_e (u_e − ℓ_e)/2.

import Distributions

# ============================================================================
# Probability intervals
# ============================================================================

"""
    clopper_pearson(x, n, α) -> (ℓ, u)

Two-sided Clopper–Pearson interval of level 1 − α for a binomial probability, from `x` successes
in `n` trials: ℓ is the α/2 quantile of Beta(x, n − x + 1) (0 when x = 0), u the 1 − α/2 quantile
of Beta(x + 1, n − x) (1 when x = n).
"""
function clopper_pearson(x::Integer, n::Integer, α::Real)
    (n >= 1 && 0 <= x <= n) || throw(ArgumentError("need n ≥ 1 and 0 ≤ x ≤ n"))
    0 < α < 1 || throw(ArgumentError("need 0 < α < 1"))
    ℓ = x == 0 ? 0.0 : Distributions.quantile(Distributions.Beta(x, n - x + 1), α / 2)
    u = x == n ? 1.0 : Distributions.quantile(Distributions.Beta(x + 1, n - x), 1 - α / 2)
    return (ℓ, u)
end

"""
    probability_intervals(d::PairwiseData; level = 0.95, simultaneous = true) -> (ℓ, u)

Clopper–Pearson intervals for P(i[e] beats j[e]), one per pair. With `simultaneous = true` the
Bonferroni correction α/K gives joint coverage at least `level` over all K pairs.
"""
function probability_intervals(d::PairwiseData; level::Real = 0.95, simultaneous::Bool = true)
    α = 1 - level
    simultaneous && (α /= npairs(d))
    K = npairs(d)
    ℓ, u = zeros(K), zeros(K)
    for e in 1:K
        ℓ[e], u[e] = clopper_pearson(d.wins[e], d.n[e], α)
    end
    return ℓ, u
end

# ============================================================================
# The interval-coefficient problem
# ============================================================================

softplus(z) = z > 0 ? z + log1p(exp(-z)) : log1p(exp(z))
logistic(z) = z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z))

"""
    incidence(d::PairwiseData) -> D

The sparse K×N matrix with row e equal to (e_i − e_j)ᵀ, so φ(x) = D x. It has 2K nonzeros, so
products with it cost O(K).
"""
function incidence(d::PairwiseData)
    K = npairs(d)
    return sparse(vcat(1:K, 1:K), vcat(d.i, d.j), vcat(ones(K), -ones(K)), K, d.N)
end

"""
    problem_hash(d::PairwiseData; κ, level, simultaneous) -> String

A 10-character content identity of a ranking problem: the items, the pairs, the counts and the
model settings. Two problems with the same hash have the same objective.
"""
function problem_hash(d::PairwiseData; κ::Real, level::Real, simultaneous::Bool)
    s = join((d.N, join(d.items, ","), join(d.i, ","), join(d.j, ","), join(d.n, ","),
              join(d.wins, ","), κ, level, simultaneous), "|")
    return bytes2hex(sha256(s))[1:10]
end

"""
    ranking_problem(d::PairwiseData; κ = 1.0, level = 0.95, simultaneous = true, x0 = zeros(N))
        -> IntervalCoefficientProblem

The ranking objective above, with weights ω_e = n_e / Σ n (the share of all comparisons) and
Clopper–Pearson intervals from `probability_intervals`. The Jacobian is the sparse incidence
matrix. The problem name ends with `problem_hash`, a fingerprint of the data and settings, so two
different problems share a database key only by a hash collision.
"""
function ranking_problem(d::PairwiseData; κ::Real = 1.0, level::Real = 0.95,
                         simultaneous::Bool = true, x0::AbstractVector = zeros(d.N))
    κ > 0 || throw(ArgumentError("need κ > 0"))
    ℓ, u = probability_intervals(d; level = level, simultaneous = simultaneous)
    ω = d.n ./ sum(d.n)
    D = incidence(d)
    c = -ω .* (ℓ .+ u) ./ 2
    r = ω .* (u .- ℓ) ./ 2
    h(x) = κ / 2 * dot(x, x) + sum(ω .* softplus.(D * x))
    ∇h(x) = κ .* x .+ D' * (ω .* logistic.(D * x))
    tag = isempty(d.name) ? "ranking" : "ranking_" * d.name
    name = tag * "_" * problem_hash(d; κ = κ, level = level, simultaneous = simultaneous)
    return IntervalCoefficientProblem(name, d.N, npairs(d), h, ∇h, x -> D * x, x -> D, c, r, x0)
end

"""
    ranking_curvature_bound(d::PairwiseData; κ = 1.0) -> B

A global Lipschitz constant for ∇m: κ + λ_max(Dᵀ diag(ω) D)/4, with ω as in `ranking_problem`.
The matrix Dᵀ diag(ω) D is the weighted graph Laplacian, built directly as an N×N matrix. The
bound never exceeds the conservative κ + 1/2.
"""
function ranking_curvature_bound(d::PairwiseData; κ::Real = 1.0)
    ω = d.n ./ sum(d.n)
    L = zeros(d.N, d.N)
    for e in 1:npairs(d)
        i, j = d.i[e], d.j[e]
        L[i, i] += ω[e]
        L[j, j] += ω[e]
        L[i, j] -= ω[e]
        L[j, i] -= ω[e]
    end
    return κ + eigmax(Symmetric(L)) / 4
end
