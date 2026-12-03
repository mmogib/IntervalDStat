# synthetic_rs.jl — Synthetic response surfaces with interval coefficients
#
# The generator of the second application of the numerical experiments (Section 6.4). The real
# data are small (n = 2–4), and the generator scales the problem to n up to about
# 40. It runs the pipeline of `nist_response_surface` on a simulated experiment in p coded
# factors: a design, a true quadratic model plus noise, least squares, Bonferroni intervals
# (`coefficient_intervals`), and `response_surface_problem`.
#
# The design. For every pair of factors i < j, the four runs with (z_i, z_j) = (±1, ±1) and the
# other factors at 0, then n0 centre runs: N = 2p(p − 1) + n0 runs, a design of Box–Behnken type
# with the pairs as blocks. Every run has at most two nonzero factors, so XᵀX is block diagonal:
# 4(p − 1)I for the main effects, 4I for the interactions, and, for the constant and the squares,
#   G = [N, 4(p − 1)1ᵀ; 4(p − 1)1, 4(p − 2)I + 4·11ᵀ].
# G has the eigenvalue 4(p − 2) on the vectors (0, v) with v ⊥ 1. On the span of (1, 0) and
# (0, 1/√p) it is [N, 4(p − 1)√p; 4(p − 1)√p, 8(p − 1)], with determinant 8(p − 1)n0. So X has
# full column rank when p ≥ 3 and n0 ≥ 1. Over the accepted arguments, λ_min(XᵀX) is at least
# min(4, det/trace) ≥ 312/3433 > 1/12 and λ_max(XᵀX) ≤ N + 8(p − 1) ≤ 3532, so cond(X) < 210.
# The pivoted QR of `ols_fit` has |R_PP| ≥ σ_min(X) and |R_11| ≤ σ_max(X), so its rank test
# passes, up to the rounding of the factorization. The standard errors are s/(2√(p − 1)) for the
# z_i and s/2 for the z_i z_j, with s the residual standard deviation.
#
# The true model. The intercept is 0. A random set of n_main factors is active. An active main
# effect is ±effect, an inactive one 0. An interaction z_i z_j of two active factors is ±effect/2
# with probability p_int, and 0 otherwise. Every other interaction is 0 (strong heredity). The
# square z_i² of an active factor is ±curvature, and that of an inactive factor 0, so only the
# active factors enter the true response. With `all_squares = true`, every
# square is ±curvature, a control with dense curvature. The signs are uniform and independent.
# An interaction is drawn as v < p_int with v uniform on the 2⁻⁵³ grid, so its probability is
# p_int rounded up to a multiple of 2⁻⁵³. Run r has the response y_r = x_rᵀβ + σε_r, with
# σ = `sigma` and ε_r standard normal by the Box–Muller transform, up to the 2⁻⁵³ grid of its
# uniforms.
#
# The radii r_k = t·se_k. With 0.5 ≤ level < 1, the tail probability of the
# quantile is at most 1/4, so t > 0. Full rank makes every se_k a positive multiple of the
# residual standard deviation s. So the radii are positive whenever the computed residual is
# nonzero. A zero computed residual is a numerical failure, which `IntervalCoefficientProblem`
# refuses. For exact continuous Gaussian noise it has probability zero, since N > P. No such
# statement is made for the grid of the sampler.
#
# The ridge weight μ, so that assumption (a) of the method (Section 5) holds from every start.
# Let ĉ be the midpoints of the problem (c for :min, −c for :max). With u = z_i z_j,
# ĉ_ij u + r_ij|u| ≥ −2N_ij|z_i||z_j|, with N_ij = max(|ĉ_ij| − r_ij, 0)/2, and
# 2|z_i||z_j| ≤ z_i² + z_j². The square z_i² contributes (ĉ_ii + r_ii)z_i², the linear term at
# least −|ĉ_i||z_i|, and the constant ĉ_0 + r_0. So
#   f₊(z) ≥ Σ_i (μ/2 + ĉ_ii + r_ii − R_i)z_i² − Σ_i |ĉ_i||z_i| + ĉ_0 + r_0,   R_i = Σ_{j≠i} N_ij.
# With μ_c = 2 max(0, max_i (R_i − ĉ_ii − r_ii)) and μ ≥ μ_c + mu, every coefficient of z_i² is
# at least mu/2 > 0. So f₊ is coercive, and every sublevel set is bounded. μ_c and μ are computed
# in rational arithmetic from the stored c and r, and μ is rounded up, so this holds for the
# stored values. B = μ + Σ_k (|c_k| + r_k)L_k, computed the same way and rounded up, satisfies
# assumptions (b)–(c) of the method on all of ℝᵖ, as `response_surface_bound` does.
#
# The kinks. Every kink lies on a coordinate hyperplane. At a point with the zero set
# S = {i : z_i = 0}, the active φ_k are z_i and z_i² for i ∈ S, and z_i z_j with i or j in S:
# 2|S| + |S|(p − |S|) + |S|(|S| − 1)/2 of them, whose gradients span {e_i : i ∈ S}, a rank of
# |S|. The z_i² and the z_i z_j with both factors in S have zero gradient, so only the z_i and
# the z_i z_j with one factor in S give nonzero active gradients, all parallel to some e_i.
# At the design centre z = 0, s = 0 and the active gradients are r_i e_i and 0, so the
# centre is LU d-stationary if and only if |ĉ_i| ≤ r_i for every i: no main effect is
# significant.
#
# Random draws. The SplitMix64 generator of synthetic.jl, seeded by `seed`: a random permutation
# of the factors (the first n_main are active), then the signs and the interaction draws in the
# order of `quadratic_terms`, then the noise in run order. The fit, the intervals and the normal
# draws are ordinary floating-point computations. The fit uses LAPACK, so the last bits of c and
# r, and so the name, can depend on the BLAS build. The name is `synthrs_p<p>_` followed by
# `response_surface_hash`, a fingerprint of the objective, as for the NIST problems: two
# problems with different data share a name only by a hash collision. The version is returned in
# `truth`. It changes whenever the draws or the construction change.

const SYNTH_RS_VERSION = "1.1.0"

# A standard normal draw by the Box–Muller transform, from two uniforms v₁, v₂ on [0, 1):
# √(−2 log(1 − v₁)) cos(2πv₂). Since 1 − v₁ ∈ [2⁻⁵³, 1], the value is finite, with absolute value
# at most √(106 log 2) < 8.6.
function _randnormal!(g::_SplitMix64)
    v1 = _randfloat!(g)
    v2 = _randfloat!(g)
    return sqrt(-2 * log1p(-v1)) * cospi(2 * v2)
end

# The design: for every pair i < j the runs (z_i, z_j) = (±1, ±1), the other factors at 0, then
# n0 centre runs.
function _pair_design(p::Int, n0::Int)
    Z = zeros(2 * p * (p - 1) + n0, p)
    run = 0
    for i in 1:p, j in i+1:p, (a, b) in ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0))
        run += 1
        Z[run, i], Z[run, j] = a, b
    end
    return Z
end

"""
    synthetic_response_surface(; p, n0 = 3, n_main = cld(p, 4), effect = 1.0, p_int = 0.5,
                               curvature = 0.5, all_squares = false, sigma = 1.0,
                               level = 0.95, simultaneous = true, mu = 1.0, sense = :min,
                               seed = 1)
        -> (problem, B, intervals, truth)

A response surface in `p` coded factors, fitted to a simulated experiment, as described at the
top of this file. `problem` is the `response_surface_problem` of the fitted intervals, with the
ridge weight μ and the start at the design centre. `B` is the constant of assumption (c) of the
method (Section 5), valid on all of ℝᵖ. `intervals` is the result of `coefficient_intervals`
(`level`, `simultaneous`). `truth` holds `beta` (the true coefficients, in the order of
`quadratic_terms(p)`), `active` (the active factors, sorted: those with a main effect, and with
`all_squares = false` the only ones in the true response), `design` (the runs), `y` (the
responses), `mu` (= μ), `mu_c` (μ_c, rounded up) and `version`.

Arguments: 3 ≤ p ≤ 40, 1 ≤ n0 ≤ 100, 0 ≤ n_main ≤ p, 0 ≤ effect ≤ 10³, 0 ≤ p_int ≤ 1,
0 ≤ curvature ≤ 10³, 10⁻³ ≤ sigma ≤ 10³, 0.5 ≤ level < 1, 0 < mu ≤ 10⁶, sense `:min` or `:max`,
and 0 ≤ seed ≤ typemax(UInt64). The reals are converted to Float64 first, then checked and used
as converted.
"""
function synthetic_response_surface(; p::Integer, n0::Integer = 3,
                                    n_main::Integer = cld(p, 4), effect::Real = 1.0,
                                    p_int::Real = 0.5, curvature::Real = 0.5,
                                    all_squares::Bool = false,
                                    sigma::Real = 1.0, level::Real = 0.95,
                                    simultaneous::Bool = true, mu::Real = 1.0,
                                    sense::Symbol = :min, seed::Integer = 1)
    ef, pin, cv = Float64(effect), Float64(p_int), Float64(curvature)
    σ, lv, mg = Float64(sigma), Float64(level), Float64(mu)
    3 <= p <= 40 || throw(ArgumentError("need 3 ≤ p ≤ 40"))
    1 <= n0 <= 100 || throw(ArgumentError("need 1 ≤ n0 ≤ 100"))
    0 <= n_main <= p || throw(ArgumentError("need 0 ≤ n_main ≤ p"))
    0 <= ef <= 1e3 || throw(ArgumentError("need 0 ≤ effect ≤ 10³"))
    0 <= pin <= 1 || throw(ArgumentError("need 0 ≤ p_int ≤ 1"))
    0 <= cv <= 1e3 || throw(ArgumentError("need 0 ≤ curvature ≤ 10³"))
    1e-3 <= σ <= 1e3 || throw(ArgumentError("need 10⁻³ ≤ sigma ≤ 10³"))
    0.5 <= lv < 1 || throw(ArgumentError("need 0.5 ≤ level < 1"))
    0 < mg <= 1e6 || throw(ArgumentError("need 0 < mu ≤ 10⁶"))
    sense in (:min, :max) || throw(ArgumentError("need sense :min or :max"))
    0 <= seed <= typemax(UInt64) || throw(ArgumentError("need 0 ≤ seed ≤ typemax(UInt64)"))
    p, n0, nm = Int(p), Int(n0), Int(n_main)
    g = _SplitMix64(UInt64(seed))

    # The active factors: the first n_main entries of a random permutation (Fisher–Yates).
    perm = collect(1:p)
    for i in p:-1:2
        j = _randint!(g, 1, i)
        perm[i], perm[j] = perm[j], perm[i]
    end
    isact = falses(p)
    isact[perm[1:nm]] .= true

    # The true coefficients, in the order of the terms.
    terms = quadratic_terms(p)
    β = zeros(length(terms))
    for (k, (i, j)) in enumerate(terms)
        if i == 0
            continue                                      # the intercept is 0
        elseif j == 0
            isact[i] && (β[k] = ef * _sign!(g))
        elseif i < j
            if isact[i] && isact[j] && _randfloat!(g) < pin
                β[k] = ef / 2 * _sign!(g)
            end
        elseif all_squares || isact[i]
            β[k] = cv * _sign!(g)
        end
    end

    # The experiment and the fit.
    Z = _pair_design(p, n0)
    X = design_matrix(Z, terms)
    y = X * β
    for run in eachindex(y)
        y[run] += σ * _randnormal!(g)
    end
    iv = coefficient_intervals(X, y; level = lv, simultaneous = simultaneous)

    # μ and B, exactly from the stored c and r, rounded up.
    Q(x) = Rational{BigInt}(x)
    ĉ = sense == :min ? iv.c : -iv.c
    R = zeros(Rational{BigInt}, p)
    D = zeros(Rational{BigInt}, p)
    for (k, (i, j)) in enumerate(terms)
        if i > 0 && j > i
            Nk = max(abs(Q(ĉ[k])) - Q(iv.r[k]), 0) / 2
            R[i] += Nk
            R[j] += Nk
        elseif i > 0 && j == i
            D[i] = Q(ĉ[k]) + Q(iv.r[k])
        end
    end
    μc = 2 * max(0, maximum(R[i] - D[i] for i in 1:p))
    μ = _round_up(μc + Q(mg))
    B = _round_up(Q(μ) + sum((abs(Q(iv.c[k])) + Q(iv.r[k])) * Q(_term_curvature(t))
                             for (k, t) in enumerate(terms)))

    problem = response_surface_problem(iv.c, iv.r, terms, p; μ = μ, sense = sense,
                                       name = "synthrs_p$(p)")
    truth = (beta = β, active = sort(perm[1:nm]), design = Z, y = y, mu = μ,
             mu_c = μc > 0 ? _round_up(μc) : 0.0, version = SYNTH_RS_VERSION)
    return (problem = problem, B = B, intervals = iv, truth = truth)
end
