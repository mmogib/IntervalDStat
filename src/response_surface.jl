# response_surface.jl — Response surface with interval coefficients
#
# Second application of the numerical experiments (Section 6.4). The coefficients are
# least-squares estimates with Bonferroni simultaneous confidence intervals.
# This is the two-step tolerance construction of Hladík and Černý (FSS 2012, §2.1): centres
# from least squares, radii proportional to the standard errors.
#
# Model, in coded factor levels z ∈ ℝᵖ, with the fitted interval response F(z) = Σ_k C_k φ_k(z),
# φ_k ∈ {1, z_i, z_i z_j (i<j), z_i²}, and the ridge term H(z) = (μ/2)‖z‖² of ridge analysis:
#   sense = :min   minimizes G = H + F;
#   sense = :max   maximizes F under the same ridge penalty, by minimizing H − F.
# The ridge term is a penalty in both senses. The constant term has no kink,
# and the squares z_i² never change sign, so the kinks come from the z_i and the z_i z_j.
#
# Standard errors come from a pivoted QR factorization, never from inverting
# XᵀX; the t quantile is computed from its tail probability; μ must be finite; and the problem
# name ends with a content hash.

# Distributions (the Student-t quantile) is imported in ranking.jl, which is included first.

# ============================================================================
# Terms of the full quadratic model
# ============================================================================

"""
    quadratic_terms(p) -> Vector{Tuple{Int,Int}}

The terms of the full quadratic model in `p` factors, as index pairs: `(0, 0)` the constant,
`(i, 0)` the linear term z_i, `(i, j)` with i < j the interaction z_i z_j, `(i, i)` the square.
The order is constant, linear, interactions, squares.
"""
function quadratic_terms(p::Int)
    p >= 1 || throw(ArgumentError("need p ≥ 1"))
    T = [(0, 0)]
    append!(T, [(i, 0) for i in 1:p])
    append!(T, [(i, j) for i in 1:p for j in i+1:p])
    append!(T, [(i, i) for i in 1:p])
    return T
end

function _term_value(z, t::Tuple{Int,Int})
    i, j = t
    i == 0 && return 1.0
    j == 0 && return z[i]
    return z[i] * z[j]
end

function _term_grad!(g, z, t::Tuple{Int,Int})
    fill!(g, 0.0)
    i, j = t
    if i == 0
    elseif j == 0
        g[i] = 1.0
    elseif i == j
        g[i] = 2 * z[i]
    else
        g[i] = z[j]
        g[j] = z[i]
    end
    return g
end

# Spectral norm of the Hessian of a term: 0 for constant and linear, 1 for z_i z_j, 2 for z_i².
_term_curvature(t::Tuple{Int,Int}) = t[1] == 0 || t[2] == 0 ? 0.0 : t[1] == t[2] ? 2.0 : 1.0

"""
    design_matrix(Z, terms) -> X

Row r is the vector of term values at the run Z[r, :].
"""
design_matrix(Z::AbstractMatrix, terms) =
    [_term_value(view(Z, r, :), t) for r in 1:size(Z, 1), t in terms]

# ============================================================================
# Least squares and confidence intervals
# ============================================================================

# ‖v‖₂ computed on v divided by its largest entry. LinearAlgebra's `norm` squares short vectors
# unscaled whenever the squares are representable, and subnormal squares lose precision.
function _scaled_norm(v::AbstractVector)
    m = maximum(abs, v; init = 0.0)
    m == 0 && return 0.0
    return m * norm(v ./ m)
end

"""
    ols_fit(X, y) -> (β, se, df, s, residuals)

Ordinary least squares with standard errors se_j = s √((XᵀX)⁻¹)_jj and s = ‖residual‖/√df,
df = runs − terms. Both come from the pivoted QR factorization X Π = QR: then
(XᵀX)⁻¹ = Π R⁻¹ R⁻ᵀ Πᵀ, so √((XᵀX)⁻¹)_jj is the norm of a row of R⁻¹. Nothing is squared, so a
well-conditioned design at an extreme common scale gives finite standard errors. A
design whose smallest |R_ii| is below max(N, P) · eps · |R_11| is refused as numerically
rank-deficient.

X and y are converted to Float64 first, and the converted arrays must be finite; they are used
for the factorization, the solve and the residuals alike.
"""
function ols_fit(X::AbstractMatrix, y::AbstractVector)
    X64, y64 = Matrix{Float64}(X), Vector{Float64}(y)
    N, P = size(X64)
    length(y64) == N || throw(DimensionMismatch("X has $N rows, y has $(length(y64)) entries"))
    N > P || throw(ArgumentError("need more runs than terms"))
    (all(isfinite, X64) && all(isfinite, y64)) ||
        throw(ArgumentError("X and y must be finite in Float64"))
    F = qr(X64, ColumnNorm())
    R = UpperTriangular(F.R)
    dR = abs.(diag(R))
    dR[end] > max(N, P) * eps() * dR[1] ||
        throw(ArgumentError("the design matrix is numerically rank-deficient"))
    β = F \ y64
    res = y64 .- X64 * β
    df = N - P
    s = _scaled_norm(res) / sqrt(df)
    Rinv = inv(R)
    se = zeros(P)
    for j in 1:P
        se[F.p[j]] = s * _scaled_norm(Rinv[j, :])  # row j of R⁻¹ belongs to column F.p[j]
    end
    all(isfinite, β) && all(isfinite, se) ||
        throw(ArgumentError("the fit is not representable in Float64"))
    return (β = β, se = se, df = df, s = s, residuals = res)
end

"""
    coefficient_intervals(X, y; level = 0.95, simultaneous = true) -> (c, r, t, fit)

Midpoints `c = β̂` and radii `r = t · se` of t-based confidence intervals. With
`simultaneous = true`, the Bonferroni quantile t_{1−(1−level)/(2P), df} gives joint coverage at
least `level` for all P coefficients. Otherwise t_{1−(1−level)/2, df}. The quantile is computed
as −t_{α', df} from the tail probability α', which stays accurate for `level` close to 1.
"""
function coefficient_intervals(X::AbstractMatrix, y::AbstractVector; level::Real = 0.95,
                               simultaneous::Bool = true)
    0 < level < 1 || throw(ArgumentError("need 0 < level < 1"))
    fit = ols_fit(X, y)
    P = length(fit.β)
    α = 1 - level
    tail = simultaneous ? α / (2P) : α / 2
    t = -Distributions.quantile(Distributions.TDist(fit.df), tail)
    return (c = fit.β, r = t .* fit.se, t = t, fit = fit)
end

# ============================================================================
# The interval-coefficient problem
# ============================================================================

"""
    response_surface_hash(c, r, terms, p; μ, sense) -> String

A 10-character fingerprint of a response-surface problem: a hash of the dimension, the ordered
terms, the coefficient midpoints and radii, μ and the sense. Two problems with different data
share a hash only by a hash collision.
"""
function response_surface_hash(c, r, terms, p::Int; μ::Real, sense::Symbol)
    s = join((p, join(terms, ","), join(c, ","), join(r, ","), μ, sense), "|")
    return bytes2hex(sha256(s))[1:10]
end

"""
    response_surface_problem(c, r, terms, p; μ = 1.0, sense = :min, name = "rs", x0 = zeros(p))
        -> IntervalCoefficientProblem

The objective (μ/2)‖z‖² + Σ_k [c_k − r_k, c_k + r_k] φ_k(z) for `sense = :min`. For
`sense = :max` the fitted response is maximized under the same ridge penalty: the objective is
(μ/2)‖z‖² − Σ_k C_k φ_k(z), so the midpoints change sign and the radii and the ridge term do not.
μ must be finite and nonnegative. The problem name is `name` followed by `response_surface_hash`.
"""
function response_surface_problem(c::AbstractVector, r::AbstractVector, terms, p::Int;
                                  μ::Real = 1.0, sense::Symbol = :min, name::String = "rs",
                                  x0::AbstractVector = zeros(p))
    length(c) == length(r) == length(terms) || throw(DimensionMismatch("c, r, terms"))
    (isfinite(μ) && μ >= 0) || throw(ArgumentError("need finite μ ≥ 0"))
    sgn = sense == :min ? 1.0 : sense == :max ? -1.0 : throw(ArgumentError("sense :min or :max"))
    K = length(terms)
    φ(z) = [_term_value(z, t) for t in terms]
    function Jφ(z)
        J = zeros(K, p)
        g = zeros(p)
        for (k, t) in enumerate(terms)
            J[k, :] .= _term_grad!(g, z, t)
        end
        return J
    end
    h(z) = μ / 2 * dot(z, z)
    ∇h(z) = μ .* z
    full = name * "_" * response_surface_hash(c, r, terms, p; μ = μ, sense = sense)
    return IntervalCoefficientProblem(full, p, K, h, ∇h, φ, Jφ, sgn .* c, r, x0)
end

"""
    response_surface_bound(c, r, terms; μ) -> B

The analytical constant of assumption (c) of the method (Section 5): B = μ + Σ_k (|c_k| + r_k) L_k,
with L_k the norm of the constant Hessian of φ_k. It is a global bound, the same for both senses.
It is 0 for an affine model with μ = 0. The method needs B > 0 (`radius_repair` refuses B = 0), so
pass a positive value in that case. μ must be finite and nonnegative.
"""
function response_surface_bound(c, r, terms; μ::Real)
    (isfinite(μ) && μ >= 0) || throw(ArgumentError("need finite μ ≥ 0"))
    return μ + sum((abs(c[k]) + r[k]) * _term_curvature(t) for (k, t) in enumerate(terms);
                   init = 0.0)
end

# The arguments of `response_surface_mu` and `response_surface_spectral_bound`: terms of the form
# of `quadratic_terms(p)` (a constant, z_i, z_i z_j with i < j, z_i²), finite c and finite r ≥ 0.
function _check_rs_terms(c, r, terms, p::Int)
    p >= 1 || throw(ArgumentError("need p ≥ 1"))
    length(c) == length(r) == length(terms) || throw(DimensionMismatch("c, r, terms"))
    ok(t) = 0 <= t[1] <= p && 0 <= t[2] <= p && (t[2] == 0 || 1 <= t[1] <= t[2])
    all(ok, terms) || throw(ArgumentError("terms must have the form of quadratic_terms($p)"))
    (all(isfinite, c) && all(x -> isfinite(x) && x >= 0, r)) ||
        throw(ArgumentError("need finite c and finite r ≥ 0"))
    return nothing
end

"""
    response_surface_mu(c, r, terms, p; sense = :min, margin = 1.0) -> (mu_c, mu)

The ridge weight of `synthetic_response_surface`, for any coefficients (s50). With ĉ = c for
`:min` and −c for `:max`, N_ij = max(|ĉ_ij| − r_ij, 0)/2 for the products, R_i = Σ_{j≠i} N_ij,
D_i = ĉ_ii + r_ii for the squares (0 for a square not in `terms`, summed over a repeated square),
and μ_c = 2 max(0, max_i (R_i − D_i)), the upper endpoint satisfies
f₊(z) ≥ Σ_i (μ/2 + D_i − R_i)z_i² − Σ_i |ĉ_i||z_i| + ĉ_0 + r_0. So μ ≥ μ_c + margin makes every
coefficient of z_i² at least margin/2, and f₊ coercive (the header of `synthetic_rs.jl`). Both are
computed in rational arithmetic from the stored values and the exact margin, and rounded up:
`mu_c` (0 when μ_c = 0) and `mu`, the exact μ_c + margin rounded up. The margin is an integer, a
rational or a floating-point number. For the coefficients of the generator they are its
`truth.mu_c` and `truth.mu`.
"""
function response_surface_mu(c::AbstractVector, r::AbstractVector, terms, p::Int;
                             sense::Symbol = :min,
                             margin::Union{Integer,Rational,AbstractFloat} = 1.0)
    _check_rs_terms(c, r, terms, p)
    sense in (:min, :max) || throw(ArgumentError("need sense :min or :max"))
    (isfinite(margin) && margin > 0) || throw(ArgumentError("need a finite margin > 0"))
    Q(x) = Rational{BigInt}(x)
    sg = sense == :min ? 1 : -1
    R = zeros(Rational{BigInt}, p)
    D = zeros(Rational{BigInt}, p)
    for (k, (i, j)) in enumerate(terms)
        ĉ = sg * Q(c[k])
        if i > 0 && j > i
            Nk = max(abs(ĉ) - Q(r[k]), 0) / 2
            R[i] += Nk
            R[j] += Nk
        elseif i > 0 && j == i
            D[i] += ĉ + Q(r[k])
        end
    end
    μc = 2 * max(0, maximum(R[i] - D[i] for i in 1:p))
    total = μc + Q(margin)
    total <= Q(floatmax(Float64)) || throw(ArgumentError("μ exceeds the Float64 range"))
    return (mu_c = μc > 0 ? _round_up(μc) : 0.0, mu = _round_up(total))
end

"""
    response_surface_spectral_bound(c, r, terms, p; μ) -> B

The constant of the B rule `spectral` (s50): B = μ + λ̄, rounded up, with λ̄ ≥ λ_max(M) for
the nonnegative symmetric matrix M = Σ_k (|c_k| + r_k)|H_k|, where |H_k| is the entrywise absolute
value of the Hessian of φ_k: M_ii = 2(|c_ii| + r_ii) for the squares and M_ij = M_ji =
|c_ij| + r_ij for the products. Since φ_k(z + d) − φ_k(z) − ∇φ_k(z)ᵀd = ½dᵀH_kd and
|dᵀH_kd| ≤ |d|ᵀ|H_k||d|, both endpoints differ from their offset model by at most
½(μ‖d‖² + |d|ᵀM|d|) ≤ (B/2)‖d‖² for every z and d. So B satisfies the bound of the model lemma
(Section 5.1) on all of ℝᵖ, which is the only use of assumption (c) of the method in the proofs of
Section 5. It is the same for both senses, and it is at most the analytic `response_surface_bound`
up to the error of λ̄.

λ̄ is the Collatz–Wielandt bound max_i (Mv)_i/v_i for a positive vector v, which is at least the
spectral radius of the nonnegative M, and so at least λ_max(M). v is the eigenvector of the
largest eigenvalue of M in floating point, in absolute value and at least floatmin. The ratio is
evaluated in rational arithmetic from the stored c and r, so λ̄ is valid whatever the error of v,
which only affects how close λ̄ is to λ_max(M). μ enters exactly, before the rounding up. B = μ
rounded up when no product or square is in `terms`, so B = 0 for an affine model with μ = 0,
which the method refuses. μ must be finite and nonnegative: an integer, a rational or a
floating-point number.
"""
function response_surface_spectral_bound(c::AbstractVector, r::AbstractVector, terms, p::Int;
                                         μ::Union{Integer,Rational,AbstractFloat})
    _check_rs_terms(c, r, terms, p)
    (isfinite(μ) && μ >= 0) || throw(ArgumentError("need finite μ ≥ 0"))
    Q(x) = Rational{BigInt}(x)
    M = zeros(Rational{BigInt}, p, p)
    for (k, (i, j)) in enumerate(terms)
        (i == 0 || j == 0) && continue
        v = abs(Q(c[k])) + Q(r[k])
        if i == j
            M[i, i] += 2v
        else
            M[i, j] += v
            M[j, i] += v
        end
    end
    λ̄ = zero(Rational{BigInt})
    if any(!iszero, M)
        Mf = Float64.(M)
        all(isfinite, Mf) || throw(ArgumentError("the coefficients are too large for the bound"))
        v = Q.(max.(abs.(eigen(Symmetric(Mf)).vectors[:, end]), floatmin(Float64)))
        Mv = M * v
        λ̄ = maximum(Mv[i] / v[i] for i in 1:p)
    end
    total = Q(μ) + λ̄
    total <= Q(floatmax(Float64)) || throw(ArgumentError("the bound exceeds the Float64 range"))
    return _round_up(total)
end

"""
    nist_response_surface(response; level = 0.95, simultaneous = true, μ = 1.0, sense = :min)
        -> (problem, B, intervals)

The full quadratic response surface of the NIST CVD experiment (`read_nist_cvd`) in coded units,
for `response = :uniformity` or `:stress`. At the defaults the upper endpoint is coercive for both
responses and both senses, so assumption (a) of the method (Section 5) holds. The test suite checks
this. It is not automatic for other settings, for example smaller μ, so check part (a) again there.
"""
function nist_response_surface(response::Symbol; level::Real = 0.95, simultaneous::Bool = true,
                               μ::Real = 1.0, sense::Symbol = :min)
    cvd = read_nist_cvd()
    y = response == :uniformity ? cvd.uniformity :
        response == :stress ? cvd.stress : throw(ArgumentError("response :uniformity or :stress"))
    terms = quadratic_terms(2)
    X = design_matrix(cvd.z, terms)
    iv = coefficient_intervals(X, y; level = level, simultaneous = simultaneous)
    name = "rs_nist_$(response)_L$(level)_" * (simultaneous ? "bonf" : "ind") * "_mu$(μ)_$(sense)"
    p = response_surface_problem(iv.c, iv.r, terms, 2; μ = μ, sense = sense, name = name)
    return (problem = p, B = response_surface_bound(iv.c, iv.r, terms; μ = μ), intervals = iv)
end
