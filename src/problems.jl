# problems.jl — Interval-coefficient objectives and test problems
#
# One interval-valued objective built by interval arithmetic:
#
#   G(x) = h(x) + Σ_k [c_k - r_k, c_k + r_k] φ_k(x),   r_k > 0,
#
# with smooth h and smooth, possibly sign-changing φ_k. Then
#
#   m(x) = h(x) + Σ_k c_k φ_k(x)        (midpoint, smooth)
#   w(x) = Σ_k r_k |φ_k(x)|             (radius, kinks where φ_k = 0)
#   f₋ = m - w,  f₊ = m + w             (lower and upper endpoints)

# ============================================================================
# Problem type
# ============================================================================

"""
    IntervalCoefficientProblem

One interval-valued objective `G(x) = h(x) + Σ_k [c_k - r_k, c_k + r_k] φ_k(x)`.

Fields:
- `h(x)::Real`, `∇h(x)::Vector` — crisp smooth part and its gradient
- `φ(x)::Vector` — the K inner functions φ_k(x)
- `Jφ(x)::Matrix` — their K×n Jacobian (row k is ∇φ_k(x)ᵀ)
- `c`, `r` — coefficient midpoints and radii, finite, with `r .> 0`
- `x0` — default starting point

`midpoint`, `radius`, `endpoints` and `model_data` convert the values of the four functions to
Float64 before they use them.
"""
struct IntervalCoefficientProblem
    name::String
    n::Int
    K::Int
    h::Function
    ∇h::Function
    φ::Function
    Jφ::Function
    c::Vector{Float64}
    r::Vector{Float64}
    x0::Vector{Float64}

    # The data are converted to Float64 first and validated after, so the checks hold for the
    # stored values.
    function IntervalCoefficientProblem(name, n, K, h, ∇h, φ, Jφ, c, r, x0)
        c64, r64, x064 = Float64.(c), Float64.(r), Float64.(x0)
        length(c64) == K || throw(ArgumentError("length(c) must equal K"))
        length(r64) == K || throw(ArgumentError("length(r) must equal K"))
        all(isfinite, c64) ||
            throw(ArgumentError("all midpoints c_k must be finite in Float64"))
        all(rk -> rk > 0 && isfinite(rk), r64) ||
            throw(ArgumentError("all radii r_k must be positive and finite in Float64"))
        length(x064) == n || throw(ArgumentError("length(x0) must equal n"))
        new(name, n, K, h, ∇h, φ, Jφ, c64, r64, x064)
    end
end

# ============================================================================
# Evaluation
# ============================================================================

# The values of h, ∇h, φ and Jφ are converted to Float64 first, and everything after uses the
# converted values. So `abs` never meets a signed integer, for which
# abs(typemin(T)) = typemin(T) < 0. A value out of the Float64 range becomes ±Inf, 0 or a
# subnormal number, as `Float64` rounds it.

# J as a Float64 matrix, sparse if J is sparse. Used by `model_data`, and by `lp_step` and
# `prox_linear_step`, which check the converted data.
_float64_matrix(J::AbstractMatrix) =
    issparse(J) ? SparseMatrixCSC{Float64,Int}(J) : Matrix{Float64}(J)

"""
    midpoint(p, x) -> m(x)

In Float64, from the values of h and φ converted to Float64.
"""
midpoint(p::IntervalCoefficientProblem, x) =
    Float64(p.h(x)) + dot(p.c, Vector{Float64}(p.φ(x)))

"""
    radius(p, x) -> w(x) = Σ_k r_k |φ_k(x)|

In Float64, from the values of φ converted to Float64.
"""
radius(p::IntervalCoefficientProblem, x) = dot(p.r, abs.(Vector{Float64}(p.φ(x))))

"""
    endpoints(p, x) -> (f₋, f₊)
"""
function endpoints(p::IntervalCoefficientProblem, x)
    m = midpoint(p, x)
    w = radius(p, x)
    return (m - w, m + w)
end

"""
    model_data(p, x) -> (a, b, J)

First-order data at `x` for the endpoint models: `a = ∇m(x)`, `b = φ(x)`,
`J = Jφ(x)`. The radius model is `W_x(d) = Σ_k r_k |b_k + J[k,:]·d|`. All three are Float64,
from the values of ∇h, φ and Jφ converted to Float64, and `J` is sparse if `Jφ(x)` is.
"""
function model_data(p::IntervalCoefficientProblem, x)
    J = _float64_matrix(p.Jφ(x))
    a = Vector{Float64}(p.∇h(x)) + J' * p.c
    return (a, Vector{Float64}(p.φ(x)), J)
end

# ============================================================================
# Test problems
# ============================================================================

const PROBLEMS = Dict{String,Function}()

# The example [-1,1]x = [-|x|, |x|] (one variable, one kink at 0).
PROBLEMS["abs_1d"] = () -> IntervalCoefficientProblem(
    "abs_1d", 1, 1,
    x -> 0.0, x -> [0.0],
    x -> [x[1]], x -> reshape([1.0], 1, 1),
    [0.0], [1.0], [0.5])

# G(x) = (-x₁ + 0.5x₂) + [-1,1](1 - x₁) + [-1,1]x₂.
# At x = 0 it is endpoint-Clarke-critical but not LU d-stationary:
# d = (1, 0.1) strictly decreases both endpoints. Regression case for the
# stationarity test.
PROBLEMS["spurious_clarke_2d"] = () -> IntervalCoefficientProblem(
    "spurious_clarke_2d", 2, 2,
    x -> -x[1] + 0.5x[2], x -> [-1.0, 0.5],
    x -> [1.0 - x[1], x[2]], x -> [-1.0 0.0; 0.0 1.0],
    [0.0, 0.0], [1.0, 1.0], [0.0, 0.0])

# The example where the set of LU d-stationary points is not closed (Section 3):
# G(x) = -x + [-1,1](1 - x) + [-1,1]x. Every x < 0 is LU d-stationary on the collinear branch
# (s = 2a, η = -2), every x ≥ 1 on the first branch of the dual form of the LP test (Section 4.1),
# and 0 is not LU d-stationary.
PROBLEMS["not_closed_1d"] = () -> IntervalCoefficientProblem(
    "not_closed_1d", 1, 2,
    x -> -x[1], x -> [-1.0],
    x -> [1.0 - x[1], x[1]], x -> reshape([-1.0, 1.0], 2, 1),
    [0.0, 0.0], [1.0, 1.0], [-1.0])

# The example of Section 1 on the Mondal–Ghosh method, G(x) = x₁ + [−1,1]e^{x₁+x₂}, with the
# ridge ½‖x‖² added to h. At x = 0 the ridge has zero gradient, so the data there are those of
# the example: a = (1, 0), s = (1, 1) and no kink. So the subproblem value of the method is zero
# at 0, while d = (−1, 1) lowers both endpoints. Without the ridge f₊ is unbounded below. With it
# f₊ is convex and coercive, e^{x₁+x₂} ≤ 1 − x₁ − ½‖x‖² ≤ 3/2 on {f₊ ≤ f₊(0) = 1}, and
# B = 1 + 2·(3/2) = 4 satisfies assumption (c) of the method (Section 5) from x = 0 (s20).
PROBLEMS["mondal_ghosh_2d"] = () -> IntervalCoefficientProblem(
    "mondal_ghosh_2d", 2, 1,
    x -> x[1] + 0.5 * (x[1]^2 + x[2]^2), x -> [1.0 + x[1], x[2]],
    x -> [exp(x[1] + x[2])], x -> fill(exp(x[1] + x[2]), 1, 2),
    [0.0], [1.0], [0.0, 0.0])

"""
    get_problem(name::String) -> IntervalCoefficientProblem
"""
function get_problem(name::String)
    haskey(PROBLEMS, name) || throw(ArgumentError("unknown problem \"$name\"; see list_problems()"))
    return PROBLEMS[name]()
end

"""
    list_problems() -> Vector{String}
"""
list_problems() = sort!(collect(keys(PROBLEMS)))
