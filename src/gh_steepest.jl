# gh_steepest.jl — competitor: the gH steepest descent method of Mondal–Ghosh
#
# Mondal–Ghosh (Numer. Algorithms 102, 2026), Algorithm 1 (p. 27), for one interval objective.
# At x, with a = ∇m(x), the j-th component of their gH gradient is [a_j − ρ_j, a_j + ρ_j] with
# ρ_j = |∂_j w(x)|: their formula on p. 13 takes the smaller and the larger of the endpoint
# partials ∂_j f₋ = a_j − ∂_j w and ∂_j f₊ = a_j + ∂_j w. Step 4 solves their subproblem (8),
#   v(x) = argmin_v  aᵀv + Σ_j ρ_j |v_j| + ‖v‖²/2,   ξ(x) = its optimal value.
# It separates by coordinates, and its solution is the soft threshold
#   v_j = −sgn(a_j) max(|a_j| − ρ_j, 0),   with ξ(x) = −‖v‖²/2,
# so no QP is solved. Step 6 starts from t = 1 and sets t ← ηt until test (16) holds:
#   f_±(x + tv) ≤ f_±(x) + σt Σ_j max{(a_j − ρ_j)v_j, (a_j + ρ_j)v_j}.
# For this v each term of the sum is a_j v_j + ρ_j|v_j| = −v_j², so the sum is −‖v‖². Step 7
# sets x ← x + tv.
#
# Kinks. Their method assumes gH-continuously differentiable maps, and at a kink some endpoint
# partials may not exist. The code uses, with the active set A = {k : φ_k(x) = 0}, tested exactly
# in floating point, the inactive slope s = Σ_{k∉A} r_k sgn(φ_k) ∇φ_k and
# R_j = Σ_{k∈A} r_k |∂_j φ_k|,
#   ρ_j = |s_j| + R_j.
# The one-sided derivatives of w along e_j and −e_j are s_j + R_j and −s_j + R_j, so ∂_j w
# exists iff R_j = 0, and then ρ_j = |∂_j w| is their value. Where R_j > 0, ρ_j is the larger of
# |w'(x; e_j)| and |w'(x; −e_j)|. This extension is ours. It keeps Step 6 well defined at every
# point: |w'(x; d)| ≤ |sᵀd| + Σ_{k∈A} r_k |∇φ_kᵀd| ≤ Σ_j ρ_j |d_j| for every d, so
# f'_±(x; v) ≤ aᵀv + Σ_j ρ_j |v_j| = −‖v‖². When v ≠ 0, test (16) therefore holds for all small
# t > 0, since σ < 1, and x is not LU d-stationary. The converse fails: at 0,
# G = x₁ + [−1, 1] e^{x₁+x₂} has smooth endpoints and v = 0, while d = (−1, 1) lowers both.
#
# Stopping (Step 5). Their test is ξ(x) > −ε. The code stops when ‖v(x)‖ ≤ eps·N, with
# N = ‖∇m(x⁰)‖₂ (1 if that is 0), which is their test with ε = (eps·N)²/2 and ≥ in place of >.
# So eps is relative to the same N as in `radius_repair` and `prox_linear`. N is computed by
# `norm`, as the common referee computes it. The run stops at x, without taking the step.
#
# Parameters. η = 1/2 and σ = 10⁻³ are the values of their §5 (p. 38). Their ε = 10⁻⁶ on ξ is
# replaced by eps, as above. The paper leaves open what follows, stated here:
#   - Step 6 makes at most `max_backtracks` reductions, so t ≥ η^max_backtracks. If test (16)
#     fails at all of them, the run stops with `:linesearch_failed`. The paper has no cap: its
#     Theorem 3.2 gives a step in exact arithmetic. For η = 1/2 the default 1075 never binds
#     before t = 2^−1075 rounds to 0, where the trial point equals x.
#   - A trial point x + tv with an entry that is not finite is rejected without an evaluation.
#     A trial point whose endpoints are not both finite is rejected.
#   - If a trial point x + tv equals x in floating point, the run stops with `:stagnation`. Every
#     smaller t gives x as well, since rounding is monotone.
#
# Floating point. The first-order data and the endpoints are converted to Float64 first. The
# first-order data and the endpoints that the line search uses are then checked and used as
# converted. Endpoints evaluated only for reporting are not checked and do not change the flag,
# as in the other solvers. ρ is computed in floating point, and a ρ_j that is
# not finite (overflow) stops the run with `:numerical_failure`. Then v is finite. ‖v‖ is
# computed by `_scaled_norm`, and a value that is not finite also stops the run with
# `:numerical_failure`. Test (16) is evaluated as f_±(x + tv) ≤ f_±(x) − ((σt)‖v‖)‖v‖ in
# floating point. The subtracted number is at least 0 (possibly Inf, never NaN), so the right
# side never exceeds f_±(x), and the endpoints computed along the run never increase. The
# stopping value is the computed ‖v‖/N, with no certified bound. The referee judges the final
# point.
#
# Budget: as in `radius_repair`. The deadline is checked before every first-order evaluation,
# before the endpoints at x⁰ are evaluated, at the start of every trial of the line search, and
# again just before its evaluation. So no first-order or endpoint evaluation
# and no new trial starts once `time_limit` has elapsed. A call that started may finish, and its
# result is used. Endpoints evaluated only for reporting are outside the budget.

const GH_STEEPEST_VERSION  = "1.0.1"
const GH_STEEPEST_DEFAULTS = (eta = 0.5, sigma = 1e-3, max_backtracks = 1075)

# ρ and the direction v at a point, from Float64 data (the driver checks that a, b and J are
# finite, and the problem that r is positive and finite). The active set is b_k = 0. Returns
# (v, ρ). An entry of ρ may be infinite or NaN after an overflow. The driver checks it before
# using v.
function _gh_direction(a::Vector{Float64}, b::Vector{Float64},
                       J::Union{Matrix{Float64},SparseMatrixCSC{Float64,Int}}, r::Vector{Float64})
    ws = r .* sign.(b)                                   # sgn(0) = 0: active rows leave s
    wa = [b[k] == 0 ? r[k] : 0.0 for k in eachindex(b)]
    ρ = abs.(transpose(J) * ws) .+ transpose(abs.(J)) * wa
    v = [-sign(a[j]) * max(abs(a[j]) - ρ[j], 0.0) for j in eachindex(a)]
    return (v, ρ)
end

"""
    gh_steepest_descent(p, x0; eps = 1e-8, eta = 0.5, sigma = 1e-3, max_backtracks = 1075,
                        maxiter = 1000, time_limit = Inf, track = false, callback = nothing)
        -> SolverResult

Algorithm 1 of Mondal–Ghosh for one interval objective, with the extension at kinks and the
stopping rule ‖v(x)‖/N ≤ eps described at the top of this file. eps, eta and sigma are converted
to Float64 first, then checked and used as converted: eps finite and at least 0,
`0 < eta < 1` and `0 < sigma < 1`. `x0` must have length `p.n` and be finite in Float64.

Flags:
- `:passed`: the computed ‖v(x)‖/N is at most eps at the returned point (for eps = 0: v(x) = 0);
- `:numerical_failure`: first-order data, ‖∇m(x⁰)‖, some ρ_j or ‖v(x)‖ not finite, or endpoints
  at the current point, evaluated for the line search, that are not both finite;
- `:linesearch_failed`: test (16) failed at every t = 1, η, …, η^max_backtracks;
- `:stagnation`: a trial point x + tv equals x in floating point;
- `:maxiter`, `:time_limit`.

`stop_value` is the computed ‖v(x)‖/N at the last point where v was computed. It is not a
certified bound. `f_evals` counts the endpoint evaluations of the method: one at x⁰ when the first
line search starts, and one per trial point evaluated. The endpoints of an accepted point are
kept, so it is not evaluated again. The endpoints in the result are the method's own
values when it has them, and are otherwise evaluated for reporting, outside the count and the
budget. Endpoints evaluated for reporting are not checked and do not change the flag.

Budget: as in `radius_repair`. The deadline is checked before every first-order evaluation,
before the endpoints at x⁰, and before every trial of the line search. No first-order or endpoint
evaluation and no new trial starts once `time_limit` has elapsed, and a zero budget starts none.
One that started before may finish, and its result is used.
"""
function gh_steepest_descent(p::IntervalCoefficientProblem, x0::AbstractVector;
                             eps::Real = 1e-8, eta::Real = GH_STEEPEST_DEFAULTS.eta,
                             sigma::Real = GH_STEEPEST_DEFAULTS.sigma,
                             max_backtracks::Integer = GH_STEEPEST_DEFAULTS.max_backtracks,
                             maxiter::Int = 1000, time_limit::Real = Inf, track::Bool = false,
                             callback = nothing)
    ϵ, η, σ = Float64(eps), Float64(eta), Float64(sigma)
    (ϵ >= 0 && isfinite(ϵ)) || throw(ArgumentError("need finite eps ≥ 0 in Float64"))
    0 < η < 1 || throw(ArgumentError("need 0 < eta < 1 in Float64"))
    0 < σ < 1 || throw(ArgumentError("need 0 < sigma < 1 in Float64"))
    max_backtracks >= 0 || throw(ArgumentError("need max_backtracks ≥ 0"))
    maxiter >= 0 || throw(ArgumentError("need maxiter ≥ 0"))
    time_limit >= 0 || throw(ArgumentError("need time_limit ≥ 0"))
    length(x0) == p.n || throw(DimensionMismatch("length(x0) must equal p.n"))
    x = Vector{Float64}(x0)
    all(isfinite, x) || throw(ArgumentError("need finite x0 in Float64"))
    t0, c0 = time(), time_ns()                       # the deadline, and the measured time
    deadline = isfinite(time_limit) ? t0 + time_limit : Inf
    history = IterRecord[]
    grad_evals, f_evals, k = 0, 0, 0
    flag, value = :maxiter, NaN
    scale = 1.0
    fx = nothing                                     # (f₋, f₊) at x, once the method has them
    while true
        if _expired(deadline)                        # no oracle call starts after the deadline
            flag = :time_limit
            break
        end
        a0, b0, J0 = model_data(p, x)
        grad_evals += 1
        a, b, J = Vector{Float64}(a0), Vector{Float64}(b0), _float64_matrix(J0)
        (length(a) == p.n && length(b) == p.K && size(J) == (p.K, p.n)) ||
            throw(DimensionMismatch("model_data returned data of the wrong size"))
        if !(all(isfinite, a) && all(isfinite, b) && _allfinite(J))
            flag = :numerical_failure
            break
        end
        if k == 0
            N = norm(a)
            if !isfinite(N)                          # an Inf scale would pass every value
                flag = :numerical_failure
                break
            end
            scale = N > 0 ? N : 1.0
        end
        v, ρ = _gh_direction(a, b, J, p.r)
        nv = all(isfinite, ρ) ? _scaled_norm(v) : Inf
        if !isfinite(nv)
            flag = :numerical_failure
            break
        end
        value = nv / scale
        if (ϵ > 0 ? value <= ϵ : nv == 0)
            flag = :passed
            break
        end
        if k >= maxiter
            flag = :maxiter
            break
        end
        if fx === nothing
            if _expired(deadline)
                flag = :time_limit
                break
            end
            fx = Float64.(endpoints(p, x))
            f_evals += 1
            if !(isfinite(fx[1]) && isfinite(fx[2]))
                flag = :numerical_failure
                break
            end
        end
        fl, fu = fx
        t = 1.0
        outcome, jacc = :linesearch_failed, -1
        xn, fln, fun = x, fl, fu
        for j in 0:max_backtracks
            if _expired(deadline)                    # no new trial starts after the deadline
                outcome = :time_limit
                break
            end
            if j > 0
                t *= η
            end
            xt = x .+ t .* v
            all(isfinite, xt) || continue            # rejected without an evaluation
            if xt == x
                outcome = :stagnation
                break
            end
            if _expired(deadline)
                outcome = :time_limit
                break
            end
            gl, gu = Float64.(endpoints(p, xt))
            f_evals += 1
            dec = σ * t * nv * nv                    # σt‖v‖², a number ≥ 0 or Inf
            if isfinite(gl) && isfinite(gu) && gl <= fl - dec && gu <= fu - dec
                outcome, jacc = :accepted, j
                xn, fln, fun = xt, gl, gu
                break
            end
        end
        if outcome != :accepted
            flag = outcome
            break
        end
        x, fx = xn, (fln, fun)
        k += 1
        if track
            push!(history, IterRecord(k, f_evals, elapsed_since(c0), fln, fun, jacc, false, 0, 0, 0,
                                      copy(x)))
        end
        callback === nothing || callback(k, value, maxiter)
    end
    fl_end, fu_end = fx === nothing ? Float64.(endpoints(p, x)) : fx
    return make_result(converged = flag == :passed, iterations = k, f_evals = f_evals,
                       cpu_time = elapsed_since(c0), x = x, flag = flag, history = history,
                       f_lower = fl_end, f_upper = fu_end, grad_evals = grad_evals, lp_calls = 0,
                       qp_calls = 0, scan_calls = 0, solver_failures = 0, stop_value = value)
end
