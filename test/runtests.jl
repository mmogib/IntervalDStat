# Test suite for IntervalDStat
#
# Run: julia --project=. test/runtests.jl

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using Test, LinearAlgebra, Random, SparseArrays

# A deadline that is not yet expired at its first check and expired at every later one, so a
# test can stop a method between two checks without timing.
struct FlipDeadline <: Real
    n::Base.RefValue{Int}
end
FlipDeadline() = FlipDeadline(Ref(0))
Base.:>=(::Float64, d::FlipDeadline) = (d.n[] += 1) > 1

@testset "IntervalDStat" begin

    # ── Problem loading and endpoint order ──────────────────────────────────
    @testset "Problem loading" begin
        for name in list_problems()
            p = get_problem(name)
            @test p.n == length(p.x0)
            @test p.K == length(p.c) == length(p.r)
            for x in (p.x0, randn(p.n), 10 .* randn(p.n))
                fl, fu = endpoints(p, x)
                @test isfinite(fl) && isfinite(fu)
                @test fl <= fu
            end
        end
    end

    # ── Midpoint gradient against finite differences ────────────────────────
    @testset "Midpoint gradient" begin
        for name in list_problems()
            p = get_problem(name)
            x = randn(p.n)
            a, _, _ = model_data(p, x)
            h = 1e-7
            fd = [(midpoint(p, x + h * e) - midpoint(p, x - h * e)) / (2h)
                  for e in eachcol(Matrix{Float64}(I, p.n, p.n))]
            @test norm(a - fd) < 1e-5
        end
    end

    # ── The spurious-Clarke example: common descent from x = 0 ──────────────
    @testset "spurious_clarke_2d" begin
        p = get_problem("spurious_clarke_2d")
        fl0, fu0 = endpoints(p, zeros(2))
        @test fl0 ≈ -1.0
        @test fu0 ≈ 1.0
        for t in (1e-1, 1e-2, 1e-3)
            fl, fu = endpoints(p, [t, 0.1t])
            @test fl < fl0
            @test fu < fu0
        end
    end

    # ── Data parsers (skipped when data/ has not been downloaded) ───────────
    # Totals checked independently with awk.
    @testset "SUSHI" begin
        if isdir(IntervalDStat.SUSHI_DIR)
            N, orders = read_sushi_orders(:a)
            @test N == 10 && length(orders) == 5000 && all(length.(orders) .== 10)
            d = pairwise_counts(orders, N)
            @test npairs(d) == 45 && all(d.n .== 5000)

            d = sushi_pairs(:b)
            @test d.N == 100 && npairs(d) == 4809 && sum(d.n) == 5000 * 45
            @test all(0 .<= d.wins .<= d.n) && all(d.i .< d.j)

            d = sushi_pairs(:b; top = 20, respondents = 1:500)
            @test d.N == 20 && length(d.items) == 20 && all(d.n .> 0)

            # The residual QPs at the ranking start x = 0, where every pair is active and s = 0,
            # end within their deadlines. With
            # s = 0, ρ₊, the Clarke residual and the distance residual (t = 1) all equal
            # min ‖a + Qu‖ over |u_k| ≤ 1, so the three values agree.
            forms = ((0.0, 1.0, true), (-1.0, 1.0, false), (1.0, 1.0, false))
            for (set, m, secs) in ((:a, 45, 5.0), (:b, 4809, 20.0))
                pr = ranking_problem(sushi_pairs(set); κ = 1.0)
                pd = IntervalDStat.point_data(pr, pr.x0)
                @test size(pd.Q, 2) == m && all(iszero, pd.s)
                vals = Float64[]
                for (tlo, thi, coupled) in forms
                    v, st = IntervalDStat._min_residual(pd.a, pd.s, pd.Q; tlo = tlo, thi = thi,
                                                        coupled = coupled,
                                                        deadline = time() + secs)
                    @test st == :ok
                    push!(vals, v)
                end
                @test all(isfinite, vals) && maximum(vals) <= norm(pd.a)
                @test maximum(vals) - minimum(vals) <= 1e-6 * norm(pd.a)
            end
            # On SUSHI A the active-set attempt reaches its iteration cap, and HiPO
            # ends the residual. Both solves count, in `rho_plus` and through `stop_test`, and
            # the handover is not a failure.
            pr = ranking_problem(sushi_pairs(:a); κ = 1.0)
            c = RRCounters()
            _, st = rho_plus(IntervalDStat.point_data(pr, pr.x0); deadline = time() + 5.0,
                             counter = c)
            @test st == :ok && c.qp == 2
            a, b, J = model_data(pr, pr.x0)
            c = RRCounters()
            out, _ = stop_test(a, b, J, pr.r, 1.0, norm(a); eps = 1e-8, eps_act = 1e-6, cnt = c,
                               deadline = time() + 5.0)
            @test out == :continue && c.qp == 2 && c.fail == 0
            # Prox-linear on SUSHI A with the ridge and B of the application (s40), from x = 0: the
            # check confirms its stop at level 10⁻⁶. Before small residuals were refined
            # (`_min_residual`), the check gave 1.4·10⁻⁶ here for a minimum below 6·10⁻⁹.
            da = sushi_pairs(:a)
            κ = ranking_curvature_bound(da; κ = 0.0) / 9
            pa, Ba = ranking_problem(da; κ = κ, x0 = zeros(10)), ranking_curvature_bound(da; κ = κ)
            r = prox_linear(pa, zeros(10); B = Ba, time_limit = 60.0)
            lv = referee(pa, zeros(10), r; B = Ba).levels[2]
            @test r.flag == :passed && lv.eps == 1e-6 && lv.passed && lv.rho_plus <= 1e-8
        else
            @info "SUSHI data not found; parser tests skipped"
        end
    end

    # ── Ranking application (no data needed) ────────────────────────────────
    @testset "Ranking" begin
        # Clopper–Pearson: closed form at x = 0, and the symmetry x ↔ n − x.
        @test clopper_pearson(0, 10, 0.05)[2] ≈ 1 - 0.025^(1 / 10)
        ℓ, u = clopper_pearson(3, 10, 0.05)
        ℓ2, u2 = clopper_pearson(7, 10, 0.05)
        @test ℓ ≈ 1 - u2 && u ≈ 1 - ℓ2
        @test ℓ < 0.3 < u

        # Three objects, all pairs observed.
        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        p = ranking_problem(d; κ = 0.5)
        @test p.K == 3 && all(p.r .> 0)
        fl, fu = endpoints(p, zeros(3))
        @test fl ≈ log(2) && fu ≈ log(2)          # φ = 0 and Σω = 1 at x = 0
        x = randn(3)
        a, b, J = model_data(p, x)
        @test b ≈ [x[1] - x[2], x[1] - x[3], x[2] - x[3]]
        hstep = 1e-7
        fd = [(midpoint(p, x + hstep * e) - midpoint(p, x - hstep * e)) / (2hstep)
              for e in eachcol(Matrix{Float64}(I, 3, 3))]
        @test norm(a - fd) < 1e-5
        @test 0.5 < ranking_curvature_bound(d; κ = 0.5) <= 1.0
    end

    # ── LP test of LU d-stationarity, residuals, referee checks (values derived by hand) ──
    @testset "Stationarity" begin
        # [-1,1]x at 0: a = 0, case (i).
        lt = lp_test(point_data(get_problem("abs_1d"), [0.0]))
        @test lt.case == :zero_gradient && lt.stationary

        # spurious_clarke_2d at 0: a = (-1, 0.5), s = (-1, 0), q = (0, 1). LP value -1, so not
        # stationary, while the Clarke-type condition holds (residual 0).
        pd = point_data(get_problem("spurious_clarke_2d"), [0.0, 0.0])
        @test pd.active == [2] && pd.s ≈ [-1.0, 0.0] && pd.Q ≈ reshape([0.0, 1.0], 2, 1)
        lt = lp_test(pd)
        @test lt.case == :lp && isapprox(lt.value, -1; atol = 1e-7) && !lt.stationary
        @test clarke_residual(pd)[1] < 1e-6
        @test rho_plus(pd)[1] ≈ sqrt(1.25) atol = 1e-6
        @test rho_minus(pd) ≈ sqrt(1.25)
        @test !sign_cell_reference(pd)[1]
        # A zero residual well below the stopping tolerance 10⁻⁸ (relative to ‖a‖),
        # one counted solve when the active-set attempt ends optimal, none when the deadline has
        # passed, and none in the closed form (no active kink at (1/2, 1/2)).
        @test clarke_residual(pd)[1] / norm(pd.a) <= 1e-10
        c = RRCounters()
        v, st = rho_plus(pd; counter = c)
        @test st == :ok && v ≈ sqrt(1.25) && c.qp == 1
        v, st = rho_plus(pd; deadline = time() - 1.0, counter = c)
        @test isnan(v) && st == :no_time && c.qp == 1
        pd1 = point_data(get_problem("spurious_clarke_2d"), [0.5, 0.5])
        v, st = rho_plus(pd1; counter = c)
        @test size(pd1.Q, 2) == 0 && st == :ok && isfinite(v) && c.qp == 1

        # The example where the set of LU d-stationary points is not closed (Section 3).
        # x = -1: collinear, η = -2 (second branch of the dual form of the LP, Section 4.1), so
        # ρ₋ = 0 and ρ₊ = 1. x = 0: η = 0, not stationary. x = 2: η = 2, ρ₊ = 0.
        p = get_problem("not_closed_1d")
        pd = point_data(p, [-1.0])
        lt = lp_test(pd)
        @test lt.case == :collinear && lt.value ≈ -2 && lt.stationary
        @test rho_minus(pd) < 1e-12 && isapprox(rho_plus(pd)[1], 1; atol = 1e-9)
        lt = lp_test(point_data(p, [0.0]))
        @test lt.case == :collinear && abs(lt.value) < 1e-12 && !lt.stationary
        pd = point_data(p, [2.0])
        @test lp_test(pd).stationary && rho_plus(pd)[1] < 1e-9

        # Non-stationarity check: m(x) = x with a constant radius gives value -1.
        @test nonstat_value(PointData([1.0], [0.0], zeros(1, 0), Int[]))[1] ≈ -1

        # s is almost parallel to a, with large cancellation against q. On H the model is
        # V = -2 + 0.1 d₂, unbounded, so the point is not stationary. Approximate collinearity
        # must not report case (ii).
        M = 1e10
        pd = PointData([1.0, 0.0], [M + 2, 0.1], reshape([M, 0.0], 2, 1), [2])
        @test collinear_eta(pd) === nothing && !lp_test(pd).stationary

        # ρ₋ with an interior minimizer β = -1 + 1/√3, value (1 + √3)/2 · L, also at
        # L = 1e40 where the unscaled quadratic overflows.
        for L in (1.0, 1e40)
            pd = PointData(L .* [1.0, 1.0], L .* [1.0, 0.0], L .* reshape([0.5, 0.0], 2, 1), [1])
            @test rho_minus(pd) ≈ (1 + sqrt(3)) / 2 * L rtol = 1e-12
        end

        # Squared norms underflow or overflow. ρ₊ without active columns is 0 at t = 1,
        # and η = −2 for s = 2a at |a| = 10⁻²⁰⁰.
        @test rho_plus(PointData([-1e200], [1e200], zeros(1, 0), Int[])) == (0.0, :ok)
        μ = 1e-200
        @test collinear_eta(PointData([μ], [2μ], zeros(1, 0), Int[])) == -2

        # A NaN in the data never gives a zero ρ₋.
        @test isnan(rho_minus(PointData([1.0], [NaN], zeros(1, 0), Int[])))

        # ρ₋ = ‖a‖ = 10⁻²⁰⁰ at β = 0, although a vanishes when divided by the scale of s.
        # Column norms whose sum overflows: c ≥ ‖s‖, so ρ₋ = ‖a‖ = 1.
        @test rho_minus(PointData([0.0, 1e-200], [1e200, 0.0], zeros(2, 0), Int[])) == 1e-200
        @test rho_minus(PointData([1.0], [0.0], [1e308 1e308], [1, 2])) == 1.0

        # An active column far below the scale of a and s keeps its penalty. With
        # A = 2⁶⁰⁰ and q = 2⁻⁶⁰⁰, f(β) = A(1 + β) − βq has its minimum q at β = −1.
        A, q = 2.0^600, 2.0^-600
        @test rho_minus(PointData([A, 0.0], [A, 0.0], reshape([0.0, q], 2, 1), [1])) == q

        # Random data: the LP test agrees with the sign-cell enumeration, and a stationary
        # point in case (iii) has ρ₊ = 0 (the dual form of the LP of the test, Section 4.1).
        rng = MersenneTwister(2026)
        for trial in 1:40
            n, m = rand(rng, 2:3), rand(rng, 0:4)
            pd = PointData(randn(rng, n), randn(rng, n), randn(rng, n, m), collect(1:m))
            lt = lp_test(pd)
            @test lt.stationary == sign_cell_reference(pd)[1]
            if lt.stationary && lt.case == :lp
                @test rho_plus(pd)[1] < 1e-6
            end
        end
    end

    # ── Radius repair (Algorithm 1) ─────────────────────────────────────────
    @testset "Radius repair" begin
        # The repair LP solved by breakpoints. G(t) = |1 + t| + |t - 1| - 3 ≤ 0 gives T = 1.5.
        T, st = lp_repair([1.0, -1.0, 1.0], [0.0, 0.0, -1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0])
        @test st == :ok && T ≈ 1.5
        # Two coincident breakpoints and a zero slope: G(t) = 2|t - 1| - 2 gives T = 2.
        T, st = lp_repair([1.0, -1.0, -1.0], zeros(3), [0.0, 1.0, 1.0], ones(3))
        @test st == :ok && T ≈ 2.0

        # A projected gradient that is tiny relative to its own gradient is kept, and a
        # gradient parallel to a gives no ray.
        M = 1e13
        a2 = IntervalDStat._pow2([1.0, 0.0])
        Jt = Matrix([M+2 0.1; -M 0.0]')
        @test IntervalDStat._repair_ray(a2, Jt, 1) ≈ [0.0, 1.0]
        @test IntervalDStat._repair_ray(a2, Jt, 2) === nothing

        # Non-finite data never pass, whether in N, in J or in r, and the
        # constructor refuses an infinite radius.
        @test stop_test([1.0], [1.0], ones(1, 1), [1.0], 1.0, NaN;
                        eps = 1e-8, eps_act = 1e-6)[1] == :invalid
        @test stop_test([1.0], [1.0], reshape([NaN], 1, 1), [1.0], 1.0, 1.0;
                        eps = 1e-8, eps_act = 0.0)[1] == :invalid
        @test stop_test([1.0], [1.0], zeros(1, 1), [Inf], 1.0, 1.0;
                        eps = 1e-8, eps_act = 1e-6)[1] == :invalid
        @test_throws ArgumentError IntervalCoefficientProblem("inf_r", 1, 1,
            x -> x[1] + x[1]^2 / 2, x -> [1 + x[1]], x -> [1.0], x -> zeros(1, 1),
            [0.0], [Inf], [0.0])
        # The checks apply to the stored Float64 values. A radius of 10⁻⁴⁰⁰ rounds to 0
        # and a midpoint of 10⁴⁰⁰ to Inf.
        for (cc, rr) in (([0.0], [big"1e-400"]), ([big"1e400"], [1.0]))
            @test_throws ArgumentError IntervalCoefficientProblem("unrepresentable", 1, 1,
                x -> 0.0, x -> [0.0], x -> [x[1]], x -> ones(1, 1), cc, rr, [0.0])
        end
        pnan = IntervalCoefficientProblem("nan_grad", 1, 1, x -> 0.0, x -> [NaN],
                                          x -> [x[1]], x -> ones(1, 1), [0.0], [1.0], [0.5])
        @test radius_repair(pnan, [0.5]; B = 1.0).flag == :numerical_failure

        # At x = 0 of h = ‖x‖²/2 + 10⁻²⁰⁰x₂, φ₁ = 1 + 10²⁰⁰x₁, r₁ = 1, the direction −e₂
        # lowers both endpoints, so the test must not pass.
        @test stop_test([0.0, 1e-200], [1.0], [1e200 0.0], [1.0], 1.0, 1e-200;
                        eps = 1e-8, eps_act = 1e-6)[1] == :continue

        # The test passes on ρ₋/N = 10⁻⁹ without computing ρ₊ = 0, so the value returned
        # is an upper bound on min(ρ₊, ρ₋)/N.
        @test stop_test([-1e-9], [1.0], ones(1, 1), [1.0], 1.0, 1.0;
                        eps = 1e-8, eps_act = 1e-6) == (:passed, 1e-9)

        # At x = 10²⁰ the accepted step d = −1 of trial (0, 0) rounds away. The run stops
        # with :stagnation and records no iteration.
        C = 1e20
        pC = IntervalCoefficientProblem("round_away", 1, 1, x -> (x[1] - C) + (x[1] - C)^2 / 2,
                                        x -> [1 + (x[1] - C)], x -> [1.0], x -> zeros(1, 1),
                                        [0.0], [1.0], [C])
        res = radius_repair(pC, [C]; B = 1.0, maxiter = 5)
        @test res.flag == :stagnation && res.iterations == 0 && res.x == [C]

        # Uniformly tiny data, μ = 10⁻²⁰⁰, B = μ. Exactly λ = μ, and trial (0, 0) gives
        # d = −1, which is accepted, with q = τ = μ = B‖d‖².
        μ = 1e-200
        pμ = IntervalCoefficientProblem("tiny", 1, 1, x -> μ / 2 * x[1]^2, x -> [μ * x[1]],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [μ], [1.0])
        res = radius_repair(pμ, [1.0]; B = μ, maxiter = 1, track = true)
        @test res.iterations == 1 && abs(res.x[1]) < 1e-6 && res.solver_failures == 0 &&
              res.history[1].trial_j == 0

        # HiGHS input limits in the step LP of Algorithm 1 (Section 5.2). With a = 2⁻⁶⁰,
        # g₁ = 2⁻¹⁰, b₁ = r₁ = 1, θ = 1/2 and τ = 2⁻⁶⁰, the entry g₁/‖a‖ = 2⁵⁰ is above 10¹⁵,
        # which HiGHS refuses, so the row is scaled. The only feasible step is d = −τ/a₁ = −1,
        # with radius change |1 − 2⁻¹⁰| − 1 < θτ.
        for Jh in (fill(2.0^-10, 1, 1), sparse(fill(2.0^-10, 1, 1)))
            dh, sh = lp_step([2.0^-60], [1.0], Jh, [1.0], 0.5, 2.0^-60)
            @test sh == :ok
            @test isapprox(dh, [-1.0]; atol = 1e-6)
        end
        # A bound that overflows, 2|b₁|/τ with b₁ = 10³⁰⁸ and τ = 10⁻¹⁰, is left out, as HiGHS
        # does from 10²⁰. The kink is out of reach, and d = −τ.
        dh, sh = lp_step([1.0], [1e308], ones(1, 1), [1.0], 0.5, 1e-10)
        @test sh == :ok
        @test isapprox(dh, [-1e-10]; rtol = 1e-6)
        # θ < 0 and r_k < 0 are refused. With θ = −1/2 and a constant radius the width
        # condition 0 ≤ θ fails, and θ = −10²⁰ would be an upper bound that HiGHS refuses.
        @test lp_step([1.0], [1.0], zeros(1, 1), [1.0], -0.5, 1.0)[2] == :invalid_data
        @test lp_step([1.0], [1.0], ones(1, 1), [1.0], -1e20, 1.0)[2] == :invalid_data
        @test lp_step([1.0], [1.0], ones(1, 1), [-1.0], 0.5, 1.0)[2] == :invalid_data
        # θ = 0 with a constant radius: 0 ≤ θ holds, the width row is left out, and d = −1.
        dh, sh = lp_step([1.0], [1.0], zeros(1, 1), [1.0], 0.0, 1.0)
        @test sh == :ok
        @test isapprox(dh, [-1.0]; atol = 1e-6)
        # The data are converted to Float64 before the checks. τ = 2⁻¹¹⁰⁰ becomes 0, and
        # g₁ = 2¹⁰²⁴ becomes Inf, so both are refused. Data that convert exactly are used: for
        # a = b = g = r = τ = 1 and θ = 1/2 the step is d = −1.
        @test lp_step([1.0], [2.0^-100], fill(2.0^1023, 1, 1), [2.0^-1023], 0.5,
                      BigFloat(2)^-1100)[2] == :invalid_data
        for Jb in (fill(BigFloat(2)^1024, 1, 1), sparse(fill(BigFloat(2)^1024, 1, 1)))
            @test lp_step([1.0], [1.0], Jb, [1.0], 0.5, nextfloat(0.0))[2] == :invalid_data
        end
        dh, sh = lp_step(BigFloat.([1.0]), BigFloat.([1.0]), ones(BigFloat, 1, 1),
                         BigFloat.([1.0]), BigFloat(0.5), BigFloat(1))
        @test sh == :ok
        @test isapprox(dh, [-1.0]; atol = 1e-6)

        # With no time left, no backend solve and no first-order evaluation
        # starts. The gradient callback counts its calls.
        res = radius_repair(get_problem("spurious_clarke_2d"), [0.0, 0.0]; B = 1.0,
                            time_limit = 0.0)
        @test res.flag == :time_limit && res.lp_calls == 0 && res.qp_calls == 0
        ngrad = Ref(0)
        pg = IntervalCoefficientProblem("count_grad", 1, 1, x -> x[1],
                                        x -> (ngrad[] += 1; [1.0]), x -> [x[1] - 1.0],
                                        x -> ones(1, 1), [0.0], [0.5], [0.0])
        res = radius_repair(pg, [0.0]; B = 1.0, time_limit = 0.0)
        @test res.flag == :time_limit && ngrad[] == 0 && res.grad_evals == 0

        # The repair checks its deadline before each signed scan. For m = x₁,
        # φ₁ = 1 + x₁ + x₂, r₁ = 10 and d⁰ = (−1/4, 0), the only ray is e₂, the two scans give
        # T = 1/4 and T = 7/4, and the best candidate is (−1/4, 1/4). A deadline that expires at
        # the third check stops after one scan.
        bq, Jq, rq, d0 = [1.0], [1.0 1.0], [10.0], [-0.25, 0.0]
        Jd0 = Jq * d0
        Fq = IntervalDStat._dW(bq, Jd0, rq)
        a2 = IntervalDStat._pow2([1.0, 0.0])
        repair(cnt, expired) = IntervalDStat._repair_candidate(d0, bq .+ Jd0, Fq, a2, Jq,
            Matrix(Jq'), rq, cnt, Tuple{Float64,Float64}[], zeros(1), expired)
        cnt = RRCounters()
        st, dq = repair(cnt, () -> false)
        @test st == :ok && dq ≈ [-0.25, 0.25] && cnt.scan == 2
        cnt, calls = RRCounters(), Ref(0)
        st, _ = repair(cnt, () -> (calls[] += 1) > 2)
        @test st == :time_limit && cnt.scan == 1

        # The aggregate ray is tried first. For m = x₁, b = (2, 2), r = (1, 1),
        # d⁰ = (−1/4, 0) and τ = 1/4, the radius falls by 1/2. With g₁ = (1, −1), g₂ = (1, 2),
        # z = (2, 1) and p₀ = (0, 1): along it the first term falls and the second rises, T = 1/2,
        # and (−1/4, 1/2) is accepted with B = 1/2 after one scan. With B = 1 it is rejected, and
        # so is the best single-ray candidate, after 1 + 4 scans. With g₁ = (1, 1), g₂ = (1, −1),
        # p₀ = 0 and the single rays give (−1/4, 2) after four scans, accepted with B = 1/20.
        function agg(J, B, deadline = Inf)
            b, r, d0, a = [2.0, 2.0], [1.0, 1.0], [-0.25, 0.0], [1.0, 0.0]
            Jd0 = J * d0
            cnt = RRCounters()
            out = IntervalDStat._rr_candidate(zeros(2), a, b, J, Matrix(J'), r, B,
                IntervalDStat._pow2(a), d0, b .+ Jd0, IntervalDStat._dW(b, Jd0, r), 0.25, true,
                cnt, Tuple{Float64,Float64}[], zeros(2), deadline)
            return out, cnt
        end
        (o, xa), ca = agg([1.0 -1.0; 1.0 2.0], 0.5)
        @test o == :accepted && xa ≈ [-0.25, 0.5] && ca.scan == 1
        (o, _), cr = agg([1.0 -1.0; 1.0 2.0], 1.0)
        @test o == :reject && cr.scan == 5
        (o, xs), cs = agg([1.0 1.0; 1.0 -1.0], 0.05)
        @test o == :accepted && xs ≈ [-0.25, 2.0] && cs.scan == 4
        # A deadline that expires after the aggregate ray is formed stops the repair
        # before its scan.
        (o, _), ct = agg([1.0 -1.0; 1.0 2.0], 0.5, FlipDeadline())
        @test o == :time_limit && ct.scan == 0

        # An aggregate sum that overflows gives no ray, and the run goes on to the single
        # rays. Here z₂ = −1e308 − 9e307 overflows. The objective is h = aᵀx + (B/2)‖x‖², so B
        # is a valid curvature bound, and the first step makes both φ_k negative.
        let a = [1e305, 1e307], J = [0.0 1.0; 0.0 1.0], r = [1e308, 9e307], B = 9.8e306
            @test IntervalDStat._aggregate_ray(IntervalDStat._pow2(a), J, r,
                                               [-0.01, -1.02]) === nothing
            b = [1.0, -0.01]
            p = IntervalCoefficientProblem("aggregate_overflow", 2, 2,
                x -> dot(a, x) + B / 2 * dot(x, x), x -> a .+ B .* x, x -> b .+ J * x,
                x -> J, zeros(2), r, zeros(2))
            res = radius_repair(p, zeros(2); B = B, maxiter = 1, time_limit = 60.0)
            @test res.flag == :maxiter && res.iterations == 1 && all(isfinite, res.x)
        end

        # One LP model for the trials at a point. On the trials of levels 0–12 the
        # shared model gives the status and ‖d⁰‖∞ of a fresh one. With b₁ = 10¹⁷ the bound
        # 2|b₁|‖a‖/(τ2^(e₁)) passes 10²⁰ at ℓ = 10, the row is left out, and a new model is built.
        let a = [1.0, 0.5], b = [1e17, -0.3, 0.0], J = [1.0 2.0; -1.0 0.5; 0.25 -1.0],
            r = [1.0, 2.0, 0.5], c = IntervalDStat._LPCache(), same = true
            for ℓ in 0:12, i in 0:min(ℓ, 3)
                θ, τ = 1 - 2.0^-(i + 1), 2.0^-ℓ
                d1, s1 = lp_step(a, b, J, r, θ, τ)
                d2, s2 = lp_step(a, b, J, r, θ, τ; cache = c)
                same &= s1 == s2 &&
                        (s1 != :ok || isapprox(norm(d1, Inf), norm(d2, Inf); rtol = 1e-6))
            end
            @test same && c.builds == 2
        end

        # Points that are already stationary stop at once.
        res = radius_repair(get_problem("not_closed_1d"), [-1.0]; B = 1.0)
        @test res.flag == :passed && res.iterations == 0
        res = radius_repair(get_problem("abs_1d"), [0.5]; B = 1.0)
        @test res.flag == :passed && res.iterations == 0

        # Trials (i, ℓ) with τ_ℓ = λ2^{-ℓ}, acceptance by q, LP reuse.
        # The trial index ℓ(ℓ+1)/2 + i and `trial_pair` are inverse to each other.
        @test all(trial_pair(IntervalDStat._trial_index(i, ℓ)) == (i, ℓ)
                  for ℓ in 0:70 for i in 0:ℓ)
        @test_throws ArgumentError trial_pair(-1)
        @test_throws ArgumentError radius_repair(get_problem("abs_1d"), [0.5]; B = 1.0,
                                                 lmax = -1)
        # h = x²/2 with a constant radius, from x = 1, B = 1: trial (0, 0) is the full step
        # d = −1, accepted with q = τ = 1.
        pq = IntervalCoefficientProblem("quadratic", 1, 1, x -> x[1]^2 / 2, x -> [x[1]],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1.0])
        res = radius_repair(pq, [1.0]; B = 1.0, track = true)
        @test res.flag == :passed && res.iterations == 1 && res.history[1].trial_j == 0 &&
              abs(res.x[1]) < 1e-6
        # Band resolution, e = 2⁻²⁵: h = x²/2 + x, φ = 10 − x, r = 1 − e,
        # x⁰ = 0. The band must satisfy δ ≤ e, so an index i ≥ 22 is needed. One step passes.
        e = 2.0^-25
        pbr = IntervalCoefficientProblem("band_resolution", 1, 1, x -> x[1]^2 / 2 + x[1],
                                         x -> [x[1] + 1], x -> [10 - x[1]], x -> fill(-1.0, 1, 1),
                                         [0.0], [1 - e], [0.0])
        res = radius_repair(pbr, [0.0]; B = 1.0, track = true)
        @test res.flag == :passed && res.iterations == 1 &&
              trial_pair(res.history[1].trial_j)[1] >= 22 && res.solver_failures == 0
        # Radius restoration, e = 2⁻²⁵: h = ‖x‖²/2 + x₁ + e x₂, φ = 10 + x₁, r = 2, x⁰ = 0. Every
        # LP step needs the repair, which forces d = (0, −τ/e), so acceptance needs τ ≤ e², at
        # level 51 in exact arithmetic and 50 or 51 in floating point. The band row is
        # slack at every level, so each level takes one LP and the other bands reuse it.
        prr = IntervalCoefficientProblem("radius_restoration", 2, 1,
                                         x -> (x[1]^2 + x[2]^2) / 2 + x[1] + e * x[2],
                                         x -> [x[1] + 1, x[2] + e], x -> [10 + x[1]],
                                         x -> [1.0 0.0], [0.0], [2.0], [0.0, 0.0])
        res = radius_repair(prr, [0.0, 0.0]; B = 1.0, track = true)
        ip, lp = res.iterations == 1 ? trial_pair(res.history[1].trial_j) : (-1, -1)
        @test res.flag == :passed && res.iterations == 1 && ip == 0 && lp in (50, 51) &&
              res.lp_calls == lp + 1 && res.solver_failures == 0
        # With lmax = 40 no trial can be accepted, in exact arithmetic too: :trial_cap at the
        # start, after one LP per level.
        res = radius_repair(prr, [0.0, 0.0]; B = 1.0, lmax = 40)
        @test res.flag == :trial_cap && res.iterations == 0 && res.lp_calls == 41
        # Reuse across the switch from repaired to raw: h = x²/2 + x, φ = 10 + x,
        # r = 7/8, x⁰ = 0. Bands 0 and 1 ask for the repair, which has no ray (n = 1), and band 2
        # takes d⁰ itself, with q = τ/8. Level 2 rejects it, and level 3 accepts (2, 3) with
        # x = −1/8, after one LP per level.
        psw = IntervalCoefficientProblem("repair_switch", 1, 1, x -> x[1]^2 / 2 + x[1],
                                         x -> [x[1] + 1], x -> [10 + x[1]], x -> ones(1, 1),
                                         [0.0], [0.875], [0.0])
        res = radius_repair(psw, [0.0]; B = 1.0, track = true)
        @test res.flag == :passed && res.iterations == 1 &&
              trial_pair(res.history[1].trial_j) == (2, 3) && res.lp_calls == 4 &&
              isapprox(res.x, [-0.125]; atol = 1e-12) && res.solver_failures == 0

        # B‖d‖² is computed on d and B split into powers of two.
        curv = IntervalDStat._curv
        @test curv(2.0, [3.0, 4.0]) == 50.0 && curv(1.0, zeros(3)) == 0.0 &&
              curv(1.0, [Inf, 0.0]) == Inf && curv(1.0, [NaN]) == Inf &&
              curv(floatmax(), [ldexp(1.0, -600)]) == ldexp(floatmax(), -1200)
        # Underflow: both endpoints are aᵀx + (γ²/2)‖x‖² with a ≈ e₁, γ = 2³³² and B = 2γ². The
        # step of trial (0, 0) has entries near 10⁻²⁰⁰, whose squares underflow, while
        # B‖d‖² = Cτ with C = n‖a‖₂²/‖a‖₁² ≈ 4.85. So level 3 is the first acceptable one, and
        # both endpoints fall below their value 0 at the start.
        au = [65535.0, 256.0, 256.0, 256.0, 256.0] ./ 65536
        γu = ldexp(1.0, 332)
        pu = IntervalCoefficientProblem("curvature_underflow", 5, 1,
                                        x -> dot(au, x) + sum(abs2, γu .* x) / 2,
                                        x -> au + (γu .* x) .* γu, x -> [0.0], x -> zeros(1, 5),
                                        [0.0], [1.0], zeros(5))
        res = radius_repair(pu, zeros(5); B = ldexp(1.0, 665), maxiter = 1, track = true)
        @test res.iterations == 1 && trial_pair(res.history[1].trial_j) == (0, 3) &&
              res.f_lower < 0 && res.f_upper < 0
        # Overflow: h = (γx)²/2 with γ = 2⁻³³², B = 2γ², x⁰ = 2⁶⁶⁵. Trial (0, 0) has d = −2⁶⁶⁴,
        # whose square overflows, and B d² = τ = 2⁶⁶⁵ exactly, so it is accepted.
        γo = ldexp(1.0, -332)
        po = IntervalCoefficientProblem("curvature_overflow", 1, 1, x -> sum(abs2, γo .* x) / 2,
                                        x -> (γo .* x) .* γo, x -> [0.0], x -> zeros(1, 1),
                                        [0.0], [1.0], [ldexp(1.0, 665)])
        res = radius_repair(po, po.x0; B = ldexp(1.0, -663), maxiter = 1, track = true)
        @test res.iterations == 1 && res.history[1].trial_j == 0 &&
              isapprox(res.x, [ldexp(1.0, 664)]; rtol = 1e-12)
        # B is checked after conversion to Float64. 2⁻¹¹⁰¹ and 2¹¹⁰¹ are finite
        # as BigFloat but become 0 and Inf, so both are refused. A BigFloat B inside the range
        # gives the same run as its Float64 value.
        @test_throws ArgumentError radius_repair(po, po.x0; B = ldexp(BigFloat(1), -1101))
        @test_throws ArgumentError radius_repair(po, po.x0; B = ldexp(BigFloat(1), 1101))
        rb = radius_repair(po, po.x0; B = ldexp(BigFloat(1), -663), maxiter = 1, track = true)
        @test rb.x == res.x && rb.history[1].trial_j == res.history[1].trial_j &&
              rb.lp_calls == res.lp_calls
        # `trial_pair` does not overflow.
        @test trial_pair(Int(1) << 61) == (1073741824, 2147483647) &&
              trial_pair(typemax(Int)) == (2147483647, 4294967295)

        # Both endpoints decrease strictly at every iteration (the decrease lemma, Section 5.2),
        # and the history has one record per iteration.
        function decreasing(p, res, x0)
            length(res.history) == res.iterations || return false
            fl, fu = endpoints(p, x0)
            ok = true
            for h in res.history
                ok &= (h.f_lower < fl) && (h.f_upper < fu)
                fl, fu = h.f_lower, h.f_upper
            end
            return ok
        end
        p = get_problem("spurious_clarke_2d")
        res = radius_repair(p, [0.0, 0.0]; B = 1.0, maxiter = 10, track = true)
        @test res.iterations >= 1 && res.flag in (:passed, :maxiter)
        @test decreasing(p, res, [0.0, 0.0])

        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        p = ranking_problem(d; κ = 0.5)
        x0 = [1.0, -1.0, 0.5]
        res = radius_repair(p, x0; B = ranking_curvature_bound(d; κ = 0.5), eps = 1e-4,
                            maxiter = 300, track = true)
        @test res.flag in (:passed, :maxiter) && res.iterations >= 1
        @test decreasing(p, res, x0)
        @test res.solver_failures == 0

        # Different settings give different problem identities.
        @test ranking_problem(d; level = 0.95).name != ranking_problem(d; level = 0.99).name
    end

    # ── Experiment database, on a temporary file ────────────────────────────
    # Every connection is closed in a `finally` block, so a failing statement cannot leave the
    # temporary file locked.
    @testset "Database" begin
        mktempdir() do dir
            db = open_db(joinpath(dir, "test.db"))
            try
                h, input = make_config_hash("RR", "1.1.0", (eps_act = 1e-6,), 1e-8, 10)
                ensure_config!(db, h, "RR", "1.1.0", (eps_act = 1e-6,), 1e-8, 10, input)
                rec = IterRecord(1, 0, 0.1, -1.0, 1.0, 1, false, 1, 0, 0)
                res = make_result(converged = true, iterations = 1, f_evals = 0, cpu_time = 0.1,
                                  x = [0.0], flag = :passed, history = [rec], f_lower = -1.0,
                                  f_upper = 1.0, lp_calls = 1)
                record_run!(db, h, "toy", 1, "x0", "run1", res)
                nhist = () -> IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db,
                              "SELECT COUNT(*) AS c FROM history")).c[1]
                @test nhist() == 1
                # A failed insertion (two history rows with the same k) rolls back the whole
                # record, so the old result row and its history stay.
                bad = make_result(converged = true, iterations = 2, f_evals = 0, cpu_time = 0.1,
                                  x = [0.0], flag = :passed, history = [rec, rec])
                @test_throws Exception record_run!(db, h, "toy", 1, "x0", "bad", bad)
                runid = () -> IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db,
                              "SELECT run_id FROM results")).run_id
                @test runid() == ["run1"] && nhist() == 1
                # A rerun without tracking replaces the old history by none.
                res2 = make_result(converged = true, iterations = 1, f_evals = 0,
                                   cpu_time = 0.1, x = [0.0], flag = :passed)
                record_run!(db, h, "toy", 1, "x0", "run2", res2)
                @test nhist() == 0
                # The export carries the new fields.
                path = joinpath(dir, "export.csv")
                @test export_results_csv(db, path) == 1
                hdr = split(readline(path), ",")
                @test all(c -> c in hdr, ["f_lower", "f_upper", "lp_calls", "solver_failures"])
            finally
                IntervalDStat.DBInterface.close!(db)
            end

            # A database from older code is refused, left without the new
            # tables, and its connection is closed. Removing the file also checks the closing
            # on Windows, where an open SQLite file cannot be deleted.
            old = joinpath(dir, "old.db")
            odb = IntervalDStat.SQLite.DB(old)
            try
                IntervalDStat.DBInterface.execute(odb, "CREATE TABLE results (config_hash TEXT)")
            finally
                IntervalDStat.DBInterface.close!(odb)
            end
            @test_throws ErrorException open_db(old)
            odb = IntervalDStat.SQLite.DB(old)
            tables = try
                IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(odb,
                    "SELECT name FROM sqlite_master WHERE type = 'table'")).name
            finally
                IntervalDStat.DBInterface.close!(odb)
            end
            @test tables == ["results"]
            rm(old)
            @test !isfile(old)
        end
    end

    @testset "NIST CVD" begin
        if isfile(joinpath(IntervalDStat.DATA_ROOT, "nist", "IMPROVE-5_4_7_3.DAT"))
            cvd = read_nist_cvd()
            @test cvd.run == 1:11
            @test size(cvd.z) == (11, 2) && all(abs.(cvd.z) .<= 1)
            @test count(r -> all(iszero, r), eachrow(cvd.z)) == 3   # centre points
        else
            @info "NIST data not found; parser tests skipped"
        end
    end

    # ── Response surface (second application) ───────────────────────────────
    @testset "Response surface" begin
        terms = quadratic_terms(2)
        @test terms == [(0, 0), (1, 0), (2, 0), (1, 2), (1, 1), (2, 2)]

        # Synthetic coefficients: midpoint gradient and Jacobian against finite differences, and
        # the curvature bound B = μ + Σ(|c_k| + r_k)L_k = 1 + 1.9 + 1.2 + 0.6.
        c = [1.0, -2.0, 0.5, 1.5, -0.3, 0.2]
        r = [0.5, 1.0, 0.2, 0.4, 0.3, 0.1]
        p = response_surface_problem(c, r, terms, 2; μ = 1.0)
        z = randn(MersenneTwister(7), 2)
        a, b, J = model_data(p, z)
        E = Matrix{Float64}(I, 2, 2)
        hs = 1e-7
        fd = [(midpoint(p, z + hs * e) - midpoint(p, z - hs * e)) / (2hs) for e in eachcol(E)]
        @test norm(a - fd) < 1e-5
        Jfd = hcat([(p.φ(z + hs * e) - p.φ(z - hs * e)) / (2hs) for e in eachcol(E)]...)
        @test norm(J - Jfd) < 1e-5
        @test response_surface_bound(c, r, terms; μ = 1.0) ≈ 4.7

        # sense = :max minimizes H − F, with the ridge H = (μ/2)‖z‖² kept as a penalty.
        pmax = response_surface_problem(c, r, terms, 2; μ = 1.0, sense = :max)
        H = dot(z, z) / 2
        @test midpoint(pmax, z) ≈ H - (midpoint(p, z) - H)
        @test radius(pmax, z) ≈ radius(p, z)

        # Different coefficients, or a different sense, give different names.
        @test p.name != response_surface_problem(c .+ 1, r, terms, 2).name
        @test p.name != pmax.name

        # A full-rank design that is nearly collinear (ε = 2⁻³⁰). XᵀX rounds to a
        # singular matrix, but the QR route gives se₂ = 1/(ε√12) exactly, with RSS = 1/6.
        ε = 2.0^-30
        Xc = [1.0 1.0; 1.0 1.0+ε; 1.0 1.0-ε]
        fit = ols_fit(Xc, [0.0, 1.0, 0.0])
        @test fit.df == 1 && isapprox(fit.se[2], 1 / (ε * sqrt(12)); rtol = 1e-4)
        @test_throws ArgumentError ols_fit([1.0 0.0; 1.0 0.0; 1.0 0.0], [1.0, 2.0, 3.0])
        # A well-conditioned design at the scale κ = 2⁻⁵²⁰. Exactly β̂ = 0, s = κ and
        # se = 1/√3, but |R⁻¹|² = 2¹⁰⁴⁰/3 overflows and κ² is subnormal, so nothing may be
        # squared unscaled.
        κ = 2.0^-520
        fitκ = ols_fit(κ .* ones(3, 1), κ .* [0.0, 1.0, -1.0])
        @test isapprox(fitκ.se[1], 1 / sqrt(3); rtol = 1e-12) && abs(fitκ.β[1]) < 1e-12
        # Data that overflow on conversion to Float64 are refused.
        @test_throws ArgumentError ols_fit(ones(3, 1), fill(big"1e400", 3))

        # μ must be finite. An affine model with μ = 0 has B = 0, which the method
        # refuses.
        @test_throws ArgumentError response_surface_problem(c, r, terms, 2; μ = Inf)
        @test_throws ArgumentError response_surface_bound(c, r, terms; μ = Inf)
        aff = [(0, 0), (1, 0)]
        @test response_surface_bound([0.0, 1.0], [1.0, 1.0], aff; μ = 0.0) == 0
        paff = response_surface_problem([0.0, 1.0], [1.0, 1.0], aff, 1; μ = 0.0)
        @test_throws ArgumentError radius_repair(paff, [0.5]; B = 0.0)

        # A confidence level next to 1 still gives a finite quantile.
        Xl = [ones(4) [0.0, 1.0, 2.0, 3.0]]
        yl = [0.1, 0.9, 2.2, 2.8]
        for sim in (true, false)
            @test isfinite(coefficient_intervals(Xl, yl; level = prevfloat(1.0),
                                                 simultaneous = sim).t)
        end

        if isfile(joinpath(IntervalDStat.DATA_ROOT, "nist", "IMPROVE-5_4_7_3.DAT"))
            # Least squares on the NIST design: z₁ and z₁z₂ coefficients and the z₁ standard error,
            # checked by hand (the design is orthogonal in these columns). 5 residual df.
            iv = nist_response_surface(:uniformity; simultaneous = false).intervals
            @test iv.fit.df == 5 && isapprox(iv.t, 2.5706; rtol = 1e-4)
            @test iv.c[2] ≈ -1.9097 rtol = 1e-3
            @test iv.c[4] ≈ 1.6862 rtol = 1e-3
            @test iv.fit.se[2] ≈ 0.3610 rtol = 1e-3

            # With Bonferroni intervals the design centre is not LU d-stationary, since
            # |β̂_{z₁}| > r_{z₁}. Radius repair lowers both endpoints from there.
            rs = nist_response_surface(:uniformity)
            @test all(rs.intervals.r .> 0)
            @test !lp_test(point_data(rs.problem, [0.0, 0.0])).stationary
            res = radius_repair(rs.problem, [0.0, 0.0]; B = rs.B, maxiter = 20, track = true)
            @test res.iterations >= 1 && length(res.history) == res.iterations
            fl, fu = endpoints(rs.problem, [0.0, 0.0])
            ok = true
            for h in res.history
                ok &= (h.f_lower < fl) && (h.f_upper < fu)
                fl, fu = h.f_lower, h.f_upper
            end
            @test ok

            # Assumption (a) of the method (Section 5) at the defaults, for both responses and
            # both senses.
            # The quadratic part of f₊ is a u² + d v² + b uv with u = |z₁|, v = |z₂|, and the
            # smallest cross coefficient is r₁₂ − |c₁₂|. Strict copositivity makes f₊ coercive.
            for resp in (:uniformity, :stress), sense in (:min, :max)
                q = nist_response_surface(resp; sense = sense).problem
                ac = 0.5 + q.c[5] + q.r[5]
                dc = 0.5 + q.c[6] + q.r[6]
                bc = q.r[4] - abs(q.c[4])
                @test ac > 0 && dc > 0 && bc > -2 * sqrt(ac * dc)
                @test isfinite(nist_response_surface(resp; sense = sense).B)
            end
        else
            @info "NIST data not found; response-surface data tests skipped"
        end
    end

    # ── Common referee ──────────────────────────────────────────────────────
    @testset "Referee" begin
        at(x, k = 0, hist = IterRecord[]) = make_result(converged = false, iterations = k,
            f_evals = 0, cpu_time = 0.0, x = x, flag = :maxiter, history = hist)

        # spurious_clarke_2d at 0: Clarke-critical, not LU d-stationary. The only active kink is
        # φ₂ = x₂, a = (−1, 0.5), s = (−1, 0), q = (0, 1). By hand: ρ₋ = ρ₊ = ‖a‖ = N, ω = −1,
        # and the non-stationarity LP, min −d₁ + d₂/2 + |d₁| + |d₂| over the box, has value 0.
        # It is conservative here, while the sign cells find the descent d = (1, 0.1).
        p = get_problem("spurious_clarke_2d")
        rep = referee(p, [0.0, 0.0], at([0.0, 0.0]); B = 1.0)
        @test length(rep.levels) == 4 && rep.version == REFEREE_VERSION
        @test rep.N ≈ sqrt(1.25) && rep.scale == rep.N
        for L in rep.levels
            @test L.nactive == 1 && L.rank == 1 && !L.passed
            @test isapprox(L.rho_minus, 1.0; rtol = 1e-12) && L.rho_plus > 1 - 1e-6
            @test L.lp_case == :lp && L.margin == 0.0
            @test L.clarke_status == :ok && L.clarke < 1e-6
            @test L.nonstat_status == :ok && L.nonstat > -1e-9
            @test L.cell_status == :ok && L.cell_decision == 0 && L.cell_value < 0
        end
        @test rep.df_lower == 0 && rep.df_upper == 0 && !rep.lu_improves
        @test rep.rise_lower_step == 0 && rep.rise_lower_start == 0     # no iterations
        @test isnan(rep.dist_bound) && rep.dist_status == :not_requested

        # The decision agrees with stop_test at ε = eps_act and tol = eps (not_closed_1d, N = 1).
        # By hand: x = −0.5 and x = 2 are LU d-stationary (ρ₋ = 0 and ρ₊ = 0), 0 and 0.5 are not.
        q = get_problem("not_closed_1d")
        for (x, expected) in ((-0.5, true), (0.0, false), (0.5, false), (2.0, true))
            L = referee(q, [-1.0], at([x]); B = 1.0).levels[2]
            a, b, J = model_data(q, [x])
            out, _ = stop_test(a, b, J, q.r, 1.0, 1.0; eps = 1e-8, eps_act = 1e-6)
            @test L.eps == 1e-6 && L.passed == expected && (out == :passed) == expected
        end
        # At 0.5 no kink is active, a = −1 and s = 0, so the LP refutes with value −1.
        L = referee(q, [-1.0], at([0.5]); B = 1.0).levels[1]
        @test isapprox(L.nonstat, -1.0; atol = 1e-9) && L.cell_decision == 0

        # LU improvement and the rises of f₋. From x⁰ = −1, f₋ = −2 and f₊ = 4. The tracked run
        # goes up to f₋ = −1.5 and back. The untracked run ends at x̂ = 1, with f₋ = −2, f₊ = 0.
        recs = [IterRecord(1, 0, 0.0, -1.5, 3.0, 1, false, 0, 0, 0),
                IterRecord(2, 0, 0.0, -2.0, 4.0, 1, false, 0, 0, 0)]
        r1 = referee(q, [-1.0], at([-1.0], 2, recs); B = 1.0)
        @test r1.rise_lower_step == 0.5 && r1.rise_lower_start == 0.5
        @test r1.df_lower == 0 && r1.df_upper == 0 && !r1.lu_improves
        r2 = referee(q, [-1.0], at([1.0], 2); B = 1.0)
        @test isnan(r2.rise_lower_step) && isnan(r2.rise_lower_start)
        @test r2.df_lower == 0 && r2.df_upper == -4 && r2.lu_improves

        # Dependent active gradients: φ = (x, 2x) at 0 gives |A| = 2 and rank 1. With a = 0 every
        # level passes, and all four sign cells have value 0.
        pdep = IntervalCoefficientProblem("dep", 1, 2, x -> x[1]^2 / 2, x -> [x[1]],
                                          x -> [x[1], 2x[1]], x -> reshape([1.0, 2.0], 2, 1),
                                          [0.0, 0.0], [1.0, 1.0], [1.0])
        for L in referee(pdep, [1.0], at([0.0]); B = 1.0).levels
            @test L.nactive == 2 && L.rank == 1 && L.passed && L.cell_decision == 1
        end

        # Distance bound for f₊ = x²/2 + |x|, which is 1-strongly convex with minimizer 0:
        # dist(0, ∂f₊(0.5)) = 1.5 and dist(0, ∂f₊(0)) = 0.
        psc = IntervalCoefficientProblem("sc", 1, 1, x -> x[1]^2 / 2, x -> [x[1]], x -> [x[1]],
                                         x -> reshape([1.0], 1, 1), [0.0], [1.0], [0.5])
        @test referee(psc, [0.5], at([0.5]); B = 1.0, kappa = 1.0).dist_bound ≈ 1.5
        r0 = referee(psc, [0.5], at([0.0]); B = 1.0, kappa = 1.0)
        @test r0.dist_status == :ok && abs(r0.dist_bound) < 1e-6

        # ∇m(x⁰) = 0 (abs_1d): the values are reported unnormalized.
        ra = referee(get_problem("abs_1d"), [0.5], at([0.0]); B = 1.0)
        @test ra.N == 0 && ra.scale == 1 && all(L -> L.passed, ra.levels)

        # Argument checks.
        @test_throws ArgumentError referee(p, [0.0, 0.0], at([0.0, 0.0]); B = 0.0)
        @test_throws ArgumentError referee(p, [0.0, 0.0], at([0.0, 0.0]); B = 1.0,
                                           eps_list = (0.0, 0.0))
        @test_throws ArgumentError referee(p, [0.0, 0.0], at([0.0, 0.0]); B = 1.0, kappa = -1.0)
        @test_throws DimensionMismatch referee(p, [0.0], at([0.0, 0.0]); B = 1.0)

        # φ(x̂) = 10³⁰⁸ + x̂ overflows to Inf, with a finite gradient and sign. No level
        # is evaluated, and stop_test also says :invalid.
        pinf = IntervalCoefficientProblem("inf", 1, 1, x -> x[1], x -> [1.0], x -> [1e308 + x[1]],
                                          x -> reshape([1.0], 1, 1), [0.0], [1.0], [0.0])
        rinf = referee(pinf, [0.0], at([1e308]); B = 1.0)
        @test all(L -> L.lp_status == :invalid && L.nactive == -1 && !L.passed, rinf.levels)
        a, b, J = model_data(pinf, [1e308])
        @test stop_test(a, b, J, pinf.r, 1.0, 1.0; eps = 1e-8, eps_act = 1e-6)[1] == :invalid
        # B = 10⁻³²⁰ is finite and positive, but ℓ = ‖∇m‖/B overflows. At x̂ = 0 the
        # exact level keeps the kink φ = x, where the point is LU d-stationary (ρ₊ = 0 with u = −1).
        # The levels ε > 0 are not evaluated, and stop_test says :invalid.
        plin = IntervalCoefficientProblem("lin", 1, 1, x -> x[1], x -> [1.0], x -> [x[1]],
                                          x -> reshape([1.0], 1, 1), [0.0], [1.0], [1.0])
        rlin = referee(plin, [1.0], at([0.0]); B = 1e-320)
        L0 = rlin.levels[1]
        @test L0.eps == 0 && L0.nactive == 1 && L0.cell_decision == 1 && L0.rho_plus < 1e-6
        @test all(L -> L.lp_status == :invalid && !L.passed, rlin.levels[2:end])
        a, b, J = model_data(plin, [0.0])
        @test stop_test(a, b, J, plin.r, 1e-320, 1.0; eps = 1e-8, eps_act = 1e-6)[1] == :invalid
        # A NaN gradient at x̂ gives levels that are not evaluated, not an exception.
        pnan = IntervalCoefficientProblem("nan", 1, 1, x -> x[1], x -> [x[1] == 0 ? NaN : 1.0],
                                          x -> [x[1]], x -> reshape([1.0], 1, 1), [0.0], [1.0],
                                          [1.0])
        rnan = referee(pnan, [1.0], at([0.0]); B = 1.0, kappa = 1.0)
        @test all(L -> L.lp_status == :invalid && !L.passed, rnan.levels)
        @test rnan.dist_status == :invalid && isnan(rnan.dist_bound)

        # Settings are checked after conversion to Float64. 10⁻⁴⁰⁰ becomes 0.0, a duplicate
        # of the first level, 10⁴⁰⁰ becomes Inf, and −0.0 is the level 0.0.
        z = [0.0, 0.0]
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, eps_list = (0.0, big"1e-400"))
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, eps_list = (0.0, -0.0))
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, tol = big"1e400")
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, kappa = big"1e400")
        @test_throws ArgumentError referee(p, z, at(z); B = big"1e-400")
        @test referee(p, z, at(z); B = 1.0, eps_list = (-0.0,)).levels[1].eps === 0.0

        # The sign-cell limit is capped, and the enumeration refuses more than 30 kinks,
        # so the cell count 2^|A| cannot wrap around.
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, max_cells = 21)
        pd31 = PointData(zeros(1), zeros(1), ones(1, 31), collect(1:31))
        @test_throws ArgumentError sign_cell_reference(pd31; max_active = 64)

        # The budget. With the defaults, 30 s per call and 5 s per
        # solve, these small checks finish, and every value equals the one without limits.
        @test rep.complete && rep.time_limit == 30.0 && rep.solve_limit == 5.0 && rep.solves > 0
        rinf2 = referee(p, z, at(z); B = 1.0, time_limit = Inf, solve_limit = Inf)
        @test rinf2.complete && rinf2.solves == rep.solves &&
              all(isequal(getfield(L1, f), getfield(L2, f))
                  for (L1, L2) in zip(rep.levels, rinf2.levels) for f in fieldnames(RefereeLevel))
        # The four levels of spurious_clarke_2d at 0 share the active set {2}, so the checks run
        # once: as many solves as for the level ε = 0 alone.
        @test referee(p, z, at(z); B = 1.0, eps_list = (0.0,)).solves == rep.solves
        # A zero budget starts no solve. ρ₋ needs none and is kept, and every other quantity has
        # the status :no_time, with value NaN and no cell decision.
        rz = referee(p, z, at(z); B = 1.0, time_limit = 0.0)
        @test !rz.complete && rz.solves == 0 && rz.df_lower == 0 && rz.df_upper == 0
        for L in rz.levels
            @test L.rho_plus_status == :no_time && isnan(L.rho_plus) && L.lp_status == :no_time &&
                  L.clarke_status == :no_time && L.nonstat_status == :no_time &&
                  L.cell_status == :no_time && L.cell_decision == -1 && isnan(L.cell_value) &&
                  isapprox(L.rho_minus, 1.0; rtol = 1e-12) && !L.passed
        end
        # A pass by ρ₋ stands without a solve (abs_1d at 0, where ∇m = 0 and ρ₊ is cut).
        rza = referee(get_problem("abs_1d"), [0.5], at([0.0]); B = 1.0, time_limit = 0.0)
        @test !rza.complete && all(L -> L.passed && L.rho_plus_status == :no_time, rza.levels)
        # The distance bound is cut too (f₊ = x²/2 + |x| at 0 needs its QP).
        rzd = referee(psc, [0.5], at([0.0]); B = 1.0, kappa = 1.0, time_limit = 0.0)
        @test rzd.dist_status == :no_time && isnan(rzd.dist_bound) && !rzd.complete
        # The limits are checked after conversion to Float64 (Inf for none).
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, time_limit = -1.0)
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, time_limit = NaN)
        @test_throws ArgumentError referee(p, z, at(z); B = 1.0, solve_limit = 0.0)
        @test referee(p, z, at(z); B = 1.0, time_limit = -0.0).time_limit === 0.0
        # The deadline of one solve: the call's deadline, or the cap from now if sooner.
        sd = IntervalDStat._solve_deadline
        @test sd(1.0, 5.0) == 1.0 && sd(Inf, Inf) == Inf && time() < sd(Inf, 5.0) <= time() + 5.0

        # Database: one row per level, replaced on a second insert, and exported with the method.
        @test length(IntervalDStat._referee_values(rep, rep.levels[1])) ==
              length(IntervalDStat.REFEREE_COLUMNS)
        mktempdir() do dir
            db = open_db(joinpath(dir, "ref.db"))
            try
                h, input = make_config_hash("RR", "1.2.0", (eps_act = 1e-6,), 1e-8, 10)
                ensure_config!(db, h, "RR", "1.2.0", (eps_act = 1e-6,), 1e-8, 10, input)
                nref() = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db,
                             "SELECT COUNT(*) AS c FROM referee")).c[1]
                insert_referee!(db, h, "spurious", 2, "x0", rep)
                insert_referee!(db, h, "spurious", 2, "x0", rep)
                @test nref() == length(rep.levels)
                path = joinpath(dir, "referee.csv")
                @test export_referee_csv(db, path) == length(rep.levels)
                hdr = split(readline(path), ",")
                @test all(c -> c in hdr, ["method", "eps", "passed", "rho_minus", "nonstat"])

                # A report with fewer levels leaves no old level behind.
                rep2 = referee(p, z, at(z); B = 1.0, eps_list = (0.0, 1e-6))
                insert_referee!(db, h, "spurious", 2, "x0", rep2)
                @test nref() == 2
                # A failed insert (two rows with one key) rolls back and keeps the earlier rows.
                fn = fieldnames(RefereeReport)
                vals = Any[getfield(rep, f) for f in fn]
                vals[findfirst(==(:levels), fn)] = [rep.levels[1], rep.levels[1]]
                @test_throws Exception insert_referee!(db, h, "spurious", 2, "x0",
                                                       RefereeReport(vals...))
                @test nref() == 2
                # Replacing the solver result deletes the referee rows, which judged the
                # final point of the old result.
                record_run!(db, h, "spurious", 2, "x0", "run-A", at(z))
                insert_referee!(db, h, "spurious", 2, "x0", rep)
                @test nref() == length(rep.levels)
                record_run!(db, h, "spurious", 2, "x0", "run-B", at([1.0, 0.0], 2, recs))
                @test nref() == 0

                # A replacement that fails restores what it deleted, through either writer.
                # Triggers make the result insert of run "run-C" fail, and the history insert of a
                # record with k = 99.
                q1(sql) = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db, sql))
                nhist() = q1("SELECT COUNT(*) AS c FROM history").c[1]
                insert_referee!(db, h, "spurious", 2, "x0", rep)
                IntervalDStat.DBInterface.execute(db, """
                    CREATE TRIGGER reject_run_c BEFORE INSERT ON results WHEN NEW.run_id = 'run-C'
                    BEGIN SELECT RAISE(ABORT, 'injected result failure'); END
                """)
                IntervalDStat.DBInterface.execute(db, """
                    CREATE TRIGGER reject_k_99 BEFORE INSERT ON history WHEN NEW.k = 99
                    BEGIN SELECT RAISE(ABORT, 'injected history failure'); END
                """)
                @test_throws Exception insert_result!(db, h, "spurious", 2, "x0", "run-C", at(z))
                @test q1("SELECT run_id FROM results").run_id == ["run-B"]
                @test nref() == length(rep.levels) && nhist() == length(recs)
                bad = [IterRecord(99, 0, 0.0, 0.0, 0.0, 1, false, 0, 0, 0)]
                @test_throws Exception record_run!(db, h, "spurious", 2, "x0", "run-D",
                                                   at(z, 1, bad))
                @test q1("SELECT run_id FROM results").run_id == ["run-B"]
                @test nref() == length(rep.levels) && nhist() == length(recs)
            finally
                IntervalDStat.DBInterface.close!(db)
            end

            # A referee table from older code is refused, as for the other tables.
            old = joinpath(dir, "oldref.db")
            odb = IntervalDStat.SQLite.DB(old)
            try
                IntervalDStat.DBInterface.execute(odb, "CREATE TABLE referee (config_hash TEXT)")
            finally
                IntervalDStat.DBInterface.close!(odb)
            end
            @test_throws ErrorException open_db(old)
        end
    end

    # ── Competitor: prox-linear (Drusvyatskiy–Paquette, Algorithm 1) ─────────
    @testset "Prox-linear" begin
        # abs_1d: F = |x| and B = 1. From 0.5 the subproblem min |0.5 + d| + d²/2 has the solution
        # d = −0.5, and at 0 it has d = 0. N = 0, so the values are not normalized.
        res = prox_linear(get_problem("abs_1d"), [0.5]; B = 1.0, eps = 1e-6)
        @test res.flag == :passed && res.iterations == 1 && abs(res.x[1]) < 1e-6
        @test res.qp_calls == 2 && res.grad_evals == 2 && res.lp_calls == 0 && res.f_evals == 0

        # spurious_clarke_2d from 0: F = −x₁ + x₂/2 + |1 − x₁| + |x₂|. The first subproblem has the
        # solution d = (1, 0). F is minimal at (1, 0), where the next subproblem gives d = 0.
        p = get_problem("spurious_clarke_2d")
        res = prox_linear(p, [0.0, 0.0]; B = 1.0, eps = 1e-6)
        @test res.flag == :passed && res.iterations <= 3
        @test isapprox(res.x, [1.0, 0.0]; atol = 1e-6)

        # Toy ranking problem. B is a global Lipschitz constant of ∇m and φ is linear, so the
        # subproblem is an upper model of F = m + γw, and F does not increase along the run, up
        # to the QP tolerance. F is strongly convex, and the run passes.
        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        q = ranking_problem(d; κ = 0.5)
        Bq = ranking_curvature_bound(d; κ = 0.5)
        x0 = [1.0, -1.0, 0.5]
        for γ in (1.0, 0.5)
            res = prox_linear(q, x0; B = Bq, gamma = γ, eps = 1e-6, maxiter = 500, track = true)
            @test res.flag == :passed
            @test res.solver_failures == 0
            @test res.iterations >= 1
            @test length(res.history) == res.iterations
            F = (fl, fu) -> (fl + fu) / 2 + γ * (fu - fl) / 2
            Fprev, ok = F(endpoints(q, x0)...), true
            for h in res.history
                Fh = F(h.f_lower, h.f_upper)
                ok &= Fh <= Fprev + 1e-9 * max(1.0, abs(Fprev))
                Fprev = Fh
            end
            @test ok
        end

        # A zero budget starts no evaluation and no solve. The gradient callback counts its calls.
        ngrad = Ref(0)
        pg = IntervalCoefficientProblem("count_grad", 1, 1, x -> x[1],
                                        x -> (ngrad[] += 1; [1.0]), x -> [x[1] - 1.0],
                                        x -> ones(1, 1), [0.0], [0.5], [0.0])
        res = prox_linear(pg, [0.0]; B = 1.0, time_limit = 0.0)
        @test res.flag == :time_limit && ngrad[] == 0 && res.grad_evals == 0 && res.qp_calls == 0

        # Argument checks, after conversion to Float64, and a NaN gradient.
        z = [0.0, 0.0]
        @test_throws ArgumentError prox_linear(p, z; B = 0.0)
        @test_throws ArgumentError prox_linear(p, z; B = big"1e-400")
        @test_throws ArgumentError prox_linear(p, z; B = 1.0, gamma = 1.5)
        @test_throws ArgumentError prox_linear(p, z; B = 1.0, gamma = -0.5)
        @test_throws ArgumentError prox_linear(p, z; B = 1.0, eps = NaN)
        @test_throws ArgumentError prox_linear(p, z; B = 1.0, time_limit = NaN)
        pnan = IntervalCoefficientProblem("nan_grad", 1, 1, x -> 0.0, x -> [NaN],
                                          x -> [x[1]], x -> ones(1, 1), [0.0], [1.0], [0.5])
        @test prox_linear(pnan, [0.5]; B = 1.0).flag == :numerical_failure
        # ‖∇m(x⁰)‖ overflows although ∇m(x⁰) = (1.5·10³⁰⁸, 1.5·10³⁰⁸) is finite. Dividing by an
        # infinite N would pass at once.
        pbig = IntervalCoefficientProblem("big_grad", 2, 1, x -> 0.0, x -> [1.5e308, 1.5e308],
                                          x -> [x[1]], x -> [1.0 0.0], [0.0], [1.0], [0.0, 0.0])
        @test prox_linear(pbig, [0.0, 0.0]; B = 1.0).flag == :numerical_failure

        # h = −3x + 4(x − 1)₊², φ = x, r = 4, γ = 1/2, from x⁰ = 1. B = 1 is valid only on
        # the sublevel set [−1/7, 1] of f₊: the exact step goes to x = 2, and F₁/₂ = h + 2|x| rises
        # from −1 to 2. With the global B = 8 the step d = 1/8 reaches the minimizer 1.125 of F₁/₂.
        pw = IntervalCoefficientProblem("leave_L0", 1, 1, x -> -3x[1] + 4 * max(x[1] - 1, 0)^2,
                                        x -> [-3 + 8 * max(x[1] - 1, 0)], x -> [x[1]],
                                        x -> ones(1, 1), [0.0], [4.0], [1.0])
        Fw = x -> ((fl, fu) -> (fl + fu) / 2 + (fu - fl) / 4)(endpoints(pw, x)...)
        r1 = prox_linear(pw, [1.0]; B = 1.0, gamma = 0.5, maxiter = 1)
        @test isapprox(r1.x, [2.0]; atol = 1e-6) && Fw(r1.x) > Fw([1.0]) + 2.9
        r8 = prox_linear(pw, [1.0]; B = 8.0, gamma = 0.5, eps = 1e-6)
        @test r8.flag == :passed && isapprox(r8.x, [1.125]; atol = 1e-6)
        @test Fw(r8.x) < Fw([1.0])

        # h = μx, φ = 1/4 + x, r = 1, B = γ = μ = 2⁻¹⁰⁷⁴. At 0 the step is d = −1/4 and
        # the value is B|d|/N = 1/4, although B|d| alone underflows to 0. The run takes that step
        # and stops at −1/4, a minimizer of F.
        μ = nextfloat(0.0)
        pu = IntervalCoefficientProblem("underflow", 1, 1, x -> μ * x[1], x -> [μ],
                                        x -> [0.25 + x[1]], x -> ones(1, 1), [0.0], [1.0], [0.0])
        ru = prox_linear(pu, [0.0]; B = μ, gamma = μ, eps = 1e-6)
        @test ru.flag == :passed && ru.iterations == 1 && isapprox(ru.x, [-0.25]; atol = 1e-6)

        # h = μx²/2, φ = x, r = μ, B = μ = 10⁻³²⁰, γ = 1. The weight γr/B is 1 although
        # γ/B overflows. From 1 the step is d = −1, to the minimizer 0.
        μs = 1e-320
        ps = IntervalCoefficientProblem("rescaled", 1, 1, x -> μs / 2 * x[1]^2, x -> [μs * x[1]],
                                        x -> [x[1]], x -> ones(1, 1), [0.0], [μs], [1.0])
        rs = prox_linear(ps, [1.0]; B = μs, eps = 1e-6)
        @test rs.flag == :passed && rs.iterations == 1 && abs(rs.x[1]) < 1e-6

        # A constant φ = 10³⁰⁸ with r = 10⁻³⁰⁸, so the radius is the constant 1, and
        # h = x²/2. 2|b| overflows, but the row has g = 0 and is left out. From 1 the step is
        # d = −1, also at γ = 0, where every radius variable is left out.
        pk = IntervalCoefficientProblem("const_phi", 1, 1, x -> x[1]^2 / 2, x -> [x[1]],
                                        x -> [1e308], x -> zeros(1, 1), [0.0], [1e-308], [1.0])
        for γ in (1.0, 0.0)
            rk = prox_linear(pk, [1.0]; B = 1.0, gamma = γ, eps = 1e-6)
            @test rk.flag == :passed && rk.iterations == 1 && abs(rk.x[1]) < 1e-6
        end
        # φ = 10³⁰⁸ + x and r = 1: 2|b| overflows with g ≠ 0, so the second inequality is left
        # out. No step crosses the kink, and the run reaches the minimizer −1 of
        # x²/2 + 10³⁰⁸ + x.
        pb = IntervalCoefficientProblem("big_offset", 1, 1, x -> x[1]^2 / 2, x -> [x[1]],
                                        x -> [1e308 + x[1]], x -> ones(1, 1), [0.0], [1.0], [1.0])
        rb = prox_linear(pb, [1.0]; B = 1.0, eps = 1e-6)
        @test rb.flag == :passed && isapprox(rb.x, [-1.0]; atol = 1e-6)

        # a = 1/2, b = g = M = 2¹⁰²³, r = 1/M, B = γ = 1. The subproblem is
        # d/2 + |1 + d| + d²/2 up to a constant, with the minimizer d = −1 at the kink. Without
        # the second inequality it would be 3d/2 + d²/2, with the minimizer −3/2.
        M = 2.0^1023
        dx, sx = prox_linear_step([0.5], [M], fill(M, 1, 1), [inv(M)], 1.0, 1.0)
        @test sx == :ok && isapprox(dx, [-1.0]; atol = 1e-6)
        # The same kink with b = 10²⁰, g = 10¹⁴, r = 10⁻¹⁴, a = 1/2, B = 10⁻⁶: the subproblem is
        # d/2 + |10⁶ + d| + 5·10⁻⁷d², with the minimizer −10⁶. Unscaled, the bound −2·10²⁰ is
        # infinite for HiGHS, and the minimizer would be −1.5·10⁶. Dense and sparse J.
        for Jh in (fill(1e14, 1, 1), sparse(fill(1e14, 1, 1)))
            dh, sh = prox_linear_step([0.5], [1e20], Jh, [1e-14], 1.0, 1e-6)
            @test sh == :ok && isapprox(dh, [-1e6]; rtol = 1e-6)
        end
        # g = 10⁻¹⁰ and r = 10¹⁰ at a = 0, b = 1/2, B = γ = 1: the radius term is |5·10⁹ + d|,
        # with slope 1, so d = −1. Unscaled, HiGHS treats the entry 10⁻¹⁰ as zero and gives
        # d = 0. The run must not pass at x = 0.
        dg, sg = prox_linear_step([0.0], [0.5], fill(1e-10, 1, 1), [1e10], 1.0, 1.0)
        @test sg == :ok && isapprox(dg, [-1.0]; atol = 1e-6)
        pg10 = IntervalCoefficientProblem("small_grad", 1, 1, x -> 0.0, x -> [0.0],
                                          x -> [0.5 + 1e-10 * x[1]], x -> fill(1e-10, 1, 1),
                                          [0.0], [1e10], [0.0])
        rg = prox_linear(pg10, [0.0]; B = 1.0, maxiter = 0)
        @test rg.flag == :maxiter && isapprox(rg.stop_value, 1.0; atol = 1e-6)
        # b = 10²⁰, g = r = a = 1, B = 1: the kink is out of reach, the row becomes the linear
        # term d, and d = −2.
        dl, sl = prox_linear_step([1.0], [1e20], ones(1, 1), [1.0], 1.0, 1.0)
        @test sl == :ok && isapprox(dl, [-2.0]; atol = 1e-6)
        # a = 10³⁰⁸ and B = 10⁻³⁰⁸ with no rows: the scaled problem is solved, but d = −a/B is
        # not finite.
        @test prox_linear_step([1e308], Float64[], zeros(0, 1), Float64[], 1.0, 1e-308)[2] ==
              :step_overflow
        @test prox_linear_step([1.0], [1.0], ones(1, 1), [1.0], 1.0, 1.0; scale = 0.0)[2] ==
              :invalid_data

        # h = Bx, φ = (1 + x, 1 − x), r = (R, R), B = 2⁻¹⁰²², R = 2¹⁰²², from 0. The
        # subproblem has the minimizer d = −1, but the weight R/B overflows: the step is refused
        # before any solve, and the run does not pass.
        Bt, R1 = 2.0^-1022, 2.0^1022
        J1 = reshape([1.0, -1.0], 2, 1)
        @test prox_linear_step([Bt], [1.0, 1.0], J1, [R1, R1], 1.0, Bt)[2] == :out_of_range
        py1 = IntervalCoefficientProblem("loose_bound", 1, 2, x -> Bt * x[1], x -> [Bt],
                                         x -> [1 + x[1], 1 - x[1]], x -> J1, [0.0, 0.0],
                                         [R1, R1], [0.0])
        ry1 = prox_linear(py1, [0.0]; B = Bt)
        @test ry1.flag == :numerical_failure && ry1.qp_calls == 0 && ry1.solver_failures == 1
        # The same structure at an ordinary scale, B = 1 and R = 10⁶: the bound D ≈ 2·10⁶ is far
        # above the step, and the step d = −1 is still found, with the value 1, here enlarged by
        # the regularization factor 1/(1 − μ), μ = 3·10⁻⁷.
        dy, sy, vy = prox_linear_step([1.0], [1.0, 1.0], J1, [1e6, 1e6], 1.0, 1.0)
        @test sy == :ok
        @test isapprox(dy, [-1.0]; atol = 1e-6)
        @test isapprox(vy, 1.0; atol = 1e-6)
        # a = 1, r = (2⁵⁴, 2⁵⁴), b = (2⁶⁰, 2⁶⁰), g = (1, −1), B = γ = 1. Both kinks are out of
        # reach and their slopes cancel, so d = −1 with the value 1. Plain summation of the slopes
        # gives 0. The compensated sum gives the step, and the value is an upper bound, large here
        # since the slopes are of size 2⁵⁴.
        d2, s2, v2 = prox_linear_step([1.0], [2.0^60, 2.0^60], J1, [2.0^54, 2.0^54], 1.0, 1.0)
        @test s2 == :ok && isapprox(d2, [-1.0]; atol = 1e-6) && v2 >= 1
        # a = 0, b = r = (R, R) with R = 2⁴⁰, g₁ = (1, 2⁻⁴⁰), g₂ = (−1, 0), B = γ = 1. The
        # step is d = (0, −1). The entry 2⁻⁴⁰ is left out of the QP, and its bound, at least
        # R·2⁻⁴⁰ = 1, is added to the value, so the value is at least 1, and the run does not pass.
        R3 = 2.0^40
        J3 = [1.0 2.0^-40; -1.0 0.0]
        d3, s3, v3 = prox_linear_step([0.0, 0.0], [R3, R3], J3, [R3, R3], 1.0, 1.0)
        @test s3 == :ok
        @test v3 >= 1 - 1e-6
        py3 = IntervalCoefficientProblem("cancel_rows", 2, 2, x -> 0.0, x -> [0.0, 0.0],
                                         x -> [R3 + x[1] + 2.0^-40 * x[2], R3 - x[1]],
                                         x -> J3, [0.0, 0.0], [R3, R3], [0.0, 0.0])
        @test prox_linear(py3, [0.0, 0.0]; B = 1.0, maxiter = 5).flag != :passed

        # a = 0, b = (2¹⁰⁰, 2¹⁰⁰), r = (1 + 2⁻²⁷, 1), g = (2⁴⁸ − 2²¹, −2⁴⁸), B = γ = 1. Both
        # rows are merged. The exact slope is −2⁻⁶, so d = 2⁻⁶ with the value 1/64, but the first
        # rounded product is 2⁴⁸, and the two cancel. With the product errors the step is 2⁻⁶,
        # and the value is an upper bound, about 0.78 here, so the run does not pass. The QP is
        # 1-strongly convex, so a solution within HiGHS's tolerance 10⁻⁷ on the optimality
        # residual lies within 10⁻⁷ of the minimizer, and the test allows 10⁻⁶.
        Jz = reshape([2.0^48 - 2.0^21, -2.0^48], 2, 1)
        rz = [1 + 2.0^-27, 1.0]
        dz, sz, vz = prox_linear_step([0.0], [2.0^100, 2.0^100], Jz, rz, 1.0, 1.0)
        @test sz == :ok
        @test isapprox(dz, [2.0^-6]; atol = 1e-6)
        @test vz >= 2.0^-6
        pz1 = IntervalCoefficientProblem("product_rounding", 1, 2, x -> 0.0, x -> [0.0],
                                         x -> [2.0^100 + Jz[1] * x[1], 2.0^100 + Jz[2] * x[1]],
                                         x -> Jz, [0.0, 0.0], rz, [0.0])
        @test prox_linear(pz1, [0.0]; B = 1.0, maxiter = 3).flag != :passed
        # a = (1, −1), b = 1, g = (1, ε) with ε = 2⁻⁴², r = 2⁻¹⁰, B = γ = 1. The entry ε is
        # dropped, and the modified minimizer is (−1, 1). The exact one is
        # u* = (−1 − ε/q, 1 − ε²/q), q = 1 + ε², with the value ‖u*‖/√2. A bound that adds
        # only L, (√2 + 2⁻¹⁰ε)/√2, lies below that value. With HiGHS the step is (−1, 1) and the
        # value about 1, to its tolerances.
        εz = 2.0^-42
        qz = 1 + εz^2
        dZ, sZ, vZ = prox_linear_step([1.0, -1.0], [1.0], [1.0 εz], [2.0^-10], 1.0, 1.0)
        @test sZ == :ok
        @test isapprox(dZ, [-1.0, 1.0]; atol = 1e-6)
        @test isapprox(vZ, 1.0; atol = 1e-6)
        # The bound itself, from the exact modified minimizer (−1, 1) without regularization
        # (μ = 0), with δ = 1, ratio = 1/√2, and ρ = 0 and L = 2⁻¹⁰ε, which lie below the code's ρ
        # and L. The bound is nondecreasing in all three, so it is at least ‖u*‖/√2 for the
        # code's μ, ρ and L too. Without L it would not be.
        @test IntervalDStat._value_bound([-1.0, 1.0], 0.0, 0.0, 2.0^-10 * εz, 1 / sqrt(2), 2, 1) >=
              sqrt(2 + (2εz - εz^2) / qz) / sqrt(2)
        @test IntervalDStat._value_bound([-1.0, 1.0], 0.0, 0.0, 0.0, 1 / sqrt(2), 2, 1) <
              sqrt(2 + (2εz - εz^2) / qz) / sqrt(2)
        # a = 0, b = g = 1, r = q = 1.5·2⁻⁵³⁷, B = γ = 1. The row is merged, c = q, and the
        # exact minimizer is u = −q, with the value q. q² is subnormal, and `norm` would give
        # √2·2⁻⁵³⁷ < q. The bound is checked on the exact minimizer: HiGHS cannot resolve a step
        # of this size, which is a solver limitation, not a fault of the bound.
        qa = 1.5 * 2.0^-537
        @test IntervalDStat._value_bound([-qa], 0.0, 0.0, 0.0, 1.0, 1, 1) >= qa
        @test IntervalDStat._bound_norm([1.0, Inf]) == Inf
        # The regularization λ acts on z as well as on u. One kept row with c = 1,
        # ω = 1, ĝ = 3/2 and β = 5, at B = δ = 1. Near the minimizer h(u) = ĝu, so the exact
        # minimizer is u₀ = −(c + ωĝ) = −5/2, and the regularized one is
        # v = −(5/2)/(1 + λ(1 + ĝ²)), since λz²/2 = λĝ²u²/2 there. μ = λ(1 + 9/4) gives a bound
        # of at least 5/2. The factor 1 + λ, which covers only u, does not.
        λr = IntervalDStat._QP_REG
        Gr = fill(1.5, 1, 1)
        @test IntervalDStat._reg_mu(Gr) == λr * (1 + 2.25)
        @test IntervalDStat._reg_mu(sparse(Gr)) == λr * (1 + 2.25)
        vr = -2.5 / (1 + λr * (1 + 2.25))
        @test IntervalDStat._value_bound([vr], IntervalDStat._reg_mu(Gr), 0.0, 0.0, 1.0, 1, 1) >=
              2.5
        @test IntervalDStat._value_bound([vr], λr, 0.0, 0.0, 1.0, 1, 1) < 2.5
        # ‖Ĝ‖₁‖Ĝ‖∞ for a ranking-type matrix (rows e_i − e_j), and no pass when μ > 1/2.
        Gk = [1.0 -1.0 0.0; 0.0 1.0 -1.0; 1.0 0.0 -1.0]
        @test IntervalDStat._reg_mu(Gk) == λr * (1 + 4)
        @test IntervalDStat._reg_mu(sparse(Gk)) == λr * (1 + 4)
        @test IntervalDStat._value_bound([1.0], 0.75, 0.0, 0.0, 1.0, 1, 1) == Inf
        # a = 0, b = g = 1, r = 2⁻¹⁰⁷⁴, B = γ = 1. The test for a kink out of reach would
        # form a quotient near 2¹⁰⁷³. The row is merged, and the step and the value are about 0.
        dt, st3, vt = prox_linear_step([0.0], [1.0], ones(1, 1), [nextfloat(0.0)], 1.0, 1.0)
        @test st3 == :ok && abs(dt[1]) < 1e-300 && vt < 1e-300
        # The data are converted to Float64 before the checks. g₁ = 2¹⁰²⁴ and a = 2¹⁰²⁴
        # become Inf, so they are refused. Data that convert exactly give the Float64 result:
        # the merged row above, with d = −2.
        for Jb in (fill(BigFloat(2)^1024, 1, 1), sparse(fill(BigFloat(2)^1024, 1, 1)))
            @test prox_linear_step([1.0], [1.0], Jb, [1.0], 1.0, 1.0)[2] == :invalid_data
        end
        @test prox_linear_step([BigFloat(2)^1024], [1.0], ones(1, 1), [1.0], 1.0, 1.0)[2] ==
              :invalid_data
        dB, sB = prox_linear_step(BigFloat.([1.0]), BigFloat.([1e20]), ones(BigFloat, 1, 1),
                                  BigFloat.([1.0]), 1, 1)
        @test sB == :ok
        @test isapprox(dB, [-2.0]; atol = 1e-6)
    end

    # ── Competitor: gH steepest descent (Mondal–Ghosh) ──────────────────────
    @testset "gH steepest descent" begin
        # The direction from explicit data. Row 1 is inactive (b₁ = 1), so s = r₁g₁ = (1, 0, 0).
        # Row 2 is active (b₂ = 0), so R = r₂|g₂| = (0, 1/2, 1/2). Then ρ = (1, 1/2, 1/2), and
        # the soft threshold of a = (3, −2, 1/2) is v = (−2, 3/2, 0).
        Jd = [1.0 0.0 0.0; 0.0 1.0 1.0]
        for Jx in (Jd, sparse(Jd))
            v, ρ = IntervalDStat._gh_direction([3.0, -2.0, 0.5], [1.0, 0.0], Jx, [1.0, 0.5])
            @test ρ == [1.0, 0.5, 0.5]
            @test v == [-2.0, 1.5, 0.0]
        end

        # Smooth endpoints: h = 2x₁² + x₂² + x₁, φ = 1 + x₁², c = 0, r = 1. At x⁰ = (1, 1),
        # a = (5, 2) and ρ = (2, 0), so v = (−3, −2). Test (16) fails at t = 1, where
        # (f₋, f₊) = (2, 12) against (2, 6) at x⁰, and holds at t = 1/2, at (−1/2, 0), where
        # (f₋, f₊) = (−5/4, 5/4). There a = (−1, 0) and ρ = (1, 0), so v = 0 and the run passes.
        ps = IntervalCoefficientProblem("smooth_2d", 2, 1, x -> 2x[1]^2 + x[2]^2 + x[1],
                                        x -> [4x[1] + 1, 2x[2]], x -> [1 + x[1]^2],
                                        x -> [2x[1] 0.0], [0.0], [1.0], [1.0, 1.0])
        res = gh_steepest_descent(ps, [1.0, 1.0]; eps = 1e-6, track = true)
        @test res.flag == :passed && res.iterations == 1 && res.x == [-0.5, 0.0]
        @test res.grad_evals == 2 && res.f_evals == 3 && res.lp_calls == 0 && res.qp_calls == 0
        @test length(res.history) == 1 && res.history[1].trial_j == 1
        @test res.f_lower == -1.25 && res.f_upper == 1.25 && res.stop_value == 0.0

        # Backtracking: h = 2x², φ = 1, r = 1, from x⁰ = 1. Then ρ = 0 and v = −4. Test (16)
        # fails at t = 1 and 1/2, and holds at t = 1/4, at x = 0, where the run passes. With at
        # most one reduction the line search fails.
        pb = IntervalCoefficientProblem("backtrack_1d", 1, 1, x -> 2x[1]^2, x -> [4x[1]],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1.0])
        res = gh_steepest_descent(pb, [1.0]; track = true)
        @test res.flag == :passed && res.iterations == 1 && res.x == [0.0]
        @test res.f_evals == 4 && res.history[1].trial_j == 2
        res = gh_steepest_descent(pb, [1.0]; max_backtracks = 1)
        @test res.flag == :linesearch_failed && res.iterations == 0 && res.x == [1.0]
        @test res.f_evals == 3

        # A kink at x⁰: G = −3x + [−1,1]x from 0, where φ = x is active. Then ρ = R = 1 and
        # v = 2 (with ρ = 0 it would be 3). Test (16) holds at t = 1, at x = 2.
        pk = IntervalCoefficientProblem("kink_1d", 1, 1, x -> -3x[1], x -> [-3.0], x -> [x[1]],
                                        x -> ones(1, 1), [0.0], [1.0], [0.0])
        res = gh_steepest_descent(pk, [0.0]; maxiter = 1)
        @test res.flag == :maxiter && res.iterations == 1 && res.x == [2.0]
        @test res.f_evals == 2 && res.f_lower == -8.0 && res.f_upper == -4.0

        # The run passes where v = 0 although both endpoints can be lowered: at 0 of
        # spurious_clarke_2d (kink φ₂ = 0, d = (1, 0.1)), and at 0 of x₁ + [−1,1]e^{x₁+x₂}
        # (smooth endpoints, d = (−1, 1)).
        res = gh_steepest_descent(get_problem("spurious_clarke_2d"), [0.0, 0.0])
        @test res.flag == :passed && res.iterations == 0 && res.f_evals == 0
        pe = IntervalCoefficientProblem("exp_2d", 2, 1, x -> x[1], x -> [1.0, 0.0],
                                        x -> [exp(x[1] + x[2])],
                                        x -> fill(exp(x[1] + x[2]), 1, 2), [0.0], [1.0],
                                        [0.0, 0.0])
        res = gh_steepest_descent(pe, [0.0, 0.0])
        @test res.flag == :passed && res.iterations == 0
        @test !lp_test(point_data(pe, [0.0, 0.0])).stationary

        # Toy ranking problem (sparse J), from a point with no tie. The computed endpoints never
        # increase along the run.
        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        q = ranking_problem(d; κ = 0.5)
        x0 = [1.0, -1.0, 0.5]
        res = gh_steepest_descent(q, x0; eps = 1e-6, maxiter = 200, track = true)
        @test res.flag != :numerical_failure && res.iterations >= 1
        @test length(res.history) == res.iterations
        flp, fup = endpoints(q, x0)
        ok = true
        for h in res.history
            ok &= h.f_lower <= flp && h.f_upper <= fup
            flp, fup = h.f_lower, h.f_upper
        end
        @test ok

        # A zero budget starts no evaluation. The gradient callback counts its calls.
        ngrad = Ref(0)
        pg = IntervalCoefficientProblem("count_grad", 1, 1, x -> x[1],
                                        x -> (ngrad[] += 1; [1.0]), x -> [x[1] - 1.0],
                                        x -> ones(1, 1), [0.0], [0.5], [0.0])
        res = gh_steepest_descent(pg, [0.0]; time_limit = 0.0)
        @test res.flag == :time_limit && ngrad[] == 0 && res.grad_evals == 0 && res.f_evals == 0

        # A trial point that equals x: a = 10⁻³ at x⁰ = 10²⁰, with φ = 1 and r = 1.
        pz = IntervalCoefficientProblem("stagnate_1d", 1, 1, x -> 1e-3 * x[1], x -> [1e-3],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1e20])
        res = gh_steepest_descent(pz, [1e20])
        @test res.flag == :stagnation && res.iterations == 0 && res.f_evals == 1

        # The deadline is checked at the start of every trial. In both problems the
        # endpoints at x⁰ take 2 s, past the budget of 1 s. In the first, the trial point C + M
        # overflows (M = C = 10³⁰⁸), and the run stops with :time_limit, not :linesearch_failed.
        # In the second, the trial point equals x⁰, and the run stops with :time_limit, not
        # :stagnation. The endpoints at x⁰ are kept, so they are not evaluated again.
        M = C = 1e308
        pt = IntervalCoefficientProblem("slow_nonfinite", 1, 1,
                                        x -> (sleep(2.0); -M * (x[1] - C)), x -> [-M],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [C])
        res = gh_steepest_descent(pt, [C]; time_limit = 1.0, max_backtracks = 0)
        @test res.flag == :time_limit && res.iterations == 0 && res.f_evals == 1
        pw = IntervalCoefficientProblem("slow_stagnate", 1, 1,
                                        x -> (sleep(2.0); 1e-3 * x[1]), x -> [1e-3],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1e20])
        res = gh_steepest_descent(pw, [1e20]; time_limit = 1.0)
        @test res.flag == :time_limit && res.iterations == 0 && res.f_evals == 1

        # Endpoints evaluated only for reporting are not checked and do not change the
        # flag. Here m = w = 10³⁰⁸, so f₊ overflows, while v = 0 and the run passes. With
        # maxiter = 0 and v ≠ 0 the run stops before any line search, with f_evals = 0, and the
        # endpoints (1, 3) at x⁰ = 1 of the backtracking problem are evaluated for reporting.
        po = IntervalCoefficientProblem("overflow_report", 1, 1, x -> 1e308, x -> [0.0],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1e308], [0.0])
        res = gh_steepest_descent(po, [0.0])
        @test res.flag == :passed && res.f_evals == 0 && res.f_lower == 0.0 && res.f_upper == Inf
        res = gh_steepest_descent(pb, [1.0]; maxiter = 0)
        @test res.flag == :maxiter && res.f_evals == 0 && res.f_lower == 1.0 && res.f_upper == 3.0

        # Data that are not finite, after conversion to Float64; ‖∇m(x⁰)‖ that overflows
        # although ∇m(x⁰) is finite; ρ = r|g| that overflows at an active kink.
        pnan = IntervalCoefficientProblem("nan_grad", 1, 1, x -> 0.0, x -> [NaN],
                                          x -> [x[1]], x -> ones(1, 1), [0.0], [1.0], [0.5])
        @test gh_steepest_descent(pnan, [0.5]).flag == :numerical_failure
        pB = IntervalCoefficientProblem("bigfloat_grad", 1, 1, x -> 0.0,
                                        x -> [BigFloat(2)^1024], x -> [x[1]], x -> ones(1, 1),
                                        [0.0], [1.0], [0.5])
        @test gh_steepest_descent(pB, [0.5]).flag == :numerical_failure
        pbig = IntervalCoefficientProblem("big_grad", 2, 1, x -> 0.0, x -> [1.5e308, 1.5e308],
                                          x -> [x[1]], x -> [1.0 0.0], [0.0], [1.0], [0.0, 0.0])
        @test gh_steepest_descent(pbig, [0.0, 0.0]).flag == :numerical_failure
        pr = IntervalCoefficientProblem("big_rho", 1, 1, x -> x[1], x -> [1.0], x -> [x[1]],
                                        x -> fill(10.0, 1, 1), [0.0], [1e308], [0.0])
        @test gh_steepest_descent(pr, [0.0]).flag == :numerical_failure

        # Argument checks, after conversion to Float64.
        p2, z = get_problem("spurious_clarke_2d"), [0.0, 0.0]
        @test_throws ArgumentError gh_steepest_descent(p2, z; eta = 0.0)
        @test_throws ArgumentError gh_steepest_descent(p2, z; eta = 1.0)
        @test_throws ArgumentError gh_steepest_descent(p2, z; eta = big"1e-400")
        @test_throws ArgumentError gh_steepest_descent(p2, z; sigma = 0.0)
        @test_throws ArgumentError gh_steepest_descent(p2, z; sigma = 1.0)
        @test_throws ArgumentError gh_steepest_descent(p2, z; eps = NaN)
        @test_throws ArgumentError gh_steepest_descent(p2, z; eps = -1.0)
        @test_throws ArgumentError gh_steepest_descent(p2, z; max_backtracks = -1)
        @test_throws ArgumentError gh_steepest_descent(p2, z; maxiter = -1)
        @test_throws ArgumentError gh_steepest_descent(p2, z; time_limit = NaN)
        @test_throws ArgumentError gh_steepest_descent(p2, [NaN, 0.0])
        @test_throws DimensionMismatch gh_steepest_descent(p2, [0.0])
    end

    # ── Competitor: sign-cell enumeration, Fliege–Svaiter subproblems ───────
    @testset "Sign-cell descent" begin
        # The two cells of spurious_clarke_2d at 0: a = (−1, 1/2), s = (−1, 0) and the active
        # q₂ = (0, 1). Cell σ = −1 (d₂ ≤ 0): c₊ = (−2, −1/2), c₋ = (0, 3/2), and the solution is
        # d = (3/4, −3/4) with c₊ᵀd = c₋ᵀd = −9/8 = −‖d‖². Cell σ = +1 (d₂ ≥ 0): c₊ = (−2, 3/2),
        # c₋ = (0, −1/2), and d = (1/4, 1/4). Here max|c_±| = 2, so d = 2d̂ and c_±ᵀd = 4p_±.
        # Neither cell constraint is binding. HiGHS solves a regularized QP to its tolerances.
        for Gx in ([0.0 1.0], sparse([0.0 1.0]))
            Gtx = Matrix(transpose(Gx))
            st, dh, e, pp, pm, vh = IntervalDStat._sc_cell([-2.0, -0.5], [0.0, 1.5], Gx, Gtx,
                                                           [-1.0], Inf)
            @test st == :ok && e == 1
            @test isapprox(ldexp.(dh, e), [0.75, -0.75]; atol = 1e-5)
            @test isapprox(ldexp(pp, 2e), -1.125; atol = 1e-5) &&
                  isapprox(ldexp(pm, 2e), -1.125; atol = 1e-5)
            # The stopping norm, from the multipliers, is ‖d‖.
            @test isapprox(ldexp(vh, e), 0.75 * sqrt(2); atol = 1e-5)
            st, dh, e, _, _, _ = IntervalDStat._sc_cell([-2.0, 1.5], [0.0, -0.5], Gx, Gtx,
                                                        [1.0], Inf)
            @test st == :ok && isapprox(ldexp.(dh, e), [0.25, 0.25]; atol = 1e-5)
        end
        @test IntervalDStat._sc_cell([0.0, 0.0], [0.0, 0.0], nothing, nothing, Float64[],
                                     Inf)[1] == :zero

        # spurious_clarke_2d from 0, B = 1: the cell σ = −1 gives the step d = (3/4, −3/4), and
        # t = 1 passes test (7), to (f₋, f₊) = (−17/8, −1/8) from (−1, 1). At the new point no kink
        # is active and the closed form gives the same d. Two QPs, then none; two first-order
        # evaluations; the endpoints at x⁰ and at one trial point.
        res = sign_cell_descent(get_problem("spurious_clarke_2d"), [0.0, 0.0]; B = 1.0,
                                maxiter = 1)
        @test res.flag == :maxiter && res.iterations == 1
        @test isapprox(res.x, [0.75, -0.75]; atol = 1e-5)
        @test res.qp_calls == 2 && res.grad_evals == 2 && res.f_evals == 2 && res.lp_calls == 0
        @test isapprox(res.f_lower, -2.125; atol = 1e-5) &&
              isapprox(res.f_upper, -0.125; atol = 1e-5)

        # A kink at x⁰: G = −3x + [−1,1]x from 0, B = 1. Cell σ = +1 (d ≥ 0) has c₊ = −2,
        # c₋ = −4 and d = 2. Cell σ = −1 (d ≤ 0) has d = 0. Test (7) holds at t = 1, at x = 2.
        pk = IntervalCoefficientProblem("kink_1d", 1, 1, x -> -3x[1], x -> [-3.0], x -> [x[1]],
                                        x -> ones(1, 1), [0.0], [1.0], [0.0])
        res = sign_cell_descent(pk, [0.0]; B = 1.0, maxiter = 1)
        @test res.flag == :maxiter && res.iterations == 1 && isapprox(res.x, [2.0]; atol = 1e-5)
        @test res.qp_calls == 2 && res.f_evals == 2

        # Three identical kinks active at 0: G = −5x + 3[−1,1]x, B = 1. Of the 8 sign patterns
        # only (−,−,−) and (+,+,+) are realizable. Pruning keeps both signs of the first kink
        # without a test, then solves 4 LPs for the second kink and 4 for the third, and keeps
        # those two. Only σ = (+,+,+) allows d > 0, with c₊ = −2, c₋ = −8 and d = 2, so the
        # stopping value is 2/N = 2/5. Without pruning all 8 patterns are solved. The cap counts
        # the patterns kept: 2 > 1 after the first kink, 8 > 4 without pruning.
        p3 = IntervalCoefficientProblem("three_kinks", 1, 3, x -> -5x[1], x -> [-5.0],
                                        x -> [x[1], x[1], x[1]], x -> ones(3, 1), zeros(3),
                                        ones(3), [0.0])
        res = sign_cell_descent(p3, [0.0]; B = 1.0, maxiter = 0)
        @test res.flag == :maxiter && res.lp_calls == 8 && res.qp_calls == 2 &&
              isapprox(res.stop_value, 0.4; atol = 1e-5)
        res = sign_cell_descent(p3, [0.0]; B = 1.0, prune = false, maxiter = 0)
        @test res.flag == :maxiter && res.lp_calls == 0 && res.qp_calls == 8 &&
              isapprox(res.stop_value, 0.4; atol = 1e-5)
        res = sign_cell_descent(p3, [0.0]; B = 1.0, max_cells = 1)
        @test res.flag == :cell_cap && res.lp_calls == 0 && res.qp_calls == 0
        res = sign_cell_descent(p3, [0.0]; B = 1.0, prune = false, max_cells = 4)
        @test res.flag == :cell_cap && res.lp_calls == 0 && res.qp_calls == 0

        # A smooth pair: h = 2x², φ = 1, r = 1, B = 4, from x⁰ = 1. No kink is active, and the one
        # cell gives d = −4. Test (7) fails at t = 1 and 1/2 and holds at t = 1/4, near x = 0.
        pb = IntervalCoefficientProblem("backtrack_1d", 1, 1, x -> 2x[1]^2, x -> [4x[1]],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1.0])
        res = sign_cell_descent(pb, [1.0]; B = 4.0, eps = 1e-6, track = true)
        @test res.flag == :passed && abs(res.x[1]) < 1e-5 && res.history[1].trial_j == 2

        # abs_1d at 0.5: a = 0, so N = 1 and ℓ = 0, no kink is active, c_± = ±1, and d = 0.
        res = sign_cell_descent(get_problem("abs_1d"), [0.5]; B = 1.0, eps = 1e-6)
        @test res.flag == :passed && res.iterations == 0 && res.qp_calls == 0 && res.f_evals == 0

        # Toy ranking problem (sparse J). From a point with no tie the computed endpoints never
        # increase. From 0 all three kinks x₁ − x₂, x₁ − x₃, x₂ − x₃ are active. Of their 8 sign
        # patterns 6 are realizable (the orderings of three scores): 4 LPs for the second kink,
        # 8 for the third, then 6 QPs.
        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        q = ranking_problem(d; κ = 0.5)
        Bq = ranking_curvature_bound(d; κ = 0.5)
        x0 = [1.0, -1.0, 0.5]
        res = sign_cell_descent(q, x0; B = Bq, eps = 1e-6, maxiter = 50, track = true)
        @test res.flag != :numerical_failure && res.iterations >= 1 && res.solver_failures == 0
        @test length(res.history) == res.iterations
        flp, fup = endpoints(q, x0)
        ok = true
        for h in res.history
            ok &= h.f_lower <= flp && h.f_upper <= fup
            flp, fup = h.f_lower, h.f_upper
        end
        @test ok
        res = sign_cell_descent(q, zeros(3); B = Bq, eps = 1e-6, maxiter = 0)
        # Six cells, each solved once: their norms are within the stop, so none is refined.
        @test res.flag in (:passed, :maxiter) && res.lp_calls == 12 && res.qp_calls == 6

        # A zero budget starts no evaluation and no QP.
        ngrad = Ref(0)
        pg = IntervalCoefficientProblem("count_grad", 1, 1, x -> x[1],
                                        x -> (ngrad[] += 1; [1.0]), x -> [x[1] - 1.0],
                                        x -> ones(1, 1), [0.0], [0.5], [0.0])
        res = sign_cell_descent(pg, [0.0]; B = 1.0, time_limit = 0.0)
        @test res.flag == :time_limit && ngrad[] == 0 && res.grad_evals == 0 && res.qp_calls == 0

        # The endpoints at x⁰ take 2 s, past the budget of 1 s, and the first trial point C + M
        # overflows (M = C = 10³⁰⁸). The deadline is checked at the start of the trial.
        M = C = 1e308
        pt = IntervalCoefficientProblem("slow_nonfinite", 1, 1,
                                        x -> (sleep(2.0); -M * (x[1] - C)), x -> [-M],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [C])
        res = sign_cell_descent(pt, [C]; B = 1.0, time_limit = 1.0, max_backtracks = 0)
        @test res.flag == :time_limit && res.iterations == 0 && res.f_evals == 1

        # A trial point that equals x: a = 10⁻³ at x⁰ = 10²⁰, with φ = 1 and r = 1.
        pz = IntervalCoefficientProblem("stagnate_1d", 1, 1, x -> 1e-3 * x[1], x -> [1e-3],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1e20])
        res = sign_cell_descent(pz, [1e20]; B = 1.0)
        @test res.flag == :stagnation && res.iterations == 0 && res.f_evals == 1

        # Endpoints evaluated only for reporting are not checked: m = w = 10³⁰⁸, so f₊ overflows,
        # while c₊ = c₋ = 0 gives d = 0 without a QP, and the run passes.
        po = IntervalCoefficientProblem("overflow_report", 1, 1, x -> 1e308, x -> [0.0],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1e308], [0.0])
        res = sign_cell_descent(po, [0.0]; B = 1.0)
        @test res.flag == :passed && res.qp_calls == 0 && res.f_upper == Inf

        # Data that are not finite, after conversion to Float64; ‖∇m(x⁰)‖ that overflows; ℓ that
        # overflows (B = 10⁻³¹⁰); v_σ = ±r g that overflows at an active kink.
        pnan = IntervalCoefficientProblem("nan_grad", 1, 1, x -> 0.0, x -> [NaN],
                                          x -> [x[1]], x -> ones(1, 1), [0.0], [1.0], [0.5])
        @test sign_cell_descent(pnan, [0.5]; B = 1.0).flag == :numerical_failure
        pB = IntervalCoefficientProblem("bigfloat_grad", 1, 1, x -> 0.0,
                                        x -> [BigFloat(2)^1024], x -> [x[1]], x -> ones(1, 1),
                                        [0.0], [1.0], [0.5])
        @test sign_cell_descent(pB, [0.5]; B = 1.0).flag == :numerical_failure
        pbig = IntervalCoefficientProblem("big_grad", 2, 1, x -> 0.0, x -> [1.5e308, 1.5e308],
                                          x -> [x[1]], x -> [1.0 0.0], [0.0], [1.0], [0.0, 0.0])
        @test sign_cell_descent(pbig, [0.0, 0.0]; B = 1.0).flag == :numerical_failure
        @test sign_cell_descent(pk, [0.0]; B = 1e-310).flag == :numerical_failure
        pr = IntervalCoefficientProblem("big_rho", 1, 1, x -> x[1], x -> [1.0], x -> [x[1]],
                                        x -> fill(10.0, 1, 1), [0.0], [1e308], [0.0])
        @test sign_cell_descent(pr, [0.0]; B = 1.0).flag == :numerical_failure

        # `near_active` forms neither ‖g_k‖ nor ε ℓ ‖g_k‖. With g = (G, G), G = 1.5·10³⁰⁸,
        # ‖g‖ overflows, but the threshold 10⁻⁶·√2·G ≈ 2.1·10³⁰² is finite and below b = 10³⁰⁸,
        # so the kink is not active. With ε = ℓ = 2⁻⁶⁰⁰ and ‖g‖ = 2⁷⁰⁰ the product ε ℓ underflows,
        # but the threshold 2⁻⁵⁰⁰ is above b = 2⁻⁵⁰¹, so the kink is active. b = 1 exactly at the
        # threshold 1 is active.
        @test near_active([1e308], fill(1.5e308, 1, 2), 1e-6, 1.0) == Int[]
        @test near_active([2.0^-501], fill(2.0^700, 1, 1), 2.0^-600, 2.0^-600) == [1]
        @test near_active([1.0, 2.0], [1.0 0.0; 0.0 1.0], 1.0, 1.0) == [1]
        # The same case in the method, dense and sparse: no kink is active, so the closed form is
        # used, with v = r g = (1.5, 1.5).
        G = 1.5e308
        for Jf in (x -> fill(G, 1, 2), x -> sparse(fill(G, 1, 2)))
            pf = IntervalCoefficientProblem("activity_norm_overflow", 2, 1, x -> x[1],
                                            x -> [1.0, 0.0], x -> [1e308 + G * (x[1] + x[2])],
                                            Jf, [0.0], [1e-308], [0.0, 0.0])
            res = sign_cell_descent(pf, [0.0, 0.0]; B = 1.0, maxiter = 0)
            @test res.flag == :maxiter && res.lp_calls == 0 && res.qp_calls == 0
        end

        # abs(Int8(−128)) is −128, so `float` comes before `abs`. |b| = 128 > 64 is not
        # active, and |b| = 1 ≤ ‖g‖ = 128 is, with g dense and sparse.
        @test near_active(Int8[-128], fill(64.0, 1, 1), 1.0, 1.0) == Int[]
        @test near_active([1.0], reshape(Int8[-128], 1, 1), 1.0, 1.0) == [1]
        @test near_active([1.0], sparse(reshape(Int8[-128], 1, 1)), 1.0, 1.0) == [1]
        # The values of the problem functions are converted to Float64 first: with h = 0,
        # φ = −128 and ∇φ = −128 as Int8 values, and r = 1, w = 128 and the endpoints are ∓128.
        # The first-order data are Float64, and J is sparse when Jφ is.
        for J8f in (x -> reshape(Int8[-128], 1, 1), x -> sparse(reshape(Int8[-128], 1, 1)))
            p8 = IntervalCoefficientProblem("int8_values", 1, 1, x -> Int8(0), x -> Int8[0],
                                            x -> Int8[-128], J8f, [0.0], [1.0], [0.0])
            @test radius(p8, [0.0]) == 128.0 && endpoints(p8, [0.0]) == (-128.0, 128.0)
            a8, b8, J8 = model_data(p8, [0.0])
            @test a8 == [0.0] && b8 == [-128.0] && J8 == fill(-128.0, 1, 1)
            @test eltype(a8) == eltype(b8) == eltype(J8) == Float64 &&
                  issparse(J8) == issparse(J8f(nothing))
        end

        # Two identical kinks active at 0, G = −3x + [−1,1]x + [−1,1]x, B = 1. The
        # pruning LPs of the second kink have the values 1, 0, 0, 1. With tol_cell = 2 none is
        # kept, so no cell is solved and the run fails. With the default, (−,−) and (+,+) are
        # kept, and the cell (+,+) has c₊ = −1, c₋ = −5 and d = 1, so the stopping value is
        # 1/N = 1/3.
        p2k = IntervalCoefficientProblem("two_kinks", 1, 2, x -> -3x[1], x -> [-3.0],
                                         x -> [x[1], x[1]], x -> ones(2, 1), zeros(2), ones(2),
                                         [0.0])
        res = sign_cell_descent(p2k, [0.0]; B = 1.0, tol_cell = 2.0, maxiter = 0)
        @test res.flag == :numerical_failure && res.lp_calls == 4 && res.qp_calls == 0 &&
              res.solver_failures == 0 && isnan(res.stop_value)
        res = sign_cell_descent(p2k, [0.0]; B = 1.0, maxiter = 0)
        @test res.flag == :maxiter && res.lp_calls == 4 && res.qp_calls == 2 &&
              isapprox(res.stop_value, 1 / 3; atol = 1e-5)

        # Without pruning the cap is exactly 2^|A| > max_cells. With 63 identical
        # active kinks 2^63 > typemax(Int), and with 62 kinks 2^62 > typemax(Int) >> 1 = 2^62 − 1
        # (on 64 bits). Both stop before any LP or QP.
        for (K, mc) in ((63, typemax(Int)), (62, typemax(Int) >> 1))
            pK = IntervalCoefficientProblem("many_kinks", 1, K, x -> -x[1], x -> [-1.0],
                                            x -> fill(x[1], K), x -> ones(K, 1), zeros(K),
                                            ones(K), [0.0])
            res = sign_cell_descent(pK, [0.0]; B = 1.0, prune = false, max_cells = mc)
            @test res.flag == :cell_cap && res.lp_calls == 0 && res.qp_calls == 0
        end

        # Both line searches allow 1075 halvings by default.
        @test SIGN_CELL_DEFAULTS.max_backtracks == 1075 &&
              GH_STEEPEST_DEFAULTS.max_backtracks == 1075

        # Argument checks, after conversion to Float64.
        p2, z = get_problem("spurious_clarke_2d"), [0.0, 0.0]
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 0.0)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = big"1e-400")
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, eps = NaN)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, eps_act = -0.1)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, eps_act = 1.5)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, beta = 0.0)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, beta = 1.0)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, max_cells = 0)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, tol_cell = NaN)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, tol_cell = -1.0)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, max_backtracks = -1)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, maxiter = -1)
        @test_throws ArgumentError sign_cell_descent(p2, z; B = 1.0, time_limit = NaN)
        @test_throws ArgumentError sign_cell_descent(p2, [NaN, 0.0]; B = 1.0)
        @test_throws DimensionMismatch sign_cell_descent(p2, [0.0]; B = 1.0)
    end

    # ── Gebken–Peitz descent on (f₋, f₊) ────────────────────────────────────
    @testset "Gebken–Peitz descent" begin
        # The QP of Algorithm 2, the least-norm point of −conv(W). W = {2, 3}: v = −2.
        # W = {e₁, e₂}: v = −(1/2, 1/2). W = {1, −1}: 0 ∈ conv(W), so v = 0. W = 0: no QP.
        st, vh, e = IntervalDStat._gp_minnorm([2.0 3.0], Inf)
        @test st == :ok && isapprox(ldexp.(vh, e), [-2.0]; atol = 1e-6)
        st, vh, e = IntervalDStat._gp_minnorm([1.0 0.0; 0.0 1.0], Inf)
        @test st == :ok && isapprox(ldexp.(vh, e), [-0.5, -0.5]; atol = 1e-6)
        st, vh, e = IntervalDStat._gp_minnorm([1.0 -1.0], Inf)
        @test st == :ok && isapprox(ldexp.(vh, e), [0.0]; atol = 1e-6)
        @test IntervalDStat._gp_minnorm(zeros(2, 2), Inf)[1] == :zero

        # Test (9), ⟨v, ξ⟩ > −c‖v‖² with c = 1/4: −0.1 > −0.25 holds, −0.5 > −0.25 does not, and
        # ξ = 0 passes. With v = 10³⁰⁰ the products overflow, but −10⁵⁹⁹ > −2.5·10⁵⁹⁹ holds and
        # −10⁶⁰⁰ > −2.5·10⁵⁹⁹ does not.
        @test IntervalDStat._gp_test9([1.0], [-0.1], 0.25)
        @test !IntervalDStat._gp_test9([1.0], [-0.5], 0.25)
        @test IntervalDStat._gp_test9([1.0], [0.0], 0.25)
        @test IntervalDStat._gp_test9([1e300], [-1e299], 0.25)
        @test !IntervalDStat._gp_test9([1e300], [-1e300], 0.25)

        # A smooth pair: h = 2x², φ = 1, r = 1, from x⁰ = 1. W₁ = {4, 4} gives v = −4 and N = 4,
        # and x + τv = 0.999 is acceptable (ε = 10⁻³). With t₀ = max(1/4, 1) = 1 the steps t = 1
        # and 1/2 fail and t = 1/4 passes, to x = 0, where v = 0. Endpoints at x⁰, at x + τv and
        # at three trial points; first-order data at x⁰ and at 0.
        pb = IntervalCoefficientProblem("backtrack_1d", 1, 1, x -> 2x[1]^2, x -> [4x[1]],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1.0])
        res = gebken_peitz_descent(pb, [1.0]; radii = [1e-3], track = true)
        @test res.flag == :passed && res.iterations == 1 && abs(res.x[1]) < 1e-12
        @test res.history[1].trial_j == 2 && res.f_evals == 5 && res.grad_evals == 2 &&
              res.scan_calls == 0
        # The default, Algorithm 4 with radii 10⁻¹, 10⁻², 10⁻³: x + τv = 0.9 is acceptable, the
        # same step follows, and at 0 every radius passes, with no new evaluation.
        res = gebken_peitz_descent(pb, [1.0])
        @test res.flag == :passed && res.iterations == 1 && abs(res.x[1]) < 1e-12 &&
              res.f_evals == 5 && res.grad_evals == 2

        # A kink at x⁰: G = −3x + [−1,1]x from 0, radius 10⁻³. W₁ = {−3, −3} (multiplier 0 at the
        # kink), v = 3, N = 3, and x + τv = 10⁻³ is acceptable. t₀ = 1 passes at once, to x = 3.
        # There W₁ = {−4, −2}, v = 2, and x + τv is acceptable again. maxiter = 1 stops there.
        pk = IntervalCoefficientProblem("kink_1d", 1, 1, x -> -3x[1], x -> [-3.0], x -> [x[1]],
                                        x -> ones(1, 1), [0.0], [1.0], [0.0])
        res = gebken_peitz_descent(pk, [0.0]; radii = [1e-3], maxiter = 1, track = true)
        @test res.flag == :maxiter && res.iterations == 1 && isapprox(res.x, [3.0]; atol = 1e-12)
        @test res.history[1].trial_j == 0 && res.f_evals == 4 && res.grad_evals == 2 &&
              res.qp_calls == 2 && isapprox(res.stop_value, 2 / 3; atol = 1e-6)
        # A fixed t₀ = 1/2 gives x = 3/2. A fixed t₀ = 10⁻⁵ below τ = 1/3000 gives t̄ = τ, the
        # point x + τv = 10⁻³ of Algorithm 2, with its endpoints kept: one new evaluation, at
        # the next x + τv.
        res = gebken_peitz_descent(pk, [0.0]; radii = [1e-3], t0 = 0.5, maxiter = 1)
        @test isapprox(res.x, [1.5]; atol = 1e-12)
        res = gebken_peitz_descent(pk, [0.0]; radii = [1e-3], t0 = 1e-5, maxiter = 1,
                                   track = true)
        @test isapprox(res.x, [1e-3]; atol = 1e-12) && res.history[1].trial_j == -1 &&
              res.f_evals == 3

        # spurious_clarke_2d from 0, radius 10⁻³: endpoint-Clarke critical, not LU d-stationary.
        # W₁ = {(0, 1/2), (−2, 1/2)} gives v = (0, −1/2), and f₊ fails (8) at
        # x + τv = (0, −10⁻³). Algorithm 1 for f₊ stops at its first t = τ/2, where φ₂ < 0 and
        # ξ₊ = (−2, −1/2) has ⟨v, ξ₊⟩ = 1/4 > −c‖v‖². Then v = (1/5, −2/5) is acceptable, with
        # ‖v‖/N = √0.2/√1.25 = 2/5. Two QPs and one bisection step; first-order data at 0 and at
        # one point; endpoints at 0 and at two points x + τv. With maxiter = 1, t₀ = √5 lowers
        # both endpoints, from (−1, 1).
        p2 = get_problem("spurious_clarke_2d")
        res = gebken_peitz_descent(p2, [0.0, 0.0]; radii = [1e-3], maxiter = 0)
        @test res.flag == :maxiter && res.qp_calls == 2 && res.scan_calls == 1 &&
              res.grad_evals == 2 && res.f_evals == 3 && isapprox(res.stop_value, 0.4; atol = 1e-5)
        res = gebken_peitz_descent(p2, [0.0, 0.0]; radii = [1e-3], maxiter = 1, track = true)
        @test res.iterations == 1 && res.history[1].trial_j == 0 &&
              res.history[1].f_lower < -1 && res.history[1].f_upper < 1

        # The caps. h = −x + x⁴, φ = 1, r = 1, from 0 with radius 1: v = 1, and x + τv = 1 fails
        # (8) for both endpoints. Algorithm 1 at t = 1/2 has ξ = −1/2, and ⟨v, ξ⟩ = −1/2 is not
        # above −c = −1/4. Then h_i(1/2) = −5/16 < h_i(1) = 1/4, so a = 1/2, and at t = 3/4 the
        # subgradient 11/16 satisfies (9). So for each endpoint 2 bisection steps and 1
        # evaluation. With both new subgradients 0 ∈ conv(W), and the run passes. max_bisect = 1
        # stops at t = 1/2, max_inner = 1 before Algorithm 1.
        p4 = IntervalCoefficientProblem("quartic_1d", 1, 1, x -> -x[1] + x[1]^4,
                                        x -> [-1.0 + 4x[1]^3], x -> [1.0], x -> zeros(1, 1),
                                        [0.0], [1.0], [0.0])
        res = gebken_peitz_descent(p4, [0.0]; radii = [1.0])
        @test res.flag == :passed && res.iterations == 0 && res.qp_calls == 2 &&
              res.scan_calls == 4 && res.grad_evals == 5 && res.f_evals == 4
        res = gebken_peitz_descent(p4, [0.0]; radii = [1.0], max_bisect = 1)
        @test res.flag == :subgradient_cap && res.scan_calls == 1 && res.grad_evals == 2 &&
              res.f_evals == 2 && res.qp_calls == 1
        res = gebken_peitz_descent(p4, [0.0]; radii = [1.0], max_inner = 1)
        @test res.flag == :direction_cap && res.scan_calls == 0 && res.f_evals == 2 &&
              res.qp_calls == 1

        # Toy ranking problem (sparse J): the computed endpoints never increase.
        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        q = ranking_problem(d; κ = 0.5)
        x0 = [1.0, -1.0, 0.5]
        res = gebken_peitz_descent(q, x0; maxiter = 50, track = true)
        @test res.flag != :numerical_failure && res.iterations >= 1 && res.solver_failures == 0
        @test length(res.history) == res.iterations
        flp, fup = endpoints(q, x0)
        ok = true
        for h in res.history
            ok &= h.f_lower <= flp && h.f_upper <= fup
            flp, fup = h.f_lower, h.f_upper
        end
        @test ok

        # A point x + τv equal to x: a = 10⁻³ at x⁰ = 10²⁰ with φ = 1 and r = 1, so v = −10⁻³,
        # and with radius 10⁻³, τ = 1. The method evaluates no endpoints.
        pz = IntervalCoefficientProblem("stagnate_1d", 1, 1, x -> 1e-3 * x[1], x -> [1e-3],
                                        x -> [1.0], x -> zeros(1, 1), [0.0], [1.0], [1e20])
        res = gebken_peitz_descent(pz, [1e20]; radii = [1e-3])
        @test res.flag == :stagnation && res.iterations == 0 && res.f_evals == 0

        # A zero budget starts no evaluation and no QP.
        ngrad = Ref(0)
        pg = IntervalCoefficientProblem("count_grad", 1, 1, x -> x[1],
                                        x -> (ngrad[] += 1; [1.0]), x -> [x[1] - 1.0],
                                        x -> ones(1, 1), [0.0], [0.5], [0.0])
        res = gebken_peitz_descent(pg, [0.0]; time_limit = 0.0)
        @test res.flag == :time_limit && ngrad[] == 0 && res.grad_evals == 0 && res.qp_calls == 0
        # The endpoints at x⁰ take 2 s, past the budget of 1 s: the run stops before x + τv is
        # evaluated.
        pt = IntervalCoefficientProblem("slow_endpoints", 1, 1, x -> (sleep(2.0); x[1]),
                                        x -> [1.0], x -> [1.0], x -> zeros(1, 1), [0.0], [1.0],
                                        [0.0])
        res = gebken_peitz_descent(pt, [0.0]; time_limit = 1.0)
        @test res.flag == :time_limit && res.iterations == 0 && res.f_evals == 1

        # Data that are not finite: ∇m = NaN; ‖∇m(x⁰)‖ that overflows; s = r sgn(φ) g that
        # overflows.
        pnan = IntervalCoefficientProblem("nan_grad", 1, 1, x -> 0.0, x -> [NaN],
                                          x -> [x[1]], x -> ones(1, 1), [0.0], [1.0], [0.5])
        @test gebken_peitz_descent(pnan, [0.5]).flag == :numerical_failure
        pbig = IntervalCoefficientProblem("big_grad", 2, 1, x -> 0.0, x -> [1.5e308, 1.5e308],
                                          x -> [x[1]], x -> [1.0 0.0], [0.0], [1.0], [0.0, 0.0])
        @test gebken_peitz_descent(pbig, [0.0, 0.0]).flag == :numerical_failure
        pr = IntervalCoefficientProblem("big_rho", 1, 1, x -> x[1], x -> [1.0], x -> [x[1]],
                                        x -> fill(10.0, 1, 1), [0.0], [1e308], [0.5])
        @test gebken_peitz_descent(pr, [0.5]).flag == :numerical_failure

        # The defaults: their Section 4.2 (Algorithm 4), and max_inner = 1000.
        # Then the argument checks, after conversion to Float64.
        @test GEBKEN_PEITZ_DEFAULTS.radii == (0.1, 0.01, 0.001) &&
              GEBKEN_PEITZ_DEFAULTS.c == 0.25 && GEBKEN_PEITZ_DEFAULTS.t0 === nothing &&
              GEBKEN_PEITZ_DEFAULTS.max_inner == 1000
        z = [0.0, 0.0]
        @test_throws ArgumentError gebken_peitz_descent(p2, z; eps = NaN)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; eps = -1.0)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; radii = Float64[])
        @test_throws ArgumentError gebken_peitz_descent(p2, z; radii = [0.01, 0.1])
        @test_throws ArgumentError gebken_peitz_descent(p2, z; radii = [0.1, 0.1])
        @test_throws ArgumentError gebken_peitz_descent(p2, z; radii = [0.0])
        @test_throws ArgumentError gebken_peitz_descent(p2, z; radii = [Inf])
        @test_throws ArgumentError gebken_peitz_descent(p2, z; c = 0.0)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; c = 1.0)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; t0 = 0.0)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; t0 = Inf)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; max_bisect = 0)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; max_inner = 0)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; maxiter = -1)
        @test_throws ArgumentError gebken_peitz_descent(p2, z; time_limit = NaN)
        @test_throws ArgumentError gebken_peitz_descent(p2, [NaN, 0.0])
        @test_throws DimensionMismatch gebken_peitz_descent(p2, [0.0])
    end

    # ── Synthetic problems with a planted LU d-stationary point ─────────────
    @testset "Synthetic problems" begin
        # SplitMix64: the first five outputs for seed 1234567, as published on Rosetta Code
        # ("Pseudo-random numbers/Splitmix64").
        sm = IntervalDStat._SplitMix64(UInt64(1234567))
        @test [IntervalDStat._next!(sm) for _ in 1:5] ==
              UInt64[6457827717110365317, 3203168211198807973, 9817491932198370423,
                     4593380528125082431, 16408922859458223821]
        sm = IntervalDStat._SplitMix64(UInt64(7))
        @test all(v -> -2 <= v <= 2, [IntervalDStat._randint!(sm, -2, 2) for _ in 1:1000])
        # Rounding up: 1/3 lies above the Float64 nearest to it, 1/2 is exact. The result does
        # not depend on the ambient BigFloat precision: at precision 2, 1/3
        # would first convert to 3/8.
        @test IntervalDStat._round_up(Rational{BigInt}(1, 3)) == nextfloat(1 / 3)
        @test IntervalDStat._round_up(Rational{BigInt}(1, 2)) == 0.5
        @test setprecision(() -> IntervalDStat._round_up(Rational{BigInt}(1, 3)), BigFloat, 2) ==
              nextfloat(1 / 3)
        ref = synthetic_problem(n = 1, K = 1, nA = 0, seed = 3)
        low = setprecision(() -> synthetic_problem(n = 1, K = 1, nA = 0, seed = 3), BigFloat, 2)
        @test low.B == ref.B && low.plant.mu == ref.plant.mu && low.problem.name == ref.problem.name

        # |A| = 6 > n = 4, γ = 1/2. At x* the computed data are exact: a is the planted one, the
        # first 6 offsets are 0 and the others are not, and a + γ(s + Σ u_k q_k) = 0 exactly. So
        # the LP test certifies x*, with ω ≥ 1/γ = 2.
        p, B, pl = synthetic_problem(n = 4, K = 9, nA = 6, gamma = 0.5, seed = 3)
        a, b, J = model_data(p, pl.x)
        @test a == pl.a && all(iszero, b[1:6]) && all(!iszero, b[7:9])
        @test pl.rank == 4 && rank(J[1:6, :]) == 4 && pl.version == SYNTHETIC_VERSION
        pd = point_data(p, pl.x)
        @test pd.active == 1:6 && all(iszero, pd.a .+ pl.gamma .* (pd.s .+ pd.Q * pl.u))
        @test lp_test(pd).stationary
        # (G): m + γw grows at least like (μ₀/2)‖x − x*‖², at points near and far.
        rng = MersenneTwister(11)
        mγ(q, γ, x) = midpoint(q, x) + γ * radius(q, x)
        m0 = mγ(p, pl.gamma, pl.x)
        ok = true
        for _ in 1:200
            y = pl.x .+ randn(rng, 4) .* 2.0^rand(rng, -3:3)
            ok &= mγ(p, pl.gamma, y) >= m0 + pl.mu0 / 2 * sum(abs2, y .- pl.x) -
                  1e-9 * (1 + abs(m0))
        end
        @test ok
        # B: the model bound of the model lemma (Section 5.1),
        # |f_±(x + d) − f_±(x) − E_±(x, d)| ≤ (B/2)‖d‖².
        ok = true
        for _ in 1:200
            x = pl.x .+ randn(rng, 4)
            d = randn(rng, 4) .* 2.0^rand(rng, -4:2)
            ax, bx, Jx = model_data(p, x)
            dW = sum(p.r .* abs.(bx .+ Jx * d)) - sum(p.r .* abs.(bx))
            fl1, fu1 = endpoints(p, x)
            fl2, fu2 = endpoints(p, x .+ d)
            tol = B / 2 * sum(abs2, d) + 1e-9 * (1 + abs(fl1) + abs(fu1))
            ok &= abs(fl2 - fl1 - (dot(ax, d) - dW)) <= tol &&
                  abs(fu2 - fu1 - (dot(ax, d) + dW)) <= tol
        end
        @test ok

        # γ = 1: x* minimizes f₊, with the same growth. γ = 0: a = 0, case (i) of the LP test of
        # LU d-stationarity (Section 4.1).
        p1, _, pl1 = synthetic_problem(n = 3, K = 7, nA = 5, gamma = 1.0, seed = 5)
        f0 = endpoints(p1, pl1.x)[2]
        ok = true
        for _ in 1:200
            y = pl1.x .+ randn(rng, 3) .* 2.0^rand(rng, -3:3)
            ok &= endpoints(p1, y)[2] >= f0 + pl1.mu0 / 2 * sum(abs2, y .- pl1.x) -
                  1e-9 * (1 + abs(f0))
        end
        @test ok && lp_test(point_data(p1, pl1.x)).stationary
        p0, _, pl0 = synthetic_problem(n = 3, K = 7, nA = 5, gamma = 0.0, seed = 5)
        @test all(iszero, model_data(p0, pl0.x)[1]) && lp_test(point_data(p0, pl0.x)).stationary

        # rank_A = 2 < n = 5 with |A| = 7: two of the y_k are e₁ and e₂, so the active gradients
        # span exactly 2 dimensions. The extremes |A| = 0 and |A| = K, n = 1,
        # and a larger instance keep the plant exact.
        p2, _, pl2 = synthetic_problem(n = 5, K = 10, nA = 7, rank_A = 2, seed = 9)
        @test pl2.rank == 2 && rank(model_data(p2, pl2.x)[3][1:7, :]) == 2 &&
              lp_test(point_data(p2, pl2.x)).stationary
        for (n, K, nA) in ((3, 4, 0), (3, 4, 4), (1, 3, 2), (64, 512, 100))
            q, _, plq = synthetic_problem(n = n, K = K, nA = nA, seed = 2)
            aq, bq, _ = model_data(q, plq.x)
            @test aq == plq.a && all(iszero, bq[1:nA]) && all(!iszero, bq[nA+1:K])
        end

        # The nonconvex option, with the same draws: the same x* and exact a, a
        # new name, and B ≥ 3B₀ with B₀ the B of the convex instance. (G) still holds, and so
        # does the model lemma (Section 5.1) with the new B. At x* + (π, …, π) the midpoint has
        # the second difference τ²e₁ᵀHe₁ − 4B₀(1 − cos τ) ≤ B₀τ² − 4B₀(1 − cos τ) < 0 along e₁.
        pn, Bn, pln = synthetic_problem(n = 4, K = 9, nA = 6, gamma = 0.5, seed = 3,
                                        nonconvex = true)
        @test pn.name != p.name && pln.x == pl.x && model_data(pn, pln.x)[1] == pln.a
        @test Rational{BigInt}(Bn) >= 3 * Rational{BigInt}(B) &&
              lp_test(point_data(pn, pln.x)).stationary
        m0 = mγ(pn, pln.gamma, pln.x)
        ok = true
        for _ in 1:200
            y = pln.x .+ randn(rng, 4) .* 2.0^rand(rng, -3:3)
            ok &= mγ(pn, pln.gamma, y) >= m0 + pln.mu0 / 2 * sum(abs2, y .- pln.x) -
                  1e-9 * (1 + abs(m0))
        end
        @test ok
        ok = true
        for _ in 1:200
            x = pln.x .+ randn(rng, 4) .* 4
            d = randn(rng, 4) .* 2.0^rand(rng, -4:2)
            ax, bx, Jx = model_data(pn, x)
            dW = sum(pn.r .* abs.(bx .+ Jx * d)) - sum(pn.r .* abs.(bx))
            fl1, fu1 = endpoints(pn, x)
            fl2, fu2 = endpoints(pn, x .+ d)
            tol = Bn / 2 * sum(abs2, d) + 1e-9 * (1 + abs(fl1) + abs(fu1))
            ok &= abs(fl2 - fl1 - (dot(ax, d) - dW)) <= tol &&
                  abs(fu2 - fu1 - (dot(ax, d) + dW)) <= tol
        end
        @test ok
        xπ, e1, τ = pln.x .+ π, [1.0, 0.0, 0.0, 0.0], 1e-2
        @test midpoint(pn, xπ .+ τ .* e1) + midpoint(pn, xπ .- τ .* e1) - 2 * midpoint(pn, xπ) < 0

        # The same arguments give the same problem, another seed another one. The start is
        # x* + δ·dir with a unit dir. start_dist = 2²⁰ stays finite, and floatmax(Float64), whose
        # δ/‖w‖ used to overflow, is refused.
        @test synthetic_problem(n = 4, K = 9, nA = 6, seed = 3).problem.name == p.name &&
              synthetic_problem(n = 4, K = 9, nA = 6, seed = 4).problem.name != p.name
        @test isapprox(norm(pl.dir), 1.0; atol = 1e-15) && p.x0 == pl.x .+ 1.0 .* pl.dir
        @test synthetic_problem(n = 4, K = 9, nA = 6, start_dist = 0.0).problem.x0 ==
              synthetic_problem(n = 4, K = 9, nA = 6).plant.x
        far = synthetic_problem(n = 1, K = 1, nA = 0, seed = 2, start_dist = 2.0^20)
        @test all(isfinite, far.problem.x0) &&
              isapprox(norm(far.problem.x0 .- far.plant.x), 2.0^20; rtol = 1e-12)
        @test_throws ArgumentError synthetic_problem(n = 1, K = 1, nA = 0, seed = 2,
                                                     start_dist = floatmax(Float64))

        # The null direction. With curvature 0 and every φ_k active, every φ_k
        # vanishes exactly at x* ± w, and the gradients there have rank ρ: the settings of s30
        # study K, a small case, and n = 300 with ρ = 1, where ‖w̃‖_∞ is large. With curvature 1,
        # w is still orthogonal to the active gradients at x*, exactly. ρ = n gives nothing.
        for (n, K, ρ, seed) in ((10, 40, 2, 101), (10, 20, 5, 103), (10, 5, 5, 102), (5, 3, 1, 4),
                                (300, 30, 1, 2))
            q, _, plq = synthetic_problem(n = n, K = K, nA = K, rank_A = ρ, curvature = 0.0,
                                          seed = seed)
            w = plq.null_dir
            @test 1 <= maximum(abs, w) < 2
            for s in (1, -1)
                x0 = plq.x .+ s .* w
                @test x0 .- plq.x == s .* w && all(iszero, q.φ(x0)) && rank(q.Jφ(x0)) == ρ
            end
        end
        q, _, plq = synthetic_problem(n = 5, K = 10, nA = 7, rank_A = 2, seed = 9)
        @test all(iszero, q.Jφ(plq.x)[1:7, :] * plq.null_dir)
        @test pl.null_dir === nothing

        # Argument checks, after conversion to Float64.
        @test_throws ArgumentError synthetic_problem(n = 0, K = 3, nA = 1)
        @test_throws ArgumentError synthetic_problem(n = 1025, K = 3, nA = 1)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 0, nA = 0)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 4)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, rank_A = 3)
        @test_throws ArgumentError synthetic_problem(n = 4, K = 5, nA = 2, rank_A = 3)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, gamma = 0.3)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, gamma = 1.5)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, curvature = -1.0)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, mu0 = 0.0)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, start_dist = Inf)
        @test_throws ArgumentError synthetic_problem(n = 2, K = 3, nA = 1, seed = -1)
    end

    # ── Synthetic pairwise comparisons (the scaled ranking benchmark) ───────
    @testset "Synthetic pairs" begin
        # A uniform draw is a multiple of 2⁻⁵³ in [0, 1).
        sm = IntervalDStat._SplitMix64(UInt64(5))
        @test all(x -> 0 <= x < 1 && isinteger(ldexp(x, 53)),
                  [IntervalDStat._randfloat!(sm) for _ in 1:1000])

        # N = 23 in clusters of 5, so C = 5 clusters of sizes 5, 5, 5, 5, 3, with the default
        # span 2, gap 2/4 = 0.5 and scores 0.5(c − 3), tied inside a cluster. Every pair inside
        # a cluster is present (4·10 + 3 = 43 pairs), there are at most 23·2 + 4 other pairs,
        # the pairs are sorted and distinct with i < j, the graph is connected, n_e ∈ 10:50 and
        # 0 ≤ wins_e ≤ n_e.
        d, tr = synthetic_pairs(N = 23, cluster_size = 5, degree = 2, seed = 4)
        @test d.N == 23 && [count(==(c), tr.cluster) for c in 1:5] == [5, 5, 5, 5, 3]
        @test tr.gap == 0.5 && all(tr.theta[k] == 0.5 * (tr.cluster[k] - 3) for k in 1:23)
        prs = collect(zip(d.i, d.j))
        @test all(d.i .< d.j) && issorted(prs) && allunique(prs)
        inside = [(a, b) for a in 1:23 for b in a+1:23 if tr.cluster[a] == tr.cluster[b]]
        @test length(inside) == 43 && all(in(Set(prs)), inside) &&
              length(prs) - 43 <= 23 * 2 + 4
        adj = [Int[] for _ in 1:23]
        for e in 1:npairs(d)
            push!(adj[d.i[e]], d.j[e])
            push!(adj[d.j[e]], d.i[e])
        end
        reached, stack = falses(23), [1]
        reached[1] = true
        while !isempty(stack)
            for m in adj[pop!(stack)]
                reached[m] || (reached[m] = true; push!(stack, m))
            end
        end
        @test all(reached)
        @test all(10 .<= d.n .<= 50) && all(0 .<= d.wins .<= d.n)

        # The same arguments give the same data, another seed other data. The data feed
        # ranking_problem unchanged, with B ≤ κ + 1/2.
        d2, _ = synthetic_pairs(N = 23, cluster_size = 5, degree = 2, seed = 4)
        d3, _ = synthetic_pairs(N = 23, cluster_size = 5, degree = 2, seed = 5)
        @test d2.name == d.name && d2.i == d.i && d2.j == d.j && d2.n == d.n &&
              d2.wins == d.wins && d3.name != d.name
        q = ranking_problem(d; κ = 1.0)
        @test q.K == npairs(d) && q.n == 23 && ranking_curvature_bound(d; κ = 1.0) <= 1.5

        # The outcomes follow the scores. C = 10 clusters with span 36, so gap 4. Across clusters
        # the higher score wins with p⁺_e = logistic(|θ_i − θ_j|), so the pooled count of its wins
        # has mean M = Σ n_e p⁺_e and variance V = Σ n_e p⁺_e(1 − p⁺_e). Inside a cluster p = 1/2.
        # For this seed both pooled counts lie within four standard deviations of their means.
        d4, tr4 = synthetic_pairs(N = 40, cluster_size = 4, span = 36.0, degree = 3, seed = 6)
        hi = M = V = 0.0
        wi = ni = 0
        for e in 1:npairs(d4)
            a, b = d4.i[e], d4.j[e]
            if tr4.cluster[a] == tr4.cluster[b]
                wi += d4.wins[e]
                ni += d4.n[e]
            else
                pp = IntervalDStat.logistic(abs(tr4.theta[a] - tr4.theta[b]))
                hi += tr4.theta[a] > tr4.theta[b] ? d4.wins[e] : d4.n[e] - d4.wins[e]
                M += d4.n[e] * pp
                V += d4.n[e] * pp * (1 - pp)
            end
        end
        @test tr4.gap == 4.0 && abs(hi - M) <= 4 * sqrt(V) && abs(wi - ni / 2) <= 4 * sqrt(ni) / 2

        # Counts drawn from a pool: every n_e is one of its values.
        dp, _ = synthetic_pairs(N = 23, counts = [1, 2, 462], seed = 4)
        @test all(in((1, 2, 462)), dp.n) && all(0 .<= dp.wins .<= dp.n)

        # jitter: scores within jitter of the cluster score. One cluster (s = N): all pairs.
        # Clusters of one: no pair inside a cluster.
        _, trj = synthetic_pairs(N = 12, cluster_size = 3, jitter = 0.1, seed = 2)
        @test all(abs(trj.theta[k] - trj.gap * (trj.cluster[k] - 2.5)) <= 0.1 for k in 1:12) &&
              !all(trj.theta[k] == trj.gap * (trj.cluster[k] - 2.5) for k in 1:12) &&
              trj.gap == 2 / 3
        d1, tr1 = synthetic_pairs(N = 6, cluster_size = 6, seed = 2)
        @test npairs(d1) == 15 && tr1.gap == 0.0
        ds, trs = synthetic_pairs(N = 10, cluster_size = 1, degree = 1, seed = 2)
        @test allunique(trs.cluster) && npairs(ds) <= 10 * 1 + 9

        # Argument checks.
        @test_throws ArgumentError synthetic_pairs(N = 1)
        @test_throws ArgumentError synthetic_pairs(N = 10001)
        @test_throws ArgumentError synthetic_pairs(N = 10, cluster_size = 0)
        @test_throws ArgumentError synthetic_pairs(N = 200, cluster_size = 101)
        @test_throws ArgumentError synthetic_pairs(N = 10, span = -1.0)
        @test_throws ArgumentError synthetic_pairs(N = 10, span = 2e4)
        @test_throws ArgumentError synthetic_pairs(N = 10, counts = Int[])
        @test_throws ArgumentError synthetic_pairs(N = 10, counts = [0, 5])
        @test_throws ArgumentError synthetic_pairs(N = 10, counts = [5, 1001])
        @test_throws ArgumentError synthetic_pairs(N = 10, jitter = NaN)
        @test_throws ArgumentError synthetic_pairs(N = 10, degree = -1)
        @test_throws ArgumentError synthetic_pairs(N = 10, n_min = 0)
        @test_throws ArgumentError synthetic_pairs(N = 10, n_min = 5, n_max = 4)
        @test_throws ArgumentError synthetic_pairs(N = 10, n_max = 1001)
        @test_throws ArgumentError synthetic_pairs(N = 10, seed = -1)
    end

    @testset "Synthetic response surface" begin
        # Box–Muller: finite draws below 8.6 in absolute value. For this seed the mean and the
        # mean square of 2000 draws lie within four standard deviations (1/√2000 and
        # √(2/2000)) of 0 and 1.
        sm = IntervalDStat._SplitMix64(UInt64(9))
        xs = [IntervalDStat._randnormal!(sm) for _ in 1:2000]
        @test all(x -> isfinite(x) && abs(x) < 8.6, xs)
        @test abs(sum(xs) / 2000) <= 4 / sqrt(2000) &&
              abs(sum(abs2, xs) / 2000 - 1) <= 4 * sqrt(2 / 2000)

        # p = 4 and n0 = 3: 2·4·3 + 3 = 27 runs, the first 24 with exactly two factors at ±1,
        # the last 3 at the centre. XᵀX is block diagonal, with 4(p − 1) = 12 and 4(p − 2) = 8,
        # so the standard errors are s/(2√3) for the z_i and s/2 for the z_i z_j. The default
        # n_main = ⌈4/4⌉ = 1: one active main effect ±1, no interaction (it needs two active
        # factors), the square of the active factor ±1/2 and the others 0, intercept 0.
        rs = synthetic_response_surface(p = 4, seed = 3)
        Z, tr, iv, q = rs.truth.design, rs.truth, rs.intervals, rs.problem
        lin, int, sq = 2:5, 6:11, 12:15
        cs = [1; collect(sq)]
        @test size(Z) == (27, 4) && all(in((-1.0, 0.0, 1.0)), Z)
        @test all(count(!iszero, Z[r, :]) == 2 for r in 1:24) && all(iszero, Z[25:27, :])
        X = design_matrix(Z, quadratic_terms(4))
        G = X' * X
        Gc = [27 fill(12, 1, 4); fill(12, 4, 1) 8I(4)+4ones(4, 4)]
        @test G[lin, lin] == 12I && G[int, int] == 4I && G[cs, cs] == Gc &&
              all(iszero, G[lin, [cs; collect(int)]]) && all(iszero, G[int, cs])
        @test all(isapprox.(iv.fit.se[lin], iv.fit.s / (2 * sqrt(3)); rtol = 1e-12)) &&
              all(isapprox.(iv.fit.se[int], iv.fit.s / 2; rtol = 1e-12))
        @test length(tr.active) == 1 && tr.beta[1] == 0 &&
              [abs(tr.beta[1 + i]) for i in 1:4] == [i in tr.active ? 1.0 : 0.0 for i in 1:4] &&
              all(iszero, tr.beta[int]) &&
              abs.(tr.beta[sq]) == [i in tr.active ? 0.5 : 0.0 for i in 1:4]
        iv2 = coefficient_intervals(X, tr.y)
        @test iv2.c == iv.c && iv2.r == iv.r && q.c == iv.c && q.r == iv.r
        @test q.n == 4 && q.K == 15 && q.x0 == zeros(4) && startswith(q.name, "synthrs_p4_") &&
              tr.version == SYNTH_RS_VERSION

        # :max uses the same experiment, with the midpoints negated. The same arguments give
        # the same name, another seed another name.
        rmax = synthetic_response_surface(p = 4, seed = 3, sense = :max)
        @test rmax.truth.beta == tr.beta && rmax.truth.y == tr.y &&
              rmax.problem.c == -iv.c && rmax.problem.r == iv.r && rmax.problem.name != q.name
        @test synthetic_response_surface(p = 4, seed = 3).problem.name == q.name &&
              synthetic_response_surface(p = 4, seed = 4).problem.name != q.name

        # Strong heredity: with p_int = 1 every pair of active factors interacts, at
        # ±effect/2 = ±1, and with p_int = 0 none does. Squares ±1/2 on the active factors
        # only, or on every factor with all_squares = true. The squares are drawn after the
        # main effects and the interactions, so all_squares changes neither.
        t8 = quadratic_terms(8)
        for (pint, mag) in ((1.0, 1.0), (0.0, 0.0)), dense in (false, true)
            rh = synthetic_response_surface(p = 8, n_main = 4, effect = 2.0, p_int = pint,
                                            all_squares = dense, seed = 5)
            act = rh.truth.active
            want = (i, j) -> i == 0 ? 0.0 : j == 0 ? (i in act ? 2.0 : 0.0) :
                             i < j ? (i in act && j in act ? mag : 0.0) :
                             (dense || i in act ? 0.5 : 0.0)
            @test length(act) == 4 && issorted(act) &&
                  all(abs(rh.truth.beta[k]) == want(t8[k]...) for k in eachindex(t8))
        end
        rs8 = synthetic_response_surface(p = 8, n_main = 4, seed = 5)
        rd8 = synthetic_response_surface(p = 8, n_main = 4, all_squares = true, seed = 5)
        @test rs8.truth.beta[1:37] == rd8.truth.beta[1:37] &&
              rs8.truth.active == rd8.truth.active

        # μ. Squares near −2 under :min, on every factor, give μ_c > 0 for this seed, and μ is
        # μ_c + mu rounded up. Every coefficient μ/2 + ĉ_ii + r_ii − R_i is at least
        # mu/2 = 1/2, and at random points f₊(z) ≥ (mu/2)‖z‖² − Σ_i |ĉ_i||z_i| + ĉ_0 + r_0.
        # B matches response_surface_bound up to its rounding.
        rc = synthetic_response_surface(p = 6, curvature = 2.0, all_squares = true, seed = 2)
        qc, trc = rc.problem, rc.truth
        t6 = quadratic_terms(6)
        Rc, Dc = zeros(6), zeros(6)
        for (k, (i, j)) in enumerate(t6)
            if i > 0 && j > i
                Rc[i] += max(abs(qc.c[k]) - qc.r[k], 0) / 2
                Rc[j] += max(abs(qc.c[k]) - qc.r[k], 0) / 2
            elseif i > 0 && j == i
                Dc[i] = qc.c[k] + qc.r[k]
            end
        end
        @test trc.mu_c > 0 && trc.mu_c ≈ 2 * maximum(Rc .- Dc) &&
              trc.mu >= trc.mu_c + 1 - 1e-12 && trc.mu <= (trc.mu_c + 1) * (1 + 1e-12)
        @test all(trc.mu / 2 .+ Dc .- Rc .>= 0.5 - 1e-12)
        sg = IntervalDStat._SplitMix64(UInt64(11))
        ok = true
        for _ in 1:200
            z = [10 * IntervalDStat._randnormal!(sg) for _ in 1:6]
            fu = endpoints(qc, z)[2]
            lb = 0.5 * dot(z, z) - sum(abs(qc.c[1 + i]) * abs(z[i]) for i in 1:6) +
                 qc.c[1] + qc.r[1]
            ok &= fu >= lb - 1e-9 * (1 + abs(fu))
        end
        @test ok
        @test isapprox(rc.B, response_surface_bound(qc.c, qc.r, t6; μ = trc.mu); rtol = 1e-12)

        # The design centre is LU d-stationary iff no main effect is significant. For p = 10 at
        # the defaults, three main effects ±1 against radii near 0.57: not stationary for this
        # seed. Without effects or curvature, all of β is 0, and for this seed no main effect is
        # significant (stationary) and μ_c = 0, so μ = mu.
        r10 = synthetic_response_surface(p = 10, seed = 1)
        q10 = r10.problem
        @test any(abs(q10.c[1 + i]) > q10.r[1 + i] for i in 1:10) &&
              !lp_test(point_data(q10, zeros(10))).stationary
        rn = synthetic_response_surface(p = 10, n_main = 0, curvature = 0.0, seed = 1)
        qn = rn.problem
        @test !any(abs(qn.c[1 + i]) > qn.r[1 + i] for i in 1:10) &&
              lp_test(point_data(qn, zeros(10))).stationary
        @test all(iszero, rn.truth.beta) && rn.truth.mu_c == 0 && rn.truth.mu == 1.0

        # The kinks at a point with S = {1, 2} on p = 4: 2·2 + 2·2 + 1 = 9 active, of rank 2.
        pd = point_data(q, [0.0, 0.0, 0.5, -0.25])
        @test length(pd.active) == 9 && rank(pd.Q) == 2

        # Radius repair lowers both endpoints at every step from the centre of r10.
        res = radius_repair(q10, zeros(10); B = r10.B, maxiter = 10, track = true)
        fl, fu = endpoints(q10, zeros(10))
        ok = res.iterations >= 1
        for hk in res.history
            ok &= (hk.f_lower < fl) && (hk.f_upper < fu)
            fl, fu = hk.f_lower, hk.f_upper
        end
        @test ok

        # p = 40 with n0 = 1: 3121 runs and 861 terms, finite radii and B, and the standard
        # errors s/(2√39) of the main effects.
        r40 = synthetic_response_surface(p = 40, n0 = 1, seed = 1)
        @test size(r40.truth.design) == (3121, 40) && r40.problem.K == 861 &&
              all(isfinite, r40.problem.r) && isfinite(r40.B) &&
              all(isapprox.(r40.intervals.fit.se[2:41], r40.intervals.fit.s / (2 * sqrt(39));
                            rtol = 1e-10))

        # Argument checks.
        @test_throws ArgumentError synthetic_response_surface(p = 2)
        @test_throws ArgumentError synthetic_response_surface(p = 41)
        @test_throws ArgumentError synthetic_response_surface(p = 4, n0 = 0)
        @test_throws ArgumentError synthetic_response_surface(p = 4, n0 = 101)
        @test_throws ArgumentError synthetic_response_surface(p = 4, n_main = -1)
        @test_throws ArgumentError synthetic_response_surface(p = 4, n_main = 5)
        @test_throws ArgumentError synthetic_response_surface(p = 4, effect = -1.0)
        @test_throws ArgumentError synthetic_response_surface(p = 4, effect = 2e3)
        @test_throws ArgumentError synthetic_response_surface(p = 4, p_int = 1.5)
        @test_throws ArgumentError synthetic_response_surface(p = 4, curvature = NaN)
        @test_throws ArgumentError synthetic_response_surface(p = 4, sigma = 1e-4)
        @test_throws ArgumentError synthetic_response_surface(p = 4, sigma = 2e3)
        @test_throws ArgumentError synthetic_response_surface(p = 4, level = 1.0)
        # At level 2⁻⁵⁵, 1 − level rounds to 1, so individual intervals would
        # have t = 0 and zero radii. Levels below 0.5 are refused. At 0.5 the tail is 1/4, so
        # t > 0 and every radius is positive.
        @test_throws ArgumentError synthetic_response_surface(p = 3, level = 2.0^-55,
                                                              simultaneous = false)
        @test_throws ArgumentError synthetic_response_surface(p = 4, level = 0.4)
        @test all(>(0), synthetic_response_surface(p = 3, level = 0.5,
                                                   simultaneous = false).problem.r)
        @test_throws ArgumentError synthetic_response_surface(p = 4, mu = 0.0)
        @test_throws ArgumentError synthetic_response_surface(p = 4, mu = Inf)
        @test_throws ArgumentError synthetic_response_surface(p = 4, sense = :both)
        @test_throws ArgumentError synthetic_response_surface(p = 4, seed = -1)
    end

    @testset "Response surface: μ_c and the spectral bound (s50)" begin
        # A hand example, p = 2, terms 1, z₁, z₂, z₁z₂, z₁², z₂². M = [3 4; 4 5], so
        # λ_max = 4 + √17 and B = 1 + 4 + √17 with μ = 1. The analytic bound is
        # 1 + 4 + 2·1.5 + 2·2.5 = 13. Under :min, N₁₂ = (3 − 1)/2 = 1, D = (1.5, −1.5), so
        # μ_c = 2·2.5 = 5 and μ = 6; under :max, D = (−0.5, 2.5), μ_c = 3 and μ = 4.
        t2 = quadratic_terms(2)
        ch = [0.0, 1.0, -1.0, 3.0, 1.0, -2.0]
        rh = [0.125, 0.125, 0.125, 1.0, 0.5, 0.5]
        Bh = response_surface_spectral_bound(ch, rh, t2, 2; μ = 1.0)
        @test Bh >= BigFloat(5) + sqrt(BigFloat(17)) && Bh <= (5 + sqrt(17)) * (1 + 1e-12)
        @test response_surface_bound(ch, rh, t2; μ = 1.0) == 13.0
        @test response_surface_spectral_bound(-ch, rh, t2, 2; μ = 1.0) == Bh
        @test response_surface_mu(ch, rh, t2, 2) == (mu_c = 5.0, mu = 6.0)
        @test response_surface_mu(ch, rh, t2, 2; sense = :max) == (mu_c = 3.0, mu = 4.0)
        @test response_surface_mu(ch, rh, t2, 2; margin = 0.5).mu == 5.5
        # A repeated square counts as one with the summed coefficient and radius:
        # f₊ = (μ/2 − 1.75)z², so μ_c = 3.5 and μ = 4.5.
        @test response_surface_mu([-3.0, 1.0], [0.125, 0.125], [(1, 1), (1, 1)], 1) ==
              response_surface_mu([-2.0], [0.25], [(1, 1)], 1) == (mu_c = 3.5, mu = 4.5)
        # μ and the margin enter exactly, before the rounding up.
        @test response_surface_spectral_bound([0.0], [1.0], [(0, 0)], 1;
                                              μ = BigFloat(1) + BigFloat(2)^-60) ==
              nextfloat(1.0)
        @test response_surface_mu([0.0], [1.0], [(0, 0)], 1; margin = BigFloat("1e-400")).mu ==
              nextfloat(0.0)
        @test response_surface_mu(ch, rh, t2, 2; margin = 1 // 2).mu == 5.5
        @test_throws ArgumentError response_surface_mu(ch, rh, t2, 2; margin = BigFloat(2)^1100)
        @test_throws TypeError response_surface_mu(ch, rh, t2, 2; margin = π)
        @test_throws TypeError response_surface_spectral_bound(ch, rh, t2, 2; μ = π)
        # Without products or squares the bound is μ, and μ_c is 0.
        aff = [(0, 0), (1, 0)]
        @test response_surface_spectral_bound([0.0, 1.0], [1.0, 1.0], aff, 1; μ = 0.0) == 0 &&
              response_surface_spectral_bound([0.0, 1.0], [1.0, 1.0], aff, 1; μ = 2.0) == 2.0
        @test response_surface_mu([0.0, 1.0], [1.0, 1.0], aff, 1) == (mu_c = 0.0, mu = 1.0)

        # μ_c and μ equal those of the generator, exactly, in both senses and with μ_c > 0.
        gens = [synthetic_response_surface(p = 4, seed = 3),
                synthetic_response_surface(p = 4, seed = 3, sense = :max),
                synthetic_response_surface(p = 6, curvature = 2.0, all_squares = true, seed = 2),
                synthetic_response_surface(p = 10, seed = 1),
                synthetic_response_surface(p = 10, seed = 1, simultaneous = false)]
        sens = [:min, :max, :min, :min, :min]
        @test gens[3].truth.mu_c > 0
        @test all(response_surface_mu(g.intervals.c, g.intervals.r, quadratic_terms(g.problem.n),
                                      g.problem.n; sense = s) ==
                  (mu_c = g.truth.mu_c, mu = g.truth.mu) for (g, s) in zip(gens, sens))

        # The spectral bound: at least μ + λ_max(M), close to it, and at most the analytic bound.
        # At random z and d, both endpoints differ from the offset model E±(z, d) of
        # the model lemma (Section 5.1) by at most (B/2)‖d‖².
        function model_gap_ok(q, B, seed)
            g = IntervalDStat._SplitMix64(UInt64(seed))
            ok = true
            for _ in 1:200
                sz = 10.0^IntervalDStat._randint!(g, -2, 1)
                sd = 10.0^IntervalDStat._randint!(g, -4, 1)
                z = [sz * IntervalDStat._randnormal!(g) for _ in 1:q.n]
                d = [sd * IntervalDStat._randnormal!(g) for _ in 1:q.n]
                b, J = q.φ(z), q.Jφ(z)
                a = q.∇h(z) .+ J' * q.c
                dW = sum(q.r .* abs.(b .+ J * d)) - sum(q.r .* abs.(b))
                f0, f1 = endpoints(q, z), endpoints(q, z .+ d)
                tol = 1e-9 * (1 + abs(f0[1]) + abs(f0[2]) + abs(f1[1]) + abs(f1[2]))
                ok &= abs(f1[1] - f0[1] - (dot(a, d) - dW)) <= B / 2 * dot(d, d) + tol
                ok &= abs(f1[2] - f0[2] - (dot(a, d) + dW)) <= B / 2 * dot(d, d) + tol
            end
            return ok
        end
        for (k, rg) in enumerate(gens)
            q = rg.problem
            t = quadratic_terms(q.n)
            Bs = response_surface_spectral_bound(q.c, q.r, t, q.n; μ = rg.truth.mu)
            M = zeros(q.n, q.n)
            for (kk, (i, j)) in enumerate(t)
                (i == 0 || j == 0) && continue
                v = abs(q.c[kk]) + q.r[kk]
                i == j ? (M[i, i] += 2v) : (M[i, j] += v; M[j, i] += v)
            end
            λ = eigmax(Symmetric(M))
            @test Bs >= (rg.truth.mu + λ) * (1 - 1e-12) &&
                  Bs <= (rg.truth.mu + λ) * (1 + 1e-9) &&
                  Bs <= response_surface_bound(q.c, q.r, t; μ = rg.truth.mu) * (1 + 1e-12)
            @test model_gap_ok(q, Bs, 20 + k)
        end
        # On the hand example too, with a problem built from it.
        qh = response_surface_problem(ch, rh, t2, 2; μ = 1.0)
        @test model_gap_ok(qh, Bh, 31)
        if isfile(joinpath(IntervalDStat.DATA_ROOT, "nist", "IMPROVE-5_4_7_3.DAT"))
            for resp in (:uniformity, :stress)
                iv = nist_response_surface(resp).intervals
                m = response_surface_mu(iv.c, iv.r, t2, 2)
                nr = nist_response_surface(resp; μ = m.mu)
                Bn = response_surface_spectral_bound(iv.c, iv.r, t2, 2; μ = m.mu)
                @test Bn <= nr.B * (1 + 1e-12) && model_gap_ok(nr.problem, Bn, 40)
            end
            # μ_c is 0 for uniformity and positive for stress (about 0.5116).
            ivu = nist_response_surface(:uniformity).intervals
            ivs = nist_response_surface(:stress).intervals
            @test response_surface_mu(ivu.c, ivu.r, t2, 2).mu_c == 0 &&
                  isapprox(response_surface_mu(ivs.c, ivs.r, t2, 2).mu_c, 0.5116; atol = 1e-3)
        end

        # Argument checks.
        @test_throws DimensionMismatch response_surface_mu(ch[1:5], rh, t2, 2)
        @test_throws DimensionMismatch response_surface_spectral_bound(ch, rh[1:5], t2, 2;
                                                                       μ = 1.0)
        @test_throws ArgumentError response_surface_mu(ch, -rh, t2, 2)
        @test_throws ArgumentError response_surface_mu(ch, rh, t2, 2; sense = :both)
        @test_throws ArgumentError response_surface_mu(ch, rh, t2, 2; margin = 0.0)
        @test_throws ArgumentError response_surface_mu([NaN; ch[2:end]], rh, t2, 2)
        @test_throws ArgumentError response_surface_spectral_bound(ch, rh, t2, 2; μ = Inf)
        @test_throws ArgumentError response_surface_spectral_bound(ch, rh, t2, 2; μ = -1.0)
        @test_throws ArgumentError response_surface_spectral_bound(ch, rh, [t2[1:5]; (2, 1)], 2;
                                                                   μ = 1.0)
        @test_throws ArgumentError response_surface_spectral_bound(ch, rh, t2, 1; μ = 1.0)
        # A square of 10³⁰⁸ gives M₁₁ = 2·10³⁰⁸, beyond Float64.
        @test_throws ArgumentError response_surface_spectral_bound([ch[1:4]; 1e308; ch[6]], rh,
                                                                   t2, 2; μ = 1.0)
    end

    # ── Experiment harness (experiments.jl) ──────────────────────────────────
    @testset "Experiment harness" begin
        specs = method_specs()
        @test [s.name for s in specs] ==
              ["radius_repair", "prox_linear", "weighted_sum", "gh_steepest", "sign_cell",
               "gebken_peitz"]
        @test [s.version for s in specs] == [RADIUS_REPAIR_VERSION, PROX_LINEAR_VERSION,
                                             PROX_LINEAR_VERSION,
                                             GH_STEEPEST_VERSION, SIGN_CELL_VERSION,
                                             GEBKEN_PEITZ_VERSION] &&
              [s.needs_B for s in specs] == [true, true, true, false, true, false] &&
              [s.eps for s in specs] == [1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-3]
        @test specs[2].params.gamma == 1.0 && specs[3].params.gamma == 0.5
        @test occursin("|protocol=$(PROTOCOL_VERSION)|",
                       config_identity(specs[1]; maxiter = 1, time_limit = 1.0,
                                       B_rule = "unit").input)

        # Identity: the six methods have distinct hashes, and eps, a parameter, maxiter, the
        # time limit and the B rule each change the hash. A variant keeps the other parameters.
        ident(s; maxiter = 100, tl = 10.0, rule = "unit") =
            config_identity(s; maxiter = maxiter, time_limit = tl, B_rule = rule).hash
        hs = [ident(s) for s in specs]
        rr = specs[1]
        h0 = hs[1]
        @test allunique(hs)
        @test ident(with_params(rr; eps = 1e-6)) != h0 && ident(with_params(rr; lmax = 10)) != h0 &&
              ident(rr; maxiter = 101) != h0 && ident(rr; tl = 11.0) != h0 &&
              ident(rr; rule = "other") != h0
        gp = with_params(specs[6]; radii = (0.1,))
        @test gp.params.radii == (0.1,) && gp.params.c == 0.25 && ident(gp) != hs[6]
        @test_throws ArgumentError with_params(rr; lmaxx = 10)
        @test_throws ArgumentError with_params(rr; jmax = 10)     # the parameter of 1.3.4
        @test_throws ArgumentError with_params(rr; eps = -1.0)
        @test_throws ArgumentError config_identity(rr; maxiter = 10, time_limit = Inf,
                                                   B_rule = "unit")
        @test_throws ArgumentError config_identity(rr; maxiter = 10, time_limit = 0.0,
                                                   B_rule = "unit")
        # A changed value takes the type of its default, so equal values give one hash,
        # and a value of another kind is refused.
        pl = specs[2]
        @test with_params(pl; gamma = 1).params.gamma === 1.0 &&
              ident(with_params(pl; gamma = 1)) == hs[2]
        gpv = with_params(specs[6]; radii = [0.1, 0.01, 0.001])
        @test gpv.params.radii === (0.1, 0.01, 0.001) && ident(gpv) == hs[6]
        @test ident(with_params(rr; lambda_const = -0.0)) == h0 &&
              ident(with_params(rr; lmax = Int32(64))) == h0 &&
              ident(with_params(rr; eps = -0.0)) == ident(with_params(rr; eps = 0.0))
        @test with_params(specs[6]; t0 = 2).params.t0 === 2.0 &&
              with_params(specs[6]; t0 = nothing).params.t0 === nothing
        @test_throws ArgumentError with_params(pl; gamma = "1")
        @test_throws ArgumentError with_params(rr; lmax = 1.5)
        @test_throws ArgumentError with_params(specs[5]; prune = 1)
        @test_throws ArgumentError with_params(rr; eps_act = true)
        @test_throws ArgumentError with_params(specs[6]; radii = (0.1, "a"))
        # The keys that the harness passes or hashes are refused as parameters.
        for k in (:B, :eps, :maxiter, :time_limit, :track, :B_rule, :needs_B, :protocol)
            @test_throws ArgumentError MethodSpec("x", "0.0.1", NamedTuple{(k,)}((1.0,)), 1e-8,
                                                  true, radius_repair)
        end
        @test MethodSpec("x", "0.0.1", (a = 1,), -0.0, false, radius_repair).eps === 0.0
        # Values and labels whose hash text could be ambiguous are refused, and the text of each
        # accepted value shows its kind. Values that are not finite are refused, since
        # the configs table stores the parameters as JSON.
        for bad in ((a = "x|b=y", b = "z"), (a = "1",), (a = :s,), (a = Int32(1),),
                    (a = 1.0f0,), (a = [1.0],), (a = (1, 2),),
                    NamedTuple{(Symbol("a|b"),)}((1.0,)), (a = Inf,), (a = -Inf,), (a = NaN,),
                    (a = (1.0, NaN),), (a = (Inf,),))
            @test_throws ArgumentError MethodSpec("x", "0.0.1", bad, 1e-8, false, radius_repair)
        end
        @test_throws ArgumentError with_params(specs[6]; t0 = Inf)
        @test_throws ArgumentError with_params(rr; eps_act = NaN)
        @test_throws ArgumentError with_params(specs[6]; radii = (0.1, Inf))
        @test_throws ArgumentError MethodSpec("x|v1", "0.0.1", (a = 1,), 1e-8, false,
                                              radius_repair)
        @test_throws ArgumentError MethodSpec("x", "", (a = 1,), 1e-8, false, radius_repair)
        @test_throws ArgumentError config_identity(rr; maxiter = 10, time_limit = 1.0,
                                                   B_rule = "unit|a=1")
        hk(nt) = config_identity(MethodSpec("x", "0.0.1", nt, 1e-8, false, radius_repair);
                                 maxiter = 10, time_limit = 1.0, B_rule = "unit").hash
        @test hk((a = 1,)) != hk((a = 1.0,)) && hk((a = true,)) != hk((a = 1,)) &&
              hk((a = nothing,)) != hk((a = (1.0,),)) && hk((a = -0.0,)) == hk((a = 0.0,))
        @test MethodSpec("x", "0.0.1", (a = -0.0, b = (-0.0, 1.0)), 1e-8, false,
                         radius_repair).params === (a = 0.0, b = (0.0, 1.0))
        # Whether B is passed is part of the identity.
        hb(nb) = config_identity(MethodSpec("x", "0.0.1", (a = 1,), 1e-8, nb, radius_repair);
                                 maxiter = 10, time_limit = 1.0, B_rule = "unit")
        @test hb(true).hash != hb(false).hash && hb(true).params.needs_B === true &&
              hb(false).params.needs_B === false
        # The fingerprint of a start: −0.0 and 0.0 agree, a changed coordinate does not.
        @test length(start_fingerprint([0.0, 1.0])) == 12 &&
              start_fingerprint([0.0, 1.0]) == start_fingerprint([-0.0, 1]) &&
              start_fingerprint([0.0, 1.0]) != start_fingerprint([0.0, nextfloat(1.0)])

        # run_method passes the parameters, eps, the budget and track = true, and B only to the
        # methods that take it.
        p = get_problem("spurious_clarke_2d")
        seen = Ref{Any}(nothing)
        spy(needB) = MethodSpec("spy", "0.0.1", (a = 1,), 1e-8, needB,
            (q, x0; kw...) -> (seen[] = Dict(kw);
                               make_result(converged = false, iterations = 0, f_evals = 0,
                                           cpu_time = 0.0, x = Vector{Float64}(x0),
                                           flag = :stub)))
        run_method(spy(true), p, p.x0; B = 2.0, maxiter = 7, time_limit = 3.0)
        @test seen[][:B] == 2.0 && seen[][:a] == 1 && seen[][:eps] == 1e-8 &&
              seen[][:maxiter] == 7 && seen[][:time_limit] == 3.0 && seen[][:track] == true
        run_method(spy(false), p, p.x0; B = 2.0, maxiter = 7, time_limit = 3.0)
        @test !haskey(seen[], :B)

        mktempdir() do dir
            db = open_db(joinpath(dir, "harness.db"))
            try
                q1(sql) = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db, sql))
                exec(sql) = IntervalDStat.DBInterface.execute(db, sql)
                nres() = q1("SELECT COUNT(*) AS c FROM results").c[1]
                go(s, id; q = p, x0 = q.x0, B = 1.0, kappa = nothing, force = false) =
                    run_and_record!(db, s, q, x0, "x0"; B = B, B_rule = "unit", maxiter = 50,
                                    time_limit = 30.0, run_id = id, kappa = kappa,
                                    force = force)
                done(h; kappa = nothing) = is_complete(db, h, p.name, p.n, "x0"; kappa = kappa)
                # Every method runs, is judged at the four referee levels and is recorded, with
                # B, the start fingerprint and the harness version.
                outs = [go(s, "t1") for s in specs]
                @test all(o -> o.status == :done && o.error === nothing &&
                               o.result isa SolverResult && length(o.report.levels) == 4, outs)
                @test nres() == 6 &&
                      q1("SELECT COUNT(*) AS c FROM referee").c[1] == 24 &&
                      q1("SELECT COUNT(*) AS c FROM configs").c[1] == 6 &&
                      q1("SELECT COUNT(*) AS c FROM history").c[1] ==
                      sum(length(o.result.history) for o in outs)
                row = q1("SELECT B, x0_hash, error_msg, harness_version FROM results " *
                         "WHERE config_hash = '$(outs[1].hash)'")
                @test row.B == [1.0] && row.x0_hash == [start_fingerprint(p.x0)] &&
                      ismissing(row.error_msg[1]) && row.harness_version == [EXPERIMENTS_VERSION]
                # A complete run is skipped unless forced.
                @test go(rr, "t2").status == :skipped
                out = go(rr, "t3"; force = true)
                @test out.status == :done && q1("SELECT run_id FROM results WHERE " *
                                                "config_hash = '$(out.hash)'").run_id == ["t3"]
                # Complete means the four levels, the current referee version and the κ asked.
                # Otherwise the run is run again.
                exec("DELETE FROM referee WHERE config_hash = '$(out.hash)' AND eps > 0")
                @test !done(out.hash)
                @test go(rr, "t4").status == :done && done(out.hash)
                @test !done(out.hash; kappa = 1.0)
                @test go(rr, "t5"; kappa = 1.0).status == :done && done(out.hash; kappa = 1.0) &&
                      !done(out.hash)
                exec("UPDATE referee SET referee_version = '0.0.0' " *
                     "WHERE config_hash = '$(out.hash)'")
                @test !done(out.hash; kappa = 1.0)
                # Another B or another start under the same label is refused unless forced.
                # The check runs in one read transaction with the check that
                # the run is complete. A refusal rolls it back: otherwise the next
                # call could not open its own transaction.
                gh, pxl = specs[4], specs[2]
                @test_throws ArgumentError go(gh, "t6"; B = 2.0)
                o7 = go(gh, "t7"; B = 2.0, force = true)
                @test o7.status == :done && go(gh, "t8"; B = 2.0).status == :skipped &&
                      q1("SELECT B FROM results WHERE config_hash = '$(o7.hash)'").B == [2.0]
                @test_throws ArgumentError go(pxl, "t9"; x0 = p.x0 .+ 1.0)
                # B, κ and the length of x0 are checked before the run, and nothing is written.
                n0 = nres()
                @test_throws ArgumentError go(rr, "t10"; B = Inf, force = true)
                @test_throws ArgumentError go(rr, "t11"; kappa = -1.0, force = true)
                @test_throws DimensionMismatch go(rr, "t12"; x0 = [0.0], force = true)
                for lim in ((referee_time_limit = Inf,), (referee_solve_limit = 0.0,))
                    @test_throws ArgumentError run_and_record!(db, rr, p, p.x0, "x0"; B = 1.0,
                        B_rule = "unit", maxiter = 50, time_limit = 30.0, run_id = "t12b",
                        force = true, lim...)
                end
                @test nres() == n0
                # The referee limits are stored with the rows, and complete means the limits
                # asked (the defaults unless given).
                hp = outs[2].hash
                lim2 = (referee_time_limit = 10.0, referee_solve_limit = 2.0)
                @test done(hp) && !is_complete(db, hp, p.name, p.n, "x0"; lim2...)
                o12 = run_and_record!(db, pxl, p, p.x0, "x0"; B = 1.0, B_rule = "unit",
                                      maxiter = 50, time_limit = 30.0, run_id = "t12c", lim2...)
                lr = q1("SELECT referee_time_limit AS t, referee_solve_limit AS s, " *
                        "referee_complete AS c FROM referee WHERE config_hash = '$hp'")
                @test o12.status == :done && o12.report.time_limit == 10.0 &&
                      o12.report.solve_limit == 2.0 && lr.t == fill(10.0, 4) &&
                      lr.s == fill(2.0, 4) && lr.c == fill(1, 4) &&
                      is_complete(db, hp, p.name, p.n, "x0"; lim2...) && !done(hp)
                # A driver that throws: the run is recorded with the flag :error at the start,
                # with its message, its elapsed time and the endpoints there, and the referee
                # judges the start. It counts as done.
                boom = MethodSpec("boom", "0.0.1", (a = 1,), 1e-8, false,
                                  (q, x0; kw...) -> error("injected failure"))
                ob = go(boom, "t13")
                fl0, fu0 = endpoints(p, p.x0)
                @test ob.status == :error && occursin("injected failure", ob.error) &&
                      ob.result.flag == :error && ob.result.x == p.x0 &&
                      ob.result.f_lower == fl0 && ob.result.f_upper == fu0 &&
                      ob.result.cpu_time >= 0 && ob.report.df_lower == 0 &&
                      ob.report.df_upper == 0
                rb = q1("SELECT flag, error_msg FROM results WHERE config_hash = '$(ob.hash)'")
                @test rb.flag == ["error"] && occursin("injected failure", rb.error_msg[1]) &&
                      done(ob.hash) && go(boom, "t14").status == :skipped
                # A referee that throws (here ‖∇m(x⁰)‖ overflows): the run is recorded with the
                # messages and no referee rows, and runs again on resume.
                big = IntervalCoefficientProblem("large_start_gradient", 2, 1,
                    x -> 1.3e308 * x[1] + 1.3e308 * x[2], x -> [1.3e308, 1.3e308],
                    x -> [1.0], x -> zeros(1, 2), [0.0], [1.0], [0.0, 0.0])
                big_done(h) = is_complete(db, h, big.name, big.n, "x0")
                bigrows(h, t) = q1("SELECT COUNT(*) AS c FROM $t WHERE config_hash = '$h' " *
                                   "AND problem = '$(big.name)'").c[1]
                o1 = go(boom, "t15"; q = big)
                @test o1.status == :referee_error && o1.report === nothing &&
                      occursin("injected failure", o1.error) && occursin("referee: ", o1.error)
                @test bigrows(o1.hash, "results") == 1 && bigrows(o1.hash, "referee") == 0 &&
                      !big_done(o1.hash) && go(boom, "t16"; q = big).status == :referee_error
                o2 = go(gh, "t17"; q = big)
                @test o2.status == :referee_error && startswith(o2.error, "referee: ") &&
                      o2.result.flag == :numerical_failure && !big_done(o2.hash)
                # A hash stored with another text is refused.
                ensure_config!(db, "feedfacecafe", "m", "1", (a = 1,), 1e-8, 10, "text-1")
                @test ensure_config!(db, "feedfacecafe", "m", "1", (a = 1,), 1e-8, 10,
                                     "text-1") === nothing
                @test_throws ErrorException ensure_config!(db, "feedfacecafe", "m", "1",
                                                           (a = 1,), 1e-8, 10, "text-2")
                # Overlapping callers. The driver of the outer call records the same
                # key on a second connection, with another B, start and κ, before it returns.
                # The write of the outer call checks the inputs again and is refused, and the
                # inner result keeps its own report. With force, the outer call replaces both.
                db2 = open_db(joinpath(dir, "harness.db"))
                try
                    rref, ncall = Ref{MethodSpec}(), Ref(0)
                    rref[] = MethodSpec("racer", "0.0.1", (a = 1,), 1e-8, false,
                        (q, x0; kw...) -> begin
                            ncall[] += 1
                            ncall[] == 1 && run_and_record!(db2, rref[], q, x0 .+ 1.0, "x0";
                                B = 2.0, B_rule = "unit", maxiter = 50, time_limit = 30.0,
                                run_id = "inner", kappa = 2.0)
                            make_result(converged = false, iterations = 0, f_evals = 0,
                                        cpu_time = 0.0, x = Vector{Float64}(x0), flag = :stub)
                        end)
                    @test_throws ArgumentError go(rref[], "outer")
                    hr = config_identity(rref[]; maxiter = 50, time_limit = 30.0,
                                         B_rule = "unit").hash
                    stored() = q1("SELECT run_id, B FROM results WHERE config_hash = '$hr'")
                    @test ncall[] == 2 && stored().run_id == ["inner"] && stored().B == [2.0] &&
                          done(hr; kappa = 2.0)
                    @test go(rref[], "outer2"; force = true).status == :done &&
                          stored().run_id == ["outer2"] && stored().B == [1.0] && done(hr) &&
                          !done(hr; kappa = 2.0)
                finally
                    IntervalDStat.DBInterface.close!(db2)
                end
            finally
                IntervalDStat.DBInterface.close!(db)
            end
        end
        # The warm-up: every method on every instance given, here a sparse ranking instance. A
        # warm-up run that throws is skipped and counted.
        @test warmup!() == 0
        dw, _ = synthetic_pairs(N = 12, cluster_size = 4, seed = 3)
        rk = (problem = ranking_problem(dw; κ = 1.0), B = ranking_curvature_bound(dw; κ = 1.0),
              kappa = 1.0)
        boomw = MethodSpec("boom", "0.0.1", (a = 1,), 1e-8, false,
                           (q, x0; kw...) -> error("injected failure"))
        @test warmup!([specs[1], boomw], [rk]) == 1
        # With io, one line per run: the two times, or the error.
        wbuf = IOBuffer()
        @test warmup!([specs[1], boomw], [rk]; io = wbuf) == 1
        wl = split(String(take!(wbuf)), '\n'; keepempty = false)
        @test length(wl) == 2 && occursin("method", wl[1]) && occursin("referee", wl[1]) &&
              occursin("threw: injected failure", wl[2])
    end

    # ── Protocol 2: solver-independent stops, rises of f₊, the residual along a run ─────────────
    @testset "Stops without solver error" begin
        # A smooth pair whose least slope norm, 5·10⁻⁸, is below HiGHS's tolerance: a = (0, 5·10⁻⁸)
        # and s = (1, 0). β* = 0 and d = −a, exactly. With s = 0, d = −a as well. With a and s
        # parallel, β* is clipped: a = (3, 0), s = (1, 0) gives β* = −1 and d = −(2, 0).
        st, dh, e, pp, pm, vh = IntervalDStat._sc_smooth([0.0, 5e-8], [1.0, 0.0])
        @test st == :closed && ldexp.(dh, e) == [0.0, -5e-8] && ldexp(vh, e) ≈ 5e-8 &&
              ldexp(pp, 2e) ≈ -25e-16 && ldexp(pm, 2e) ≈ -25e-16
        @test ldexp.(IntervalDStat._sc_smooth([1.0, 2.0], [0.0, 0.0])[2:3]...) == [-1.0, -2.0]
        @test ldexp.(IntervalDStat._sc_smooth([3.0, 0.0], [1.0, 0.0])[2:3]...) == [-2.0, 0.0]
        @test IntervalDStat._sc_smooth([0.0], [1.0])[1] == :zero

        # One active kink, g = e₂, with a = (5·10⁻⁸, 0), s = (0, 1), q = e₂. In the cell σ = 1,
        # c_± = a ± (0, 2), and the least-norm point is a itself, so ‖d_σ‖ = 5·10⁻⁸. The stopping
        # norm from the multipliers does not fall below it, whatever HiGHS returns for d.
        G1, Gt1 = [0.0 1.0], reshape([0.0, 1.0], 2, 1)
        st, dh, e, _, _, vh = IntervalDStat._sc_cell([5e-8, 2.0], [5e-8, -2.0], G1, Gt1, [1.0], Inf)
        @test st == :ok && ldexp(vh, e) >= 5e-8 * (1 - 1e-12)

        # The step of a cell is the solver's direction, which lies in the cell. The point rebuilt
        # from the multipliers need not: with c_± = (ε, 1) and the cell d₁ ≥ 0, the weights that
        # leave ν = 0 give (−ε, −1).
        for ε in (0.5, 1e-3, 1e-6, 3e-8)
            c = [ε, 1.0]
            st, dh, e, _, _, _ = IntervalDStat._sc_cell(c, copy(c), [1.0 0.0],
                                                        reshape([1.0, 0.0], 2, 1), [1.0], Inf)
            d = ldexp.(dh, e)
            @test st == :ok && d[1] >= -1e-9 && isapprox(d, [0.0, -1.0]; atol = 1e-6)
        end

        # The unit of the prox-linear step changes the scaling only. d + 2|t + d| + d²/2 has its
        # minimizer at the kink d = −t, since the slopes there are −1 − t and 3 − t.
        for t in (1e-4, 1e-6), unit in (2.0^-14, 2.0^-21)
            d, st, _, _ = prox_linear_step([1.0], [t], ones(1, 1), [2.0], 1.0, 1.0; unit = unit)
            @test st == :ok && isapprox(d[1], -t; atol = 2e-7)
        end

        # h = 10⁻⁷x + x²/2 with a constant radius, from x⁰ = 0 with N = 1 by the scale of a second
        # variable: the gradient at the start is (10⁻⁷, 1). Prox-linear solves no QP and reaches
        # the minimizer (−10⁻⁷, −1) in one step, and stops there with the value 0.
        ps = IntervalCoefficientProblem("smooth_2d", 2, 1, x -> 1e-7 * x[1] + x[2] + dot(x, x) / 2,
                                        x -> [1e-7, 1.0] .+ x, x -> [1.0], x -> zeros(1, 2), [0.0],
                                        [1.0], [0.0, 0.0])
        rs = prox_linear(ps, [0.0, 0.0]; B = 1.0)
        @test rs.flag == :passed && rs.iterations == 1 && rs.qp_calls == 0 &&
              rs.x == [-1e-7, -1.0] && rs.stop_value <= 1e-14
        rc = sign_cell_descent(ps, [0.0, 0.0]; B = 1.0)
        @test rc.flag == :passed && rc.qp_calls == 0 && isapprox(rc.x, [-1e-7, -1.0]; atol = 1e-15)

        # The closed form is used only when no kink is crossed. φ = x − 1, r = 1, a = −3, B = 1,
        # at 0: the step that keeps the sign is d = 3 + 1 = 4, beyond the kink, so the QP is
        # solved, with the minimizer d = 2 of −3d + |d − 1| + d²/2. With a = 1/2, d = 1/2 crosses
        # nothing. A kink at b = 0 is never closed.
        cnt = RRCounters()
        d1, s1, _, _ = prox_linear_step([-3.0], [-1.0], ones(1, 1), [1.0], 1.0, 1.0; counter = cnt)
        @test s1 == :ok && cnt.qp >= 1 && isapprox(d1, [2.0]; atol = 1e-6)
        cnt = RRCounters()
        d2, s2, v2, r2 = prox_linear_step([0.5], [-1.0], ones(1, 1), [1.0], 1.0, 1.0;
                                          scale = 1.0, counter = cnt)
        @test s2 == :ok && cnt.qp == 0 && d2 == [0.5] && v2 ≈ 0.5 && r2 == v2
        cnt = RRCounters()
        d3, s3, v3, r3 = prox_linear_step([0.5], [0.0], ones(1, 1), [1.0], 1.0, 1.0;
                                          scale = 1.0, counter = cnt)
        @test s3 == :ok && cnt.qp >= 1 && abs(d3[1]) < 1e-6 && r3 < 1e-6

        # The known-zero control. On the toy ranking problem (optimum at a kink for γ = 1, where
        # three dependent kinks are active, and at a smooth point for γ = 1/2) the methods stop at
        # the tolerance 10⁻⁸ of the experiments, and the common check confirms every stop at
        # level 10⁻⁶. HiGHS alone returns a zero step here at a residual of 3.7·10⁻⁶.
        dt = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        qt, Bt = ranking_problem(dt; κ = 0.5), ranking_curvature_bound(dt; κ = 0.5)
        for s in method_specs()
            s.name in ("prox_linear", "weighted_sum", "sign_cell") || continue
            rt = run_method(s, qt, [1.0, -1.0, 0.5]; B = Bt, maxiter = 1000, time_limit = 60.0)
            lv = referee(qt, [1.0, -1.0, 0.5], rt; B = Bt).levels[2]
            @test rt.flag == :passed && lv.eps == 1e-6 && lv.passed
        end

        # The policy counts the fallback solver apart.
        cnt = RRCounters()
        IntervalDStat._count_qp!(cnt, "qpasm")
        IntervalDStat._count_qp!(cnt, "hipo")
        @test cnt.qp == 2 && cnt.hipo == 1
    end

    # ρ₊ is a minimum over the feasible multipliers, so it never exceeds the residual of a known
    # feasible point. HiGHS alone stops too early near the tolerance: without the refinement of
    # `_min_residual` the check gives 4.5·10⁻⁶ on the first two problems, for a minimum below
    # 7·10⁻⁹.
    @testset "Residual near the tolerance" begin
        # A feasible point of the problem of ρ₊ by least squares in (γ, u), with γ free or γ = 1,
        # where its solution is feasible. Inf otherwise.
        function feasible(pd)
            M = hcat(pd.s, pd.Q)
            y = -pinv(M) * pd.a
            v = 0 <= y[1] <= 1 && maximum(abs, y[2:end]; init = 0.0) <= y[1] ?
                norm(pd.a .+ M * y) : Inf
            c = pd.a .+ pd.s
            u = -pinv(pd.Q) * c
            return min(v, maximum(abs, u; init = 0.0) <= 1 ? norm(c .+ pd.Q * u) : Inf)
        end
        sp = synthetic_problem(n = 50, K = 150, nA = 50, rank_A = 50, gamma = 0.5, curvature = 1.0,
                               mu0 = 1.0, nonconvex = false, seed = 101)
        for σ in (1, -1)
            x0 = sp.plant.x .+ σ .* sp.plant.dir
            r = prox_linear(sp.problem, x0; B = sp.B, time_limit = 60.0)
            lv = referee(sp.problem, x0, r; B = sp.B).levels[2]
            pd = point_data(sp.problem, r.x; ε = 1e-6, B = sp.B)
            N = norm(model_data(sp.problem, x0)[1])
            @test r.flag == :passed && lv.eps == 1e-6 && lv.passed
            @test isfinite(feasible(pd)) && rho_plus(pd)[1] <= feasible(pd) * (1 + 1e-6) + 1e-14 * N
        end
        # Where HiGHS already had the minimum, the refinement changes nothing beyond rounding.
        sk = synthetic_problem(n = 10, K = 10, nA = 10, rank_A = 5, gamma = 0.5, curvature = 0.0,
                               mu0 = 1.0, nonconvex = false, seed = 101)
        x0 = sk.plant.x .+ sk.plant.null_dir
        r = radius_repair(sk.problem, x0; B = sk.B, time_limit = 60.0)
        pd = point_data(sk.problem, r.x; ε = 1e-6, B = sk.B)
        v, st = rho_plus(pd)
        @test st == :ok && isapprox(v, feasible(pd); rtol = 1e-6)

        # A planted minimum: a = −(s + 0.3 q) + δ e₃ with s = e₁, q = e₂, so ρ₊ = δ at γ = 1 and
        # u = 0.3. With t free in [−1, 1] and |u| ≤ 1 the Clarke residual is δ as well.
        for δ in (1e-5, 1e-7, 1e-9, 1e-11)
            pd = PointData([-1.0, -0.3, δ], [1.0, 0.0, 0.0], reshape([0.0, 1.0, 0.0], 3, 1), [1])
            @test rho_plus(pd)[1] ≈ δ rtol = 1e-2
            @test clarke_residual(pd)[1] ≈ δ rtol = 1e-2
        end
        # A deadline that has passed still starts no solve.
        cnt = RRCounters()
        pd = PointData([-1.0, -0.3, 1e-9], [1.0, 0.0, 0.0], reshape([0.0, 1.0, 0.0], 3, 1), [1])
        @test rho_plus(pd; deadline = 0.0, counter = cnt)[2] == :no_time && cnt.qp == 0
    end

    @testset "Rises of f₊ and checkpoints" begin
        # The weighted sum can raise f₊: h = −3x/4 + x²/2, w = |1 + x|, from 0 with B = 1. The
        # exact step for m + w/2 is 1/4. f₊ rises from 1 to 35/32, and f₋ falls from −1 to −45/32.
        pw = IntervalCoefficientProblem("rise_upper", 1, 1, x -> -0.75x[1] + x[1]^2 / 2,
                                        x -> [-0.75 + x[1]], x -> [1 + x[1]], x -> ones(1, 1),
                                        [0.0], [1.0], [0.0])
        ws = method_specs()[3]
        res = run_method(ws, pw, [0.0]; B = 1.0, maxiter = 10, time_limit = 30.0)
        rep = referee(pw, [0.0], res; B = 1.0)
        @test res.x == [0.25] && rep.rise_upper_step ≈ 3 / 32 && rep.rise_upper_start ≈ 3 / 32 &&
              rep.rise_lower_step == 0 && rep.rise_lower_start == 0

        @test checkpoint_iterates(0) == [0] && checkpoint_iterates(3) == 0:3 &&
              checkpoint_iterates(64) == 0:64 && checkpoint_iterates(65) == 0:65 &&
              checkpoint_iterates(300) == [0:64; 128; 256; 300] &&
              checkpoint_iterates(128) == [0:64; 128]
        # One row per iterate and level. The last agrees with the referee at the final point, the
        # times increase, and at the start the residual is 1/4: ∇m = −3/4, ∇w = 1, N = 3/4 and
        # ρ₊ = 0 at β = 3/4, so the start passes, as f₋ and f₊ have slopes of opposite signs.
        cps = checkpoints(pw, [0.0], res; B = 1.0)
        @test [(c.k, c.eps) for c in cps] == [(k, ε) for k in 0:1 for ε in CHECKPOINT_LEVELS]
        @test all(c -> c.status == :ok && c.passed, cps) && cps[1].elapsed == 0 &&
              cps[end].elapsed > 0
        sp = synthetic_problem(; n = 3, K = 6, nA = 4, rank_A = 2, seed = 7)
        x0 = sp.plant.x .+ sp.plant.dir
        r = run_method(method_specs()[2], sp.problem, x0; B = sp.B, maxiter = 30, time_limit = 30.0)
        c = checkpoints(sp.problem, x0, r; B = sp.B)
        L = referee(sp.problem, x0, r; B = sp.B).levels
        for (row, lev) in zip(c[end-1:end], L[1:2])
            @test row.k == r.iterations && row.nactive == lev.nactive && row.passed == lev.passed &&
                  isapprox(row.residual, min(lev.rho_plus, lev.rho_minus); rtol = 1e-6, atol = 1e-9)
        end
        # No time left: every solve is refused, and ρ₋ alone remains. An untracked run is refused.
        c0 = checkpoints(sp.problem, x0, r; B = sp.B, time_limit = 0.0)
        @test all(q -> q.status in (:ok, :no_time), c0) && length(c0) == length(c)
        u = prox_linear(sp.problem, x0; B = sp.B, maxiter = 2)
        @test_throws ArgumentError checkpoints(sp.problem, x0, u; B = sp.B)

        # The harness stores the checkpoints and the planted point, and a run without all its
        # checkpoint rows is not complete.
        mktempdir() do dir
            db = open_db(joinpath(dir, "cp.db"))
            try
                q1(sql) = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db, sql))
                go(id) = run_and_record!(db, ws, sp.problem, x0, "x0"; B = sp.B, B_rule = "unit",
                                         maxiter = 20, time_limit = 30.0, run_id = id,
                                         xstar = sp.plant.x)
                o = go("a")
                row = q1("SELECT * FROM results")
                n = q1("SELECT COUNT(*) AS c FROM checkpoints").c[1]
                @test o.status == :done && row.protocol == [PROTOCOL_VERSION] &&
                      row.n_checkpoints == [n] &&
                      n == 2 * length(checkpoint_iterates(o.result.iterations))
                fs = endpoints(sp.problem, sp.plant.x)
                @test row.dist_start[1] ≈ norm(x0 .- sp.plant.x) &&
                      row.dist_final[1] ≈ norm(o.result.x .- sp.plant.x) &&
                      row.dist_min[1] <= min(row.dist_start[1], row.dist_final[1]) &&
                      row.f_lower_star[1] ≈ fs[1] && row.f_upper_star[1] ≈ fs[2] &&
                      row.qp_fallbacks == [o.result.qp_fallbacks]
                @test go("b").status == :skipped
                @test export_checkpoints_csv(db, joinpath(dir, "cp.csv")) == n
                IntervalDStat.DBInterface.execute(db, "DELETE FROM checkpoints WHERE k = 0")
                @test go("c").status == :done && go("d").status == :skipped
                @test_throws DimensionMismatch run_and_record!(db, ws, sp.problem, x0, "x0";
                    B = sp.B, B_rule = "unit", maxiter = 20, time_limit = 30.0, run_id = "e",
                    xstar = [0.0])
            finally
                close(db)
            end
        end

        # A run stored without its planted point, or with another one, is not complete.
        mktempdir() do dir
            db = open_db(joinpath(dir, "plant.db"))
            try
                go(xs) = run_and_record!(db, ws, sp.problem, x0, "x0"; B = sp.B, B_rule = "unit",
                                         maxiter = 3, time_limit = 30.0, run_id = "p", xstar = xs)
                @test go(nothing).status == :done && go(nothing).status == :skipped
                @test go(sp.plant.x).status == :done && go(sp.plant.x).status == :skipped
                @test go(sp.plant.x .+ 1).status == :done && go(sp.plant.x .+ 1).status == :skipped
                @test_throws ArgumentError go(fill(NaN, 3))

                # f± = h ± 1 with strict local minima at (1, 0) and (−1, 0). Both are at distance √2
                # from the start (0, 1) and have the endpoints [−1, 1], so only the point itself
                # tells them apart. One step moves towards (−1, 0).
                h(x) = (x[1]^2 - 1)^2 / 4 + x[2]^2 / 2 + x[2]^4 / 4 + x[1] * x[2]^2 / 4
                ∇h(x) = [x[1] * (x[1]^2 - 1) + x[2]^2 / 4, x[2] + x[2]^3 + x[1] * x[2] / 2]
                two = IntervalCoefficientProblem("two_minima", 2, 1, h, ∇h, x -> ones(1),
                                                 x -> zeros(1, 2), zeros(1), ones(1), [0.0, 1.0])
                go2(xs) = run_and_record!(db, ws, two, two.x0, "x0"; B = 100.0, B_rule = "unit",
                                          maxiter = 1, time_limit = 30.0, run_id = "q", xstar = xs)
                stored() = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db, """
                    SELECT dist_start, f_lower_star, f_upper_star, dist_final FROM results
                    WHERE problem = 'two_minima'"""))
                @test go2([1.0, 0.0]).status == :done && go2([1.0, 0.0]).status == :skipped
                a = stored()
                @test go2([-1.0, 0.0]).status == :done && go2([-1.0, 0.0]).status == :skipped
                b = stored()
                @test a[:, 1:3] == b[:, 1:3] && b.dist_final[1] < a.dist_final[1]
            finally
                close(db)
            end
        end
    end

    @testset "Outcome tables" begin
        # The rises: a relative threshold, and nothing for a missing or a non-finite value.
        @test rose(2e-9, 0.0) && !rose(1e-9, 0.0) && rose(1.1e-6, -999.0) && !rose(0.9e-6, 999.0) &&
              !rose(missing, 0.0) && !rose(NaN, 0.0)
        row(; kw...) = merge((passed = 0, rho_minus = 1.0, rho_plus = 1e-9,
                              rho_plus_status = "ok"), NamedTuple(kw))
        @test final_residual(row()) == 1e-9 && ismissing(final_residual(nothing)) &&
              final_residual(row(rho_plus_status = "time_limit")) == 1.0 &&
              ismissing(final_residual(row(rho_minus = missing, rho_plus = missing)))
        # No verdict: no row, or no pass while ρ₊ was not computed. A pass by ρ₋ is a verdict.
        @test unassessed(nothing) && unassessed(row(rho_plus_status = "time_limit")) &&
              !unassessed(row()) && !unassessed(row(passed = 1, rho_plus_status = "time_limit"))

        # Two methods on the problem where the weighted sum raises f₊ by 3/32 and lowers f₋: it
        # stops at 1/4. Radius repair raises neither endpoint. A run that is not stored, and one
        # stored with another B, are left out.
        pw = IntervalCoefficientProblem("rise_upper", 1, 1, x -> -0.75x[1] + x[1]^2 / 2,
                                        x -> [-0.75 + x[1]], x -> [1 + x[1]], x -> ones(1, 1),
                                        [0.0], [1.0], [0.0])
        mktempdir() do dir
            db = open_db(joinpath(dir, "out.db"))
            try
                rows = []
                for s in (method_specs()[1], method_specs()[3])
                    o = run_and_record!(db, s, pw, [0.0], "x0"; B = 1.0, B_rule = "unit",
                                        maxiter = 50, time_limit = 30.0, run_id = "o")
                    @test o.status == :done
                    run = (hash = o.hash, problem = pw, init = "x0", x0 = [0.0], B = 1.0)
                    push!(rows, (label = "toy", method = s.name,
                                 runs = [run, merge(run, (init = "x1",)), merge(run, (B = 2.0,))]))
                end
                push!(rows, (label = "empty", method = "none", runs = []))
                io = IOBuffer()
                t = outcome_table(db, io, rows)
                rr, ws1 = t.table
                @test length(t.table) == 2 && rr.N == 1 && ws1.N == 1
                @test ws1.rise_upper == 1 && ws1.max_upper ≈ 3 / 32 && ws1.rise_lower == 0
                @test rr.rise_upper == 0 && rr.rise_lower == 0
                @test ws1.ref6 == 1 && ws1.unassessed == 0 && ws1.below == [1, 1, 1] &&
                      ws1.attained == [1, 1, 1] && all(isfinite, ws1.attain_time)
                M = t.flags[("weighted_sum", "passed")]
                @test sum(M; dims = 2) == reshape([1, 1], 2, 1) && M[2, 1] == 1
                s = String(take!(io))
                @test occursin("rise+", s) && occursin("weighted_sum", s) && !occursin("empty", s)
            finally
                close(db)
            end
        end
    end

    # s10: random first-order data at endpoint-Clarke-critical points (stat_tests.jl).
    @testset "Stationarity data (s10)" begin
        # The data: rank Q = ρ exactly, no q_k = 0, |t| and |u_k| < 1, s = 0 when σ = 0, and
        # a = −(t s + Q u) exactly, checked in rational arithmetic. So the Clarke residual
        # vanishes up to the QP tolerance.
        R(x) = Rational{BigInt}.(x)
        for (n, m, ρ, σ) in ((2, 1, 1, 1.0), (3, 5, 2, 0.25), (5, 4, 4, 4.0), (10, 12, 3, 1.0),
                             (4, 8, 1, 0.0))
            d = clarke_critical_data(; n = n, m = m, rank = ρ, s_scale = σ, seed = 5)
            pd, info = d.data, d.info
            @test size(pd.Q) == (n, m) && pd.active == 1:m && rank(pd.Q) == ρ &&
                  all(q -> any(!iszero, q), eachcol(pd.Q))
            @test abs(info.t) < 1 && all(x -> abs(x) < 1, info.u) && (σ > 0 || all(iszero, pd.s))
            @test R(pd.a) == -(R(info.t) .* R(pd.s) .+ R(pd.Q) * R(info.u))
            @test clarke_residual(pd)[1] <= 1e-6 * max(1, norm(pd.a))
            @test info.version == STAT_TESTS_VERSION && length(info.hash) == 10
        end
        # The same arguments give the same data. A change of σ alone keeps every draw, so only s
        # and a change: the cells of study A are paired across σ.
        d1 = clarke_critical_data(; n = 5, m = 4, rank = 2, s_scale = 1.0, seed = 9)
        d2 = clarke_critical_data(; n = 5, m = 4, rank = 2, s_scale = 1.0, seed = 9)
        d4 = clarke_critical_data(; n = 5, m = 4, rank = 2, s_scale = 4.0, seed = 9)
        @test d1.data.a == d2.data.a && d1.info.hash == d2.info.hash
        @test d4.data.Q == d1.data.Q && d4.data.s == 4 .* d1.data.s && d4.info.t == d1.info.t &&
              d4.info.u == d1.info.u && d4.info.hash != d1.info.hash
        @test clarke_critical_data(; n = 5, m = 4, rank = 2, seed = 10).info.hash != d1.info.hash
        # s in range(Q): the same Q as the free draw of the same seed, s ≠ 0 in
        # range(Q), a still exact, and the draws paired across σ within the mode. t and u are
        # not shared between the modes.
        for (n, m, ρ) in ((5, 4, 2), (20, 12, 6), (3, 1, 1))
            df_ = clarke_critical_data(; n = n, m = m, rank = ρ, s_scale = 1.0, seed = 7)
            dr = clarke_critical_data(; n = n, m = m, rank = ρ, s_scale = 1.0, s_in_range = true,
                                      seed = 7)
            dr4 = clarke_critical_data(; n = n, m = m, rank = ρ, s_scale = 4.0,
                                       s_in_range = true, seed = 7)
            @test dr.data.Q == df_.data.Q && dr.info.s_in_range && !df_.info.s_in_range
            @test any(!iszero, dr.data.s) && rank(hcat(dr.data.Q, dr.data.s)) == ρ
            @test R(dr.data.a) == -(R(dr.info.t) .* R(dr.data.s) .+ R(dr.data.Q) * R(dr.info.u))
            @test dr4.data.s == 4 .* dr.data.s && dr4.info.u == dr.info.u
        end
        @test_throws ArgumentError clarke_critical_data(; n = 2, m = 3, rank = 3)
        @test_throws ArgumentError clarke_critical_data(; n = 2, m = 0)
        @test_throws ArgumentError clarke_critical_data(; n = 2, m = 2, s_scale = 0.1)
        @test_throws ArgumentError clarke_critical_data(; n = 2, m = 2, s_scale = 2048.0)
        @test_throws ArgumentError clarke_critical_data(; n = 2, m = 2, seed = -1)
        # The control of part (b) of the theorem on Clarke criticality (Section 3): with s = 0,
        # a = −Q u and |u_k| ≤ 7/8, so every d with aᵀd = −1 has Σ|q_kᵀd| ≥ 8/7. Every instance
        # is LU d-stationary, with margin ≥ 8/7.
        for seed in 1:10
            lt = lp_test(clarke_critical_data(; n = 4, m = 6, rank = 2, s_scale = 0.0,
                                              seed = seed).data)
            @test lt.stationary && lt.margin >= 8 / 7 - 1e-7
        end
        # The LP test of LU d-stationarity (Section 4.1) against the sign-cell reference, and
        # some false Clarke certificates.
        nfalse = 0
        for seed in 1:20
            r = stat_test(clarke_critical_data(; n = 3, m = 4, rank = 2, s_scale = 1.0,
                                               seed = seed).data)
            @test r.clarke_status == :ok && r.lp_status == :ok && r.cell_status == :ok &&
                  r.cell_done == 16 && r.decision >= 0 && r.cell_decision == r.decision
            # Times by `time_ns`: every measured check takes a positive time.
            @test r.clarke_time > 0 && r.cell_time > 0 && (r.lp_case != :lp || r.lp_time > 0)
            nfalse += r.decision == 0
        end
        @test nfalse > 0
        # The two inputs with exact η = 1, LU d-stationary, which the floating-point
        # ratios put just below 1. The decision is exact, and agrees with the sign cells.
        for (n, seed) in ((5, 10002), (20, 10029))
            r = stat_test(clarke_critical_data(; n = n, m = 4, rank = 1, s_scale = 4.0,
                                               s_in_range = true, seed = seed).data)
            @test r.lp_case == :collinear && r.margin < 1 && r.decision == 1 &&
                  r.decision_basis == :exact && r.cell_decision == 1
        end
        # An example: η = 56/43, 8/13 and −8/11 at σ = 1/4, 1 and 4, exactly.
        for (σ, η) in ((0.25, 56 // 43), (1.0, 8 // 13), (4.0, -8 // 11))
            d = clarke_critical_data(; n = 2, m = 1, rank = 1, s_scale = σ, s_in_range = true,
                                     seed = 10002)
            @test IntervalDStat._exact_eta(d.data) == η
            r = stat_test(d.data)
            @test r.decision == Int(abs(η) >= 1) && r.decision_basis == :exact &&
                  r.cell_decision == r.decision
        end
        # Exact collinearity that the floating-point check can miss, since the ratios
        # are not dyadic. The four quick inputs are decided exactly whatever the case of the
        # floating-point test, and agree with the sign cells.
        for (n, m, σ, seed, η) in ((2, 1, 0.25, 10008, 72 // 49), (2, 4, 0.25, 10004, 488 // 49),
                                   (5, 2, 1.0, 10006, 40 // 47), (5, 4, 0.25, 10003, 536 // 239))
            d = clarke_critical_data(; n = n, m = m, rank = 1, s_scale = σ, s_in_range = true,
                                     seed = seed)
            @test IntervalDStat._exact_eta(d.data) == η
            r = stat_test(d.data)
            @test r.decision == Int(abs(η) >= 1) && r.decision_basis == :exact &&
                  r.cell_decision == r.decision
        end
        # The input at σ = 16: η = −8/7, so LU d-stationary, which the LP branch decided 0. And
        # the dispatch itself: these exact collinear data with the label :lp and margin 0.
        d16 = clarke_critical_data(; n = 2, m = 1, rank = 1, s_scale = 16.0, s_in_range = true,
                                   seed = 10008)
        @test IntervalDStat._exact_eta(d16.data) == -8 // 7
        r16 = stat_test(d16.data)
        @test r16.decision == 1 && r16.decision_basis == :exact && r16.cell_decision == 1
        @test IntervalDStat._decide(d16.data, LPTestResult(:lp, -8 / 7, 0.0, false, :ok)) ==
              (1, :exact)
        # Cases (i) and invalid data are read from the data, before any rational conversion.
        nolp = LPTestResult(:lp, NaN, NaN, false, :invalid)
        @test IntervalDStat._decide(PointData(zeros(2), [0.0, 1.0], zeros(2, 0), Int[]), nolp) ==
              (1, :exact)
        @test IntervalDStat._decide(PointData([NaN, 0.0], [0.0, 1.0], zeros(2, 0), Int[]),
                                    nolp) == (-1, :failed)
        # The rules of the decision: no exact η off the span of a, a tie in case (iii) undecided,
        # and a failed LP undecided.
        @test IntervalDStat._exact_eta(PointData([1.0, 0.0], [0.0, 1.0], zeros(2, 0), Int[])) ===
              nothing
        pdl = PointData([1.0, 0.0], [0.0, 1.0], zeros(2, 0), Int[])
        dec(case, v, st) = IntervalDStat._decide(pdl, LPTestResult(case, v, max(v, 0.0),
                                                                   v >= 1, st))
        @test dec(:lp, 1 - 1e-12, :ok) == (-1, :tie) && dec(:lp, 1 + 1e-12, :ok) == (-1, :tie) &&
              dec(:lp, 0.5, :ok) == (0, :lp) && dec(:lp, 2.0, :ok) == (1, :lp) &&
              dec(:lp, -Inf, :ok) == (0, :lp) && dec(:lp, NaN, :time_limit) == (-1, :failed)
        @test dec(:collinear, 1.0, :ok) == (-1, :inexact)
        rs = stat_test(d1.data; cells = false)
        @test rs.cell_status == :skipped && rs.cell_decision == -1 && rs.cell_done == 0 &&
              isnan(rs.cell_time) && rs.lp_time >= 0
        @test_throws ArgumentError stat_test(d1.data; cell_time = 0.0)
        # The table: insert, done, replace, export, and a row without a column refused.
        mktempdir() do dir
            db = open_db(joinpath(dir, "s10.db"))
            try
                d = clarke_critical_data(; n = 3, m = 2, rank = 1, s_scale = 0.25, seed = 3)
                r = stat_test(d.data)
                row = merge((version = STAT_TESTS_VERSION, study = "A", n = 3, m = 2,
                             rank_q = 1, s_scale = 0.25, s_mode = "free", seed = 3,
                             data_hash = d.info.hash, norm_a = norm(d.data.a),
                             s_ratio = d.info.s_ratio), r, (cell_limit = 30.0, run_id = "t"))
                done(st; mode = "free") = stat_test_done(db, STAT_TESTS_VERSION, st, 3, 2, 1,
                                                         0.25, mode, 3)
                @test !done("A") && insert_stat_tests!(db, [row]) == 1 && done("A") &&
                      !done("B") && !done("A"; mode = "range")
                insert_stat_tests!(db, [row])
                q = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db,
                        "SELECT * FROM stat_tests"))
                @test size(q, 1) == 1 && q.lp_status == [string(r.lp_status)] &&
                      q.lp_stationary == [Int(r.lp_stationary)] && q.data_hash == [d.info.hash] &&
                      q.decision == [r.decision] && q.decision_basis == [string(r.decision_basis)]
                path = joinpath(dir, "s10.csv")
                @test export_stat_tests_csv(db, path) == 1
                @test all(c -> c in split(readline(path), ","), IntervalDStat.STAT_COLUMNS)
                @test_throws Exception insert_stat_tests!(db,
                                                          [Base.structdiff(row, (run_id = 0,))])
                @test size(IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db,
                        "SELECT * FROM stat_tests")), 1) == 1
            finally
                IntervalDStat.DBInterface.close!(db)
            end
        end
    end

    # ── s20: the example of Section 1 on the Mondal–Ghosh method, the iterates, the paths ───────
    @testset "Illustrations (s20)" begin
        p = get_problem("mondal_ghosh_2d")
        a, b, J = model_data(p, zeros(2))
        @test a == [1.0, 0.0] && b == [1.0] && J == [1.0 1.0] &&
              endpoints(p, zeros(2)) == (-1.0, 1.0)
        for t in (1e-1, 1e-2, 1e-3)                    # d = (−1, 1) lowers both endpoints
            fl, fu = endpoints(p, [-t, t])
            @test fl < -1 && fu < 1
        end
        # The bound behind B = 4: e^{x₁+x₂} ≤ 3/2 wherever f₊ ≤ f₊(0) = 1.
        rng = MersenneTwister(20)
        inL0 = filter(x -> endpoints(p, x)[2] <= 1, [6 .* rand(rng, 2) .- 3 for _ in 1:10_000])
        @test length(inL0) > 100 && all(x -> exp(x[1] + x[2]) <= 1.5, inL0)
        specs = Dict(s.name => s for s in method_specs())
        solve(name, q, x0, B) = run_method(specs[name], q, x0; B = B, maxiter = 100,
                                           time_limit = 30.0)
        # The Mondal–Ghosh method stops at 0. Radius repair moves, lowering both endpoints at
        # every step.
        rg = solve("gh_steepest", p, zeros(2), 4.0)
        @test rg.flag == :passed && rg.iterations == 0
        rr = solve("radius_repair", p, zeros(2), 4.0)
        fls = [-1.0; [h.f_lower for h in rr.history]]
        fus = [1.0; [h.f_upper for h in rr.history]]
        @test rr.iterations > 0 && all(diff(fls) .<= 0) && all(diff(fus) .<= 0) && fus[end] < 1
        # Every driver records its iterate at every step, with the endpoints recorded there.
        for s in method_specs()
            r = solve(s.name, p, [1.0, -2.0], 4.0)
            @test r.iterations >= 1 && length(r.history) == r.iterations &&
                  all(h -> length(h.x) == 2 && endpoints(p, h.x) == (h.f_lower, h.f_upper),
                      r.history) && r.history[end].x == r.x
        end
        # A record built without the iterate has none.
        @test IterRecord(1, 0, 0.0, -1.0, 1.0, 1, false, 0, 0, 0).x == Float64[]
        # The table `paths`: insert, done, a later run of the same key, refusals, export.
        mktempdir() do dir
            db = open_db(joinpath(dir, "s20.db"))
            try
                go(id; force = false) = run_and_record!(db, specs["radius_repair"], p, zeros(2),
                                                        "x=0"; B = 4.0, B_rule = "analytic",
                                                        maxiter = 100, time_limit = 30.0,
                                                        run_id = id, force = force)
                out = go("r1")
                h, K = out.hash, out.result.iterations
                @test !paths_done(db, h, p.name, 2, "x=0")
                @test insert_paths!(db, h, p, "x=0", zeros(2), out.result, "r1") == K + 1 &&
                      paths_done(db, h, p.name, 2, "x=0")
                rows = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db,
                        "SELECT * FROM paths ORDER BY k"))
                @test rows.k == 0:K && (rows.x1[1], rows.x2[1]) == (0.0, 0.0) &&
                      [rows.x1[end], rows.x2[end]] == out.result.x &&
                      (rows.f_lower[1], rows.f_upper[1]) == (-1.0, 1.0) &&
                      all(==("r1"), rows.run_id)
                # The path of an earlier run of the key does not count for a later one, is not
                # exported, and cannot replace the later run's path.
                out2 = go("r2"; force = true)
                @test !paths_done(db, h, p.name, 2, "x=0") &&
                      export_paths_csv(db, joinpath(dir, "stale.csv")) == 0
                @test_throws ArgumentError insert_paths!(db, h, p, "x=0", zeros(2), out.result,
                                                         "r1")
                @test insert_paths!(db, h, p, "x=0", zeros(2), out2.result, "r2") == K + 1 &&
                      paths_done(db, h, p.name, 2, "x=0")
                @test_throws ArgumentError insert_paths!(db, h, p, "x=0", zeros(2), out.result,
                                                         "r1")
                # Refused: another start, another iteration count, no result row.
                @test K >= 2
                hs = out2.result.history[1:K-1]
                short = make_result(converged = false, iterations = K - 1, f_evals = 0,
                                    cpu_time = 0.0, x = hs[end].x, flag = :maxiter, history = hs)
                @test_throws ArgumentError insert_paths!(db, h, p, "x=0", [0.25, 0.0],
                                                         out2.result, "r2")
                @test_throws ArgumentError insert_paths!(db, h, p, "x=0", zeros(2), short, "r2")
                @test_throws ArgumentError insert_paths!(db, h, p, "x=9", zeros(2), out2.result,
                                                         "r2")
                noiter = make_result(converged = false, iterations = 1, f_evals = 0,
                                     cpu_time = 0.0, x = [1.0, 1.0], flag = :maxiter,
                                     history = [IterRecord(1, 0, 0.0, 0.0, 0.0, 1, false, 0, 0, 0)])
                moved = make_result(converged = false, iterations = 0, f_evals = 0,
                                    cpu_time = 0.0, x = [1.0, 1.0], flag = :maxiter)
                sp = synthetic_problem(n = 4, K = 8, nA = 6, rank_A = 2, seed = 7).problem
                @test_throws ArgumentError insert_paths!(db, h, p, "x=0", zeros(2), noiter, "r2")
                @test_throws ArgumentError insert_paths!(db, h, p, "x=0", zeros(2), moved, "r2")
                @test_throws ArgumentError insert_paths!(db, h, sp, "x=0", zeros(4), out.result,
                                                         "r2")
                @test paths_done(db, h, p.name, 2, "x=0")       # the refusals wrote nothing
                @test export_paths_csv(db, joinpath(dir, "p.csv")) == K + 1
            finally
                IntervalDStat.DBInterface.close!(db)
            end
        end
    end

    # The durations come from the monotonic clock, so a run of no iteration and the referee on it
    # record a positive time, which `time()` did not.
    @testset "Timing" begin
        p = get_problem("mondal_ghosh_2d")
        for s in method_specs()
            r = run_method(s, p, zeros(2); B = 4.0, maxiter = 0, time_limit = 30.0)
            rep = referee(p, zeros(2), r; B = 4.0)
            @test r.iterations == 0 && r.cpu_time > 0 && rep.time > 0
        end
    end

    @testset "Spurious points (s35)" begin
        @test IntervalDStat._exact_rank([1.0 2.0; 2.0 4.0]) == 1 &&
              IntervalDStat._exact_rank([0.0 1.0; 1.0 0.0; 1.0 1.0]) == 2 &&
              IntervalDStat._exact_rank(zeros(2, 3)) == 0
        for (n, m) in ((4, 2), (10, 5), (10, 9)), δ in (0.125, 1.0), seed in 1:3
            sp = spurious_problem(; n = n, m = m, delta = δ, seed = seed)
            p, pd = sp.problem, sp.data
            a, b, J = model_data(p, sp.xstar)
            near = near_active(b, J, 0.0, 0.0)
            qd = point_data(a, b, J, p.r, near)
            # The computed data at x* are the data drawn: the m kinks active, φ₀ = 1.
            @test near == collect(2:m+1) && qd.a == pd.a && qd.s == pd.s && qd.Q == pd.Q
            # Clarke-critical, and not LU d-stationary, by the multipliers and by the LP.
            @test maximum(abs, sp.info.u) == sp.info.t * (1 + δ) <= 1
            @test clarke_residual(pd)[1] <= 1e-9 * norm(a)
            lt = lp_test(pd)
            @test !lt.stationary && lt.status in (:ok, :infeasible_or_unbounded) && lt.value < 1
            @test rho_plus(pd)[1] > 1e-6 * norm(a)
        end
        # Paired across δ: the same Q, s and t. The same arguments give the same problem.
        p1 = spurious_problem(n = 10, m = 5, delta = 0.125, seed = 2)
        p2 = spurious_problem(n = 10, m = 5, delta = 1.0, seed = 2)
        @test p1.data.Q == p2.data.Q && p1.data.s == p2.data.s && p1.info.t == p2.info.t &&
              p1.problem.name != p2.problem.name
        @test spurious_problem(n = 10, m = 5, delta = 1.0, seed = 2).problem.name ==
              p2.problem.name
        dp = spurious_dependent_problem(n = 5, m = 10, seed = 1)
        @test dp.info.omega < 1 && dp.info.draws >= 1 && rank(dp.data.Q) == 5 &&
              clarke_residual(dp.data)[1] <= 1e-9 * norm(dp.data.a)
        st = spurious_starts(p1, 2)
        @test first.(st) == ["xstar", "rho1e-07", "rho1e-04", "rho1e-01"] &&
              st[1][2] == zeros(10) && all(i -> isapprox(norm(st[i][2]), (0, 1e-7, 1e-4, 1e-1)[i];
                                                         rtol = 1e-12), 2:4)
        # Radius repair leaves x*, lowering both endpoints. The gH method stops there at once.
        specs = Dict(s.name => s for s in method_specs())
        go(name) = run_method(specs[name], p2.problem, p2.xstar; B = p2.B, maxiter = 5,
                              time_limit = 30.0)
        rr, gh = go("radius_repair"), go("gh_steepest")
        fs = endpoints(p2.problem, p2.xstar)
        @test rr.iterations >= 1 && rr.f_lower < fs[1] && rr.f_upper < fs[2]
        @test gh.flag == :passed && gh.iterations == 0

        # Here B = 1 makes the prox-linear model exact, so F = m + γw has one minimizer, and every
        # start must reach it, also the one at distance 10⁻⁴ from the kinks. The stop takes the
        # kinks with |b_k| ≤ ρ‖g_k‖, ρ = max(10⁻⁶‖∇m(x)‖, 10⁻⁸N)/B, as active. With its multipliers
        # y and residual vN, |φ_k| ≥ y_kφ_k and the strong convexity of F give
        # F(x) − min F ≤ 2γρ Σ_k r_k‖g_k‖ + (vN)²/2.
        for (n, m, δ, seed) in ((10, 5, 1.0, 2), (10, 9, 1.0, 2), (50, 25, 1.0, 1),
                                (50, 49, 0.125, 5)), γ in (1.0, 0.5)
            sp = spurious_problem(; n = n, m = m, delta = δ, seed = seed)
            p, F = sp.problem, x -> sum(endpoints(sp.problem, x) .* ((1 - γ) / 2, (1 + γ) / 2))
            starts = last.(spurious_starts(sp, seed))
            rs = [prox_linear(p, x0; B = sp.B, gamma = γ, maxiter = 50, time_limit = 30.0,
                              track = true) for x0 in starts]
            @test [r.flag for r in rs] == fill(:passed, 4)
            @test maximum(r -> r.iterations, rs) <= 5
            passed = [L.passed for (r, x0) in zip(rs, starts)
                      for L in referee(p, x0, r; B = sp.B).levels if L.eps == 1e-6]
            @test passed == fill(true, 4)
            bound = maximum(zip(rs, starts)) do (r, x0)
                a, _, J = model_data(p, r.x)
                vN = 1e-8 * norm(model_data(p, x0)[1])
                ρ = max(1e-6 * norm(a), vN) / sp.B
                2γ * ρ * sum(p.r[k] * norm(J[k, :]) for k in 1:p.K) + vN^2 / 2
            end
            @test maximum(r -> F(r.x), rs) - minimum(r -> F(r.x), rs) <= bound
        end
        @test_throws ArgumentError spurious_problem(n = 5, m = 5, delta = 1.0, seed = 1)
        @test_throws ArgumentError spurious_problem(n = 5, m = 4, delta = 0.1, seed = 1)
        @test_throws ArgumentError spurious_dependent_problem(n = 5, m = 5, seed = 1)
    end

    # ── s45: the test of fuzzy LU d-stationarity for triangular coefficients ───────────────────
    @testset "Fuzzy triangular test (s45)" begin
        e(i) = (v = zeros(3); v[i] = 1.0; v)
        none = zeros(3, 0)
        dec(r) = (r.decision, r.case, r.basis)
        # a₀ = 0: stationary.
        @test dec(fuzzy_tri_decide(PointData(zeros(3), zeros(3), none, Int[]), e(1))) ==
              (1, :a0_zero, :exact)
        # a₁ = θa₀ with θ ≤ 0, a₁ = 0 included: stationary, although the support is not.
        pd0 = PointData(e(1), zeros(3), none, Int[])
        for a1 in (-2 .* e(1), zeros(3))
            @test dec(fuzzy_tri_decide(pd0, a1)) == (1, :opposite, :exact)
        end
        # a₁ = θa₀ with θ > 0: the support decides, here not stationary and stationary (η = −2).
        @test dec(fuzzy_tri_decide(pd0, 3 .* e(1)))[1:2] == (0, :parallel)
        @test dec(fuzzy_tri_decide(PointData(e(1), 2 .* e(1), none, Int[]), 0.5 .* e(1))) ==
              (1, :parallel, :exact)
        # Independent: a₁ = −e₁ + εe₂ with s = Q = 0 is not stationary for every ε > 0, so
        # collinearity must not be decided with a tolerance. g ≡ 0, so the supremum is 0.
        for ε in (1e-3, 1.0)
            r = fuzzy_tri_decide(pd0, -e(1) .+ ε .* e(2))
            @test dec(r) == (0, :independent, :lp) && r.sup == 0.0 &&
                  isapprox(r.inf, 0; atol = 1e-12)
        end
        # s = 2e₁ − εe₂ with a₁ = e₂: g(β) = −2 + εβ. Its supremum is +∞ for ε > 0, so not
        # stationary, and −2 for ε = 0, so stationary without an LP.
        r = fuzzy_tri_decide(PointData(e(1), [2.0, -1e-3, 0.0], none, Int[]), e(2))
        @test dec(r) == (0, :independent, :lp) && r.sup == Inf && r.inf ≈ -2.0
        r = fuzzy_tri_decide(PointData(e(1), 2 .* e(1), none, Int[]), e(2))
        @test dec(r) == (1, :independent, :exact) && r.sup == -2.0 && r.status == :none
        # A q_k outside span{a₀, a₁}, and a q_k in it with a positive final slope: both give an
        # infinite supremum and a point that is not stationary.
        r = fuzzy_tri_decide(PointData(e(1), 2 .* e(1), reshape(e(3), 3, 1), [1]), e(2))
        @test dec(r) == (0, :independent, :lp) && r.sup == Inf
        r = fuzzy_tri_decide(PointData(e(1), 2 .* e(1), reshape(2 .* e(2), 3, 1), [1]), e(2))
        @test dec(r) == (0, :independent, :lp) && r.sup == Inf
        # q₁ = 2e₁ in the plane: sup = 2, and the LP value 2 > 1 makes the point stationary.
        r = fuzzy_tri_decide(PointData(e(1), zeros(3), reshape(2 .* e(1), 3, 1), [1]), e(2))
        @test dec(r) == (1, :independent, :lp) && r.sup == 2.0 && r.inf ≈ 2.0
        # s = e₃ outside the plane: sup = +∞, and the LP value 0 < 1.
        r = fuzzy_tri_decide(PointData(e(1), e(3), reshape(2 .* e(3), 3, 1), [1]), e(2))
        @test dec(r) == (0, :independent, :lp) && r.sup == Inf
        # s = 2e₁ + 3e₂ and q₁ = e₂: final slope −3 + 1 < 0, so sup = g(0) = −2 and stationary.
        r = fuzzy_tri_decide(PointData(e(1), [2.0, 3.0, 0.0], reshape(e(2), 3, 1), [1]), e(2))
        @test dec(r) == (1, :independent, :exact) && r.sup == -2.0
        # A tie: q₁ = e₁ in the plane, sup = 1, and the LP value is exactly 1.
        r = fuzzy_tri_decide(PointData(e(1), zeros(3), reshape(e(1), 3, 1), [1]), e(2))
        @test dec(r) == (-1, :independent, :tie) && r.sup == 1.0 && r.inf ≈ 1.0
        # A failed LP is undecided, never stationary.
        r = fuzzy_tri_decide(pd0, -e(1) .+ e(2); deadline = time() - 1)
        @test dec(r) == (-1, :independent, :failed) && r.status == :no_time
        # Invalid data.
        @test dec(fuzzy_tri_decide(pd0, [NaN, 0.0, 0.0])) == (-1, :invalid, :failed)
        @test dec(fuzzy_tri_decide(pd0, [1.0, 0.0])) == (-1, :invalid, :failed)
        # The symmetric control a₁ = a₀ gives the verdict of the support.
        pds = point_data(get_problem("spurious_clarke_2d"), [0.0, 0.0])
        @test fuzzy_tri_decide(pds, pds.a).decision ==
              first(IntervalDStat._decide(pds, lp_test(pds))) == 0
        # At x = 0 of a ranking problem every pair is active and each core lies in its support,
        # so the asymmetric verdict equals that of the support.
        d = PairwiseData("toy", 3, [1, 1, 2], [2, 3, 3], [10, 20, 30], [7, 15, 10], [0, 1, 2])
        q = ranking_problem(d; κ = 0.1)
        ω, p̂ = d.n ./ sum(d.n), d.wins ./ d.n
        ℓ, u = probability_intervals(d)
        @test all(ℓ .<= p̂ .<= u) && any(p̂ .!= (ℓ .+ u) ./ 2)
        pdz = point_data(q, zeros(3))
        @test length(pdz.active) == 3
        a1 = q.∇h(zeros(3)) .+ incidence(d)' * (-ω .* p̂)
        r = fuzzy_tri_decide(pdz, a1)
        @test r.decision ==
              first(IntervalDStat._decide(pdz, lp_test(pdz))) != -1
    end

    # ── s30: the table `instances`, its export, the variants of study S ─────────────────────────
    @testset "Instances (s30)" begin
        sp = synthetic_problem(n = 3, K = 6, nA = 4, rank_A = 2, seed = 7)
        name, args = sp.problem.name, (n = 3, K = 6, nA = 4, rank_A = 2, seed = 7)
        q(db, sql) = IntervalDStat.DataFrame(IntervalDStat.DBInterface.execute(db, sql))
        mktempdir() do dir
            db = open_db(joinpath(dir, "s30.db"))
            try
                rec(a, B; gen = "synthetic_problem", v = SYNTHETIC_VERSION) =
                    record_instance!(db, name, gen, v, a, B)
                @test rec(args, sp.B) === nothing && rec(args, sp.B) === nothing
                @test rec((seed = 7, rank_A = 2, nA = 4, K = 6, n = 3), sp.B) === nothing
                # Refused: other arguments, B, generator or version under the same name.
                @test_throws ArgumentError rec(merge(args, (seed = 8,)), sp.B)
                @test_throws ArgumentError rec(args, 2 * sp.B)
                @test_throws ArgumentError rec(args, sp.B; gen = "other")
                @test_throws ArgumentError rec(args, sp.B; v = "0.0.0")
                @test_throws ArgumentError rec(args, Inf)
                rows = q(db, "SELECT * FROM instances")
                @test rows.problem == [name] && rows.B == [sp.B] &&
                      rows.args_json == ["{\"K\":6,\"n\":3,\"nA\":4,\"rank_A\":2,\"seed\":7}"]
                # One run on it, exported with the referee row at ε = 0 and the least ε passed.
                spec = method_specs()[1]
                out = run_and_record!(db, spec, sp.problem, sp.plant.x .+ sp.plant.dir, "+1dir";
                                      B = sp.B, B_rule = "generator", maxiter = 20,
                                      time_limit = 30.0, run_id = "t")
                path = joinpath(dir, "runs.csv")
                @test export_instance_runs_csv(db, path; generator = "synthetic_problem") == 1
                e = IntervalDStat.CSV.read(path, IntervalDStat.DataFrame)
                lv = out.report.levels
                pass = [L.eps for L in lv if L.passed]
                @test e.problem == [name] && e.init_point == ["+1dir"] && e.method == [spec.name] &&
                      e.iterations == [out.result.iterations] && lv[1].eps == 0 &&
                      e.passed_eps0 == [Int(lv[1].passed)] && e.nactive == [lv[1].nactive] &&
                      (isempty(pass) ? ismissing(e.pass_eps[1]) : e.pass_eps == [minimum(pass)])
                @test e.maxiter == [20] && !ismissing(e.hash_input[1]) &&
                      e.referee_time_limit == [out.report.time_limit] &&
                      e.referee_solve_limit == [out.report.solve_limit]
                @test export_instance_runs_csv(db, path; generator = "other") == 0
                # Every referee level of the run, in order of ε.
                path = joinpath(dir, "referee.csv")
                @test export_instance_referee_csv(db, path; generator = "synthetic_problem") ==
                      length(lv)
                f = IntervalDStat.CSV.read(path, IntervalDStat.DataFrame)
                @test f.method == fill(spec.name, length(lv)) && f.eps == [L.eps for L in lv] &&
                      f.nactive == [L.nactive for L in lv] &&
                      f.passed == [Int(L.passed) for L in lv]
                @test export_instance_referee_csv(db, path; generator = "other") == 0
            finally
                IntervalDStat.DBInterface.close!(db)
            end
            # A table `instances` from older code is refused.
            old = joinpath(dir, "old.db")
            odb = IntervalDStat.SQLite.DB(old)
            try
                IntervalDStat.DBInterface.execute(odb, "CREATE TABLE instances (problem TEXT)")
            finally
                IntervalDStat.DBInterface.close!(odb)
            end
            @test_throws ErrorException open_db(old)
        end
        # Each parameter of the variants of study S is accepted by its driver.
        s = Dict(m.name => m for m in method_specs())
        for v in (with_params(s["prox_linear"]; gamma = 0.5),
                  with_params(s["gebken_peitz"]; radii = (1e-3,)),
                  with_params(s["gebken_peitz"]; eps = 1e-6),
                  with_params(s["radius_repair"]; eps_act = 0.0),
                  with_params(s["radius_repair"]; eps_act = 1e-8),
                  with_params(s["sign_cell"]; eps_act = 0.0),
                  with_params(s["sign_cell"]; eps_act = 1e-8))
            r = run_method(v, sp.problem, sp.problem.x0; B = sp.B, maxiter = 2, time_limit = 30.0)
            @test r.flag != :error && isfinite(r.f_upper)
        end
    end

    # Every script parses. The tests never run a script.
    @testset "Scripts parse" begin
        bad(e) = e isa Expr && (e.head in (:error, :incomplete) || any(bad, e.args))
        files = filter(endswith(".jl"), readdir(joinpath(@__DIR__, "..", "scripts"); join = true))
        @test !isempty(files)
        for f in files
            @test !bad(Meta.parseall(read(f, String); filename = f))
        end
    end

    # ── I/O Utilities ───────────────────────────────────────────────────────
    @testset "TeeIO" begin
        buf = IOBuffer()
        tee = TeeIO(devnull, buf)
        print(tee, "hello")
        flush(tee)
        @test String(take!(buf)) == "hello"
        # Single bytes and characters reach both streams: `println` with no argument, a Char
        # of one and of two bytes, `@printf` and a `Printf.Format`, as the scripts use them.
        a, b = IOBuffer(), IOBuffer()
        t2 = TeeIO(a, b)
        println(t2)
        print(t2, 'x', 'ε')
        IntervalDStat.@printf(t2, "%5.2f|%s\n", 1.5, "s")
        IntervalDStat.Printf.format(t2, IntervalDStat.Printf.Format("%-4d|\n"), 7)
        want = "\nxε 1.50|s\n7   |\n"
        @test String(take!(a)) == want && String(take!(b)) == want
        # setup_logging and teardown_logging: the log holds what was printed, and its name
        # has the date and the time to the second.
        mktempdir() do dir
            logpath, t3, _ = setup_logging("t"; logdir = dir)
            println(t3, "line")
            teardown_logging(t3, logpath)
            s = read(logpath, String)
            @test occursin(r"log_t_\d{8}_\d{6}\.txt$", logpath) &&
                  startswith(s, "Log file: $logpath\nTimestamp: ") && endswith(s, "\n\nline\n")
        end
    end

end  # @testset "IntervalDStat"
