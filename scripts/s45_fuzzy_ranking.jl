# ============================================================================
# s45: fuzzy coefficients on the SUSHI data (Section 6.5)
# ============================================================================
#
# The test of fuzzy LU d-stationarity for triangular coefficients (Proposition 4.11 of the paper)
# at two points of each of the 15 SUSHI problems of s40 study R. No method runs, and nothing is
# written to the database.
#   Coefficients. Pair e has the interval coefficient C_e = −ω_e[ℓ_e, u_e] of `ranking_problem`,
#     with [ℓ_e, u_e] its Clopper–Pearson interval. The triangular coefficient has this support
#     and the core −ω_e p̂_e, with p̂_e = wins_e/n_e, which lies in the support. Its core gradient
#     is a₁ = ∇h − Dᵀ(ω ∘ p̂), the gradient of the ridge Bradley–Terry loss at the observed
#     frequencies. The control has its core at the midpoint of the support, so a₁ = a₀, where
#     Proposition 4.9 says the support decides.
#   Points.
#     - x = 0. Every pair is active and each core lies in its support, so the fuzzy verdict and
#       that of the support agree in exact arithmetic: a second control.
#     - x̂, the minimizer of the core m₁, which is the ridge Bradley–Terry estimate, computed by
#       Newton's method. At the exact minimizer a₁ = 0, so x̂ is fuzzy LU d-stationary (the case
#       a₁ = θa₀ with θ = 0). The computed x̂ has ‖a₁‖ at rounding level, which is reported, with
#       Newton's method counted as converged when ‖a₁(x̂)‖ ≤ 10⁻⁸‖a₁(0)‖. Its fuzzy verdict is
#       that of the exact minimizer, basis `analytic` in the CSV: the test applied to the rounded
#       coordinates, where a₁ is tiny but not zero, would decide another point.
#   Activity. Exact at x = 0. At x̂, the active set of the support at level 10⁻⁶ with
#     ℓ = ‖a₀‖/B, as in the common check. The same set serves all three verdicts.
#   Verdicts, on this model (decision 1 stationary, 0 not, −1 undecided):
#     - support: the LP test of Theorem 4.1 with the decision of s10 (`_decide`): cases (i) and
#       (ii) exact, an LP margin within STAT_TIE of 1 undecided. This is not the residual-based
#       verdict of the common check;
#     - fuzzy: `fuzzy_tri_decide`, with the asymmetric cores;
#     - control: `fuzzy_tri_decide` with a₁ = a₀.
#   Checks on the resolved verdicts, each expected to count 0: the control against the support,
#     the fuzzy verdict against the support at x = 0, and a point stationary for the support but
#     not fuzzy stationary.
#   The problems are rebuilt as in s40 and checked against the names and B stored in the table
#     `instances`; the names fingerprint the data and the settings. Run it under Julia 1.10.12, as
#     s40: under a later version `randperm` draws other respondent subsets, and the check stops
#     the script.
#
# Usage:  cd jcode && julia --project=. scripts/s45_fuzzy_ranking.jl [--db=PATH]
#   --db=PATH    read the database at PATH instead of results/experiments_v2.db
#
# Output: output/tables/fuzzy_ranking.csv (one row per point), the console and
#         results/logs/log_s45_fuzzy_ranking_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using CSV, DataFrames, Dates, LinearAlgebra, Printf, Random, SHA

const DBI = IntervalDStat.DBInterface
const LEVEL = 0.95
const RESPONDENTS = 5000
const EPS_ACT = 1e-6               # the activity level at x̂
const NEWTON_TOL = 1e-8            # converged: ‖a₁(x̂)‖ ≤ NEWTON_TOL·‖a₁(0)‖
const OUT_CSV = joinpath(IntervalDStat.JCODE_ROOT, "output", "tables", "fuzzy_ranking.csv")

# ============================================================================
# The 15 data sets of s40 study R (s40_ranking.jl: r_datasets, build_r, ridge)
# ============================================================================

rset(label, set; T = RESPONDENTS, subset_seed = nothing, top = nothing, simultaneous = true) =
    (label = label, set = set, T = T, subset_seed = subset_seed, top = top,
     simultaneous = simultaneous)

function datasets()
    v = NamedTuple[rset("A all", :a)]
    for T in (1000, 100), s in 101:105
        push!(v, rset("A T=$T s$s", :a; T = T, subset_seed = s))
    end
    append!(v, [rset("B top$M", :b; top = M) for M in (20, 50, 100)])
    push!(v, rset("B top100 ind", :b; top = 100, simultaneous = false))
    return v
end

group(label) = replace(label, r" s\d+$" => "")

# κ = λ_L/36 and B = κ + λ_L/4 = 10κ, as in s40.
function ridge(d)
    κ = ranking_curvature_bound(d; κ = 0.0) / 9
    (κ > 0 && isfinite(κ)) || error("$(d.name): λ_L is not positive and finite")
    return κ, ranking_curvature_bound(d; κ = κ)
end

function build(c)
    resp = c.subset_seed === nothing ? nothing :
           randperm(MersenneTwister(c.subset_seed), RESPONDENTS)[1:c.T]
    d = sushi_pairs(c.set; respondents = resp, top = c.top)
    κ, B = ridge(d)
    p = ranking_problem(d; κ = κ, level = LEVEL, simultaneous = c.simultaneous)
    return (c = c, d = d, p = p, κ = κ, B = B)
end

# ============================================================================
# The triangular coefficients and the points
# ============================================================================

# The cores −ω_e p̂_e, checked to lie in their supports, and the number of asymmetric pairs.
function cores(ins)
    d, p = ins.d, ins.p
    ℓ, u = probability_intervals(d; level = LEVEL, simultaneous = ins.c.simultaneous)
    ω, p̂ = d.n ./ sum(d.n), d.wins ./ d.n
    all(ℓ .<= p̂ .<= u) || error("$(p.name): an observed frequency lies outside its interval")
    -ω .* (ℓ .+ u) ./ 2 == p.c || error("$(p.name): the support is not that of the problem")
    return (c1 = -ω .* p̂, D = incidence(d), ω = ω, asym = count(p̂ .!= (ℓ .+ u) ./ 2))
end

core_gradient(ins, cr, x) = ins.p.∇h(x) .+ cr.D' * cr.c1

# The minimizer of the core m₁(x) = h(x) + Σ_e c1_e φ_e(x), which is smooth and κ-strongly
# convex: Newton's method from 0, halving the step while m₁ does not decrease, until the step
# no longer changes x or after 100 steps. Near the minimizer the step can change x at rounding
# level without end, so convergence is judged by the gradient: ‖a₁(x)‖ ≤ NEWTON_TOL·‖a₁(0)‖.
# Returns x, that judgement and the number of steps.
function core_minimizer(ins, cr)
    p, D = ins.p, cr.D
    m1(x) = p.h(x) + dot(cr.c1, D * x)
    x = zeros(p.n)
    g0 = norm(core_gradient(ins, cr, x))
    steps = 0
    for k in 1:100
        σ = IntervalDStat.logistic.(D * x)
        H = Matrix(D' * (Diagonal(cr.ω .* σ .* (1 .- σ)) * D)) + ins.κ * I
        step = H \ core_gradient(ins, cr, x)
        t, f0 = 1.0, m1(x)
        while m1(x .- t .* step) > f0 && t > 1e-10
            t /= 2
        end
        xn = x .- t .* step
        xn == x && break
        x, steps = xn, k
    end
    return (x = x, converged = norm(core_gradient(ins, cr, x)) <= NEWTON_TOL * g0, steps = steps)
end

point_hash(x) = bytes2hex(sha256(reinterpret(UInt8, Vector{Float64}(x))))[1:10]

# ============================================================================
# The verdicts at one point
# ============================================================================

# At x̂ the fuzzy verdict is that of the exact minimizer of the core, where a₁ = 0: basis
# `analytic`, not a test of the computed coordinates. `newton` is "converged" or "not converged"
# there, and empty at x = 0.
function assess(ins, cr, kind, x; newton = "", steps = 0)
    p = ins.p
    pd = kind == "zero" ? point_data(p, x) : point_data(p, x; ε = EPS_ACT, B = ins.B)
    lt = lp_test(pd)
    sdec, sbasis = IntervalDStat._decide(pd, lt)
    a1 = core_gradient(ins, cr, x)
    fz = kind == "bt" ?
         (decision = 1, case = :core_minimizer, basis = :analytic, inf = NaN, sup = NaN,
          status = :none) : fuzzy_tri_decide(pd, a1)
    ct = fuzzy_tri_decide(pd, pd.a)
    return (label = ins.c.label, group = group(ins.c.label), problem = p.name, kind = kind,
            point = point_hash(x), n = p.n, pairs = p.K, asym_pairs = cr.asym,
            eps = kind == "zero" ? 0.0 : EPS_ACT, nactive = length(pd.active),
            support = sdec, support_basis = String(sbasis), support_margin = lt.margin,
            support_status = String(lt.status),
            fuzzy = fz.decision, fuzzy_case = String(fz.case), fuzzy_basis = String(fz.basis),
            fuzzy_inf = fz.inf, fuzzy_sup = fz.sup, fuzzy_status = String(fz.status),
            control = ct.decision, control_basis = String(ct.basis),
            control_status = String(ct.status), core_grad = norm(a1), support_grad = norm(pd.a),
            newton = newton, newton_steps = steps, tie = STAT_TIE)
end

# ============================================================================
# Summary
# ============================================================================

const _HEAD = Printf.Format("  %-14s %-20s %4s %4s | %4s %4s %4s | %4s %4s %4s | " *
                             "%5s %4s %4s %4s\n")
const _ROW = Printf.Format("  %-14s %-20s %4d %4d | %4d %4d %4d | %4d %4d %4d | " *
                            "%5d %4d %4d %4d\n")

resolved(a, b) = a != -1 && b != -1

function summary_line(tee, g, k, rows)
    sup, fz, ct = rows.support, rows.fuzzy, rows.control
    differ = count(i -> sup[i] == 0 && fz[i] == 1, eachindex(sup))
    ctl = count(i -> resolved(sup[i], ct[i]) && sup[i] != ct[i], eachindex(sup))
    zero = k == "zero" ? count(i -> resolved(sup[i], fz[i]) && sup[i] != fz[i], eachindex(sup)) : 0
    impl = count(i -> sup[i] == 1 && fz[i] == 0, eachindex(sup))
    Printf.format(tee, _ROW, g, k, nrow(rows), length(unique(rows.point)),
                  count(==(1), sup), count(==(0), sup), count(==(-1), sup),
                  count(==(1), fz), count(==(0), fz), count(==(-1), fz), differ, ctl, zero, impl)
    return ctl + zero + impl
end

# The failures are counted on the lines per group only. The lines of all groups repeat them.
function summary(tee, df)
    println(tee, "\n  Verdicts per group and point kind (1 stationary, 0 not, −1 undecided).")
    println(tee, "  differ: not stationary for the support but fuzzy stationary. The last three")
    println(tee, "  count check failures, each expected 0: ctl (the control against the support),")
    println(tee, "  x=0 (fuzzy against support at x = 0), impl (support 1 but fuzzy 0).")
    Printf.format(tee, _HEAD, "group", "kind", "N", "uniq", "S=1", "S=0", "S=?", "F=1", "F=0",
                  "F=?", "differ", "ctl", "x=0", "impl")
    bad = 0
    kinds = ("zero", "bt")
    for g in unique(df.group), k in kinds
        rows = df[(df.group .== g) .& (df.kind .== k), :]
        nrow(rows) == 0 || (bad += summary_line(tee, g, k, rows))
    end
    println(tee, "  All groups:")
    for k in kinds
        summary_line(tee, "all", k, df[df.kind .== k, :])
    end
    bt = df[df.kind .== "bt", :]
    @printf(tee, "\n  x̂: max ‖a₁‖ %.2e, max ‖a₁‖/‖a₀‖ %.2e, support margins %.4f to %.4f\n",
            maximum(bt.core_grad), maximum(bt.core_grad ./ bt.support_grad),
            minimum(bt.support_margin), maximum(bt.support_margin))
    @printf(tee, "  Newton: %d of %d converged, at most %d steps.\n",
            count(==("converged"), bt.newton), nrow(bt), maximum(bt.newton_steps))
    for (name, col) in (("support", :support_basis), ("fuzzy", :fuzzy_basis),
                        ("control", :control_basis))
        @printf(tee, "  Undecided %-8s tie %d, failed %d, inexact %d\n", name,
                count(==("tie"), df[!, col]), count(==("failed"), df[!, col]),
                count(==("inexact"), df[!, col]))
    end
    println(tee, bad == 0 ? "  Checks: all pass." : "  Checks: $bad FAILURES (see the table).")
    return bad
end

# ============================================================================
# Main
# ============================================================================

function main()
    dbpath = IntervalDStat.DB_PATH
    for a in ARGS
        if startswith(a, "--db=")
            dbpath = a[6:end]
        else
            error("unknown argument $a (only --db=PATH)")
        end
    end
    isfile(dbpath) || error("no database at $dbpath")
    logpath, tee, _ = setup_logging("s45_fuzzy_ranking")
    t0 = time()
    db = IntervalDStat.SQLite.DB(dbpath)
    DataFrame(DBI.execute(db, "PRAGMA query_only = ON"))
    try
        println(tee, "=" ^ 78)
        println(tee, "  s45: fuzzy coefficients on the SUSHI data — $(Dates.now())")
        println(tee, "  Database $dbpath, read-only.")
        println(tee, "=" ^ 78)
        stored = Dict(String(r.problem) => Float64(r.B) for r in eachrow(DataFrame(DBI.execute(db,
            "SELECT problem, B FROM instances WHERE generator = 'sushi_pairs'"))))
        rows = NamedTuple[]
        for c in datasets()
            ins = build(c)
            haskey(stored, ins.p.name) ||
                error("$(c.label): $(ins.p.name) is not in the database. s40 built its problems " *
                      "under Julia 1.10.12: another version draws other respondent subsets " *
                      "(randperm), and another LAPACK gives another κ.")
            stored[ins.p.name] == ins.B ||
                error("$(c.label): stored B $(stored[ins.p.name]), rebuilt B $(ins.B)")
            cr = cores(ins)
            @printf(tee, "  %-14s n = %3d, %4d pairs, %4d with an asymmetric core\n",
                    c.label, ins.p.n, ins.p.K, cr.asym)
            push!(rows, assess(ins, cr, "zero", zeros(ins.p.n)))
            bt = core_minimizer(ins, cr)
            push!(rows, assess(ins, cr, "bt", bt.x;
                               newton = bt.converged ? "converged" : "not converged",
                               steps = bt.steps))
        end
        df = DataFrame(rows)
        bad = summary(tee, df)
        mkpath(dirname(OUT_CSV))
        CSV.write(OUT_CSV, df)
        @printf(tee, "\n  %d points written to %s, in %.1f s.\n", nrow(df), OUT_CSV, time() - t0)
        bad == 0 || println(tee, "  WARNING: some checks failed.")
    finally
        close(db)
        teardown_logging(tee, logpath)
    end
end

main()
