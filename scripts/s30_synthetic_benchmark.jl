# ============================================================================
# s30: The synthetic benchmark (Section 6.4)
# ============================================================================
#
# The methods on `synthetic_problem`, whose planted point x* is LU d-stationary with |A| active
# kinks.
#   Study A, size: n ∈ {5, 20, 50}, |A| = n, K = 3n, at the base values
#     (convex, γ = 1/2, C = 1, rank n, δ = 1). The methods of `method_specs()`.
#   Study B, one dial at a time: n = 10, K = 30, |A| = 10, the base values, and one of
#     γ ∈ {0, 3/4, 1} (the weight for which x* minimizes m + γw: the weighted sum and prox-linear
#     on f₊ match γ = 1/2 and γ = 1),
#     C ∈ {0, 0.1, 10}, rank ∈ {1, 2}, the nonconvex stratum or δ ∈ {0.1, 10}. The same methods.
#   Study S, the sensitivity variants, on the base setting of B. One of them continues the radii of
#     Gebken–Peitz down to 10⁻⁸, with the tolerance 10⁻⁸ of the other methods. Its own stop at the
#     radii of the source is a stop for the radius 10⁻³, not for the point.
#   Study K, starts on the kinks: n = 10, affine φ_k (C = 0), all K active at x*, rank ρ ∈ {2, 5}
#     and K ∈ {5, 10, 20, 40}. The same methods. A control: it backs starts on dependent kinks
#     and the cost of enumeration there, not final stationarity at kinks.
# Each setting of A, B and S has the seeds 101–110 and the starts x* ± δ·dir, labelled "+1dir",
# "-0.1dir". The start distance does not enter the data, so the settings δ = 0.1 and 10 of B use
# the problems of the base setting, from other starts. Study K starts at x* ± w, labelled "+null"
# and "-null", with w = `plant.null_dir` orthogonal to every active gradient: every kink is
# active there exactly, which is checked for every instance. Every run goes through the run
# harness, so the referee judges its final point. The arguments of each problem go to the table
# `instances`.
#
# Without --force, the runs already stored are skipped, and a run recorded with another B or
# start is refused. A quick run is a subset of the full run, and its runs count for it.
#
# Usage:  cd jcode && julia --project=. scripts/s30_synthetic_benchmark.jl [flags]
#   --quick      the seed 101 only (a tenth of the runs)
#   --study=A    one study only (A, B, S or K; default all four)
#   --force      run again the runs already stored
#   --summary    print the summary of the stored runs, then exit
#   --export     write results/s30_runs.csv (one row per run), results/s30_referee.csv (one
#                row per run and ε level) and results/s30_checkpoints.csv (the residual along
#                every run), then exit
#   --db=PATH    use the database at PATH instead of results/experiments_v2.db
#
# Output: tables results, history, referee and instances in results/experiments_v2.db, the console
#         and results/logs/log_s30_synthetic_benchmark_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, Dates, LinearAlgebra, Printf, Statistics

const MAXITER = 1000               # the default cap of the drivers
const TIME_LIMIT = 60.0            # seconds per run
const SEEDS = 101:110              # not the seeds of the tests
const B_RULE = "generator"
const FLAGS = ("--quick", "--force", "--summary", "--export")

# A setting: a label, the arguments of `synthetic_problem` other than the seed, the start
# distance δ, and the starts: `:dir` for x* ± δ·dir, `:null` for x* ± w (study K, δ unused).
setting(label, n, K, nA, rank; gamma = 0.5, curvature = 1.0, nonconvex = false, delta = 1.0,
        start = :dir) =
    (label = label, n = n, K = K, nA = nA, rank = rank, gamma = gamma, curvature = curvature,
     nonconvex = nonconvex, delta = delta, start = start)

settings_A() = [setting("n=$n", n, 3n, n, n) for n in (5, 20, 50)]

const BASE_B = setting("base", 10, 30, 10, 10)

settings_B() = vcat([BASE_B],
                    [setting(@sprintf("γ=%g", g), 10, 30, 10, 10; gamma = g)
                     for g in (0.0, 0.75, 1.0)],
                    [setting(@sprintf("C=%g", c), 10, 30, 10, 10; curvature = c)
                     for c in (0.0, 0.1, 10.0)],
                    [setting("rank=$r", 10, 30, 10, r) for r in (1, 2)],
                    [setting("nonconvex", 10, 30, 10, 10; nonconvex = true)],
                    [setting(@sprintf("δ=%g", d), 10, 30, 10, 10; delta = d) for d in (0.1, 10.0)])

# Study K: affine φ_k, all active, so that x* ± w lies on every kink. K = ρ = 5 is the control with
# independent gradients.
settings_K() = [setting("ρ=$ρ K=$K", 10, K, K, ρ; curvature = 0.0, start = :null)
                for ρ in (2, 5) for K in (5, 10, 20, 40)]

# The methods as (label, spec): the defaults, or the variants of study S.
defaults() = [(s.name, s) for s in method_specs()]

# The radii 10⁻¹, …, 10⁻⁸ as stored: written out, since `10.0^-k` rounds differently across Julia
# versions (1.12 gives 1.0000000000000001e-7), which would change the configuration hash.
const RADII_TO_1E8 = (0.1, 0.010000000000000002, 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)

function variants()
    s = Dict(sp.name => sp for sp in method_specs())
    return [("gebken_peitz radii→1e-8", with_params(s["gebken_peitz"]; eps = 1e-8,
                                                    radii = RADII_TO_1E8)),
            ("gebken_peitz alg3", with_params(s["gebken_peitz"]; radii = (1e-3,))),
            ("gebken_peitz eps=1e-6", with_params(s["gebken_peitz"]; eps = 1e-6)),
            ("radius_repair act=0", with_params(s["radius_repair"]; eps_act = 0.0)),
            ("radius_repair act=1e-8", with_params(s["radius_repair"]; eps_act = 1e-8)),
            ("sign_cell act=0", with_params(s["sign_cell"]; eps_act = 0.0)),
            ("sign_cell act=1e-8", with_params(s["sign_cell"]; eps_act = 1e-8))]
end

studies() = [("A", "size", settings_A(), defaults()),
             ("B", "one dial at a time", settings_B(), defaults()),
             ("S", "sensitivity variants", [BASE_B], variants()),
             ("K", "starts on the kinks", settings_K(), defaults())]

# The keyword arguments of `synthetic_problem` for a setting, all given, start_dist aside.
gen_args(c, seed) = (n = c.n, K = c.K, nA = c.nA, rank_A = c.rank, gamma = c.gamma,
                     curvature = c.curvature, mu0 = 1.0, nonconvex = c.nonconvex, seed = seed)

instance(c, seed) = synthetic_problem(; gen_args(c, seed)...)

# The starts x* ± w of study K. Every kink is active there exactly, and the active gradients have
# rank ρ: checked for every instance, before any run.
function null_starts(sp)
    w, p, A = sp.plant.null_dir, sp.problem, sp.plant.active
    w === nothing && error("$(p.name): no null direction, since rank_A = n")
    out = [("+null", sp.plant.x .+ w), ("-null", sp.plant.x .- w)]
    for (label, x0) in out
        (all(iszero, p.φ(x0)[A]) && rank(p.Jφ(x0)[A, :]) == sp.plant.rank) ||
            error("$(p.name) $label: a kink is not exactly active, or the rank is not ",
                  sp.plant.rank)
    end
    return out
end

# The paired starts of a setting: x* ± δ·dir, labelled "+1dir", "-0.1dir" (text, not numbers, in
# a CSV file), or x* ± w for study K.
starts(sp, c) = c.start == :null ? null_starts(sp) :
                [(@sprintf("%+gdir", s * c.delta), sp.plant.x .+ (s * c.delta) .* sp.plant.dir)
                 for s in (1, -1)]

passed0(rep) = (i = findfirst(L -> L.eps == 0, rep.levels); i === nothing ? missing :
                rep.levels[i].passed)
yesno(v) = ismissing(v) ? "—" : v ? "yes" : "no"

function run_study!(db, tee, study, settings, specs, seeds, force::Bool, run_id::String)
    for c in settings, seed in seeds
        sp = instance(c, seed)
        p = sp.problem
        record_instance!(db, p.name, "synthetic_problem", sp.plant.version, gen_args(c, seed),
                         sp.B)
        for (label, x0) in starts(sp, c), (mlabel, spec) in specs
            out = run_and_record!(db, spec, p, x0, label; B = sp.B, B_rule = B_RULE,
                                  maxiter = MAXITER, time_limit = TIME_LIMIT, run_id = run_id,
                                  force = force, xstar = sp.plant.x)
            if out.status == :skipped
                @printf(tee, "  %s %-12s %4d %-8s %-23s stored\n", study, c.label, seed, label,
                        mlabel)
                continue
            end
            r = out.result
            @printf(tee, "  %s %-12s %4d %-8s %-23s %-17s %5d it %8.2f s  ref0 %-3s (%s)\n",
                    study, c.label, seed, label, mlabel, string(r.flag), r.iterations,
                    r.cpu_time, out.report === nothing ? "—" : yesno(passed0(out.report)),
                    string(out.status))
            out.error === nothing || println(tee, "    error: ", out.error)
            flush(tee)
        end
    end
end

show_or_dash(v, fmt) = v === nothing ? "—" : Printf.format(Printf.Format(fmt), v)
med(v) = (w = collect(skipmissing(v)); isempty(w) ? nothing : median(w))

const _ROW = Printf.Format("  %-12s %-23s %3s %4s %4s %4s %4s %4s %4s %4s %4s %4s %5s %4s " *
                           "%7s %8s %8s %8s %5s %5s\n")
const _OWN = ("passed", "maxiter", "time_limit")
const _THRESHOLDS = (1e-4, 1e-6, 1e-8)

# The distinct hyperplanes among the active kinks: the rows of G up to a nonzero factor, compared
# exactly, since their entries are multiples of 1/4.
function nplanes(G)
    dirs = Set{Vector{Rational{Int}}}()
    for g in eachrow(G)
        q = Rational{Int}.(g)
        push!(dirs, q ./ q[findfirst(!iszero, q)])
    end
    return length(dirs)
end

# The starts of study K, per setting, over the seeds and both signs: H, ‖w‖₂, and the normalized
# residual at x* ± w, ‖w‖/‖a* ± μw‖ in exact arithmetic.
function start_census(tee, settings)
    println(tee, "  Starts x* ± w: H distinct hyperplanes, ‖w‖₂, and the residual there ",
            "‖w‖₂/‖a* ± μw‖₂, as ranges")
    for c in settings
        H, nw, r0 = Int[], Float64[], Float64[]
        for seed in SEEDS
            sp = instance(c, seed)
            pl, w = sp.plant, sp.plant.null_dir
            push!(H, nplanes(sp.problem.Jφ(pl.x)[pl.active, :]))
            push!(nw, norm(w))
            append!(r0, [norm(w) / norm(pl.a .+ (s * pl.mu) .* w) for s in (1, -1)])
        end
        @printf(tee, "  %-12s H %d–%d, ‖w‖₂ %.3g–%.3g, residual %.3g–%.3g\n", c.label,
                extrema(H)..., extrema(nw)..., extrema(r0)...)
    end
end

# The summary of the stored runs of one study, over the full design. A run stored with another B
# or start than s30's is only counted.
function summary_study(db, tee, study, title, settings, specs)
    q(sql, key) = DataFrame(IntervalDStat.DBInterface.execute(db, sql, key))
    w = "WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?"
    println(tee, "\n  Study $study, $title")
    any(c -> c.start == :null, settings) && start_census(tee, settings)
    Printf.format(tee, _ROW, "setting", "method", "N", "ref0", "ref6", "refε", "r-4", "r-6", "r-8",
                  "stop", "cap", "time", "other", "LU", "iter", "time s", "LP", "QP", "|A|", "rank")
    notrun = other = incomplete = noref = 0
    flags = Dict{String,Int}()
    rows = []                                 # for `outcome_table`
    for c in settings
        runs = []
        for seed in SEEDS
            sp = instance(c, seed)
            append!(runs, [(sp, label, x0) for (label, x0) in starts(sp, c)])
        end
        for (mlabel, spec) in specs
            h = config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT,
                                B_rule = B_RULE).hash
            push!(rows, (label = c.label, method = mlabel,
                         runs = [(hash = h, problem = sp.problem, init = label, x0 = x0, B = sp.B)
                                 for (sp, label, x0) in runs]))
            R = DataFrame[]
            F = DataFrame[]
            for (sp, label, x0) in runs
                key = (h, sp.problem.name, sp.problem.n, label)
                got = IntervalDStat._in_transaction(db) do
                    r = q("SELECT flag, iterations, cpu_time, lp_calls, qp_calls, B, x0_hash " *
                          "FROM results $w", key)
                    f = q("SELECT eps, passed, nactive, active_rank, lu_improves, " *
                          "referee_complete, rho_minus, rho_plus, " *
                          "rho_plus_status FROM referee $w ORDER BY eps", key)
                    (r = r, f = f)
                end
                if nrow(got.r) == 0
                    notrun += 1
                elseif !(isequal(got.r.B[1], sp.B) &&
                         isequal(got.r.x0_hash[1], start_fingerprint(x0)))
                    other += 1
                else
                    push!(R, got.r)
                    push!(F, got.f)
                end
            end
            isempty(R) && continue
            r = vcat(R...)
            # A run that threw returns no point: its counters are not measured, and its referee
            # rows are at its start. It counts in N, other and the time only.
            ok = [!isequal(x.flag[1], "error") for x in R]
            rk, Fk = r[ok, :], F[ok]
            z = [(i = findfirst(==(0.0), f.eps); i === nothing ? nothing : f[i, :]) for f in Fk]
            at0(col) = [x === nothing ? missing : x[col] for x in z]
            yes(v) = count(x -> isequal(x, 1), v)
            ref0 = yes(at0(:passed))
            ref6 = count(f -> any(x -> isequal(x.eps, 1e-6) && isequal(x.passed, 1), eachrow(f)),
                         Fk)
            refe = count(f -> any(x -> isequal(x, 1), f.passed), Fk)
            incomplete += count(f -> any(x -> !isequal(x, 1), f.referee_complete), F)
            noref += count(f -> nrow(f) == 0, F)
            for fl in r.flag
                fl in _OWN || (flags[fl] = get(flags, fl, 0) + 1)
            end
            res0 = [final_residual(x) for x in z]
            below = [string(count(v -> !ismissing(v) && v <= t, res0)) for t in _THRESHOLDS]
            Printf.format(tee, _ROW, c.label, mlabel, string(nrow(r)), string(ref0), string(ref6),
                          string(refe), below..., string(count(==("passed"), r.flag)),
                          string(count(==("maxiter"), r.flag)),
                          string(count(==("time_limit"), r.flag)),
                          string(count(fl -> !(fl in _OWN), r.flag)),
                          string(yes(at0(:lu_improves))),
                          show_or_dash(med(rk.iterations), "%.0f"),
                          show_or_dash(med(r.cpu_time), "%.3g"),
                          show_or_dash(med(rk.lp_calls), "%.0f"),
                          show_or_dash(med(rk.qp_calls), "%.0f"),
                          show_or_dash(med(at0(:nactive)), "%.0f"),
                          show_or_dash(med(at0(:active_rank)), "%.0f"))
        end
    end
    others = isempty(flags) ? "none" :
             join(["$k $v" for (k, v) in sort!(collect(flags); by = first)], ", ")
    println(tee, "  Runs not stored: $notrun. Stored with another B or start: $other. ",
            "Without referee rows (the referee threw): $noref. Referee reports out of time: ",
            "$incomplete. Other flags: $others.")
    outcome_table(db, tee, rows)
end

function summary(db, tee)
    println(tee, "\n--- Summary (synthetic_problem $SYNTHETIC_VERSION, seeds $(first(SEEDS))–",
            "$(last(SEEDS)), 2 starts each) ---")
    for (study, title, settings, specs) in studies()
        summary_study(db, tee, study, title, settings, specs)
    end
    println(tee, "\n  N: runs stored, of 20 per setting and method. ref0: the referee passes the ",
            "final point at ε = 0. ref6: at ε = 1e-6. refε: at some ε of ",
            "$(REFEREE_DEFAULTS.eps_list). r-4, r-6, ",
            "r-8: the final residual at ε = 0, min(ρ₋, ρ₊)/scale with ρ₊ only when its QP ended ",
            "ok, is at most 1e-4, 1e-6, 1e-8; a missing residual counts as above. stop: the ",
            "method's own stop (`passed`). cap: $MAXITER iterations. time: $TIME_LIMIT s. ",
            "other: any other flag, error included. LU: neither endpoint is higher at the end ",
            "than at the start, and one is lower. Medians: iterations, time, LP and QP calls, ",
            "and the active kinks and their rank at the ",
            "final point at ε = 0 (referee). A run that threw counts in N, other and the time ",
            "only. Study K: the starts lie on every kink, a control (sign-cell out of time with ",
            "no QP: interrupted while pruning). Per-level residuals: results/s30_referee.csv.")
end

function main()
    bad = [a for a in ARGS if !(a in FLAGS) && !startswith(a, "--study=") &&
                              !startswith(a, "--db=")]
    isempty(bad) || error("unknown arguments: $(join(bad, ", "))")
    quick, force = "--quick" in ARGS, "--force" in ARGS
    sarg = findfirst(a -> startswith(a, "--study="), ARGS)
    chosen = sarg === nothing ? ["A", "B", "S", "K"] :
             [uppercase(String(split(ARGS[sarg], "="; limit = 2)[2]))]
    all(in(("A", "B", "S", "K")), chosen) || error("--study needs A, B, S or K")
    darg = findfirst(a -> startswith(a, "--db="), ARGS)
    dbpath = darg === nothing ? IntervalDStat.DB_PATH :
             String(split(ARGS[darg], "="; limit = 2)[2])
    isempty(dbpath) && error("--db needs a path")

    logpath, tee, _ = setup_logging("s30_synthetic_benchmark")
    db = open_db(dbpath)
    try
        if "--export" in ARGS
            path = joinpath(IntervalDStat.JCODE_ROOT, "results", "s30_runs.csv")
            n = export_instance_runs_csv(db, path; generator = "synthetic_problem")
            println(tee, "Exported $n rows to $path")
            path = joinpath(IntervalDStat.JCODE_ROOT, "results", "s30_referee.csv")
            n = export_instance_referee_csv(db, path; generator = "synthetic_problem")
            println(tee, "Exported $n rows to $path")
            path = joinpath(IntervalDStat.JCODE_ROOT, "results", "s30_checkpoints.csv")
            n = export_checkpoints_csv(db, path; generator = "synthetic_problem")
            println(tee, "Exported $n rows to $path")
            return
        end
        if "--summary" in ARGS
            summary(db, tee)
            return
        end
        seeds = quick ? SEEDS[1:1] : SEEDS
        todo = [s for s in studies() if s[1] in chosen]
        println(tee, "=" ^ 78)
        println(tee, "  s30: the synthetic benchmark — $(Dates.now())")
        println(tee, "  Studies $(join(chosen, ", ")), seeds $(first(seeds))–$(last(seeds)). ",
                "maxiter $MAXITER, time limit $TIME_LIMIT s per run, referee limits ",
                "$(REFEREE_DEFAULTS.time_limit) s per call and $(REFEREE_DEFAULTS.solve_limit) ",
                "s per solve. Database $dbpath.")
        println(tee, "=" ^ 78)
        # Warm-up: every method of the chosen studies on a small convex and a small nonconvex
        # instance, whose h differ, and on a small instance of study K from its start x* + w,
        # where every kink is active. Not stored.
        println(tee, "  Warm-up (3 iterations per method, not stored):")
        specs = unique(MethodSpec[spec for s in todo for (_, spec) in s[4]])
        ws = [synthetic_problem(n = 3, K = 6, nA = 4, rank_A = 2, nonconvex = nc, seed = 1)
              for nc in (false, true)]
        wk = synthetic_problem(n = 4, K = 6, nA = 6, rank_A = 2, curvature = 0.0, seed = 1)
        pk, xk = wk.problem, null_starts(wk)[1][2]
        kink = IntervalCoefficientProblem(pk.name, pk.n, pk.K, pk.h, pk.∇h, pk.φ, pk.Jφ, pk.c,
                                          pk.r, xk)
        warmup!(specs, vcat([(problem = w.problem, B = w.B, kappa = nothing) for w in ws],
                            [(problem = kink, B = wk.B, kappa = nothing)]); io = tee)
        run_id = "s30-" * Dates.format(now(), "yyyymmdd-HHMMSS")
        for (study, title, settings, ms) in todo
            println(tee, "\n--- Study $study, $title: $(length(settings)) settings, ",
                    "$(length(seeds)) seeds, 2 starts, $(length(ms)) methods ---")
            run_study!(db, tee, study, settings, ms, seeds, force, run_id)
        end
        summary(db, tee)
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
