# ============================================================================
# s35: Starts at and near spurious Clarke-critical points (Section 6.4)
# ============================================================================
#
# The methods on problems whose point x* = 0 is endpoint-Clarke-critical and not LU d-stationary
# (src/spurious.jl). The question is which methods stop at such a point, end at one, or move on.
#   - Independent kinks (`spurious_problem`): n ∈ {10, 50}, |A| ∈ {n/2, n − 1}, and the excess
#     δ ∈ {1/8, 1} of the planted multiplier. The instances are paired across δ. With |A| = n
#     independent gradients the slope s would lie in their span, so n − 1 is the largest |A|.
#   - Dependent kinks (`spurious_dependent_problem`): n = 10, |A| = 20, rank 10, by rejection.
# Each setting has the seeds 1–5 and the starts x*, x* + 10⁻⁷e, x* + 10⁻⁴e and x* + 10⁻¹e, with e a
# random unit vector, for the methods of `method_specs()`. Every run goes through the run harness.
#
# What the runs can and cannot show. x* is not a minimizer, so they say nothing about reaching
# kinks. With B = 1 the model of prox-linear is the objective itself, so it and the weighted sum
# take one exact step. The step of the gH steepest descent method is 0 at x* by construction.
# Sign-cell enumeration stops at its cap on cells when the rank of the active gradients is above
# 16, since 2^17 > 65536. Ending near x* does not show that x* attracts the method: the problem
# can have LU d-stationary points close to x*.
#
# Without --force, the runs already stored are skipped, and a run recorded with another B or
# start is refused. A quick run is a subset of the full run, and its runs count for it.
#
# Usage:  cd jcode && julia --project=. scripts/s35_spurious_points.jl [flags]
#   --quick      the seed 1 only (a fifth of the runs)
#   --force      run again the runs already stored
#   --summary    print the summary of the stored runs, then exit
#   --export     write results/s35_runs.csv, results/s35_referee.csv and
#                results/s35_checkpoints.csv, then exit
#   --db=PATH    use the database at PATH instead of results/experiments_v2.db
#
# Output: tables results, history, referee, checkpoints and instances in
#         results/experiments_v2.db, the console and
#         results/logs/log_s35_spurious_points_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, Dates, LinearAlgebra, Printf, Statistics

const MAXITER = 1000               # the default cap of the drivers
const TIME_LIMIT = 60.0            # seconds per run
const SEEDS = 1:5
const B_RULE = "generator"
const GENERATOR = "spurious_problem"
const TOL = REFEREE_DEFAULTS.tol   # the tolerance of the common check
const FLAGS = ("--quick", "--force", "--summary", "--export")

# A setting: a label and the arguments of its generator other than the seed. `delta = nothing` is
# the dependent kind.
settings() = vcat([(label = @sprintf("n=%d |A|=%d δ=%g", n, m, δ), n = n, m = m, delta = δ)
                   for n in (10, 50) for m in (n ÷ 2, n - 1) for δ in (0.125, 1.0)],
                  [(label = "n=10 |A|=20 dep", n = 10, m = 20, delta = nothing)])

instance(c, seed) = c.delta === nothing ?
    spurious_dependent_problem(n = c.n, m = c.m, seed = seed) :
    spurious_problem(n = c.n, m = c.m, delta = c.delta, seed = seed)

# The arguments stored in the table `instances`, with delta = 0 for the dependent kind.
gen_args(c, seed) = (kind = c.delta === nothing ? "dependent" : "independent", n = c.n, m = c.m,
                     delta = c.delta === nothing ? 0.0 : c.delta, seed = seed)

function run_all!(db, tee, seeds, force::Bool, run_id::String)
    for c in settings(), seed in seeds
        sp = instance(c, seed)
        p = sp.problem
        record_instance!(db, p.name, GENERATOR, SPURIOUS_VERSION, gen_args(c, seed), sp.B)
        for (label, x0) in spurious_starts(sp, seed), spec in method_specs()
            out = run_and_record!(db, spec, p, x0, label; B = sp.B, B_rule = B_RULE,
                                  maxiter = MAXITER, time_limit = TIME_LIMIT, run_id = run_id,
                                  force = force, xstar = sp.xstar)
            if out.status == :skipped
                @printf(tee, "  %-18s %2d %-8s %-14s stored\n", c.label, seed, label, spec.name)
                continue
            end
            r = out.result
            @printf(tee, "  %-18s %2d %-8s %-14s %-17s %5d it %8.2f s  ‖x̂−x*‖ %8.2e (%s)\n",
                    c.label, seed, label, spec.name, string(r.flag), r.iterations, r.cpu_time,
                    norm(r.x .- sp.xstar), string(out.status))
            out.error === nothing || println(tee, "    error: ", out.error)
            flush(tee)
        end
    end
end

show_or_dash(v, fmt) = v === nothing ? "—" : Printf.format(Printf.Format(fmt), v)
med(v) = (w = collect(skipmissing(v)); isempty(w) ? nothing : median(w))

const _ROW = Printf.Format("  %-18s %-8s %-14s %2s %5s %5s %5s %5s %4s %4s %4s %9s %9s %3s " *
                           "%6s %8s  %s\n")

# The instances: the data drawn until one was accepted, the least ‖a‖ and the LP value ω.
function census(tee)
    println(tee, "  Instances (accepted draws of all draws; ω the LP value, 1 or more at an LU ",
            "d-stationary point):")
    for c in settings()
        sps = [instance(c, seed) for seed in SEEDS]
        draws = sum(sp.info.draws for sp in sps)
        ω = [sp.info.omega for sp in sps]
        @printf(tee, "  %-18s %d of %d, ω in [%.3g, %.3g]\n", c.label, length(sps), draws,
                extrema(ω)...)
    end
end

function summary(db, tee)
    q(sql, key) = DataFrame(IntervalDStat.DBInterface.execute(db, sql, key))
    w = "WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?"
    println(tee, "\n--- Summary ($GENERATOR $SPURIOUS_VERSION, seeds $(first(SEEDS))–",
            "$(last(SEEDS))) ---")
    census(tee)
    println(tee)
    Printf.format(tee, _ROW, "setting", "start", "method", "N", "stop0", "cut0", "clk0", "clk6",
                  "ref6", "refε", "unas", "‖x̂−x*‖", "least", "LU", "iter", "time s", "flags")
    notrun = other = 0
    rows = []                                 # for `outcome_table`
    for c in settings()
        sps = [(seed, instance(c, seed)) for seed in SEEDS]
        labels = first.(spurious_starts(sps[1][2], SEEDS[1]))
        for (i, label) in enumerate(labels), spec in method_specs()
            h = config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT,
                                B_rule = B_RULE).hash
            push!(rows, (label = "$(c.label) $label", method = spec.name,
                         runs = [(hash = h, problem = sp.problem, init = label,
                                  x0 = spurious_starts(sp, seed)[i][2], B = sp.B)
                                 for (seed, sp) in sps]))
            R, F = DataFrame[], DataFrame[]
            for (seed, sp) in sps
                key = (h, sp.problem.name, sp.problem.n, label)
                r = q("SELECT flag, iterations, cpu_time, dist_final, dist_min, B, x0_hash " *
                      "FROM results $w", key)
                if nrow(r) == 0
                    notrun += 1
                elseif !(isequal(r.B[1], sp.B) &&
                         isequal(r.x0_hash[1], start_fingerprint(spurious_starts(sp, seed)[i][2])))
                    other += 1
                else
                    push!(R, r)
                    push!(F, q("SELECT eps, passed, clarke, clarke_status, lu_improves, " *
                               "rho_plus_status FROM referee $w ORDER BY eps", key))
                end
            end
            isempty(R) && continue
            r = vcat(R...)
            at(f, ε) = (j = findfirst(==(ε), f.eps); j === nothing ? nothing : f[j, :])
            # Clarke pass, check fail at level ε: the Clarke-type residual passes, and the common
            # check rejects the point. A point without a verdict (`unassessed`) is counted apart.
            clk(f, ε) = (x = at(f, ε); !unassessed(x) && isequal(x.clarke_status, "ok") &&
                         !ismissing(x.clarke) && x.clarke <= TOL && isequal(x.passed, 0))
            pass(f, ε) = (x = at(f, ε); x !== nothing && isequal(x.passed, 1))
            col(f, s) = (x = at(f, 0.0); x === nothing ? missing : x[s])
            flags = Dict{String,Int}()
            foreach(fl -> flags[fl] = get(flags, fl, 0) + 1, r.flag)
            Printf.format(tee, _ROW, c.label, label, spec.name, string(nrow(r)),
                          string(count((r.iterations .== 0) .& (r.flag .== "passed"))),
                          string(count((r.iterations .== 0) .& (r.flag .!= "passed"))),
                          string(count(f -> clk(f, 0.0), F)), string(count(f -> clk(f, 1e-6), F)),
                          string(count(f -> pass(f, 1e-6), F)),
                          string(count(f -> any(isequal(1), f.passed), F)),
                          string(count(f -> unassessed(at(f, 1e-6)), F)),
                          show_or_dash(med(r.dist_final), "%.2e"),
                          show_or_dash(med(r.dist_min), "%.2e"),
                          string(count(f -> isequal(col(f, :lu_improves), 1), F)),
                          show_or_dash(med(r.iterations), "%.0f"),
                          show_or_dash(med(r.cpu_time), "%.3g"),
                          join(["$k $v" for (k, v) in sort!(collect(flags); by = first)], ", "))
        end
    end
    println(tee, "\n  Runs not stored: $notrun. Stored with another B or start: $other.")
    println(tee, "  N: runs stored, of $(length(SEEDS)). stop0: stopped at the start by the ",
            "method's own test. cut0: ended at the start for another reason (a cap, the time ",
            "limit, stagnation). clk0, clk6: the final point passes the Clarke-type condition ",
            "and the common check rejects it, both at the level ε = 0 or 1e-6 and the tolerance ",
            "$TOL. This is the outcome of the check, not a proof that the point is not ",
            "stationary. ref6, refε: the common check passes the final point at ε = 1e-6, at ",
            "some ε. unas: it gives no verdict at ε = 1e-6. ",
            "‖x̂−x*‖ and least: the medians of the final distance to x* and of the least one ",
            "along the run. LU: neither endpoint is higher at the end than at the start, and one ",
            "is lower. Level 0 says little here: a ",
            "final point lies on a kink only up to rounding.")
    outcome_table(db, tee, rows)
end

function main()
    bad = [a for a in ARGS if !(a in FLAGS) && !startswith(a, "--db=")]
    isempty(bad) || error("unknown arguments: $(join(bad, ", "))")
    darg = findfirst(a -> startswith(a, "--db="), ARGS)
    dbpath = darg === nothing ? IntervalDStat.DB_PATH :
             String(split(ARGS[darg], "="; limit = 2)[2])
    isempty(dbpath) && error("--db needs a path")

    logpath, tee, _ = setup_logging("s35_spurious_points")
    db = open_db(dbpath)
    try
        if "--export" in ARGS
            out(name) = joinpath(IntervalDStat.JCODE_ROOT, "results", "s35_$name.csv")
            for (name, f) in (("runs", export_instance_runs_csv),
                              ("referee", export_instance_referee_csv),
                              ("checkpoints", export_checkpoints_csv))
                n = f(db, out(name); generator = GENERATOR)
                println(tee, "Exported $n rows to $(out(name))")
            end
            return
        end
        if "--summary" in ARGS
            summary(db, tee)
            return
        end
        seeds = "--quick" in ARGS ? SEEDS[1:1] : SEEDS
        println(tee, "=" ^ 78)
        println(tee, "  s35: starts at and near spurious points — $(Dates.now())")
        println(tee, "  Seeds $(first(seeds))–$(last(seeds)). maxiter $MAXITER, time limit ",
                "$TIME_LIMIT s per run. Database $dbpath.")
        println(tee, "=" ^ 78)
        println(tee, "  Warm-up (3 iterations per method, not stored):")
        ws = [spurious_problem(n = 4, m = 2, delta = 1.0, seed = 900),
              spurious_dependent_problem(n = 3, m = 5, seed = 900)]
        warmup!(method_specs(), [(problem = w.problem, B = w.B, kappa = nothing) for w in ws];
                io = tee)
        run_id = "s35-" * Dates.format(now(), "yyyymmdd-HHMMSS")
        println(tee, "\n--- $(length(settings())) settings, $(length(seeds)) seeds, 4 starts, ",
                "$(length(method_specs())) methods ---")
        run_all!(db, tee, seeds, "--force" in ARGS, run_id)
        summary(db, tee)
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
