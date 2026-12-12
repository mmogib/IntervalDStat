# ============================================================================
# s20: The illustrations on the paper's examples, n ≤ 2 (Section 6.3), data only
# ============================================================================
#
# The methods of `method_specs()`, with their defaults, from the points that the paper
# discusses.
#   - spurious_clarke_2d (the example of a spurious Clarke-critical point, Section 3) from x = 0,
#     endpoint-Clarke-critical but not LU d-stationary;
#   - not_closed_1d (the example where the set of LU d-stationary points is not closed, Section 3)
#     from x = −1, LU d-stationary on the branch η ≤ −1 of the dual form of the LP test of LU
#     d-stationarity (Section 4.1), and from x = 0, which is not LU d-stationary;
#   - mondal_ghosh_2d (the example of Section 1 on the Mondal–Ghosh method, with a ridge,
#     problems.jl) from x = 0, where the subproblem value of that method is zero while
#     d = (−1, 1) lowers both endpoints. The weighted sum is not run here: its steps can leave the
#     sublevel set of f₊ on which B = 4 is valid, and no global B exists for this problem.
# Every run goes through the run harness, so the referee judges its final point, and its iterates
# go to the table `paths` for the figures of s70, which also draws the contours from the problems.
# The summary gives, per run, the flag, the iterations, the endpoints at the start and at the end,
# the referee verdicts, and the largest one-step change of each endpoint along the path.
#
# Without --force, the runs already stored are skipped, and a run recorded with another B or
# start is refused. A run stored without its path, after an interruption, needs --force.
#
# Usage:  cd jcode && julia --project=. scripts/s20_illustrations.jl [flags]
#   --force      run again the runs already stored
#   --summary    print the summary of the stored runs, then exit
#   --export     write results/s20_paths.csv, then exit
#   --db=PATH    use the database at PATH instead of results/experiments_v2.db
#
# Output: tables results, history, referee and paths in results/experiments_v2.db, the console and
#         results/logs/log_s20_illustrations_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, Dates, Printf

const MAXITER = 1000               # the default cap of the drivers
const TIME_LIMIT = 60.0            # seconds per run
const FLAGS = ("--force", "--summary", "--export")

# The instances: the problem, B with the label of its rule, and the starts as (label, point).
# Any B > 0 is valid for affine data, and B = 4 for mondal_ghosh_2d from x = 0 (problems.jl), on
# the sublevel set of f₊ only (`global_B = false`).
instances() = [
    (problem = get_problem("spurious_clarke_2d"), B = 1.0, B_rule = "unit", global_B = true,
     starts = [("x=0", [0.0, 0.0])]),
    (problem = get_problem("not_closed_1d"), B = 1.0, B_rule = "unit", global_B = true,
     starts = [("x=-1", [-1.0]), ("x=0", [0.0])]),
    (problem = get_problem("mondal_ghosh_2d"), B = 4.0, B_rule = "analytic", global_B = false,
     starts = [("x=0", [0.0, 0.0])]),
]

# The methods run on an instance. The weighted sum needs a global B.
methods_for(ins) = [s for s in method_specs() if ins.global_B || s.name != "weighted_sum"]

run_hash(spec, ins) =
    config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT, B_rule = ins.B_rule).hash

# Every run goes through the harness with the user's --force only. Unless forced, the harness
# refuses a run recorded with another B or start, and skips a complete run. A skipped run whose
# path is missing, which only an interruption between the two writes leaves, needs --force, since
# its iterates are stored nowhere else. Returns the count of those.
function run_all!(db, tee, force::Bool, run_id::String)
    nopath = 0
    for ins in instances(), (label, x0) in ins.starts, spec in methods_for(ins)
        p = ins.problem
        out = run_and_record!(db, spec, p, x0, label; B = ins.B, B_rule = ins.B_rule,
                              maxiter = MAXITER, time_limit = TIME_LIMIT, run_id = run_id,
                              force = force)
        if out.status == :skipped
            done = paths_done(db, out.hash, p.name, p.n, label)
            done || (nopath += 1)
            @printf(tee, "  %-18s %-5s %-13s %s\n", p.name, label, spec.name,
                    done ? "stored" : "stored without its path")
            continue
        end
        insert_paths!(db, out.hash, p, label, x0, out.result, run_id)
        @printf(tee, "  %-18s %-5s %-13s %-14s %4d iterations (%s)\n", p.name, label,
                spec.name, string(out.result.flag), out.result.iterations, string(out.status))
        out.error === nothing || println(tee, "    error: ", out.error)
        flush(tee)
    end
    nopath == 0 || println(tee, "  $nopath runs are stored without their path: run s20 again ",
                           "with --force.")
    return nopath
end

yesno(v) = ismissing(v) ? "—" : v == 1 ? "yes" : "no"
show_or_dash(v, fmt) = v === nothing ? "—" : Printf.format(Printf.Format(fmt), v)

# The largest one-step change of an endpoint along a path, or `nothing` for a path of one point
# or with a missing value. A value ≤ 0 means that the endpoint never rose.
function largest_rise(f)
    (length(f) >= 2 && !any(ismissing, f)) || return nothing
    return maximum(diff(Float64.(f)))
end

# The referee's residual at ε = 0, min(ρ₋, ρ₊) divided by its scale, with ρ₊ only when its QP
# ended ok, as in its pass rule (referee.jl), or `nothing` when neither is available.
function residual(ref, z)
    z === nothing && return nothing
    ok(v) = !ismissing(v) && !isnan(v)
    v = Float64[]
    ok(ref.rho_minus[z]) && push!(v, ref.rho_minus[z])
    isequal(ref.rho_plus_status[z], "ok") && ok(ref.rho_plus[z]) && push!(v, ref.rho_plus[z])
    return isempty(v) ? nothing : minimum(v)
end

const _ROW = Printf.Format("  %-18s %-5s %-13s %-14s %5s %10s %10s %10s %10s %4s %6s %7s " *
                           "%3s %9s %9s\n")

# The summary of the stored runs of s20. A run stored with another B or start than s20's is only
# flagged, and the columns from the path need a current path (`paths_done`).
function summary(db, tee)
    q(sql, key) = DataFrame(IntervalDStat.DBInterface.execute(db, sql, key))
    w = "WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?"
    println(tee, "\n--- Summary ---")
    Printf.format(tee, _ROW, "problem", "start", "method", "flag", "iter", "f₋ start",
                  "f₊ start", "f₋ end", "f₊ end", "ref0", "ref ε", "res", "LU", "rise f₋",
                  "rise f₊")
    incomplete = nopath = other = 0
    for ins in instances(), (label, x0) in ins.starts, spec in methods_for(ins)
        p = ins.problem
        key = (run_hash(spec, ins), p.name, p.n, label)
        # One read transaction per run, so that its rows belong together.
        got = IntervalDStat._in_transaction(db) do
            res = q("SELECT flag, iterations, f_lower, f_upper, B, x0_hash FROM results $w", key)
            nrow(res) == 0 && return (r = res, pa = nothing, ref = nothing)
            (r = res,
             pa = paths_done(db, key...) ?
                  q("SELECT k, f_lower, f_upper FROM paths $w ORDER BY k", key) : nothing,
             ref = q("SELECT eps, passed, rho_minus, rho_plus, rho_plus_status, lu_improves, " *
                     "referee_complete FROM referee $w ORDER BY eps", key))
        end
        r, pa, ref = got.r, got.pa, got.ref
        if nrow(r) == 0
            @printf(tee, "  %-18s %-5s %-13s not run\n", p.name, label, spec.name)
            continue
        end
        if !(isequal(r.B[1], ins.B) && isequal(r.x0_hash[1], start_fingerprint(x0)))
            other += 1
            @printf(tee, "  %-18s %-5s %-13s stored with another B or start\n", p.name, label,
                    spec.name)
            continue
        end
        pa === nothing && (nopath += 1)
        incomplete += count(v -> !isequal(v, 1), ref.referee_complete)
        z = findfirst(==(0.0), ref.eps)
        pass = ref.eps[findall(v -> isequal(v, 1), ref.passed)]
        f0(c) = pa === nothing || ismissing(pa[1, c]) ? nothing : pa[1, c]
        fe(c) = ismissing(r[1, c]) ? nothing : r[1, c]
        rise(c) = pa === nothing ? nothing : largest_rise(pa[!, c])
        Printf.format(tee, _ROW, p.name, label, spec.name, r.flag[1], string(r.iterations[1]),
                      show_or_dash(f0(:f_lower), "%.4f"), show_or_dash(f0(:f_upper), "%.4f"),
                      show_or_dash(fe(:f_lower), "%.4f"), show_or_dash(fe(:f_upper), "%.4f"),
                      z === nothing ? "—" : yesno(ref.passed[z]),
                      isempty(pass) ? "—" : show_or_dash(minimum(pass), "%.0e"),
                      show_or_dash(residual(ref, z), "%.1e"),
                      z === nothing ? "—" : yesno(ref.lu_improves[z]),
                      show_or_dash(rise(:f_lower), "%.2e"), show_or_dash(rise(:f_upper), "%.2e"))
    end
    println(tee, "  ref0: the referee passes the final point at ε = 0. ref ε: the smallest ε at ",
            "which it passes (— if none). res: the referee's residual min(ρ₋, ρ₊) at ε = 0, ",
            "scaled. It passes when res ≤ tol = $(REFEREE_DEFAULTS.tol), or when case (ii) ",
            "holds exactly with |η| ≥ 1 − tol. LU: neither endpoint is higher at the end than ",
            "at the start, and one is lower. rise: the largest one-step change of the endpoint ",
            "along the path, ≤ 0 if it never rose (— for a path of one point, or without its ",
            "path). Referee rows that ran out of time: $incomplete. Runs without their path: ",
            "$nopath. Runs stored with another B or start: $other.")
end

function main()
    bad = [a for a in ARGS if !(a in FLAGS) && !startswith(a, "--db=")]
    isempty(bad) || error("unknown arguments: $(join(bad, ", "))")
    force = "--force" in ARGS
    darg = findfirst(a -> startswith(a, "--db="), ARGS)
    dbpath = darg === nothing ? IntervalDStat.DB_PATH :
             String(split(ARGS[darg], "="; limit = 2)[2])
    isempty(dbpath) && error("--db needs a path")

    logpath, tee, _ = setup_logging("s20_illustrations")
    db = open_db(dbpath)
    try
        if "--export" in ARGS
            path = joinpath(IntervalDStat.JCODE_ROOT, "results", "s20_paths.csv")
            println(tee, "Exported $(export_paths_csv(db, path)) rows to $path")
            return
        end
        if "--summary" in ARGS
            summary(db, tee)
            return
        end
        println(tee, "=" ^ 78)
        println(tee, "  s20: the illustrations — $(Dates.now())")
        println(tee, "  maxiter $MAXITER, time limit $TIME_LIMIT s per run, referee limits ",
                "$(REFEREE_DEFAULTS.time_limit) s per call and $(REFEREE_DEFAULTS.solve_limit) ",
                "s per solve. Database $dbpath.")
        println(tee, "=" ^ 78)
        println(tee, "  Warm-up (3 iterations per method, not stored):")
        for ins in instances()               # the methods of the runs only (`methods_for`)
            warmup!(methods_for(ins), [(problem = ins.problem, B = ins.B, kappa = nothing)];
                    io = tee)
        end
        run_id = "s20-" * Dates.format(now(), "yyyymmdd-HHMMSS")
        println(tee, "\n--- Runs ---")
        run_all!(db, tee, force, run_id)
        summary(db, tee)
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
