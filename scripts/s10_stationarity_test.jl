# ============================================================================
# s10: The test of stationarity on random first-order data (Section 6.2)
# ============================================================================
#
# Each instance is first-order data (a, s, Q) at an endpoint-Clarke-critical point, with m active
# kinks (`clarke_critical_data`).
#   Study A, false certificates: the share of instances that are not LU d-stationary, decided by
#     the LP test of LU d-stationarity (Section 4.1), over n, m, the rank of Q and the multiplier
#     σ of s, with the sign-cell reference for m ≤ 8. s = 0 is the control of part (b) of the
#     theorem on Clarke criticality (Section 3). The direction v of s is drawn in ℝⁿ ("free"),
#     and, where rank Q < n and σ > 0, also in range(Q) ("range"). With rank Q < n a free v
#     usually lies outside range(Q), and then σ cannot change the decision, so the range rows show
#     the effect of the size of s there. The free rows are the control. The decision is exact in
#     the collinear case, which is checked on every row from the stored data. An LP margin within
#     10⁻⁹ of 1 is undecided: such rows are left out of the rates and counted apart.
#   Study B, cost: the time of the LP test of LU d-stationarity (Section 4.1) against the
#     sign-cell enumeration as m grows, the enumeration capped at 30 s per instance. The exact
#     decision is not timed.
# Every instance is one row of the table `stat_tests`, keyed by the data version, the study and
# the arguments, so a run that stops resumes where it stopped. A quick run computes a subset of
# the full grid, and its rows count for the full run.
#
# Usage:  cd jcode && julia --project=. scripts/s10_stationarity_test.jl [flags]
#   --quick      a small grid: n ∈ {2, 5}, m ∈ {1, 2, 4} and 10 seeds; study B up to m = 6, 2 seeds
#   --study=A    one study only (A or B; default both)
#   --force      recompute the rows already stored
#   --summary    print the summary of the stored rows, then exit
#   --export     write results/s10_stat_tests.csv, then exit
#   --db=PATH    use the database at PATH instead of results/experiments_v2.db
#
# Output: table `stat_tests` in results/experiments_v2.db, the console and
#         results/logs/log_s10_stationarity_test_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, Dates, LinearAlgebra, Printf, Statistics

const CELL_LIMIT = 30.0            # seconds per sign-cell enumeration
const CELLS_MAX_M_A = 8            # study A runs the sign-cell reference for m ≤ 8
const SEEDS_A = 10_001:10_100      # not the seeds of the tests
const SEEDS_B = 20_001:20_005
const FLAGS = ("--quick", "--force", "--summary", "--export")
const BUDGET = ("no_time", "time_limit")    # the statuses of an enumeration cut by the cap

# Study A: every (n, m, ρ, σ), with ρ ∈ {1, ⌈min(n, m)/2⌉, min(n, m)}, duplicates removed, and
# v free. Where ρ < n and σ > 0, the same cell again with v in range(Q). (With σ = 0, s = 0 in
# both modes, and with ρ = n every v lies in range(Q).)
function grid_A(quick::Bool)
    cells = NamedTuple[]
    for n in (quick ? (2, 5) : (2, 5, 10, 20)), m in (quick ? (1, 2, 4) : (1, 2, 4, 8, 12))
        r = min(n, m)
        for ρ in unique((1, cld(r, 2), r)), σ in (0.0, 0.25, 1.0, 4.0)
            push!(cells, (n = n, m = m, rank = ρ, s_scale = σ, s_mode = "free"))
            (ρ < n && σ > 0) &&
                push!(cells, (n = n, m = m, rank = ρ, s_scale = σ, s_mode = "range"))
        end
    end
    return cells
end

# Study B: n = 10, full rank, σ = 1, v free, m = 2, 4, …, 20.
grid_B(quick::Bool) = [(n = 10, m = m, rank = min(10, m), s_scale = 1.0, s_mode = "free")
                       for m in (quick ? (2, 4, 6) : 2:2:20)]

# The rows of one cell that are not stored yet (all of them with --force), computed, then written
# in one transaction. Returns the new rows.
function run_cell!(db, study::String, c, seeds, cells::Bool, force::Bool, run_id::String)
    rows = []
    for seed in seeds
        !force && stat_test_done(db, STAT_TESTS_VERSION, study, c.n, c.m, c.rank, c.s_scale,
                                 c.s_mode, seed) && continue
        d = clarke_critical_data(; n = c.n, m = c.m, rank = c.rank, s_scale = c.s_scale,
                                 s_in_range = c.s_mode == "range", seed = seed)
        r = stat_test(d.data; cells = cells, cell_time = CELL_LIMIT)
        key = (version = STAT_TESTS_VERSION, study = study, n = c.n, m = c.m, rank_q = c.rank,
               s_scale = c.s_scale, s_mode = c.s_mode, seed = seed, data_hash = d.info.hash,
               norm_a = norm(d.data.a), s_ratio = d.info.s_ratio)
        push!(rows, merge(key, r, (cell_limit = cells ? CELL_LIMIT : NaN, run_id = run_id)))
    end
    isempty(rows) || insert_stat_tests!(db, rows)
    return rows
end

yes(v) = coalesce.(v, false)       # a missing comparison counts as false

# A value for the summary, or "—" when there is none.
show_or_dash(v, fmt) = v === nothing ? "—" : Printf.format(Printf.Format(fmt), v)
maybe(f, v) = isempty(v) ? nothing : f(v)

# The summary of the stored rows of the current data version.
function summary(db, tee)
    df = DataFrame(IntervalDStat.DBInterface.execute(db,
                   "SELECT * FROM stat_tests WHERE version = ?", (STAT_TESTS_VERSION,)))
    println(tee, "\n--- Summary (data version $STAT_TESTS_VERSION, $(nrow(df)) rows) ---")
    nrow(df) == 0 && return
    A = df[df.study .== "A", :]
    if nrow(A) > 0
        println(tee, "\n  Study A: endpoint-Clarke-critical points that are not LU d-stationary")
        @printf(tee, "  %4s %4s %4s %6s %5s %5s %6s %5s %7s %5s %5s %5s %5s %10s %8s\n", "n",
                "m", "rank", "σ", "v", "N", "notLU", "undec", "rate", "LP!ok", "C!ok", "ref",
                "agree", "maxClarke", "LP ms")
        for g in groupby(A, [:n, :m, :rank_q, :s_scale, :s_mode]; sort = true)
            ok = yes(g.lp_status .== "ok")
            decided = yes(g.decision .>= 0)
            nfalse = count(yes(g.decision .== 0))
            cok = yes(g.clarke_status .== "ok")
            ref = yes(g.cell_status .== "ok")
            agree = count(ref .& decided .& yes(g.cell_decision .== g.decision))
            rate = count(decided) > 0 ? nfalse / count(decided) : nothing
            maxc = maybe(maximum, collect(skipmissing(g.clarke[cok])))
            lpms = maybe(median, collect(skipmissing(g.lp_time[ok])))
            @printf(tee, "  %4d %4d %4d %6.2f %5s %5d %6d %5d %7s %5d %5d %5d %5d %10s %8s\n",
                    g.n[1], g.m[1], g.rank_q[1], g.s_scale[1], g.s_mode[1], nrow(g), nfalse,
                    count(.!decided), show_or_dash(rate, "%.3f"), count(.!ok), count(.!cok),
                    count(ref), agree, show_or_dash(maxc, "%.2e"),
                    show_or_dash(lpms === nothing ? nothing : 1000 * lpms, "%.3f"))
        end
        basis(b) = count(yes(A.decision_basis .== b))
        println(tee, "  σ: the multiplier of s = σv. v: drawn free in ℝⁿ, or in range(Q). notLU: ",
                "not LU d-stationary. undec: undecided. rate: notLU over the decided rows (— if ",
                "none). LP!ok, C!ok: LPs and Clarke residuals that did not end ok. maxClarke: ",
                "over the Clarke residuals that did. ref: complete sign-cell references, agree: ",
                "those that agree with a decided row. Decided exactly (cases (i) and (ii)): ",
                "$(basis("exact")). Undecided: $(basis("tie")) LP margins within ",
                "$STAT_TIE of 1, $(basis("inexact")) collinear in floating point only, ",
                "$(basis("failed")) failed.")
    end
    Bd = df[df.study .== "B", :]
    if nrow(Bd) > 0
        println(tee, "\n  Study B: the LP against the sign-cell enumeration (cap $CELL_LIMIT s)")
        @printf(tee, "  %4s %4s %5s %5s %10s %12s %15s %5s %6s %5s\n", "m", "N", "LP!ok",
                "undec", "LP ms", "cells s", "cells done", "cut", "failed", "agree")
        for g in groupby(Bd, :m; sort = true)
            ok = yes(g.lp_status .== "ok")
            decided = yes(g.decision .>= 0)
            ref = yes(g.cell_status .== "ok")
            cut = count(yes(in.(g.cell_status, Ref(BUDGET))))
            failed = nrow(g) - count(ref) - cut
            agree = count(ref .& decided .& yes(g.cell_decision .== g.decision))
            lpms = maybe(median, collect(skipmissing(g.lp_time[ok])))
            @printf(tee, "  %4d %4d %5d %5d %10s %12.4f %7d/%-7d %5d %6d %5d\n", g.m[1],
                    nrow(g), count(.!ok), count(.!decided),
                    show_or_dash(lpms === nothing ? nothing : 1000 * lpms, "%.3f"),
                    median(skipmissing(g.cell_time)), minimum(g.cell_done), 2^g.m[1], cut,
                    failed, agree)
        end
        println(tee, "  Medians over the seeds. LP ms: the LP test only, the exact ",
                "decision excluded, over the LPs that ended ok. cells s: the enumeration time, ",
                "a cut one counted at the cap. ",
                "cells done: the fewest cell LPs completed by any seed, out of 2^m. cut: ",
                "stopped by the cap. failed: a cell LP that ended otherwise.")
    end
end

function main()
    bad = [a for a in ARGS if !(a in FLAGS) && !startswith(a, "--study=") &&
                              !startswith(a, "--db=")]
    isempty(bad) || error("unknown arguments: $(join(bad, ", "))")
    quick, force = "--quick" in ARGS, "--force" in ARGS
    sarg = findfirst(a -> startswith(a, "--study="), ARGS)
    studies = sarg === nothing ? ["A", "B"] :
              [uppercase(String(split(ARGS[sarg], "="; limit = 2)[2]))]
    all(in(("A", "B")), studies) || error("--study needs A or B")
    darg = findfirst(a -> startswith(a, "--db="), ARGS)
    dbpath = darg === nothing ? IntervalDStat.DB_PATH :
             String(split(ARGS[darg], "="; limit = 2)[2])
    isempty(dbpath) && error("--db needs a path")

    logpath, tee, _ = setup_logging("s10_stationarity_test")
    db = open_db(dbpath)
    try
        if "--export" in ARGS
            path = joinpath(IntervalDStat.JCODE_ROOT, "results", "s10_stat_tests.csv")
            println(tee, "Exported $(export_stat_tests_csv(db, path)) rows to $path")
            return
        end
        if "--summary" in ARGS
            summary(db, tee)
            return
        end
        println(tee, "=" ^ 78)
        println(tee, "  s10: the test of stationarity — $(Dates.now())")
        println(tee, "  Data version $STAT_TESTS_VERSION. Studies $(join(studies, ", "))",
                quick ? ", quick grid." : ".", " Database $dbpath.")
        println(tee, "=" ^ 78)
        # Warm-up: every check once, on a small instance, before the timed rows. Not stored.
        w = clarke_critical_data(; n = 2, m = 2, rank = 1, s_scale = 1.0, seed = 1)
        stat_test(w.data; cells = true, cell_time = CELL_LIMIT)
        println(tee, "  Warm-up done")
        run_id = "s10-" * Dates.format(now(), "yyyymmdd-HHMMSS")

        if "A" in studies
            seeds = quick ? SEEDS_A[1:10] : SEEDS_A
            println(tee, "\n--- Study A: $(length(grid_A(quick))) cells, ",
                    "$(length(seeds)) seeds ---")
            for c in grid_A(quick)
                rows = run_cell!(db, "A", c, seeds, c.m <= CELLS_MAX_M_A, force, run_id)
                nf = count(r -> r.decision == 0, rows)
                @printf(tee, "  n = %-3d m = %-3d rank = %-3d σ = %-5.2f v %-5s %4d new, %4d %s\n",
                        c.n, c.m, c.rank, c.s_scale, c.s_mode, length(rows), nf, "not LU")
                flush(tee)
            end
        end
        if "B" in studies
            seeds = quick ? SEEDS_B[1:2] : SEEDS_B
            println(tee, "\n--- Study B: $(length(grid_B(quick))) cells, ",
                    "$(length(seeds)) seeds ---")
            for c in grid_B(quick)
                rows = run_cell!(db, "B", c, seeds, true, force, run_id)
                tl = isempty(rows) ? NaN : maximum(r.cell_time for r in rows)
                @printf(tee, "  m = %-3d  %2d new rows, longest enumeration %8.3f s\n", c.m,
                        length(rows), tl)
                flush(tee)
            end
        end
        summary(db, tee)
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
