# ============================================================================
# s70_tables: the tables of Section 6, from the saved results (no plotting)
# ============================================================================
#
# Every table of Section 6 from results/experiments_v2.db, read-only, with no method run again.
# The shared rules (cohorts, referee levels, residual, rises, controls) are in s70_common.jl. Each
# table is a LaTeX tabular for \input in Section 6 or in the supplement, whose caption stays in the
# LaTeX source, except `benchmarks`: a longtable, which holds its own caption and label. The file
# names and every label are in the words of the paper.
#   s10: `stationarity_full_rank` (supplement), the Clarke-critical instances that are not LU
#     d-stationary, at full rank, split by the mode of v where range(Q) is a proper subspace.
#   s20: `examples` (supplement), the 23 runs on the examples.
#   s35: `spurious`, the runs from the spurious points, one row per method.
#   s30, s40, s50: `benchmarks` (supplement), one block per family and one row per method, with
#     radius repair also by size, and the variants of s30 S beside their methods on the base
#     setting; and `totals`, per method the sums of its counts over the families, without the
#     variants.
#   s30, s35, s40, s50: `flags` (supplement), the terminations of each method against the final
#     residual at level 10⁻⁶, over the runs of `spurious` and `benchmarks` without the variants.
#
# Usage:  cd jcode && julia --project=. scripts/s70_tables.jl [flags]
#         julia --project=. scripts/s70_tables.jl --only=s10 --db=results/experiments.db
#   --only=s10,s20,s30,s35,s40,s50   the outputs of these scripts only (default all but s10,
#                                whose rows are in the database of release v1.0.0: the second
#                                line). `benchmarks` and `totals` need s30, s40 and s50, `flags`
#                                also s35.
#   --db=PATH                    read the database at PATH instead of results/experiments_v2.db
#   --out=DIR                    write every output, the log included, under DIR instead
#
# Output: output/tables/*.tex (the names above), the console and
#         results/logs/log_s70_tables_<timestamp>.txt, which lists each output with its cohort and
#         counts.
# ============================================================================

include(joinpath(@__DIR__, "s70_common.jl"))
using Dates

tablepath(name) = joinpath(tables_dir(), name * ".tex")

# A tabular: the header lines, then the body, with a rule before each row index in `breaks`.
function tabular(colspec, header::Vector{String}, body::Vector{Vector{String}}, breaks)
    io = IOBuffer()
    println(io, "\\begin{tabular}{", colspec, "}")
    println(io, "\\toprule")
    foreach(l -> println(io, l), header)
    println(io, "\\midrule")
    for (i, row) in enumerate(body)
        i in breaks && println(io, "\\midrule")
        println(io, join(row, " & "), " \\\\")
    end
    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    return String(take!(io))
end

function emit(tee, name, content, cohort)
    path = write_atomic(tablepath(name), content)
    println(tee, "  ", path, ": ", cohort)
end

# ============================================================================
# Section 6.2, s10
# ============================================================================

const SIGMAS = (0.0, 0.25, 1.0, 4.0)

# A cell of Table 1: the instances that are not LU d-stationary (decision 0), with the undecided
# ones (ties, decision < 0) in parentheses. "k/N" when the cell does not hold 100 instances.
function t1_cell(g)
    nrow(g) == 0 && return ""
    bad = count(isequal(0), g.decision)
    und = count(v -> !(isequal(v, 0) || isequal(v, 1)), g.decision)
    s = nrow(g) == 100 ? string(bad) : "$bad/$(nrow(g))"
    return und > 0 ? s * " ($und)" : s
end

function t1_rows(A, cells)
    body, breaks, used = Vector{String}[], Int[], 0
    lastn = nothing
    medrat = Dict(σ => Float64[] for σ in SIGMAS)
    for (n, m, ρ) in cells
        modes = ρ < n ? ("free", "range") : ("free",)
        lastn !== nothing && n != lastn && push!(breaks, length(body) + 1)
        for (j, mode) in enumerate(modes)
            row = [j == 1 && n != lastn ? string(n) : "", j == 1 ? string(m) : "",
                   j == 1 ? string(ρ) : "", mode == "free" ? "free" : "range"]
            for σ in SIGMAS
                # σ = 0 gives s = 0 in both modes: the control is shown once, on the free row.
                (σ == 0 && mode == "range") && (push!(row, ""); continue)
                g = A[(A.n .== n) .& (A.m .== m) .& (A.rank_q .== ρ) .& (A.s_scale .== σ) .&
                      (A.s_mode .== mode), :]
                used += nrow(g)
                append!(medrat[σ], collect(skipmissing(g.s_ratio)))
                push!(row, t1_cell(g))
            end
            push!(body, row)
            lastn = n
        end
    end
    push!(breaks, length(body) + 1)
    push!(body, vcat(["\\multicolumn{4}{l}{median \$\\|s\\|/\\overline{\\|q_k\\|}\$}"],
                     [isempty(medrat[σ]) ? "--" : texnum(median(medrat[σ])) for σ in SIGMAS]))
    return body, breaks, used
end

function tables_s10(tee, db)
    d = q(db, "SELECT * FROM stat_tests WHERE version = ?", (STAT_TESTS_VERSION,))
    nrow(d) == TOTALS["s10"] ||
        error("s10: $(nrow(d)) rows of version $STAT_TESTS_VERSION, the design has " *
              "$(TOTALS["s10"])")
    A = d[d.study .== "A", :]
    head = ["\$n\$ & \$m\$ & rank & \$v\$ & \$\\sigma=0\$ & \$\\sigma=1/4\$ & \$\\sigma=1\$ " *
            "& \$\\sigma=4\$ \\\\"]
    full = [(n, m, min(n, m)) for n in (2, 5, 10, 20) for m in (1, 2, 4, 8, 12)]
    b1, k1, u1 = t1_rows(A, full)
    emit(tee, "stationarity_full_rank", tabular("rrrlrrrr", head, b1, k1),
         "s10 study A at full rank, $u1 instances")
    println(tee, "    study A: $(nrow(A)) rows. Undecided: ",
            "$(count(v -> !(isequal(v, 0) || isequal(v, 1)), A.decision)).")
end

# ============================================================================
# Section 6.3, s20
# ============================================================================

const S20_ORDER = [("spurious_clarke_2d", "x=0"), ("not_closed_1d", "x=-1"),
                   ("not_closed_1d", "x=0"), ("mondal_ghosh_2d", "x=0")]
const S20_TEX = Dict("spurious_clarke_2d" => "Example~\\ref{ex:spurious}",
                     "not_closed_1d" => "Example~\\ref{ex:not-closed}",
                     "mondal_ghosh_2d" => "Section~\\ref{sec:intro}, with a ridge")

# The least ε at which the referee passes, "none" when no evaluated level passes and every level
# was evaluated, and "unassessed" otherwise.
function least_level(x)
    x.errored && return "--"
    i = findfirst(c -> isequal(x[c], true), PASS_COLS)
    i !== nothing && return lvl_tex(EPS[i])
    return x.unas > 0 ? "unassessed" : "none"
end

# Table 2: no flag column (the caption names the one run that does not stop by its own test), no
# initial endpoint values (the log gives them, for the caption), one start column. The weighted
# sum has no run on the example with a ridge, whose B is not global; no other run may be missing.
function tables_s20(tee, db, R)
    head = [" & & & & & & & \\multicolumn{2}{c}{largest one-step rise} \\\\",
            "\\cmidrule(lr){8-9}",
            "example & start & method & iterations & \$f_-(\\hat x)\$ & \$f_+(\\hat x)\$ & " *
            "least passing level & \$f_-\$ & \$f_+\$ \\\\"]
    body, breaks = Vector{String}[], Int[]
    for (prob, start) in S20_ORDER
        isempty(body) || push!(breaks, length(body) + 1)
        first = true
        for m in METHODS
            sel = R[(R.problem .== prob) .& (R.init_point .== start) .& (R.method .== m), :]
            (nrow(sel) == 0 && m == "weighted_sum" && prob == "mondal_ghosh_2d") && continue
            nrow(sel) == 1 || error("s20: $(nrow(sel)) runs of $m on $prob from $start")
            x = sel[1, :]
            x.flag == "passed" ||
                println(tee, "    $m on $prob from $start ends with $(x.flag) (for the caption)")
            r(v) = x.iterations == 0 ? "--" : texnum(v)
            st = "\$" * replace(start, "x=" => "x^0=") * "\$"
            first && println(tee, @sprintf("    %s from %s: f₋(x⁰) = %.4f, f₊(x⁰) = %.4f",
                                           prob, start, x.fl0, x.fu0))
            push!(body, [first ? S20_TEX[prob] : "", first ? st : "",
                         METHOD_TEX[m], string(x.iterations),
                         mm(@sprintf("%.4f", x.f_lower)), mm(@sprintf("%.4f", x.f_upper)),
                         least_level(x), r(x.rise_lower_step), r(x.rise_upper_step)])
            first = false
        end
    end
    emit(tee, "examples", tabular("lllrrrlrr", head, body, breaks), "s20, all $(nrow(R)) runs")
end

# ============================================================================
# Section 6.4, s35
# ============================================================================

const NEAR_STARTS = ("rho1e-07", "rho1e-04")

const SPURIOUS_HEAD = [
    " & \\multicolumn{2}{c}{from \$x^*\$} & near & \\multicolumn{6}{c}{all runs} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(l){5-10}",
    " & stops & ends & starts: & Clarke- & passes & LU- & \\multicolumn{2}{c}{rises} & " *
    "median \\\\",
    "\\cmidrule(lr){8-9}",
    "method & there & there & ends near & critical & at \$10^{-6}\$ & better & \$f_-\$ & " *
    "\$f_+\$ & time (s) \\\\"]

# Per method: from x*, the stops there by the method's own test, at iteration 0, and the other
# runs that end exactly at x*; from x* + ρu with ρ ≤ 10⁻⁴, the runs that end within 2ρ of x*; over
# all runs, the final points whose Clarke residual at level 10⁻⁶ is at most the tolerance but
# which fail the check there, the passes at 10⁻⁶, LU-better, the rises and the median time.
function tables_s35(tee, R)
    starts = Set(R.init_point)
    starts == Set(["xstar", "rho1e-07", "rho1e-04", "rho1e-01"]) ||
        error("s35: the starts are $(collect(starts))")
    any(R.errored) && error("s35: a run threw")
    body = Vector{String}[]
    for m in METHODS
        g = R[R.method .== m, :]
        xs = g[g.init_point .== "xstar", :]
        nr = g[[s in NEAR_STARTS for s in g.init_point], :]
        s = stats(g)
        push!(body, string.([
            count(x -> x.flag == "passed" && x.iterations == 0, eachrow(xs)),
            count(x -> x.flag != "passed" && isequal(x.dist_final, x.dist_start), eachrow(xs)),
            count(x -> x.dist_final <= 2x.dist_start, eachrow(nr)),
            count(x -> finite(x.clarke6) && x.clarke6 <= TOL && isequal(x.pass_1e6, false),
                  eachrow(g)),
            s.pass_1e6, s.lu, s.rise_lower, s.rise_upper]))
        pushfirst!(body[end], METHOD_TEX[m])
        push!(body[end], texnum(s.time_med))
    end
    emit(tee, "spurious", tabular("@{}lrrrrrrrrr@{}", SPURIOUS_HEAD, body, Int[]),
         "s35, $(nrow(R)) runs")
end

# ============================================================================
# Section 6.4, s30, s40, s50: the benchmarks
# ============================================================================

# The families: unions of the groups of the benchmarks, over the runs compared (no control, no
# variant of s30 S). Radius repair is also given by size in the families of SIZE_ROWS.
const FAMILIES = [
    ("sizes", "s30", ["A, n = 5", "A, n = 20", "A, n = 50"]),
    ("one factor", "s30", ["B"]),
    ("dependent starts", "s30", ["K, ρ = 2", "K, ρ = 5"]),
    ("independent kinks, \$K=5\$ at rank \$5\$", "s30", ["K, control"]),
    ("SUSHI", "s40", ["R, zero", "R, +perm", "R, blocks"]),
    ("generated graphs", "s40", ["P, zero", "P, +perm", "P, blocks"]),
    ("NIST", "s50", ["N"]),
    ("generated designs", "s50", ["G, p = 3", "G, p = 5", "G, p = 10", "G, p = 20", "G, null"])]
const SIZE_ROWS = ("sizes", "generated designs")
const SIZE_TEX = Dict("A, n = 5" => "\$n=5\$", "A, n = 20" => "\$n=20\$",
                      "A, n = 50" => "\$n=50\$", "G, p = 3" => "\$p=3\$", "G, p = 5" => "\$p=5\$",
                      "G, p = 10" => "\$p=10\$", "G, p = 20" => "\$p=20\$",
                      "G, null" => "null model")
const VARIANTS_FAMILY = "variants, base setting"

# The table is a longtable, so that it can break across pages with its header repeated. A
# longtable holds its own caption, so this caption is written here, not in the paper's source.
# Each family is a block under an italic heading row, and the rows inside a block carry
# \nopagebreak, so a page breaks only between families. The continued pages have no foot rule,
# since the rule between families already closes them.
const BENCH_CAPTION = """
The benchmarks: runs per method, stops by the method's own test, runs cut by the time
limit, passes of the common check at level \$0\$, at level \$10^{-6}\$ and at some level, runs in which
\$f_-\$ or \$f_+\$ rose in one iteration by more than \$10^{-9}(1+|f(x^0)|)\$, final points that are
LU-better than the start, and median elapsed times: to the first checkpoint with a residual at most
\$10^{-8}\$, over the runs that reach one (--: none), and of the whole run. Control runs are left
out. The variants run on the base setting of one factor at a time."""

const BENCH_HEAD = [
    " & & own & time & \\multicolumn{3}{c}{passes at level} & \\multicolumn{2}{c}{rises} & " *
    "LU- & \\multicolumn{2}{c}{median time (s)} \\\\",
    "\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}\\cmidrule(l){11-12}",
    "method & runs & stops & limit & \$0\$ & \$10^{-6}\$ & some & \$f_-\$ & \$f_+\$ & better & " *
    "to \$10^{-8}\$ & total \\\\"]

function bench_row(label, g)
    s = stats(g)
    s.unassessed == 0 || error("benchmarks: $label has levels not assessed")
    return vcat([label], string.([s.N, s.stop, s.time_limit, s.pass_0, s.pass_1e6, s.any_pass,
                                  s.rise_lower, s.rise_upper, s.lu]),
                [texnum(s.t8_med), texnum(s.time_med)])
end

# The longtable of `blocks`, a vector of (family, rows).
function bench_longtable(blocks)
    io = IOBuffer()
    ncol = length(blocks[1][2][1])
    print_head() = (println(io, "\\toprule"); foreach(l -> println(io, l), BENCH_HEAD);
                    println(io, "\\midrule"))
    println(io, "\\begin{longtable}{@{}l", "r"^(ncol - 1), "@{}}")
    println(io, "\\caption{", BENCH_CAPTION, "}\\label{tab:benchmarks-full}\\\\")
    print_head()
    println(io, "\\endfirsthead")
    println(io, "\\caption[]{(continued)}\\\\")
    print_head()
    println(io, "\\endhead")
    println(io, "\\endfoot")
    println(io, "\\bottomrule")
    println(io, "\\endlastfoot")
    for (b, (fam, rows)) in enumerate(blocks)
        b > 1 && println(io, "\\midrule")
        println(io, "\\multicolumn{", ncol, "}{@{}l}{\\textit{", fam, "}} \\\\ \\nopagebreak")
        for (i, row) in enumerate(rows)
            println(io, join(row, " & "), i < length(rows) ? " \\\\ \\nopagebreak" : " \\\\")
        end
    end
    println(io, "\\end{longtable}")
    return String(take!(io))
end

compared(R) = R[[!x.control && !x.variant for x in eachrow(R)], :]

const TOTALS_FIELDS = (:N, :stop, :time_limit, :pass_0, :pass_1e6, :any_pass, :rise_lower,
                       :rise_upper, :lu)

function bench_table(tee, Rs)
    blocks, counts = Tuple{String,Vector{Vector{String}}}[], String[]
    sums = Dict(m => zeros(Int, length(TOTALS_FIELDS)) for m in METHODS)
    for (fam, bench, groups) in FAMILIES
        F = compared(Rs[bench])
        F = F[[g in groups for g in F.group], :]
        n = [count(==(m), F.method) for m in METHODS]
        (n[1] > 0 && all(==(n[1]), n)) ||
            error("benchmarks: $fam has unequal runs per method, $n")
        rows = Vector{String}[]
        for m in METHODS
            g = F[F.method .== m, :]
            s = stats(g)
            sums[m] .+= [getfield(s, f) for f in TOTALS_FIELDS]
            push!(rows, bench_row(METHOD_TEX[m], g))
            if m == "radius_repair" && fam in SIZE_ROWS
                for gname in groups
                    push!(rows, bench_row("\\quad " * SIZE_TEX[gname], g[g.group .== gname, :]))
                end
            end
        end
        push!(blocks, (fam, rows))
        push!(counts, "$fam $(n[1])")
    end
    # The variants beside the default of their method, on the base setting of s30 B.
    R = Rs["s30"]
    base = R[(R.group .== "B") .& (R.setting .== "base"), :]
    rows = Vector{String}[]
    for m in unique(first.(split.(VARIANTS, " ")))
        d = base[base.method .== m, :]
        push!(rows, bench_row(METHOD_TEX[m], d))
        for (v, label) in VARIANT_TEX
            startswith(v, m * " ") || continue
            g = R[R.method .== v, :]
            nrow(g) == nrow(d) || error("benchmarks: $v has $(nrow(g)) runs, $m $(nrow(d))")
            push!(rows, bench_row("\\quad " * label, g))
        end
    end
    push!(blocks, (VARIANTS_FAMILY, rows))
    push!(counts, "$VARIANTS_FAMILY $(nrow(base) ÷ length(METHODS))")
    emit(tee, "benchmarks", bench_longtable(blocks), "runs per method: " * join(counts, ", "))
    totals_table(tee, sums)
end

# The totals of the paper: per method, the sums of the counts of `benchmarks` over its families,
# without the variants and the size rows. Medians do not add, so there is no time column. A
# tabular, whose caption and label stay in the paper's source.
const TOTALS_HEAD = [
    " & & own & time & \\multicolumn{3}{c}{passes at level} & \\multicolumn{2}{c}{rises} & " *
    "LU- \\\\",
    "\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}",
    "method & runs & stops & limit & \$0\$ & \$10^{-6}\$ & some & \$f_-\$ & \$f_+\$ & better \\\\"]

function totals_table(tee, sums)
    N = sums[METHODS[1]][1]
    all(m -> sums[m][1] == N, METHODS) || error("totals: unequal runs per method")
    body = [vcat([METHOD_TEX[m]], string.(sums[m])) for m in METHODS]
    emit(tee, "totals", tabular("@{}l" * "r"^length(TOTALS_FIELDS) * "@{}", TOTALS_HEAD, body,
                                Int[]),
         "the families of `benchmarks` without the variants, $N runs per method")
end

# ============================================================================
# Section 6.4: terminations against the final residual
# ============================================================================

const FLAGS_HEAD = [" & & & \\multicolumn{4}{c}{final residual at level \$10^{-6}\$} \\\\",
                    "\\cmidrule(l){4-7}",
                    "method & termination & runs & \$\\le10^{-8}\$ & \$\\le10^{-6}\$ & " *
                    "\$\\le10^{-4}\$ & larger \\\\"]

# Per method, one row per flag, the most frequent first: the runs, and in which band their
# residual at level 10⁻⁶ lies, each run in the first band that holds it.
function flags_table(tee, Rs)
    C = vcat([compared(Rs[b]) for b in ("s30", "s35", "s40", "s50")]...; cols = :union)
    n = count(ismissing, C.res6)
    n == 0 || error("flags: $n runs without a residual at level 1e-6")
    body, breaks = Vector{String}[], Int[]
    for m in METHODS
        g = C[C.method .== m, :]
        isempty(body) || push!(breaks, length(body) + 1)
        fl = sort(unique(g.flag); by = f -> (-count(==(f), g.flag), flag_word(f)))
        for (i, f) in enumerate(fl)
            r = g[g.flag .== f, :res6]
            push!(body, [i == 1 ? METHOD_TEX[m] : "", flag_word(f), string(length(r)),
                         string(count(<=(1e-8), r)), string(count(v -> 1e-8 < v <= 1e-6, r)),
                         string(count(v -> 1e-6 < v <= 1e-4, r)), string(count(>(1e-4), r))])
        end
    end
    emit(tee, "flags", tabular("@{}llrrrrr@{}", FLAGS_HEAD, body, breaks),
         "s30, s35, s40, s50 without controls and variants, $(nrow(C)) runs")
end

# ============================================================================
# Main
# ============================================================================

function main()
    a = parse_args(ARGS)
    logpath, tee, _ = setup_logging("s70_tables"; logdir = log_dir())
    db = open_readonly(a.db)
    try
        println(tee, "=" ^ 78)
        println(tee, "  s70: the tables of Section 6 — $(Dates.now())")
        println(tee, "  Database $(a.db), read-only. Outputs of $(join(a.only, ", ")).")
        println(tee, "=" ^ 78)
        Rs = Dict{String,DataFrame}()
        runs = filter(!=("s10"), a.only)
        if !isempty(runs)
            cfg = expected_configs()
            check_configs(db, cfg)
            for bench in runs
                R = run_table(db, bench, cfg)
                check_cohort(db, R, bench)
                log_groups(tee, R, bench)
                Rs[bench] = R
            end
        end
        "s10" in a.only && tables_s10(tee, db)
        haskey(Rs, "s20") && tables_s20(tee, db, Rs["s20"])
        haskey(Rs, "s35") && tables_s35(tee, Rs["s35"])
        all(b -> haskey(Rs, b), ("s30", "s40", "s50")) && bench_table(tee, Rs)
        all(b -> haskey(Rs, b), ("s30", "s35", "s40", "s50")) && flags_table(tee, Rs)
        println(tee, "  Done.")
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
