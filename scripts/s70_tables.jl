# ============================================================================
# s70_tables: the tables of Section 6, from the saved results (no plotting)
# ============================================================================
#
# Every table of Section 6 from results/experiments.db, read-only, with no method run again. The
# shared rules (cohorts, referee levels, residual, rises, controls) are in s70_common.jl. Each
# table is a LaTeX tabular for \input in Section 6 (or an additional output, not in the paper),
# whose caption stays in the LaTeX source, except `benchmarks`: a longtable, which holds its own
# caption and label. The file names and every label are in the words of the paper.
#   s10: `stationarity_full_rank`, the Clarke-critical instances that are not LU d-stationary,
#     at full rank, split by the mode of v where range(Q) is a proper subspace;
#     `stationarity_lower_rank`, the lower ranks (an additional output, not in the paper).
#   s20: `examples`, the 20 runs on the examples.
#   s30, s40, s50: `benchmarks`, the condensed table of the main text, one block per family and
#     one row per method, with radius repair also by size (needs all three). Additional outputs,
#     not in the paper: `synthetic`, `ranking`, `response_surface`, one per benchmark, one row per
#     group and method; `synthetic_variants` (s30 S); `ranking_reference`; `sushi_point`, one
#     SUSHI point in full; `nist_points`, the final points of the NIST runs. One CSV per benchmark
#     with every column per setting (and start) and method, its headers and values in words
#     (`public_csv`).
#
# Usage:  cd jcode && julia --project=. scripts/s70_tables.jl [flags]
#   --only=s10,s20,s30,s40,s50   the outputs of these scripts only (default all five)
#   --db=PATH                    read the database at PATH instead of results/experiments.db
#   --out=DIR                    write every output, the log included, under DIR instead
#
# Output: output/tables/*.tex (the names above), output/tables/supplement_synthetic.csv,
#         supplement_ranking.csv, supplement_response_surface.csv, the console and
#         results/logs/log_s70_tables_<timestamp>.txt, which lists each output with its cohort and
#         counts.
# ============================================================================

include(joinpath(@__DIR__, "s70_common.jl"))
using CSV, Dates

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
    low = [(n, m, ρ) for n in (2, 5, 10, 20) for m in (1, 2, 4, 8, 12)
           for ρ in unique((1, cld(min(n, m), 2), min(n, m))) if ρ < min(n, m)]
    b1, k1, u1 = t1_rows(A, full)
    emit(tee, "stationarity_full_rank", tabular("rrrlrrrr", head, b1, k1),
         "s10 study A at full rank, $u1 instances")
    b2, k2, u2 = t1_rows(A, low)
    emit(tee, "stationarity_lower_rank", tabular("rrrlrrrr", head, b2, k2),
         "s10 study A below full rank, $u2 instances")
    u1 + u2 == nrow(A) || error("s10: Table 1 uses $(u1 + u2) of the $(nrow(A)) rows of study A")
    println(tee, "    study A: $(nrow(A)) rows, all in Table 1 or its lower-rank table. ",
            "Undecided: $(count(v -> !(isequal(v, 0) || isequal(v, 1)), A.decision)).")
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

# The largest one-step change along a path: negative when every step lowered the value.
largest_rise(f) = length(f) < 2 || any(ismissing, f) ? missing : maximum(diff(Float64.(f)))

# Table 2: no flag column (all 20 runs stop by their own test, which is checked), no
# initial endpoint values (the log gives them, for the caption), one start column.
function tables_s20(tee, db, R)
    all(==("passed"), R.flag) || error("s20: a run did not stop by its own test")
    head = [" & & & & & & & \\multicolumn{2}{c}{largest one-step change} \\\\",
            "\\cmidrule(lr){8-9}",
            "example & start & method & iterations & \$f_-(\\hat x)\$ & \$f_+(\\hat x)\$ & " *
            "least passing level & \$f_-\$ & \$f_+\$ \\\\"]
    body, breaks = Vector{String}[], Int[]
    for (prob, start) in S20_ORDER
        isempty(body) || push!(breaks, length(body) + 1)
        first = true
        for m in METHODS
            sel = R[(R.problem .== prob) .& (R.init_point .== start) .& (R.method .== m), :]
            nrow(sel) == 1 || error("s20: $(nrow(sel)) runs of $m on $prob from $start")
            x = sel[1, :]
            pa = stored_path(db, x)
            r(c) = x.iterations == 0 ? "--" : texnum(largest_rise(pa[!, c]))
            st = "\$" * replace(start, "x=" => "x^0=") * "\$"
            first && println(tee, @sprintf("    %s from %s: f₋(x⁰) = %.4f, f₊(x⁰) = %.4f",
                                           prob, start, pa.f_lower[1], pa.f_upper[1]))
            push!(body, [first ? S20_TEX[prob] : "", first ? st : "",
                         METHOD_TEX[m], string(x.iterations),
                         mm(@sprintf("%.4f", x.f_lower)), mm(@sprintf("%.4f", x.f_upper)),
                         least_level(x), r(:f_lower), r(:f_upper)])
            first = false
        end
    end
    emit(tee, "examples", tabular("lllrrrlrr", head, body, breaks), "s20, all 20 runs")
end

# ============================================================================
# Section 6.4, s30, s40, s50
# ============================================================================

# The per-benchmark tables, an additional output, not in the paper. "Levels not assessed" counts
# levels, not runs.
const MAIN_HEAD = [
    " & & & & \\multicolumn{5}{c}{passes at level \$\\varepsilon\$} & & " *
    "\\multicolumn{3}{c}{active kinks of a pass at level 0} & & " *
    "\\multicolumn{4}{c}{other terminations} & \\\\",
    "\\cmidrule(lr){5-9}\\cmidrule(lr){11-13}\\cmidrule(lr){15-18}",
    "group & method & runs & own stops & \$0\$ & \$10^{-6}\$ & \$10^{-4}\$ & \$10^{-2}\$ & " *
    "some & levels not assessed & none & independent & dependent & " *
    "level-0 residual \$\\le 10^{-6}\$ & time limit & iteration cap & numerical failure & " *
    "other & median time (s) \\\\"]

# One row of a per-benchmark table. A cost-only row shows no passes (s40, N = 1000).
function main_row(label, m, s, cost::Bool)
    dash(v) = cost ? "--" : string(v)
    return [label, METHOD_TEX[m], string(s.N), string(s.stop), dash(s.pass_0), dash(s.pass_1e6),
            dash(s.pass_1e4), dash(s.pass_1e2), dash(s.any_pass), string(s.unassessed),
            dash(s.pass0_smooth), dash(s.pass0_indep), dash(s.pass0_dep), dash(s.res_1e6),
            string(s.time_limit), string(s.maxiter), string(s.numerical_failure),
            string(s.other_total), texnum(s.time_med)]
end

function main_table(R, order, gtex)
    body, breaks = Vector{String}[], Int[]
    for gname in order
        G = R[R.group .== gname, :]
        nrow(G) == 0 && continue
        isempty(body) || push!(breaks, length(body) + 1)
        first = true
        for m in method_order(G)
            g = G[G.method .== m, :]
            push!(body, main_row(first ? gtex[gname] : "", m, stats(g), all(g.costonly)))
            first = false
        end
    end
    return tabular("ll" * "r"^17, MAIN_HEAD, body, breaks)
end

const SUPP_NAME = Dict("s30" => "synthetic", "s40" => "ranking", "s50" => "response_surface")

# The CSV files name the families, settings, starts, methods and columns in words, in plain text
# The computation keeps the internal keys, and only the written copy changes.
const FAMILY_TEXT = Dict("A" => "sizes", "B" => "one factor at a time", "K" => "dependent starts",
                         "S" => "sensitivity", "R" => "SUSHI", "P" => "generated graphs",
                         "N" => "NIST", "G" => "generated designs")
const START_TEXT = Dict("zero" => "x0 = 0", "+perm" => "random ranking",
                        "blocks" => "block start", "centre" => "centre", "+u" => "+u",
                        "-u" => "-u", "axis_sig" => "axis, significant factor",
                        "axis_ns" => "axis, not significant factor")
const CSV_HEAD = merge(Dict(
    :study => "family", :setting => "setting", :init_point => "start", :method => "method",
    :control => "control", :cost_only => "cost_only", :N => "runs", :stop => "own_stops",
    :pass_0 => "passes_level_0", :pass_1e6 => "passes_level_1e-6",
    :pass_1e4 => "passes_level_1e-4", :pass_1e2 => "passes_level_1e-2",
    :any_pass => "passes_some_level", :own_no_pass => "own_stops_no_pass",
    :unassessed => "levels_not_assessed", :pass0_smooth => "passes_level_0_no_active_kink",
    :pass0_indep => "passes_level_0_independent_kinks",
    :pass0_dep => "passes_level_0_dependent_kinks",
    :res_1e4 => "residual_level_0_at_most_1e-4", :res_1e6 => "residual_level_0_at_most_1e-6",
    :res_1e8 => "residual_level_0_at_most_1e-8", :res_missing => "residual_level_0_missing",
    :time_limit => "time_limit", :maxiter => "iteration_cap",
    :numerical_failure => "numerical_failure", :other_total => "other_termination",
    :stagnation => "stagnation", :direction_cap => "direction_iteration_cap",
    :cell_cap => "sign_cell_cap", :error => "run_error", :rise => "runs_lower_endpoint_rose",
    :rise_max => "largest_lower_endpoint_rise", :outside => "final_points_outside_design_box"),
    Dict(Symbol(k, "_", q) => "$(w)_$(v)"
         for (k, w) in ("time" => "time_s", "iter" => "iterations",
                        "grad" => "gradient_evaluations", "lp" => "linear_programs",
                        "qp" => "quadratic_programs", "scan" => "scans"),
             (q, v) in ("med" => "median", "q1" => "lower_quartile", "q3" => "upper_quartile")))

# METHOD_TEX without LaTeX: an en dash, the scalarization in Unicode, 10^{-k} as 1e-k, no math
# delimiters.
method_text(m) = replace(replace(replace(METHOD_TEX[m], "--" => "–",
                                         "\$(f_-+3f_+)/4\$" => "(f₋ + 3f₊)/4"),
                                 r"\$10\^\{(-\d+)\}\$" => s"1e\1"), "\$" => "")

# The written copy of a CSV file of `supplement`. The variants of s30 S run on the base setting of
# B. The control of s30 K has independent kinks, so it is not named a dependent start.
function public_csv(D)
    P = copy(D)
    P.setting = [s == "S" ? "base" : replace(v, "ρ=" => "rank=", r" ind$" => " individual")
                 for (s, v) in zip(D.study, D.setting)]
    P.study = [s == "K" && c ? "independent kinks, control" : FAMILY_TEXT[s]
               for (s, c) in zip(D.study, D.control)]
    :init_point in propertynames(P) && (P.init_point = [START_TEXT[v] for v in D.init_point])
    P.method = [method_text(m) for m in D.method]
    left = setdiff(propertynames(P), keys(CSV_HEAD))
    isempty(left) || error("no public name for the columns $left")
    return rename(P, [c => Symbol(CSV_HEAD[c]) for c in propertynames(P)
                      if CSV_HEAD[c] != String(c)])
end

# One CSV row per setting (and start, for s40 and s50) and method, with every column. The column
# `outside` is kept only where it is set (s50).
function supplement(tee, R, bench; by_start::Bool)
    keys = by_start ? [:study, :setting, :init_point, :method] : [:study, :setting, :method]
    rows = NamedTuple[]
    for g in groupby(R, keys; sort = true)
        lead = NamedTuple{Tuple(keys)}(Tuple(g[1, k] for k in keys))
        push!(rows, merge(lead, (control = all(g.control), cost_only = all(g.costonly)),
                          stats(DataFrame(g))))
    end
    D = DataFrame(rows)
    all(ismissing, D.outside) && select!(D, Not(:outside))
    mkpath(supp_dir())
    path = joinpath(supp_dir(), "supplement_$(SUPP_NAME[bench]).csv")
    b, e = splitext(path)
    CSV.write(b * ".tmp" * e, public_csv(D))
    mv(b * ".tmp" * e, path; force = true)
    println(tee, "  ", path, ": $bench, $(length(rows)) rows ",
            "over $(nrow(R)) runs")
end

function tables_s30(tee, db, R)
    main = R[R.study .!= "S", :]
    emit(tee, "synthetic", main_table(main, GROUP_ORDER["s30"], GROUP_TEX),
         "s30 A, B and K, $(nrow(main)) runs, the K control (K = ρ = 5) apart")
    # The sensitivity table: the five methods on the base setting of B beside the variants of S.
    sens = R[((R.study .== "B") .& (R.setting .== "base")) .| (R.study .== "S"), :]
    sens.group = [x.study == "S" ? "variants" : "defaults" for x in eachrow(sens)]
    emit(tee, "synthetic_variants",
         main_table(sens, ["defaults", "variants"],
                    Dict("defaults" => "one factor, base setting", "variants" => "variants")),
         "s30 B base and S, $(nrow(sens)) runs")
    supplement(tee, R, "s30"; by_start = false)
end

# ============================================================================
# The condensed table of the main text
# ============================================================================

# The families: unions of the groups of the per-benchmark tables, over the runs compared (no
# control, no cost-only run, no variant of s30 S). Radius repair is also given by size in the
# families of SIZE_ROWS.
const FAMILIES = [
    ("sizes", "s30", ["A, n = 5", "A, n = 20", "A, n = 50"]),
    ("one factor", "s30", ["B"]),
    ("dependent starts", "s30", ["K, ρ = 2", "K, ρ = 5"]),
    ("SUSHI", "s40", ["R, zero", "R, +perm", "R, blocks"]),
    ("generated graphs", "s40", ["P, zero", "P, +perm", "P, blocks"]),
    ("NIST", "s50", ["N"]),
    ("generated designs", "s50", ["G, p = 3", "G, p = 5", "G, p = 10", "G, p = 20", "G, p = 40",
                                  "G, null"])]
const SIZE_ROWS = ("sizes", "generated designs")
const SIZE_TEX = Dict("A, n = 5" => "\$n=5\$", "A, n = 20" => "\$n=20\$",
                      "A, n = 50" => "\$n=50\$", "G, p = 3" => "\$p=3\$", "G, p = 5" => "\$p=5\$",
                      "G, p = 10" => "\$p=10\$", "G, p = 20" => "\$p=20\$",
                      "G, p = 40" => "\$p=40\$", "G, null" => "null model")

# The condensed table is a longtable, so that it can break across pages with its header repeated.
# A longtable holds its own caption, so this caption is written here, not in the paper's source.
# Each family is a block under an italic heading row, and the rows inside a block carry
# \nopagebreak, so a page breaks only between families. The continued pages have no foot rule,
# since the rule between families already closes them.
const CONDENSED_CAPTION =
    "The benchmarks: runs per method, terminations, passes of the common check and median\n" *
    "elapsed time. Own stops are stops by the method's own test. The residual is that of the " *
    "common\ncheck at level \$0\$. Control runs are left out."

const CONDENSED_HEAD = [
    " & & & \\multicolumn{2}{c}{passes at} & & level-0 & " *
    "\\multicolumn{4}{c}{other terminations} & \\\\",
    "\\cmidrule(lr){4-5}\\cmidrule(lr){8-11}",
    " & & own & level & some & own stop, & residual & time & iteration & numerical & & " *
    "median \\\\",
    "method & runs & stops & 0 & level & no pass & \$\\le 10^{-6}\$ & limit & cap & failure & " *
    "other & time (s) \\\\"]

condensed_row(mlabel, s) =
    [mlabel, string(s.N), string(s.stop), string(s.pass_0), string(s.any_pass),
     string(s.own_no_pass), string(s.res_1e6), string(s.time_limit), string(s.maxiter),
     string(s.numerical_failure), string(s.other_total), texnum(s.time_med)]

# The longtable of `blocks`, a vector of (family, rows).
function condensed_longtable(blocks)
    io = IOBuffer()
    ncol = length(blocks[1][2][1])
    print_head() = (println(io, "\\toprule"); foreach(l -> println(io, l), CONDENSED_HEAD);
                    println(io, "\\midrule"))
    println(io, "\\begin{longtable}{@{}l", "r"^(ncol - 1), "@{}}")
    println(io, "\\caption{", CONDENSED_CAPTION, "}\\label{tab:benchmarks}\\\\")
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

function condensed_table(tee, Rs)
    blocks, counts = Tuple{String,Vector{Vector{String}}}[], String[]
    for (fam, bench, groups) in FAMILIES
        R = Rs[bench]
        F = R[[g in groups for g in R.group], :]
        (any(F.control) || any(F.costonly) || any(F.study .== "S")) &&
            error("condensed table: $fam holds a control, cost-only or variant run")
        n = [count(==(m), F.method) for m in METHODS]
        (n[1] > 0 && all(==(n[1]), n)) ||
            error("condensed table: $fam has unequal runs per method, $n")
        rows = Vector{String}[]
        for m in METHODS
            g = F[F.method .== m, :]
            s = stats(g)
            s.unassessed == 0 || error("condensed table: $fam, $m has levels not assessed")
            push!(rows, condensed_row(METHOD_TEX[m], s))
            if m == "radius_repair" && fam in SIZE_ROWS
                for gname in groups
                    push!(rows, condensed_row("\\quad " * SIZE_TEX[gname],
                                              stats(g[g.group .== gname, :])))
                end
            end
        end
        push!(blocks, (fam, rows))
        push!(counts, "$fam $(n[1])")
    end
    emit(tee, "benchmarks", condensed_longtable(blocks),
         "runs per method: " * join(counts, ", "))
end

# The s40 target: on each instance where prox-linear's `zero` run stopped by its own test, its
# final point is the reference. Over every run on those instances: the Euclidean distance to it
# and the signed gaps in both endpoints.
function target_table(tee, db, R)
    elig = Dict{String,Any}()
    for x in eachrow(R[(R.method .== "prox_linear") .& (R.init_point .== "zero") .&
                       .!R.costonly, :])
        x.flag == "passed" || continue
        elig[x.problem] = (pt = stored_point(db, "s40", x), fl = x.f_lower, fu = x.f_upper)
    end
    T = R[[!x.costonly && !x.errored && haskey(elig, x.problem) for x in eachrow(R)], :]
    T.dist = [norm(stored_point(db, "s40", x) .- elig[x.problem].pt) for x in eachrow(T)]
    T.gap_lower = [x.f_lower - elig[x.problem].fl for x in eachrow(T)]
    T.gap_upper = [x.f_upper - elig[x.problem].fu for x in eachrow(T)]
    head = [" & & & \\multicolumn{3}{c}{median, to the reference point} \\\\",
            "\\cmidrule(lr){4-6}",
            "group & method & runs & distance & \$\\Delta f_-\$ & \$\\Delta f_+\$ \\\\"]
    body, breaks = Vector{String}[], Int[]
    for gname in GROUP_ORDER["s40"]
        G = T[T.group .== gname, :]
        nrow(G) == 0 && continue
        isempty(body) || push!(breaks, length(body) + 1)
        first = true
        for m in method_order(G)
            g = G[G.method .== m, :]
            push!(body, [first ? GROUP_TEX[gname] : "", METHOD_TEX[m], string(nrow(g)),
                         texnum(med(g.dist)), texnum(med(g.gap_lower)), texnum(med(g.gap_upper))])
            first = false
        end
    end
    ninst = length(unique(R.problem[.!R.costonly]))
    push!(breaks, length(body) + 1)
    push!(body, ["\\multicolumn{6}{l}{instances with a reference point: " *
                 "$(length(elig)) of $ninst}"])
    emit(tee, "ranking_reference", tabular("llrrrr", head, body, breaks),
         "s40 without N = 1000, $(nrow(T)) runs on $(length(elig)) of $ninst instances")
end

# `sushi_point`, an additional output, not in the paper: SUSHI A with all 5000 respondents, from
# `zero`: radius repair beside the reference.
function tied_groups(x)
    v = x .+ 0.0                              # −0.0 == 0.0, one group
    groups = [findall(==(u), v) for u in unique(v)]
    groups = filter(g -> length(g) >= 2, groups)
    return isempty(groups) ? "none" :
           join(["\\{" * join(g, ", ") * "\\}" for g in groups], ", ")
end

function lu_compare(a, b)
    a == b && return "equal"
    (a[1] <= b[1] && a[2] <= b[2]) && return "radius repair lower"
    (b[1] <= a[1] && b[2] <= a[2]) && return "reference lower"
    return "incomparable"
end

function sushi_table(tee, db, R)
    full = R[[x.generator == "sushi_pairs" && x.init_point == "zero" && x.args.set == "a" &&
              x.args.respondents == 5000 for x in eachrow(R)], :]
    pick(m) = (s = full[full.method .== m, :]; nrow(s) == 1 ? s[1, :] :
               error("s40: $(nrow(s)) runs of $m on SUSHI A with 5000 respondents"))
    rr, pl = pick("radius_repair"), pick("prox_linear")
    pl.flag == "passed" || error("s40: the reference run on SUSHI A did not stop by its own test")
    xr, xp = stored_point(db, "s40", rr), stored_point(db, "s40", pl)
    head = [" & radius repair & reference point \\\\"]
    f6(v) = mm(@sprintf("%.6f", v))
    body = [["item $i", f6(xr[i]), f6(xp[i])] for i in eachindex(xr)]
    breaks = [length(body) + 1]
    push!(body, ["termination", flag_word(rr.flag), flag_word(pl.flag)])
    push!(body, ["\$f_-\$", f6(rr.f_lower), f6(pl.f_lower)])
    push!(body, ["\$f_+\$", f6(rr.f_upper), f6(pl.f_upper)])
    push!(body, ["residual at level 0", texnum(rr.res0), texnum(pl.res0)])
    push!(body, ["active kinks, rank at level 0", "$(rr.nact0), $(rr.rank0)",
                 "$(pl.nact0), $(pl.rank0)"])
    push!(body, ["passes at level 0", rr.pass_0 ? "yes" : "no", pl.pass_0 ? "yes" : "no"])
    push!(body, ["exact ties", tied_groups(xr), tied_groups(xp)])
    push!(body, ["\\multicolumn{3}{l}{distance " * texnum(norm(xr .- xp)) * ", endpoints " *
                 lu_compare((rr.f_lower, rr.f_upper), (pl.f_lower, pl.f_upper)) *
                 " in the LU order}"])
    emit(tee, "sushi_point", tabular("lrr", head, body, breaks),
         "s40 SUSHI A, T = 5000, N = $(length(xr)), from zero")
end

function tables_s40(tee, db, R)
    emit(tee, "ranking", main_table(R, GROUP_ORDER["s40"], GROUP_TEX),
         "s40, $(nrow(R)) runs, the zero controls and N = 1000 (cost only) apart")
    target_table(tee, db, R)
    sushi_table(tee, db, R)
    supplement(tee, R, "s40"; by_start = true)
end

# The final points of the NIST runs with the Bonferroni intervals (`nist_paths`), with the least
# passing level: it separates exact zeros from near zeros.
const START_ORDER = ["centre", "+u", "-u", "axis_sig", "axis_ns"]

function nist_points_table(tee, db, R)
    head = ["response & start & method & termination & \$\\hat z_1\$ & \$\\hat z_2\$ & " *
            "least passing level \\\\"]
    body, breaks = Vector{String}[], Int[]
    zt(v) = v == 0 ? "0" : texnum(v)
    n = 0
    for resp in ("uniformity", "stress")
        isempty(body) || push!(breaks, length(body) + 1)
        sel = R[[x.generator == "nist_cvd" && x.args.response == resp && x.args.simultaneous
                 for x in eachrow(R)], :]
        for s in START_ORDER, m in METHODS
            g = sel[(sel.init_point .== s) .& (sel.method .== m), :]
            nrow(g) == 0 && continue
            x = g[1, :]
            z = stored_point(db, "s50", x)
            push!(body, [resp, START_TEX[s], METHOD_TEX[m], flag_word(x.flag), zt(z[1]),
                         zt(z[2]), least_level(x)])
            n += 1
        end
    end
    emit(tee, "nist_points", tabular("llllrrl", head, body, breaks),
         "s50 N with Bonferroni intervals, $n runs")
end

# The column `outside` of the s50 CSV file, an additional output, not in the paper: a final point
# outside the design region, ‖ẑ‖∞ > 1 in coded units; missing for a run that threw.
function tables_s50(tee, db, R)
    emit(tee, "response_surface", main_table(R, GROUP_ORDER["s50"], GROUP_TEX),
         "s50, $(nrow(R)) runs, the centre controls and the null setting apart")
    nist_points_table(tee, db, R)
    R.outside = [x.errored ? missing : norm(stored_point(db, "s50", x), Inf) > 1
                 for x in eachrow(R)]
    supplement(tee, R, "s50"; by_start = true)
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
        cfg = expected_configs()
        check_configs(db, cfg)
        Rs = Dict{String,DataFrame}()
        for bench in ("s20", "s30", "s40", "s50")
            bench in a.only || continue
            R = run_table(db, bench, cfg)
            check_cohort(db, R, bench)
            Rs[bench] = R
        end
        "s10" in a.only && tables_s10(tee, db)
        for (bench, f) in (("s20", tables_s20), ("s30", tables_s30), ("s40", tables_s40),
                           ("s50", tables_s50))
            haskey(Rs, bench) || continue
            log_groups(tee, Rs[bench], bench)
            f(tee, db, Rs[bench])
        end
        all(b -> haskey(Rs, b), ("s30", "s40", "s50")) && condensed_table(tee, Rs)
        println(tee, "  Done.")
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
