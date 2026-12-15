# ============================================================================
# s70_common.jl: shared by s70_tables.jl and s70_figures.jl
# ============================================================================
#
# The read-only database, the cohorts of s10–s50, and the rules that every output of s70 follows.
# Nothing here runs a method or writes to the database.
#   - A run is keyed by (config_hash, problem, dimension, init_point), and its referee rows by that
#     key and ε. Its method comes from its configuration, which must be one of the design (the six
#     methods per B rule, and the seven variants of s30 S). Its benchmark comes from the generator
#     of its instance, since s30 and s35 share their configurations.
#   - Its study, setting and group come from the stored arguments of its instance and its start.
#   - The referee levels ε = 0, 10⁻⁶, 10⁻⁴ and 10⁻² are kept apart. A level whose status is
#     `too_large` or `invalid` is unassessed. The headline level is 10⁻⁶.
#   - The residual at a level is min(ρ₋, ρ₊), from the stored values, which the referee has already
#     divided by its scale, with ρ₊ only when its QP ended `ok`. Without either it is missing.
#   - A rise of f₋ is a step that raised f₋ by more than 10⁻⁹(1 + |f₋(x⁰)|), with
#     f₋(x⁰) = f₋(x̂) − Δf₋ from the referee row at ε = 0, and the same for f₊.
#   - The time to 10⁻⁸ is the elapsed time of the first checkpoint whose residual is at most 10⁻⁸
#     (at level 0 or 10⁻⁶), as `attainment` reads it, and missing when no checkpoint is.
#   - A run that threw counts in N, in the flags and in the time only (as in s30).
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, JSON3, LinearAlgebra, Printf, Statistics

const DBI = IntervalDStat.DBInterface
const EPS = Float64[Float64(e) for e in REFEREE_DEFAULTS.eps_list]
EPS == [0.0, 1e-6, 1e-4, 1e-2] || error("s70 expects the referee levels 0, 1e-6, 1e-4 and 1e-2")
const PASS_COLS = [:pass_0, :pass_1e6, :pass_1e4, :pass_1e2]   # in the order of EPS
const TOL = Float64(REFEREE_DEFAULTS.tol)
const RISE_TOL = 1e-9
const ATTAIN = 1e-8                # the residual of the time column
const TIME_LIMIT = 60.0            # seconds per run, in every benchmark
const UNASSESSED = ("too_large", "invalid")
const BUDGET = ("no_time", "time_limit")   # an enumeration of s10 cut by its cap
const BENCHES = ("s10", "s20", "s30", "s35", "s40", "s50")
const TOTALS = Dict("s10" => 29_450, "s20" => 23, "s30" => 2900, "s35" => 1080, "s40" => 1350,
                    "s50" => 1428)
const B_RULES = Dict("s20" => ("unit", "analytic"), "s30" => ("generator",),
                     "s35" => ("generator",), "s40" => ("laplacian",), "s50" => ("spectral",))
const GENERATORS = Dict("s30" => ("synthetic_problem",), "s35" => ("spurious_problem",),
                        "s40" => ("sushi_pairs", "synthetic_pairs"),
                        "s50" => ("nist_cvd", "synthetic_response_surface"))   # s20: none
maxiter_of(rule) = rule == "spectral" ? 10_000 : 1000
const METHODS = ["radius_repair", "prox_linear", "weighted_sum", "sign_cell", "gh_steepest",
                 "gebken_peitz"]
const OUTPUT_DIR = joinpath(IntervalDStat.JCODE_ROOT, "output")
const KEY = "config_hash=? AND problem=? AND dimension=? AND init_point=?"

# The tables go to output/tables/, the figures to output/figures/, and the log to results/logs/.
# `--out=DIR` puts all of them under DIR instead, the log in DIR/logs/.
const OUT = Ref{Union{Nothing,String}}(nothing)
out_root() = OUT[] === nothing ? OUTPUT_DIR : OUT[]
tables_dir() = joinpath(out_root(), "tables")
figures_dir() = joinpath(out_root(), "figures")
log_dir() = OUT[] === nothing ? nothing : joinpath(OUT[], "logs")

# The variants of s30 study S, labelled and built as in s30_synthetic_benchmark.jl, with its radii
# 10⁻¹, …, 10⁻⁸ as stored: written out, since `10.0^-k` rounds differently across Julia versions.
const RADII_TO_1E8 = (0.1, 0.010000000000000002, 0.001, 0.0001, 1.0e-5, 1.0e-6, 1.0e-7, 1.0e-8)

function s30_variants()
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

# The tables and figures name the methods, the variants and the ways a run ends in the words of the
# paper, with no internal label. A variant is a row under its method, in the order of VARIANT_TEX.
const METHOD_TEX = Dict(
    "radius_repair" => "radius repair", "prox_linear" => "prox-linear",
    "weighted_sum" => "weighted sum", "sign_cell" => "sign-cell",
    "gh_steepest" => "gH steepest descent", "gebken_peitz" => "Gebken--Peitz")

const VARIANT_TEX = [
    ("radius_repair act=0", "stop at level \$0\$"),
    ("radius_repair act=1e-8", "stop at level \$10^{-8}\$"),
    ("sign_cell act=0", "cells at level \$0\$"),
    ("sign_cell act=1e-8", "cells at level \$10^{-8}\$"),
    ("gebken_peitz alg3", "one radius \$10^{-3}\$"),
    ("gebken_peitz eps=1e-6", "tolerance \$10^{-6}S\$"),
    ("gebken_peitz radii→1e-8", "radii to \$10^{-8}\$")]
const VARIANTS = first.(VARIANT_TEX)

const FLAG_WORD = Dict("passed" => "own stop", "time_limit" => "time limit",
                       "maxiter" => "iteration cap", "numerical_failure" => "numerical failure",
                       "stagnation" => "stagnation", "direction_cap" => "direction cap",
                       "cell_cap" => "cell cap", "error" => "error")
flag_word(s) = get(FLAG_WORD, s, "other termination")

# The groups of each benchmark. Every run must fall in one of them.
const GROUP_ORDER = Dict(
    "s30" => ["A, n = 5", "A, n = 20", "A, n = 50", "B", "K, ρ = 2", "K, ρ = 5", "K, control",
              "S"],
    "s35" => ["T"],
    "s40" => ["R, zero", "R, +perm", "R, blocks", "P, zero", "P, +perm", "P, blocks", "controls"],
    "s50" => ["N", "G, p = 3", "G, p = 5", "G, p = 10", "G, p = 20", "G, null", "controls"])

# ============================================================================
# The database, read-only
# ============================================================================

function open_readonly(path::AbstractString)
    isfile(path) || error("no database at $path")
    db = IntervalDStat.SQLite.DB(path)
    DataFrame(DBI.execute(db, "PRAGMA query_only = ON"))
    return db
end

q(db, sql, args = ()) = DataFrame(DBI.execute(db, sql, args))

# `--only=s10,s20,…`, `--db=PATH` and `--out=DIR`. The default is every benchmark but s10, whose
# rows are in the database of release v1.0.0 (`--only=s10 --db=results/experiments.db`).
function parse_args(args)
    only = filter(!=("s10"), collect(BENCHES))
    dbpath = IntervalDStat.DB_PATH
    for a in args
        if startswith(a, "--only=")
            only = String.(split(a[8:end], ","))
            (!isempty(only) && all(in(BENCHES), only)) ||
                error("--only needs a list of s10, s20, s30, s35, s40 and s50")
        elseif startswith(a, "--db=")
            dbpath = String(a[6:end])
            isempty(dbpath) && error("--db needs a path")
        elseif startswith(a, "--out=")
            isempty(a[7:end]) && error("--out needs a directory")
            OUT[] = abspath(String(a[7:end]))
        else
            error("unknown argument: $a")
        end
    end
    return (only = only, db = dbpath)
end

# The configurations of the design: hash => (method label, method name, B rule, variant). A stored
# result with any other configuration is refused.
function expected_configs()
    out = Dict{String,NamedTuple{(:method, :base, :rule, :variant),
                                 Tuple{String,String,String,Bool}}}()
    function add!(label, spec, rule, variant)
        h = config_identity(spec; maxiter = maxiter_of(rule), time_limit = TIME_LIMIT,
                            B_rule = rule).hash
        haskey(out, h) && error("the configuration $h appears twice in the design")
        out[h] = (method = label, base = spec.name, rule = rule, variant = variant)
    end
    for rule in ("unit", "analytic", "generator", "laplacian", "spectral"), sp in method_specs()
        add!(sp.name, sp, rule, false)
    end
    for (label, sp) in s30_variants()
        add!(label, sp, "generator", true)
    end
    return out
end

# Configurations whose runs were superseded and are not reported: prox-linear and the weighted sum
# at 1.7.0, run again at 1.8.0 (the refinement in smaller units).
const SUPERSEDED = Set(["70887278b1a0", "e94e60891d48", "35f635a91c05", "765c7be3e6d3",
                        "fdb2dc4ad063", "4403c3fa6901", "4b1bd931af49", "815bb68d3d1e",
                        "d680bfb15280"])

function check_configs(db, cfg)
    have = String.(q(db, "SELECT DISTINCT config_hash FROM results").config_hash)
    bad = setdiff(have, keys(cfg), SUPERSEDED)
    isempty(bad) || error("the database holds results of $(length(bad)) configurations that " *
                          "are not in the design, for example $(first(bad))")
    return nothing
end

# ============================================================================
# One row per run
# ============================================================================

function final_residual(z)
    v = Float64[]
    !ismissing(z.rho_minus) && isfinite(z.rho_minus) && push!(v, z.rho_minus)
    isequal(z.rho_plus_status, "ok") && !ismissing(z.rho_plus) && isfinite(z.rho_plus) &&
        push!(v, z.rho_plus)
    return isempty(v) ? missing : minimum(v)
end

finite(v) = !ismissing(v) && isfinite(v)

# The referee fields of a run, from its rows f (one per ε, in the order of EPS). A run that threw
# has rows at its start, which are not used. The endpoint changes, the rises and LU are read at
# ε = 0 (they do not depend on ε), the residuals at ε = 0 and 10⁻⁶.
function referee_fields(f, errored::Bool, what::String)
    if errored
        return (pass_0 = missing, pass_1e6 = missing, pass_1e4 = missing, pass_1e2 = missing,
                any_pass = missing, unas = 0, complete = missing, ref_version = missing,
                ref_tol = missing, res0 = missing, res6 = missing, clarke6 = missing,
                df_lower = missing, df_upper = missing, lu = missing, rise_lower_step = missing,
                rise_upper_step = missing)
    end
    (f !== nothing && nrow(f) == length(EPS) && Float64.(f.eps) == EPS) ||
        error("$what: its referee rows are not the four levels $(EPS)")
    pv = [isequal(v, 1) for v in f.passed]
    z, z6 = f[1, :], f[2, :]
    vers, tols = unique(f.referee_version), unique(f.tol)
    (length(vers) == 1 && length(tols) == 1) || error("$what: mixed referee settings")
    return (pass_0 = pv[1], pass_1e6 = pv[2], pass_1e4 = pv[3], pass_1e2 = pv[4],
            any_pass = any(pv),
            unas = count(s -> string(coalesce(s, "")) in UNASSESSED, f.rho_plus_status),
            complete = all(v -> isequal(v, 1), f.referee_complete),
            ref_version = vers[1], ref_tol = tols[1], res0 = final_residual(z),
            res6 = final_residual(z6),
            clarke6 = isequal(z6.clarke_status, "ok") ? z6.clarke : missing,
            df_lower = z.df_lower, df_upper = z.df_upper, lu = isequal(z.lu_improves, 1),
            rise_lower_step = z.rise_lower_step, rise_upper_step = z.rise_upper_step)
end

rose(step, f0) = finite(step) && finite(f0) ? step > RISE_TOL * (1 + abs(f0)) : missing

# The runs of one benchmark, one row each, with the referee fields, the time to 10⁻⁸ and the
# classification.
function run_table(db, bench, cfg)
    hs = sort!([h for (h, c) in cfg
                if c.rule in B_RULES[bench] && (bench == "s30" || !c.variant)])
    ph = join(fill("?", length(hs)), ", ")
    gen = bench == "s20" ? "i.generator IS NULL" :
          "i.generator IN (" * join(["'$g'" for g in GENERATORS[bench]], ", ") * ")"
    r = q(db, """
        SELECT r.config_hash, r.problem, r.dimension, r.init_point, r.run_id, r.flag,
               r.iterations, r.cpu_time, r.f_lower, r.f_upper, r.B, r.x0_hash, r.dist_start,
               r.dist_final, i.generator, i.args_json, i.B AS inst_B
        FROM results r LEFT JOIN instances i ON i.problem = r.problem
        WHERE r.config_hash IN ($ph) AND $gen""", hs)
    f = q(db, """
        SELECT f.config_hash, f.problem, f.dimension, f.init_point, f.eps, f.referee_version,
               f.tol, f.passed, f.rho_minus, f.rho_plus, f.rho_plus_status, f.clarke,
               f.clarke_status, f.df_lower, f.df_upper, f.lu_improves, f.rise_lower_step,
               f.rise_upper_step, f.referee_complete
        FROM referee f LEFT JOIN instances i ON i.problem = f.problem
        WHERE f.config_hash IN ($ph) AND $gen ORDER BY f.eps""", hs)
    F = Dict{Tuple{String,String,Int,String},DataFrame}()
    for g in groupby(f, [:config_hash, :problem, :dimension, :init_point])
        F[(g.config_hash[1], g.problem[1], g.dimension[1], g.init_point[1])] = DataFrame(g)
    end
    t = q(db, """
        SELECT k.config_hash, k.problem, k.dimension, k.init_point, MIN(k.elapsed) AS t
        FROM checkpoints k LEFT JOIN instances i ON i.problem = k.problem
        WHERE k.config_hash IN ($ph) AND $gen AND k.residual <= $ATTAIN
        GROUP BY k.config_hash, k.problem, k.dimension, k.init_point""", hs)
    T = Dict((x.config_hash, x.problem, x.dimension, x.init_point) => Float64(x.t)
             for x in eachrow(t))
    ctl = control_problems(db, bench)
    rows = NamedTuple[]
    for x in eachrow(r)
        c = cfg[x.config_hash]
        k = (x.config_hash, x.problem, x.dimension, x.init_point)
        err = isequal(x.flag, "error")
        ref = referee_fields(get(F, k, nothing), err, "$(x.problem) from $(x.init_point)")
        args = ismissing(x.args_json) ? nothing : JSON3.read(x.args_json)
        fl0 = finite(x.f_lower) && finite(ref.df_lower) ? x.f_lower - ref.df_lower : missing
        fu0 = finite(x.f_upper) && finite(ref.df_upper) ? x.f_upper - ref.df_upper : missing
        base = (bench = bench, method = c.method, base = c.base, variant = c.variant,
                config_hash = x.config_hash, problem = x.problem, dimension = x.dimension,
                init_point = x.init_point, run_id = x.run_id,
                flag = string(coalesce(x.flag, "missing")), errored = err,
                iterations = x.iterations, cpu_time = x.cpu_time, f_lower = x.f_lower,
                f_upper = x.f_upper, B = x.B, inst_B = x.inst_B, x0_hash = x.x0_hash,
                dist_start = x.dist_start, dist_final = x.dist_final,
                generator = coalesce(x.generator, ""), args = args, fl0 = fl0, fu0 = fu0,
                rise_lower = rose(ref.rise_lower_step, fl0),
                rise_upper = rose(ref.rise_upper_step, fu0),
                t8 = err ? missing : get(T, k, missing))
        cl = classify(bench, base, ctl)
        push!(rows, merge(base, ref, cl))
    end
    return DataFrame(rows)
end

# The problems whose control start passes the referee at ε = 0: x = 0 in s40, z = 0 in s50.
function control_problems(db, bench)
    bench == "s40" && return Set(String.(q(db, "SELECT problem FROM s40_start_checks " *
                                              "WHERE eps = 0 AND passed = 1").problem))
    bench == "s50" && return Set(String.(q(db, "SELECT problem FROM s50_centre_checks " *
                                              "WHERE eps = 0 AND passed = 1").problem))
    return Set{String}()
end

# ============================================================================
# Study, setting and group of a run, from its arguments and start
# ============================================================================

# `control`: a run that the tables and figures leave out (s40 and s50).
cls(study, setting, group; control = false) =
    (study = study, setting = setting, group = group, control = control)

function classify(bench, x, ctl)
    bench == "s20" && return cls("examples", x.problem, x.problem)
    bench == "s30" && return classify_s30(x)
    bench == "s35" && return cls("T", "", "T")
    bench == "s40" && return classify_s40(x, ctl)
    return classify_s50(x, ctl)
end

# s30: K from its starts x* ± w; S by its variant configuration; B at n = 10, K = 30; A otherwise.
function classify_s30(x)
    a = x.args
    a === nothing && error("$(x.problem): no instance arguments")
    if endswith(x.init_point, "null")
        # K = ρ has independent kinks: a control of the design, reported as its own block.
        c = a.K == a.rank_A
        return cls("K", "ρ=$(a.rank_A) K=$(a.K)", c ? "K, control" : "K, ρ = $(a.rank_A)")
    elseif x.variant
        return cls("S", "base", "S")
    elseif a.n == 10 && a.K == 30
        return cls("B", b_label(a, x.init_point), "B")
    end
    return cls("A", "n=$(a.n) |A|=$(a.nA)", "A, n = $(a.n)")
end

# The dial of a setting of s30 B. The start distance δ is in the label of the start, "+0.1dir".
function b_label(a, init)
    δ = abs(parse(Float64, replace(init, "dir" => "")))
    a.gamma != 0.5 && return @sprintf("γ=%g", a.gamma)
    a.curvature != 1.0 && return @sprintf("C=%g", a.curvature)
    a.rank_A != 10 && return "rank=$(a.rank_A)"
    a.nonconvex && return "nonconvex"
    δ != 1.0 && return @sprintf("δ=%g", δ)
    return "base"
end

# s40: R the SUSHI data, P the generator. A `zero` run is a control when x = 0 of its data set
# passes the referee at ε = 0.
function classify_s40(x, ctl)
    x.args === nothing && error("$(x.problem): no instance arguments")
    st = x.generator == "sushi_pairs" ? "R" : "P"
    c = x.init_point == "zero" && x.problem in ctl
    return cls(st, "", c ? "controls" : "$st, $(x.init_point)"; control = c)
end

# s50: N the NIST data, G the generator, grouped by p, with the null setting apart. A `centre`
# run is a control when z = 0 of its data set passes the referee at ε = 0.
function classify_s50(x, ctl)
    a = x.args
    a === nothing && error("$(x.problem): no instance arguments")
    c = x.init_point == "centre" && x.problem in ctl
    x.generator == "nist_cvd" && return cls("N", "", c ? "controls" : "N"; control = c)
    group = c ? "controls" : a.n_main == 0 ? "G, null" : "G, p = $(a.p)"
    return cls("G", "", group; control = c)
end

# ============================================================================
# Checks of a cohort
# ============================================================================

# The checks of a cohort, all before any output: the stored total; one referee version and
# tolerance; a complete referee report for every run that did not throw; one start fingerprint per
# problem and start across the methods; B as stored with the instance; a known group for every
# run; and a complete and current path for every run of s20.
function check_cohort(db, R, bench)
    nrow(R) == TOTALS[bench] ||
        error("$bench: $(nrow(R)) runs stored, the design has $(TOTALS[bench])")
    v, t = unique(skipmissing(R.ref_version)), unique(skipmissing(R.ref_tol))
    (length(v) == 1 && length(t) == 1 && t[1] == TOL) ||
        error("$bench: the referee version or tolerance is not single-valued, or not $TOL")
    all(x -> x.errored || isequal(x.complete, true), eachrow(R)) ||
        error("$bench: a referee report is incomplete (a budget status)")
    for g in groupby(R, [:problem, :dimension, :init_point])
        length(unique(g.x0_hash)) == 1 ||
            error("$bench: $(g.problem[1]) from $(g.init_point[1]): the methods have different " *
                  "starts")
    end
    if bench == "s20"
        foreach(x -> stored_path(db, x), eachrow(R))
    else
        all(i -> isequal(R.B[i], R.inst_B[i]), 1:nrow(R)) ||
            error("$bench: a run was stored with another B than its instance")
        bad = setdiff(Set(R.group), Set(GROUP_ORDER[bench]))
        isempty(bad) || error("$bench: runs in unknown groups $(collect(bad))")
    end
    return nothing
end

# The reconciliation of a cohort, for the log: runs per group.
function log_groups(tee, R, bench)
    g = combine(groupby(R, :group), nrow => :runs)
    println(tee, "  $bench: $(nrow(R)) runs: ",
            join(["$(r.group) $(r.runs)" for r in eachrow(sort!(g, :group))], ", "))
end

# The path of a run: k = 0, …, iterations, every row with the run_id of its result.
function stored_path(db, x)
    d = q(db, "SELECT k, x1, x2, f_lower, f_upper, run_id FROM paths WHERE $KEY ORDER BY k",
          (x.config_hash, x.problem, x.dimension, x.init_point))
    (nrow(d) == x.iterations + 1 && d.k == 0:x.iterations && all(==(x.run_id), d.run_id)) ||
        error("$(x.problem) from $(x.init_point), $(x.method): its path is not complete and " *
              "current")
    return d
end

# ============================================================================
# Summaries of a set of runs
# ============================================================================

med(v) = (w = collect(skipmissing(v)); isempty(w) ? missing : median(w))
yes(v) = count(isequal(true), v)

# The counts and medians of one set of runs. A run that threw counts in N and the time only.
# `unassessed` counts levels, not runs.
function stats(g)
    k = g[.!g.errored, :]
    return (N = nrow(g), stop = count(==("passed"), g.flag),
            time_limit = count(==("time_limit"), g.flag), pass_0 = yes(k.pass_0),
            pass_1e6 = yes(k.pass_1e6), any_pass = yes(k.any_pass),
            rise_lower = yes(k.rise_lower), rise_upper = yes(k.rise_upper), lu = yes(k.lu),
            t8_med = med(k.t8), time_med = med(g.cpu_time), unassessed = sum(k.unas; init = 0))
end

# ============================================================================
# Output
# ============================================================================

# Writes `content` to `path` through a temporary file, so that a failed run leaves the earlier
# complete file in place.
function write_atomic(path::AbstractString, content::AbstractString)
    mkpath(dirname(path))
    b, e = splitext(path)
    tmp = b * ".tmp" * e
    write(tmp, content)
    mv(tmp, path; force = true)
    return path
end

# A negative number in math mode, so that LaTeX prints a minus sign, not a hyphen.
mm(s::AbstractString) = startswith(s, "-") ? "\$" * s * "\$" : s

# A number for LaTeX: up to three significant digits, a power of ten as ×10^k, "--" if none.
function texnum(v)
    (ismissing(v) || v === nothing || !isfinite(v)) && return "--"
    v == 0 && return "0"
    s = @sprintf("%.3g", v)
    occursin('e', s) || return mm(s)
    m, e = split(s, 'e')
    return "\$" * (m == "1" ? "" : m * "\\times ") * "10^{" * string(parse(Int, e)) * "}\$"
end

lvl_tex(e) = e == 0 ? "0" : "\$10^{$(round(Int, log10(e)))}\$"
