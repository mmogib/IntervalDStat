# ============================================================================
# s70_common.jl: shared by s70_tables.jl and s70_figures.jl
# ============================================================================
#
# The read-only database, the cohorts of s10–s50, and the rules that every output of s70 follows.
# Nothing here runs a method or writes to the database.
#   - A run is keyed by (config_hash, problem, dimension, init_point), and its referee rows by that
#     key and ε. Its benchmark and method come from its configuration, which must be one of the
#     design (the five methods per benchmark and B rule, and the seven variants of s30 S).
#   - Its study, setting and group come from the stored arguments of its instance and its start.
#   - The referee levels ε = 0, 10⁻⁶, 10⁻⁴ and 10⁻² are kept apart. A level whose status is
#     `too_large` or `invalid` is unassessed.
#   - The residual at ε = 0 is min(ρ₋, ρ₊), from the stored values, which the referee has already
#     divided by its scale, with ρ₊ only when its QP ended `ok`. Without either it is missing.
#   - A rise of f₋ is a step that raised f₋ by more than 10⁻⁹(1 + |f₋(x⁰)|), with
#     f₋(x⁰) = f₋(x̂) − Δf₋ from the referee row at ε = 0.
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
const TIME_LIMIT = 60.0            # seconds per run, in every benchmark
const UNASSESSED = ("too_large", "invalid")
const BUDGET = ("no_time", "time_limit")   # an enumeration of s10 cut by its cap
const BENCHES = ("s10", "s20", "s30", "s40", "s50")
const TOTALS = Dict("s10" => 29_450, "s20" => 20, "s30" => 2940, "s40" => 1200, "s50" => 1315)
const MAXITER = Dict("s20" => 1000, "s30" => 1000, "s40" => 1000, "s50" => 10_000)
const B_RULES = Dict("s20" => ("unit", "analytic"), "s30" => ("generator",),
                     "s40" => ("laplacian",), "s50" => ("spectral",))
const POINT_TABLE = Dict("s40" => "s40_points", "s50" => "s50_points")
const METHODS = ["radius_repair", "prox_linear", "gh_steepest", "sign_cell", "gebken_peitz"]
const OUTPUT_DIR = joinpath(IntervalDStat.JCODE_ROOT, "output")
const KEY = "config_hash=? AND problem=? AND dimension=? AND init_point=?"

# The tables and the CSV files go to output/tables/, the figures to output/figures/, and the log
# to results/logs/. `--out=DIR` puts all of them under DIR instead, the log in DIR/logs/.
const OUT = Ref{Union{Nothing,String}}(nothing)
out_root() = OUT[] === nothing ? OUTPUT_DIR : OUT[]
tables_dir() = joinpath(out_root(), "tables")
figures_dir() = joinpath(out_root(), "figures")
supp_dir() = tables_dir()
log_dir() = OUT[] === nothing ? nothing : joinpath(OUT[], "logs")

# The variants of s30 study S, labelled as in s30_synthetic_benchmark.jl.
function s30_variants()
    s = Dict(sp.name => sp for sp in method_specs())
    return [("prox_linear γ=1/2", with_params(s["prox_linear"]; gamma = 0.5)),
            ("gebken_peitz alg3", with_params(s["gebken_peitz"]; radii = (1e-3,))),
            ("gebken_peitz eps=1e-6", with_params(s["gebken_peitz"]; eps = 1e-6)),
            ("radius_repair act=0", with_params(s["radius_repair"]; eps_act = 0.0)),
            ("radius_repair act=1e-8", with_params(s["radius_repair"]; eps_act = 1e-8)),
            ("sign_cell act=0", with_params(s["sign_cell"]; eps_act = 0.0)),
            ("sign_cell act=1e-8", with_params(s["sign_cell"]; eps_act = 1e-8))]
end

const VARIANTS = ["prox_linear γ=1/2", "gebken_peitz alg3", "gebken_peitz eps=1e-6",
                  "radius_repair act=0", "radius_repair act=1e-8", "sign_cell act=0",
                  "sign_cell act=1e-8"]

# The tables and figures name the methods, the variants, the groups, the starts and the ways a
# run ends in the words of the paper, with no internal label.
const METHOD_TEX = Dict(
    "radius_repair" => "radius repair", "prox_linear" => "prox-linear",
    "gh_steepest" => "gH steepest descent", "sign_cell" => "sign-cell",
    "gebken_peitz" => "Gebken--Peitz",
    "prox_linear γ=1/2" => "prox-linear on \$(f_-+3f_+)/4\$",
    "gebken_peitz alg3" => "Gebken--Peitz, one radius \$10^{-3}\$",
    "gebken_peitz eps=1e-6" => "Gebken--Peitz, tolerance \$10^{-6}\$",
    "radius_repair act=0" => "radius repair, activity level 0",
    "radius_repair act=1e-8" => "radius repair, activity level \$10^{-8}\$",
    "sign_cell act=0" => "sign-cell, activity level 0",
    "sign_cell act=1e-8" => "sign-cell, activity level \$10^{-8}\$")

const FLAG_WORD = Dict("passed" => "own stop", "time_limit" => "time limit",
                       "maxiter" => "iteration cap", "numerical_failure" => "numerical failure")
flag_word(s) = get(FLAG_WORD, s, "other termination")

const START_TEX = Dict("centre" => "centre", "+u" => "\$+u\$", "-u" => "\$-u\$",
                       "axis_sig" => "axis, significant", "axis_ns" => "axis, not significant")

# The groups of the per-benchmark tables, in their order.
const GROUP_ORDER = Dict(
    "s30" => ["A, n = 5", "A, n = 20", "A, n = 50", "B", "K, ρ = 2", "K, ρ = 5", "K, control"],
    "s40" => ["R, zero", "R, +perm", "R, blocks", "P, zero", "P, +perm", "P, blocks", "controls",
              "P, N = 1000"],
    "s50" => ["N", "G, p = 3", "G, p = 5", "G, p = 10", "G, p = 20", "G, p = 40", "G, null",
              "controls"])

const GROUP_TEX = Dict(
    "A, n = 5" => "sizes, \$n=5\$", "A, n = 20" => "sizes, \$n=20\$",
    "A, n = 50" => "sizes, \$n=50\$", "B" => "one factor",
    "K, ρ = 2" => "dependent starts, rank 2", "K, ρ = 5" => "dependent starts, rank 5",
    "K, control" => "control, independent kinks",
    "R, zero" => "SUSHI, \$x^0=0\$", "R, +perm" => "SUSHI, random ranking",
    "R, blocks" => "SUSHI, block start", "P, zero" => "generated, \$x^0=0\$",
    "P, +perm" => "generated, random ranking", "P, blocks" => "generated, block start",
    "controls" => "control runs", "P, N = 1000" => "generated, 1000 items",
    "N" => "NIST", "G, p = 3" => "generated, \$p=3\$", "G, p = 5" => "generated, \$p=5\$",
    "G, p = 10" => "generated, \$p=10\$", "G, p = 20" => "generated, \$p=20\$",
    "G, p = 40" => "generated, \$p=40\$", "G, null" => "generated, null model")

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

# `--only=s10,s20,…` (default all five), `--db=PATH` and `--out=DIR`.
function parse_args(args)
    # The tables and figures are those of release v1.0.0, so they read its database.
    only = collect(BENCHES)
    dbpath = joinpath(IntervalDStat.JCODE_ROOT, "results", "experiments.db")
    for a in args
        if startswith(a, "--only=")
            only = String.(split(a[8:end], ","))
            (!isempty(only) && all(in(BENCHES), only)) ||
                error("--only needs a list of s10, s20, s30, s40 and s50")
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

# The configurations of the design: hash => (bench, method label, method name). A stored result
# with any other configuration is refused.
function expected_configs()
    out = Dict{String,NamedTuple{(:bench, :method, :base),NTuple{3,String}}}()
    function add!(bench, label, spec, rule)
        h = config_identity(spec; maxiter = MAXITER[bench], time_limit = TIME_LIMIT,
                            B_rule = rule).hash
        haskey(out, h) && error("the configuration $h appears twice in the design")
        out[h] = (bench = bench, method = label, base = spec.name)
    end
    for bench in ("s20", "s30", "s40", "s50"), rule in B_RULES[bench], sp in method_specs()
        add!(bench, sp.name, sp, rule)
    end
    for (label, sp) in s30_variants()
        add!("s30", label, sp, "generator")
    end
    return out
end

# Configurations whose runs were superseded and are not reported: radius repair 2.0.2 in s20
# (B rules `unit` and `analytic`), run again at 3.0.1, the version of Section 5.
const SUPERSEDED = Set(["e7fee74993b7", "130c64d4ff23"])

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

# The final geometry at ε = 0, from |A| and the rank of its gradients.
function geometry(n, r)
    (ismissing(n) || ismissing(r) || n < 0 || r < 0) && return "unassessed"
    return n == 0 ? "smooth" : n == r ? "independent" : "dependent"
end

finite(v) = !ismissing(v) && isfinite(v)

# The referee fields of a run, from its rows f (one per ε, in the order of EPS). A run that threw
# has rows at its start, which are not used.
function referee_fields(f, errored::Bool, what::String)
    if errored
        return (pass_0 = missing, pass_1e6 = missing, pass_1e4 = missing, pass_1e2 = missing,
                any_pass = missing, unas = 0, complete = missing, ref_version = missing,
                ref_tol = missing, res0 = missing, nact0 = missing, rank0 = missing,
                geom0 = "unassessed", df_lower = missing, df_upper = missing, lu = missing,
                rise_step = missing)
    end
    (f !== nothing && nrow(f) == length(EPS) && Float64.(f.eps) == EPS) ||
        error("$what: its referee rows are not the four levels $(EPS)")
    pv = [isequal(v, 1) for v in f.passed]
    z = f[1, :]
    vers, tols = unique(f.referee_version), unique(f.tol)
    (length(vers) == 1 && length(tols) == 1) || error("$what: mixed referee settings")
    return (pass_0 = pv[1], pass_1e6 = pv[2], pass_1e4 = pv[3], pass_1e2 = pv[4],
            any_pass = any(pv),
            unas = count(s -> string(coalesce(s, "")) in UNASSESSED, f.rho_plus_status),
            complete = all(v -> isequal(v, 1), f.referee_complete),
            ref_version = vers[1], ref_tol = tols[1], res0 = final_residual(z),
            nact0 = z.nactive, rank0 = z.active_rank, geom0 = geometry(z.nactive, z.active_rank),
            df_lower = z.df_lower, df_upper = z.df_upper, lu = isequal(z.lu_improves, 1),
            rise_step = z.rise_lower_step)
end

# The runs of one benchmark, one row each, with the referee fields and the classification.
function run_table(db, bench, cfg)
    hs = sort!([h for (h, c) in cfg if c.bench == bench])
    ph = join(fill("?", length(hs)), ", ")
    r = q(db, """
        SELECT r.config_hash, r.problem, r.dimension, r.init_point, r.run_id, r.flag,
               r.iterations, r.cpu_time, r.f_lower, r.f_upper, r.grad_evals, r.lp_calls,
               r.qp_calls, r.scan_calls, r.B, r.x0_hash, i.generator, i.args_json,
               i.B AS inst_B
        FROM results r LEFT JOIN instances i ON i.problem = r.problem
        WHERE r.config_hash IN ($ph)""", hs)
    f = q(db, """
        SELECT config_hash, problem, dimension, init_point, eps, referee_version, tol, nactive,
               active_rank, passed, rho_minus, rho_plus, rho_plus_status, df_lower, df_upper,
               lu_improves, rise_lower_step, referee_complete
        FROM referee WHERE config_hash IN ($ph) ORDER BY eps""", hs)
    F = Dict{Tuple{String,String,Int,String},DataFrame}()
    for g in groupby(f, [:config_hash, :problem, :dimension, :init_point])
        F[(g.config_hash[1], g.problem[1], g.dimension[1], g.init_point[1])] = DataFrame(g)
    end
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
        rise = finite(ref.rise_step) && finite(fl0) ? ref.rise_step > RISE_TOL * (1 + abs(fl0)) :
               missing
        base = (bench = bench, method = c.method, base = c.base, config_hash = x.config_hash,
                problem = x.problem, dimension = x.dimension, init_point = x.init_point,
                run_id = x.run_id, flag = string(coalesce(x.flag, "missing")), errored = err,
                iterations = x.iterations, cpu_time = x.cpu_time, grad_evals = x.grad_evals,
                lp_calls = x.lp_calls, qp_calls = x.qp_calls, scan_calls = x.scan_calls,
                f_lower = x.f_lower, f_upper = x.f_upper, B = x.B, inst_B = x.inst_B,
                x0_hash = x.x0_hash, generator = coalesce(x.generator, ""), args = args,
                fl0 = fl0, fu0 = fu0, rise = rise)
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

cls(study, setting, group; control = false, costonly = false) =
    (study = study, setting = setting, group = group, control = control, costonly = costonly)

function classify(bench, x, ctl)
    bench == "s20" && return cls("examples", x.problem, x.problem)
    bench == "s30" && return classify_s30(x)
    bench == "s40" && return classify_s40(x, ctl)
    return classify_s50(x, ctl)
end

# s30: K from its starts x* ± w; S by its variant configuration; B at n = 10, K = 30; A otherwise.
function classify_s30(x)
    a = x.args
    a === nothing && error("$(x.problem): no instance arguments")
    if endswith(x.init_point, "null")
        c = a.K == a.rank_A
        return cls("K", "ρ=$(a.rank_A) K=$(a.K)", c ? "K, control" : "K, ρ = $(a.rank_A)";
                   control = c)
    elseif x.method != x.base
        return cls("S", x.method, "S")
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

# s40: R the SUSHI data, P the generator. N = 1000 measures cost only. A `zero` run is a control
# when x = 0 of its data set passes the referee at ε = 0.
function classify_s40(x, ctl)
    a = x.args
    a === nothing && error("$(x.problem): no instance arguments")
    if x.generator == "sushi_pairs"
        st = "R"
        setting = a.set == "a" ?
                  (a.respondents == 5000 ? "A all" : "A T=$(a.respondents) s$(a.subset_seed)") :
                  "B top$(a.top)" * (a.simultaneous ? "" : " ind")
        cost = false
    else
        st, setting, cost = "P", p_label(a), a.N == 1000
    end
    c = !cost && x.init_point == "zero" && x.problem in ctl
    group = cost ? "P, N = 1000" : c ? "controls" : "$st, $(x.init_point)"
    return cls(st, setting, group; control = c, costonly = cost)
end

function p_label(a)
    a.N != 100 && return "N=$(a.N)"
    a.cluster_size != 5 && return "cluster=$(a.cluster_size)"
    a.degree != 3 && return "degree=$(a.degree)"
    a.counts == "uniform" && return "uniform"
    a.span != 2.0 && return @sprintf("span=%g", a.span)
    a.jitter != 0.0 && return "jitter"
    return "base"
end

# s50: N the NIST data, G the generator, grouped by p, with the null setting apart. A `centre`
# run is a control when z = 0 of its data set passes the referee at ε = 0.
function classify_s50(x, ctl)
    a = x.args
    a === nothing && error("$(x.problem): no instance arguments")
    c = x.init_point == "centre" && x.problem in ctl
    if x.generator == "nist_cvd"
        return cls("N", String(a.response) * (a.simultaneous ? "" : " ind"),
                   c ? "controls" : "N"; control = c)
    end
    setting = a.p != 10 ? "p=$(a.p)" : a.n_main == 0 ? "null" :
              a.sigma != 0.25 ? @sprintf("σ=%g", a.sigma) : a.all_squares ? "all squares" :
              !a.simultaneous ? "individual" : "base"
    group = c ? "controls" : setting == "null" ? "G, null" : "G, p = $(a.p)"
    return cls("G", setting, group; control = c)
end

# ============================================================================
# Checks of a cohort
# ============================================================================

# The checks of a cohort, all before any output: the stored total; one referee version and
# tolerance; a complete referee report for every run that did not throw; one start fingerprint per
# problem and start across the methods; B as stored with the instance; a known group for every
# run; for s40 and s50, one current final point of the right length per run; and a complete and
# current path for every run of s20 and of the NIST data.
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
    if bench != "s20"
        all(i -> isequal(R.B[i], R.inst_B[i]), 1:nrow(R)) ||
            error("$bench: a run was stored with another B than its instance")
        known = Set(vcat(GROUP_ORDER[bench], bench == "s30" ? ["S"] : String[]))
        bad = setdiff(Set(R.group), known)
        isempty(bad) || error("$bench: runs in unknown groups $(collect(bad))")
    end
    if haskey(POINT_TABLE, bench)
        hs = unique(R.config_hash)
        n = q(db, """SELECT COUNT(*) AS n FROM results r LEFT JOIN $(POINT_TABLE[bench]) p
                     ON p.config_hash = r.config_hash AND p.problem = r.problem
                     AND p.dimension = r.dimension AND p.init_point = r.init_point
                     WHERE r.config_hash IN ($(join(fill("?", length(hs)), ", ")))
                     AND (p.problem IS NULL OR p.run_id != r.run_id
                          OR length(p.x) != 8 * r.dimension)""", hs).n[1]
        n == 0 || error("$bench: $n runs lack their current final point")
    end
    for x in eachrow(R)
        (bench == "s20" || x.generator == "nist_cvd") && stored_path(db, x)
    end
    return nothing
end

# The reconciliation of a cohort, for the log: runs per group.
function log_groups(tee, R, bench)
    g = combine(groupby(R, :group), nrow => :runs)
    println(tee, "  $bench: $(nrow(R)) runs: ",
            join(["$(r.group) $(r.runs)" for r in eachrow(sort!(g, :group))], ", "))
end

# ============================================================================
# Points and paths
# ============================================================================

function stored_point(db, bench, x)
    d = q(db, "SELECT run_id, x FROM $(POINT_TABLE[bench]) WHERE $KEY",
          (x.config_hash, x.problem, x.dimension, x.init_point))
    nrow(d) == 1 || error("$(x.problem) from $(x.init_point): no stored final point")
    d.run_id[1] == x.run_id ||
        error("$(x.problem) from $(x.init_point): the point is not that of its result")
    v = collect(reinterpret(Float64, Vector{UInt8}(d.x[1])))
    length(v) == x.dimension || error("$(x.problem): a point of the wrong length")
    return v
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
qnt(v, p) = (w = collect(skipmissing(v)); isempty(w) ? missing : quantile(w, p))
yes(v) = count(isequal(true), v)

# The counts and medians of one set of runs. A run that threw counts in N, the flags and the
# time only (as in s30). `other_total` counts every flag but passed, maxiter, time_limit and
# numerical_failure: stagnation, direction_cap, cell_cap and error are parts of it.
# `own_no_pass`: own stops that pass at no level. `rise_max`: the largest one-step rise of f₋
# over the runs, raw (0 when f₋ never rose). `outside`: final points with ‖ẑ‖∞ > 1, only where
# the column `outside` is set (s50).
function stats(g)
    k = g[.!g.errored, :]
    flag(s) = count(==(s), g.flag)
    own = flag("passed") + flag("maxiter") + flag("time_limit") + flag("numerical_failure")
    p0 = k[isequal.(k.pass_0, true), :]
    below(t) = count(v -> !ismissing(v) && v <= t, k.res0)
    rs = [v for v in k.rise_step if finite(v)]
    return (N = nrow(g), stop = flag("passed"), pass_0 = yes(k.pass_0),
            pass_1e6 = yes(k.pass_1e6), pass_1e4 = yes(k.pass_1e4), pass_1e2 = yes(k.pass_1e2),
            any_pass = yes(k.any_pass),
            own_no_pass = count(x -> x.flag == "passed" && isequal(x.any_pass, false),
                                eachrow(k)),
            unassessed = sum(k.unas; init = 0),
            pass0_smooth = count(==("smooth"), p0.geom0),
            pass0_indep = count(==("independent"), p0.geom0),
            pass0_dep = count(==("dependent"), p0.geom0),
            res_1e4 = below(1e-4), res_1e6 = below(1e-6), res_1e8 = below(1e-8),
            res_missing = count(ismissing, k.res0), time_limit = flag("time_limit"),
            maxiter = flag("maxiter"), numerical_failure = flag("numerical_failure"),
            other_total = nrow(g) - own, stagnation = flag("stagnation"),
            direction_cap = flag("direction_cap"), cell_cap = flag("cell_cap"),
            error = flag("error"), rise = yes(k.rise),
            rise_max = isempty(rs) ? missing : maximum(rs),
            outside = :outside in propertynames(k) ? yes(k.outside) : missing,
            time_med = med(g.cpu_time), time_q1 = qnt(g.cpu_time, 0.25),
            time_q3 = qnt(g.cpu_time, 0.75), iter_med = med(k.iterations),
            iter_q1 = qnt(k.iterations, 0.25), iter_q3 = qnt(k.iterations, 0.75),
            grad_med = med(k.grad_evals), grad_q1 = qnt(k.grad_evals, 0.25),
            grad_q3 = qnt(k.grad_evals, 0.75), lp_med = med(k.lp_calls),
            lp_q1 = qnt(k.lp_calls, 0.25), lp_q3 = qnt(k.lp_calls, 0.75),
            qp_med = med(k.qp_calls), qp_q1 = qnt(k.qp_calls, 0.25),
            qp_q3 = qnt(k.qp_calls, 0.75), scan_med = med(k.scan_calls),
            scan_q1 = qnt(k.scan_calls, 0.25), scan_q3 = qnt(k.scan_calls, 0.75))
end

# The methods present in R, in the order of the tables.
method_order(R) = [m for m in vcat(METHODS, VARIANTS) if m in R.method]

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
