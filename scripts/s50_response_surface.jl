# ============================================================================
# s50: The response surface (Section 6.4)
# ============================================================================
#
# The methods on response surfaces with interval coefficients from a fitted experiment: least
# squares on the full quadratic model in coded units, with Bonferroni-simultaneous 95% intervals.
#   Model: μ = μ_c + 1 on every instance (`response_surface_mu`), and B rule `spectral`:
#     B = μ + λ̄ with λ̄ ≥ λ_max(M), M = Σ_k (|c_k| + r_k)|H_k| (`response_surface_spectral_bound`).
#     It satisfies the bound of the model lemma (Section 5.1). The analytic B is recorded beside
#     it. The same B goes to the methods and the referee.
#   Study N, the NIST CVD experiment (p = 2): uniformity and stress, sense :min, with simultaneous
#     and individual intervals. 4 data sets. Their paths go to the table `paths`.
#   Study G, the generator `synthetic_response_surface`, one dial at a time around p = 10, 3
#     centre runs, ⌈p/4⌉ active factors, σ = 0.25: p ∈ {3, 5, 20, 40}, σ ∈ {0.1, 1}, squares on
#     every factor, individual intervals, and the null setting (no active factor, a control).
#     10 settings, seeds 101–105.
# Starts, the same for the five methods: `centre` (z = 0), `+u` and `-u` (u = σ/√p, random
# signs), and `axis_sig` and `axis_ns` (u with the coordinate of a significant, or a
# non-significant, main effect set to 0, the first in a random order). The significance is that of
# the Bonferroni intervals of the same data, so both coverages get the same starts. A start with
# no such coordinate is skipped. The activity of each start is checked exactly. Each data set gets
# one referee call at z = 0, beside the analytic centre test (table s50_centre_checks). Where it
# passes at ε = 0, the `centre` runs are controls, shown apart. The final point of every run goes
# to the table s50_points, and the arguments of each data set to the table `instances`.
#
# The iteration cap is 10⁴, not the 1000 of s30 and s40: the iterations are cheap here, and with
# 1000 the runs of study G would stop at the cap before the 60 s limit.
#
# κ is not used. μ and B come from rational arithmetic on the fitted coefficients, and the fit
# uses LAPACK, so another LAPACK may change their last bits and the problem names. Then the
# script refuses the database, whose s50 problems it no longer builds (as s40).
#
# Without --force, the runs already stored are skipped, and a run recorded with another B or
# start is refused. A stored run without its final point, or a run of study N without its path, is
# run again. A quick run is a subset of the full run, and its runs count for it. After a quick run
# of both studies, the script prints the forecast of the runtime rule.
#
# Usage:  cd jcode && julia --project=. scripts/s50_response_surface.jl [flags]
#   --quick      the seed 101 only, for the generator
#   --study=N    one study only (N or G; default both)
#   --cut=1      the runtime rule: p = 40 runs the seeds 101–103. --cut=2: also p = 20. Default 0.
#   --force      run again the runs and the centre checks already stored
#   --summary    print the summary of the stored runs, then exit
#   --export     write results/s50_runs.csv, results/s50_referee.csv and results/s50_paths.csv,
#                then exit
#   --db=PATH    use the database at PATH instead of results/experiments.db
#
# Output: tables results, history, referee, instances, paths, s50_points and s50_centre_checks in
#         results/experiments.db, the console and results/logs/log_s50_response_surface_<time>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, Dates, LinearAlgebra, Printf, Random, SHA, Statistics

const DBI = IntervalDStat.DBInterface

const MAXITER = 10_000
const TIME_LIMIT = 60.0            # seconds per run
const B_RULE = "spectral"
const LEVEL = 0.95
const MARGIN = 1.0                 # μ = μ_c + MARGIN
const SEEDS = 101:105              # the generator; not the seeds of the tests
const NIST_SEED = 101              # the start seed of the NIST data sets
const START_OFFSET = 30_000        # the start streams, apart from those of the data
const RISE_TOL = 1e-9              # rise: f₋ rose by more than RISE_TOL·(1 + |f₋(x⁰)|)
const NIST_FILE = joinpath(IntervalDStat.DATA_ROOT, "nist", "IMPROVE-5_4_7_3.DAT")
const NIST_CODING = (pressure_centre = 42.0, pressure_half = 38.0, ratio_centre = 6.0,
                     ratio_half = 4.0)                 # torr and H2/WF6, from the data file
const START_GROUPS = ("centre", "centre ctl", "+u", "-u", "axis_sig", "axis_ns")
const GENERATORS = ("nist_cvd", "synthetic_response_surface")
const EPS = Float64[Float64(ε) for ε in REFEREE_DEFAULTS.eps_list]
const FLAGS = ("--quick", "--force", "--summary", "--export")
const UNASSESSED = ("too_large", "invalid")

# ============================================================================
# The tables of s50
# ============================================================================

# s50_points: the final point of each run, n Float64 in machine byte order, with the run_id of the
# result row it belongs to. s50_centre_checks: the referee at z = 0 of each data set, per level,
# with the analytic centre test.
function create_tables!(db)
    DBI.execute(db, """
        CREATE TABLE IF NOT EXISTS s50_points (
            config_hash TEXT NOT NULL,
            problem     TEXT NOT NULL,
            dimension   INTEGER NOT NULL,
            init_point  TEXT NOT NULL,
            run_id      TEXT NOT NULL,
            x           BLOB NOT NULL,
            created_at  TEXT NOT NULL,
            PRIMARY KEY (config_hash, problem, dimension, init_point)
        )
    """)
    DBI.execute(db, """
        CREATE TABLE IF NOT EXISTS s50_centre_checks (
            problem             TEXT NOT NULL,
            eps                 REAL NOT NULL,
            referee_version     TEXT NOT NULL,
            nactive             INTEGER NOT NULL,
            active_rank         INTEGER NOT NULL,
            passed              INTEGER NOT NULL,
            rho_minus           REAL,
            rho_plus            REAL,
            rho_plus_status     TEXT NOT NULL,
            lp_status           TEXT NOT NULL,
            referee_time        REAL NOT NULL,
            referee_complete    INTEGER NOT NULL,
            referee_time_limit  REAL NOT NULL,
            referee_solve_limit REAL NOT NULL,
            analytic_stationary INTEGER NOT NULL,
            margin              REAL NOT NULL,
            analytic_residual   REAL NOT NULL,
            created_at          TEXT NOT NULL,
            PRIMARY KEY (problem, eps)
        )
    """)
end

stamp() = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
const KEY = "config_hash=? AND problem=? AND dimension=? AND init_point=?"

# :none (no result row), :current (the point of the stored result) or :stale (none, or another).
function point_state(db, h, p, label)
    df = DataFrame(DBI.execute(db, """
        SELECT r.run_id AS rid, q.run_id AS pid FROM results r
        LEFT JOIN s50_points q ON q.config_hash = r.config_hash AND q.problem = r.problem
             AND q.dimension = r.dimension AND q.init_point = r.init_point
        WHERE r.config_hash=? AND r.problem=? AND r.dimension=? AND r.init_point=?
    """, (h, p.name, p.n, label)))
    nrow(df) == 0 && return :none
    return isequal(df.rid[1], df.pid[1]) ? :current : :stale
end

# The final point of the run just recorded, checked against its result row (run_id).
function store_point!(db, h, p, label, run_id, x)
    xs = Vector{Float64}(x)
    length(xs) == p.n || throw(DimensionMismatch("the final point must have length $(p.n)"))
    IntervalDStat._in_transaction(db; immediate = true) do
        r = DataFrame(DBI.execute(db, "SELECT run_id FROM results WHERE $KEY",
                                  (h, p.name, p.n, label)))
        (nrow(r) == 1 && isequal(r.run_id[1], run_id)) ||
            error("the result row of $(p.name) from `$label` is not that of this run")
        DBI.execute(db, """
            INSERT OR REPLACE INTO s50_points
                (config_hash, problem, dimension, init_point, run_id, x, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (h, p.name, p.n, label, run_id, collect(reinterpret(UInt8, xs)), stamp()))
    end
end

blob_point(b) = collect(reinterpret(Float64, Vector{UInt8}(b)))

# ============================================================================
# The data sets
# ============================================================================

check_data() = isfile(NIST_FILE) || error("missing $NIST_FILE (data/README.md): study N needs it")

const _NIST_SHA = Ref("")
nist_sha() = (isempty(_NIST_SHA[]) && (_NIST_SHA[] = bytes2hex(sha256(read(NIST_FILE))));
              _NIST_SHA[])

# The main effects whose intervals exclude 0, |c_i| > r_i (terms of `quadratic_terms(p)`).
significant(iv, p) = [abs(iv.c[1 + i]) > iv.r[1 + i] for i in 1:p]

nset(label, response; simultaneous = true) =
    (study = "N", label = label, response = response, simultaneous = simultaneous)

# The 4 data sets of study N.
n_datasets() = [nset("uniformity", :uniformity), nset("uniformity ind", :uniformity;
                                                       simultaneous = false),
                nset("stress", :stress), nset("stress ind", :stress; simultaneous = false)]

gset(label; p = 10, n_main = cld(p, 4), sigma = 0.25, all_squares = false, simultaneous = true) =
    (study = "G", label = label, p = p, n_main = n_main, sigma = sigma, all_squares = all_squares,
     simultaneous = simultaneous)

# The 10 settings of study G: the base, then one dial at a time.
g_settings() = [gset("base"), gset("p=3"; p = 3), gset("p=5"; p = 5), gset("p=20"; p = 20),
                gset("p=40"; p = 40), gset("sigma=0.1"; sigma = 0.1),
                gset("sigma=1"; sigma = 1.0), gset("all squares"; all_squares = true),
                gset("individual"; simultaneous = false), gset("null"; n_main = 0)]

# The seeds of a setting of G: all five, or as cut by the runtime rule, or 101 for a quick run.
function g_seeds(c, quick::Bool, cut::Int)
    quick && return SEEDS[1:1]
    c.p == 40 && cut >= 1 && return SEEDS[1:3]
    c.p == 20 && cut >= 2 && return SEEDS[1:3]
    return SEEDS
end

instance(c, p, iv, sig, m, B, Ban, seed, generator, version, args) =
    (c = c, p = p, iv = iv, sig = sig, mu_c = m.mu_c, mu = m.mu, B = B, B_analytic = Ban,
     seed = seed, generator = generator, version = version, args = args,
     paths = c.study == "N")

function build_n(c)
    t2 = quadratic_terms(2)
    iv = nist_response_surface(c.response; level = LEVEL, simultaneous = c.simultaneous).intervals
    m = response_surface_mu(iv.c, iv.r, t2, 2; sense = :min, margin = MARGIN)
    nr = nist_response_surface(c.response; level = LEVEL, simultaneous = c.simultaneous,
                               μ = m.mu, sense = :min)
    B = response_surface_spectral_bound(iv.c, iv.r, t2, 2; μ = m.mu)
    sig = significant(nist_response_surface(c.response; level = LEVEL).intervals, 2)
    args = merge((response = String(c.response), level = LEVEL, simultaneous = c.simultaneous,
                  sense = "min", mu_margin = MARGIN, mu_c = m.mu_c, mu = m.mu, B_rule = B_RULE,
                  B_analytic = nr.B, start_seed = NIST_SEED), NIST_CODING)
    return instance(c, nr.problem, iv, sig, m, B, nr.B, NIST_SEED, GENERATORS[1], nist_sha(),
                    args)
end

function build_g(c, seed)
    kw = (p = c.p, n0 = 3, n_main = c.n_main, effect = 1.0, p_int = 0.5, curvature = 0.5,
          all_squares = c.all_squares, sigma = c.sigma, level = LEVEL, mu = MARGIN,
          sense = :min, seed = seed)
    rg = synthetic_response_surface(; kw..., simultaneous = c.simultaneous)
    B = response_surface_spectral_bound(rg.intervals.c, rg.intervals.r, quadratic_terms(c.p),
                                        c.p; μ = rg.truth.mu)
    ivB = c.simultaneous ? rg.intervals :
          synthetic_response_surface(; kw..., simultaneous = true).intervals
    # The generator's argument `mu` is the margin, saved as mu_margin; mu is the μ it computed.
    args = (p = c.p, n0 = 3, n_main = c.n_main, effect = 1.0, p_int = 0.5, curvature = 0.5,
            all_squares = c.all_squares, sigma = c.sigma, level = LEVEL,
            simultaneous = c.simultaneous, sense = "min", seed = seed, mu_margin = MARGIN,
            mu_c = rg.truth.mu_c, mu = rg.truth.mu, B_rule = B_RULE, B_analytic = rg.B,
            start_seed = seed)
    m = (mu_c = rg.truth.mu_c, mu = rg.truth.mu)
    return instance(c, rg.problem, rg.intervals, significant(ivB, c.p), m, B, rg.B, seed,
                    GENERATORS[2], SYNTH_RS_VERSION, args)
end

build(c, seed) = c.study == "N" ? build_n(c) : build_g(c, seed)

# The data sets of a study as (label, [(descriptor, seed)]): one per data set of N, and the seeds
# of each setting of G. Built one at a time, so that each is timed with its runs.
study_items(study, quick::Bool, cut::Int) = study == "N" ?
    [(c.label, [(c, nothing)]) for c in n_datasets()] :
    [(c.label, [(c, s) for s in g_seeds(c, quick, cut)]) for c in g_settings()]

inst_label(ins) = ins.c.study == "N" ? ins.c.label : "$(ins.c.label) s$(ins.seed)"

# The s50 problems stored in the database must be among those of the full design now (a quick run
# or a cut builds a subset of them). Otherwise the database is refused (as s40).
function check_identities(db)
    want = Set(build(c, s).p.name for study in ("N", "G")
               for (_, its) in study_items(study, false, 0) for (c, s) in its)
    r = DataFrame(DBI.execute(db, "SELECT problem FROM instances WHERE generator IN (?, ?)",
                              GENERATORS))
    bad = nrow(r) == 0 ? String[] : setdiff(String.(r.problem), want)
    isempty(bad) || error("the database holds $(length(bad)) s50 problems that the design does " *
                          "not build now (another LAPACK?), for example $(first(bad)). Use a " *
                          "new database.")
    return nothing
end

# ============================================================================
# The starts
# ============================================================================

# The starts of an instance, from rng = MersenneTwister(START_OFFSET + seed): a sign vector σ (one
# rand(rng, Bool) per coordinate), then a random order of 1:p. The active terms are checked
# exactly before any run: all but the constant at `centre`, none at ±u, and the terms of the
# zeroed coordinate at the axis starts.
function starts(ins)
    p = ins.p
    n = p.n
    rng = MersenneTwister(START_OFFSET + ins.seed)
    σ = [rand(rng, Bool) ? 1.0 : -1.0 for _ in 1:n]
    order = randperm(rng, n)
    u = σ ./ sqrt(n)
    out = Tuple{String,Vector{Float64}}[("centre", zeros(n)), ("+u", u), ("-u", -u)]
    for (label, want) in (("axis_sig", true), ("axis_ns", false))
        k = findfirst(i -> ins.sig[i] == want, order)
        k === nothing && continue
        z = copy(u)
        z[order[k]] = 0.0
        push!(out, (label, z))
    end
    terms = quadratic_terms(n)
    for (label, x0) in out
        Z = Set(findall(iszero, x0))
        want = [t[1] != 0 && (t[1] in Z || t[2] in Z) for t in terms]
        iszero.(p.φ(x0)) == want || error("$(p.name) $label: the active terms are not as built")
    end
    return out
end

# ============================================================================
# The runs
# ============================================================================

lvl(passed::Bool, st) = string(st) in UNASSESSED ? "–" : passed ? "y" : "n"

# The analytic centre test (sense :min): z = 0 is LU d-stationary iff |c_i| ≤ r_i for every main
# effect. The margin min_i(r_i − |c_i|) and the residual ‖(|c_main| − r_main)₊‖/‖c_main‖ (0 when
# both norms are 0).
function centre_analytic(p)
    cm = [p.c[1 + i] for i in 1:p.n]
    rm = [p.r[1 + i] for i in 1:p.n]
    num, den = norm(max.(abs.(cm) .- rm, 0.0)), norm(cm)
    return (stationary = all(abs.(cm) .<= rm), margin = minimum(rm .- abs.(cm)),
            residual = den == 0 ? (num == 0 ? 0.0 : Inf) : num / den)
end

# Whether the stored check of z = 0 is the one `centre_check!` writes now: one row per level of
# EPS, from REFEREE_VERSION, with the default limits of the referee (as s40).
function centre_checked(db, name)
    r = DataFrame(DBI.execute(db, """
        SELECT eps, referee_version, referee_time_limit, referee_solve_limit
        FROM s50_centre_checks WHERE problem = ?
    """, (name,)))
    nrow(r) == length(EPS) || return false
    tl = Float64(REFEREE_DEFAULTS.time_limit) + 0.0
    sl = Float64(REFEREE_DEFAULTS.solve_limit)
    return sort!(Float64.(r.eps)) == sort(EPS) &&
           all(==(REFEREE_VERSION), r.referee_version) &&
           all(v -> isequal(v, tl), r.referee_time_limit) &&
           all(v -> isequal(v, sl), r.referee_solve_limit)
end

# The referee at z = 0, once per data set, with the limits of the runs, beside the analytic test.
# A stored check counts, even one that ran out of time, as for the runs (`is_complete`).
function centre_check!(db, ins, force::Bool)
    name = ins.p.name
    !force && centre_checked(db, name) && return nothing
    x0 = zeros(ins.p.n)
    res = make_result(converged = false, iterations = 0, f_evals = 0, cpu_time = 0.0,
                      x = copy(x0), flag = :start)
    rep = referee(ins.p, x0, res; B = ins.B)
    an = centre_analytic(ins.p)
    IntervalDStat._in_transaction(db; immediate = true) do
        DBI.execute(db, "DELETE FROM s50_centre_checks WHERE problem = ?", (name,))
        for L in rep.levels
            DBI.execute(db, """
                INSERT INTO s50_centre_checks
                    (problem, eps, referee_version, nactive, active_rank, passed, rho_minus,
                     rho_plus, rho_plus_status, lp_status, referee_time, referee_complete,
                     referee_time_limit, referee_solve_limit, analytic_stationary, margin,
                     analytic_residual, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (name, L.eps, rep.version, L.nactive, L.rank, Int(L.passed), L.rho_minus,
                  L.rho_plus, string(L.rho_plus_status), string(L.lp_status), rep.time,
                  Int(rep.complete), rep.time_limit, rep.solve_limit, Int(an.stationary),
                  an.margin, an.residual, stamp()))
        end
    end
    return (rep = rep, an = an)
end

passed0(rep) = (i = findfirst(L -> L.eps == 0, rep.levels); i === nothing ? missing :
                rep.levels[i].passed)
yesno(v) = ismissing(v) ? "—" : v ? "yes" : "no"

function run_instance!(db, tee, ins, specs, force::Bool, run_id::String, tally)
    p = ins.p
    record_instance!(db, p.name, ins.generator, ins.version, ins.args, ins.B)
    c0 = centre_check!(db, ins, force)
    c0 === nothing ||
        @printf(tee, "  %s %-18s z = 0: p %d, K %d, referee %s, analytic %s (%.2f s)\n",
                ins.c.study, inst_label(ins), p.n, p.K,
                join([lvl(L.passed, L.rho_plus_status) for L in c0.rep.levels], "/"),
                c0.an.stationary ? "y" : "n", c0.rep.time)
    for (label, x0) in starts(ins), (mlabel, spec) in specs
        h = config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT,
                            B_rule = B_RULE).hash
        fr = force
        if !force
            st = point_state(db, h, p, label)
            # A stored run without its final point, or a run of N without its path, runs again,
            # if its inputs are those of now.
            if st == :stale || (ins.paths && st == :current &&
                                !paths_done(db, h, p.name, p.n, label))
                IntervalDStat._check_stored(db, spec, h, p, label, Float64(ins.B),
                                            start_fingerprint(x0))
                fr = true
            end
        end
        out = run_and_record!(db, spec, p, x0, label; B = ins.B, B_rule = B_RULE,
                              maxiter = MAXITER, time_limit = TIME_LIMIT, run_id = run_id,
                              force = fr)
        if out.status == :skipped
            tally[:skipped] += 1
            @printf(tee, "  %s %-18s %-8s %-14s stored\n", ins.c.study, inst_label(ins), label,
                    mlabel)
            continue
        end
        store_point!(db, out.hash, p, label, run_id, out.result.x)
        ins.paths && insert_paths!(db, out.hash, p, label, x0, out.result, run_id)
        r = out.result
        @printf(tee, "  %s %-18s %-8s %-14s %-17s %5d it %8.2f s  ref0 %-3s (%s)\n",
                ins.c.study, inst_label(ins), label, mlabel, string(r.flag), r.iterations,
                r.cpu_time, out.report === nothing ? "—" : yesno(passed0(out.report)),
                string(out.status))
        out.error === nothing || println(tee, "    error: ", out.error)
        flush(tee)
    end
end

# The group of an instance in the forecast of the runtime rule.
forecast_group(ins) = ins.c.study == "N" ? :N : ins.seed == first(SEEDS) ? :G1 : :Gs

# T̂ = H + N + 5G₁, from the wall times of a quick run, the referee and the recording included.
function forecast(tee, times, total, skipped)
    t(k) = get(times, k, 0.0)
    H = total - sum(values(times); init = 0.0)
    println(tee, "\n--- The runtime rule ---")
    @printf(tee, "  Wall times: H %.0f s, N %.0f s, G₁ %.0f s.\n", H, t(:N), t(:G1))
    @printf(tee, "  T̂ = H + N + 5G₁ = %.2f h.\n", (H + t(:N) + 5t(:G1)) / 3600)
    println(tee, "  If T̂ > 10 h, decide before the run. The cuts, in this order: ",
            "--cut=1 (p = 40 to seeds 101–103), --cut=2 (also p = 20).")
    skipped > 0 && println(tee, "  Not a valid forecast: $skipped runs were already stored and ",
                           "skipped. Run the quick run on a new database.")
end

# The warm-up instances: a generated surface with p = 3, at `centre` and at a point off the kinks.
# Not stored.
function warm_instances()
    rg = synthetic_response_surface(p = 3, seed = 1)
    t = quadratic_terms(3)
    B = response_surface_spectral_bound(rg.intervals.c, rg.intervals.r, t, 3; μ = rg.truth.mu)
    u = [1.0, -1.0, 1.0] ./ sqrt(3)
    return [(problem = response_surface_problem(rg.intervals.c, rg.intervals.r, t, 3;
                                                μ = rg.truth.mu, name = "warm", x0 = x0),
             B = B, kappa = nothing) for x0 in (zeros(3), u)]
end

# ============================================================================
# The summary
# ============================================================================

show_or_dash(v, fmt) = v === nothing ? "—" : Printf.format(Printf.Format(fmt), v)
med(v) = (w = collect(skipmissing(v)); isempty(w) ? nothing : median(w))
span_of(v, fmt) = isempty(v) ? "—" : minimum(v) == maximum(v) ?
    Printf.format(Printf.Format(fmt), minimum(v)) :
    Printf.format(Printf.Format(fmt), minimum(v)) * "–" *
    Printf.format(Printf.Format(fmt), maximum(v))

const _ROW = Printf.Format("  %-14s %-13s %-10s %3s %4s %4s %4s %4s %4s %4s %4s %4s %4s %5s " *
                           "%4s %4s %4s %7s %4s %6s %7s %8s %8s %6s %8s %4s %4s %4s %4s " *
                           "%6s %4s\n")
const _OWN = ("passed", "maxiter", "time_limit", "cell_cap")
const _THRESHOLDS = (1e-4, 1e-6, 1e-8)

# The final residual of a referee row, min(ρ₋, ρ₊)/scale, with ρ₊ only when its QP ended `ok`,
# as in s30. `missing` when neither is available, which counts as above every threshold.
function final_residual(x)
    x === nothing && return missing
    v = Float64[]
    !ismissing(x.rho_minus) && isfinite(x.rho_minus) && push!(v, x.rho_minus)
    isequal(x.rho_plus_status, "ok") && !ismissing(x.rho_plus) && isfinite(x.rho_plus) &&
        push!(v, x.rho_plus)
    return isempty(v) ? missing : minimum(v)
end

centre_rows(db, name) = DataFrame(DBI.execute(db, """
    SELECT eps, passed, rho_plus_status, analytic_stationary, margin FROM s50_centre_checks
    WHERE problem = ? ORDER BY eps
""", (name,)))

# Whether the referee passes z = 0 at ε = 0: true, false, or missing when not stored.
function centre_pass0(db, name)
    s = centre_rows(db, name)
    nrow(s) == 0 && return missing
    i = findfirst(==(0.0), s.eps)
    return i === nothing ? missing : isequal(s.passed[i], 1)
end

# A numerical sufficient test that f₊ is strongly convex (sense :min): in every open orthant its
# Hessian is Q + DWD with Q_ii = μ + 2(c_ii + r_ii), Q_ij = c_ij, W_ij = r_ij and D = diag(±1),
# and it is at least Q − (r_* + δ)I, with r_* the least r_ij and δ = max_i Σ_{j≠i} (r_ij − r_*).
# The kinks only add convex terms.
function convex_test(ins)
    p, n = ins.p, ins.p.n
    Q, W = zeros(n, n), zeros(n, n)
    for (k, (i, j)) in enumerate(quadratic_terms(n))
        (i == 0 || j == 0) && continue
        if i == j
            Q[i, i] = ins.mu + 2 * (p.c[k] + p.r[k])
        else
            Q[i, j] = Q[j, i] = p.c[k]
            W[i, j] = W[j, i] = p.r[k]
        end
    end
    rs = [W[i, j] for i in 1:n for j in i+1:n]
    r0 = minimum(rs)
    δ = maximum(sum(W[i, j] - r0 for j in 1:n if j != i) for i in 1:n)
    return eigmin(Symmetric(Q)) > r0 + δ
end

# One census line per data set (N) or setting (G, ranges over the seeds).
function census_line(db, tee, label, insts)
    K, M, df, tq, s, rmain, rint, rsq, smain, sint, marg, μc, μs, Bs, Ban =
        (Float64[] for _ in 1:15)
    pass = zeros(Int, length(EPS))
    an = conv = unas = nstored = 0
    for ins in insts
        iv, n = ins.iv, ins.p.n
        terms = quadratic_terms(n)
        cls(f) = [k for (k, t) in enumerate(terms) if f(t)]
        main, prod, sq = cls(t -> t[1] > 0 && t[2] == 0), cls(t -> 0 < t[1] < t[2]),
                         cls(t -> t[1] > 0 && t[1] == t[2])
        push!(K, ins.p.K)
        push!(M, length(iv.fit.residuals))
        push!(df, iv.fit.df)
        push!(tq, iv.t)
        push!(s, iv.fit.s)
        push!(rmain, median(iv.r[main]))
        push!(rint, median(iv.r[prod]))
        push!(rsq, median(iv.r[sq]))
        push!(smain, count(k -> abs(iv.c[k]) > iv.r[k], main))
        push!(sint, count(k -> abs(iv.c[k]) > iv.r[k], prod))
        a = centre_analytic(ins.p)
        push!(marg, a.margin)
        an += a.stationary
        push!(μc, ins.mu_c)
        push!(μs, ins.mu)
        push!(Bs, ins.B)
        push!(Ban, ins.B_analytic)
        conv += convex_test(ins)
        c = centre_rows(db, ins.p.name)
        nrow(c) == length(EPS) || continue
        nstored += 1
        for (j, ε) in enumerate(EPS)
            i = findfirst(==(ε), c.eps)
            i === nothing && continue
            string(c.rho_plus_status[i]) in UNASSESSED ? (unas += 1) :
                isequal(c.passed[i], 1) && (pass[j] += 1)
        end
    end
    p = insts[1].p.n
    @printf(tee, "\n  %s: p %d, K %s, runs %s, df %s, t %s, s %s, radius main/int/sq %s/%s/%s, ",
            label, p, span_of(K, "%.0f"), span_of(M, "%.0f"), span_of(df, "%.0f"),
            span_of(tq, "%.3g"), span_of(s, "%.3g"), span_of(rmain, "%.3g"),
            span_of(rint, "%.3g"), span_of(rsq, "%.3g"))
    @printf(tee, "significant main %s int %s, centre margin %s, analytic yes %d of %d, ",
            span_of(smain, "%.0f"), span_of(sint, "%.0f"), span_of(marg, "%.3g"), an,
            length(insts))
    @printf(tee, "z = 0 passes %s of %d stored (unassessed levels %d), μ_c %s, μ %s, ",
            join(pass, "/"), nstored, unas, span_of(μc, "%.4g"), span_of(μs, "%.4g"))
    @printf(tee, "B %s, analytic B %s, f₊ convex (sufficient test) %d of %d, ‖u‖∞ %.3g\n",
            span_of(Bs, "%.4g"), span_of(Ban, "%.4g"), conv, length(insts), 1 / sqrt(p))
end

function stored_run(db, h, p, label)
    key = (h, p.name, p.n, label)
    q(sql) = DataFrame(DBI.execute(db, sql, key))
    IntervalDStat._in_transaction(db) do
        (r = q("SELECT flag, iterations, cpu_time, lp_calls, qp_calls, B, x0_hash, run_id " *
               "FROM results WHERE $KEY"),
         f = q("SELECT eps, passed, nactive, active_rank, lu_improves, rise_lower_step, " *
               "referee_complete, rho_minus, rho_plus, rho_plus_status FROM referee " *
               "WHERE $KEY ORDER BY eps"),
         pt = q("SELECT run_id, x FROM s50_points WHERE $KEY"))
    end
end

# The rows of one data set or setting: one per method and start group. The `centre` runs of the
# data sets whose z = 0 passes the referee at ε = 0 are the group "centre ctl".
function summary_group(db, tee, label, insts, specs, tot)
    census_line(db, tee, label, insts)
    runs = Dict(g => [] for g in START_GROUPS)
    for ins in insts
        ctl = isequal(centre_pass0(db, ins.p.name), true)
        for (s, x0) in starts(ins)
            g = s == "centre" && ctl ? "centre ctl" : s
            push!(runs[g], (ins = ins, label = s, x0 = x0, fl0 = endpoints(ins.p, x0)[1]))
        end
    end
    lev(f, ε) = (i = findfirst(==(ε), f.eps); i === nothing ? nothing : f[i, :])
    yes(v) = count(x -> isequal(x, 1), v)
    for (mlabel, spec) in specs, g in START_GROUPS
        isempty(runs[g]) && continue
        h = config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT,
                            B_rule = B_RULE).hash
        R, F, L0, X = DataFrame[], DataFrame[], Float64[], Vector{Float64}[]
        for u in runs[g]
            got = stored_run(db, h, u.ins.p, u.label)
            if nrow(got.r) == 0
                tot[:notrun] += 1
            elseif !(isequal(got.r.B[1], u.ins.B) &&
                     isequal(got.r.x0_hash[1], start_fingerprint(u.x0)))
                tot[:other] += 1
            else
                push!(R, got.r)
                push!(F, got.f)
                push!(L0, u.fl0)
                cur = nrow(got.pt) == 1 && isequal(got.pt.run_id[1], got.r.run_id[1])
                cur || (tot[:nopoint] += 1)
                # The point of a run that threw is its start, not a final point.
                cur && !isequal(got.r.flag[1], "error") && push!(X, blob_point(got.pt.x[1]))
                u.ins.paths && !paths_done(db, h, u.ins.p.name, u.ins.p.n, u.label) &&
                    (tot[:nopath] += 1)
            end
        end
        isempty(R) && continue
        r = vcat(R...)
        # A run that threw returns no point: its counters are not measured, and its referee
        # rows are at its start. It counts in N, other and the time only.
        ok = [!isequal(x.flag[1], "error") for x in R]
        rk, Fk, Lk = r[ok, :], F[ok], L0[ok]
        z = [lev(f, 0.0) for f in Fk]
        zt = [lev(f, last(EPS)) for f in Fk]
        at(zz, col) = [x === nothing ? missing : x[col] for x in zz]
        tot[:incomplete] += count(f -> any(x -> !isequal(x, 1), f.referee_complete), F)
        tot[:noref] += count(f -> nrow(f) == 0, F)
        for f in Fk, st in f.rho_plus_status
            s = string(coalesce(st, ""))
            s in UNASSESSED && (tot[Symbol(s)] += 1)
        end
        for fl in r.flag
            fl in _OWN || (tot[:flags][fl] = get(tot[:flags], fl, 0) + 1)
        end
        res0 = [final_residual(x) for x in z]
        below = [string(count(v -> !ismissing(v) && v <= t, res0)) for t in _THRESHOLDS]
        rises = [ismissing(v) || isnan(v) ? missing : v for v in at(z, :rise_lower_step)]
        rise = count(i -> !ismissing(rises[i]) && rises[i] > RISE_TOL * (1 + abs(Lk[i])),
                     eachindex(rises))
        mr = collect(skipmissing(rises))
        p0 = at(z, :passed)
        # A rejection is a level that was evaluated, in a complete report, and not passed: a
        # missing, unevaluated or unfinished level is not one.
        st0, cp0 = at(z, :rho_plus_status), at(z, :referee_complete)
        rejected(i) = isequal(p0[i], 0) && isequal(cp0[i], 1) &&
                      !(string(coalesce(st0[i], "")) in UNASSESSED)
        ownno = count(i -> isequal(rk.flag[i], "passed") && rejected(i), 1:nrow(rk))
        unas = sum(f -> count(st -> string(coalesce(st, "")) in UNASSESSED, f.rho_plus_status),
                   Fk; init = 0)
        it = [i for i in 1:nrow(rk) if !ismissing(rk.iterations[i]) && rk.iterations[i] > 0]
        lpit = [rk.lp_calls[i] / rk.iterations[i] for i in it]
        sit = [rk.cpu_time[i] / rk.iterations[i] for i in it]
        rank_of(zz) = [v for v in at(zz, :active_rank) if !ismissing(v) && v >= 0]
        zinf = [maximum(abs, x) for x in X]
        Printf.format(tee, _ROW, label, mlabel, g, string(nrow(r)), string(yes(p0)),
                      string(count(f -> any(x -> isequal(x, 1), f.passed), Fk)), below...,
                      string(count(==("passed"), r.flag)), string(count(==("maxiter"), r.flag)),
                      string(count(==("time_limit"), r.flag)),
                      string(count(==("cell_cap"), r.flag)),
                      string(count(fl -> !(fl in _OWN), r.flag)), string(ownno),
                      string(yes(at(z, :lu_improves))), string(rise),
                      isempty(mr) ? "—" : @sprintf("%.1e", maximum(mr)), string(unas),
                      show_or_dash(med(rk.iterations), "%.0f"),
                      show_or_dash(med(r.cpu_time), "%.3g"),
                      show_or_dash(med(rk.lp_calls), "%.0f"),
                      show_or_dash(med(rk.qp_calls), "%.0f"), show_or_dash(med(lpit), "%.3g"),
                      show_or_dash(med(sit), "%.3g"), show_or_dash(med(at(z, :nactive)), "%.0f"),
                      show_or_dash(med(rank_of(z)), "%.0f"),
                      show_or_dash(med(at(zt, :nactive)), "%.0f"),
                      show_or_dash(med(rank_of(zt)), "%.0f"),
                      show_or_dash(med(zinf), "%.3g"),
                      string(count(>(1), zinf), "/", length(zinf)))
    end
end

function summary(db, tee, cfg)
    specs = [(s.name, s) for s in method_specs()]
    tot = Dict{Symbol,Any}(:notrun => 0, :other => 0, :noref => 0, :incomplete => 0,
                           :too_large => 0, :invalid => 0, :nopoint => 0, :nopath => 0,
                           :flags => Dict{String,Int}())
    println(tee, "\n--- Summary (s50: μ = μ_c + 1, B rule spectral, maxiter $MAXITER; ",
            cfg.quick ? "seed 101" : "seeds $(first(SEEDS))–$(last(SEEDS)), cut $(cfg.cut)",
            ") ---")
    for study in cfg.studies
        println(tee, "\n  Study $study, ", study == "N" ? "the NIST CVD data" :
                "the generator (synthetic_response_surface $SYNTH_RS_VERSION)")
        Printf.format(tee, _ROW, "data", "method", "start", "N", "ref0", "refε", "r-4", "r-6",
                      "r-8", "stop", "cap", "time", "ccap", "other", "own✗", "LU", "rise",
                      "maxrise", "unas", "iter", "time s", "LP", "QP", "LP/it", "s/it", "|A|",
                      "rank", "|A|ε", "rkε", "‖z‖∞", "out")
        for (label, items) in study_items(study, cfg.quick, cfg.cut)
            summary_group(db, tee, label, [build(c, s) for (c, s) in items], specs, tot)
        end
    end
    fl = tot[:flags]
    others = isempty(fl) ? "none" : join(["$k $v" for (k, v) in sort!(collect(fl); by = first)],
                                         ", ")
    println(tee, "\n  Runs not stored: $(tot[:notrun]). Stored with another B or start: ",
            "$(tot[:other]). Without referee rows (the referee threw): $(tot[:noref]). Referee ",
            "reports out of time: $(tot[:incomplete]). Levels not evaluated: too_large ",
            "$(tot[:too_large]), invalid $(tot[:invalid]). Runs without their final point: ",
            "$(tot[:nopoint]). Runs of N without their path: $(tot[:nopath]). Other flags: ",
            "$others.")
    println(tee, "\n  Census: K terms; runs of the experiment; df and t of the intervals; s the ",
            "fitted residual standard deviation; the median radius of the main effects, ",
            "interactions and squares; the main effects and interactions whose intervals ",
            "exclude 0; the centre margin min_i(r_i − |c_i|) and the analytic centre test; ",
            "z = 0 passes: the data sets whose z = 0 the referee passes, per level ",
            "$(Tuple(EPS)); μ_c, μ = μ_c + 1, B (spectral) and the analytic B; the data sets ",
            "whose f₊ the sufficient test shows strongly convex; ‖u‖∞ = 1/√p for ±u and the ",
            "axis starts. Rows: N runs stored. ref0: the referee passes at ε = 0. refε: at some ",
            "level. r-4, r-6, r-8: the residual at ε = 0, min(ρ₋, ρ₊)/scale, at most 1e-4, ",
            "1e-6, 1e-8. stop: the method's own stop. cap: $MAXITER iterations. time: ",
            "$TIME_LIMIT s. ccap: the sign-cell pattern cap. other: any other flag, error ",
            "included. own✗: own stop, but the referee rejects at ε = 0, in a complete report ",
            "and at an evaluated level. LU: both endpoints ",
            "no higher, one lower. rise: f₋ rose by more than $(RISE_TOL)·(1 + |f₋(x⁰)|) at ",
            "some step; maxrise the largest raw rise. unas: levels not evaluated (too_large, ",
            "invalid). Medians: iterations, time, LP and QP calls, LPs and seconds per ",
            "iteration, |A| and rank at ε = 0 and at ε = $(last(EPS)), and ‖ẑ‖∞ of the final ",
            "points; out: the final points with ‖ẑ‖∞ > 1, outside the design region, over the ",
            "final points stored. A run that threw counts in N, other and the time only, and its ",
            "point, its start, is not a final point. centre ctl: the `centre` runs of the ",
            "data sets whose z = 0 passes at ε = 0, controls. Per-level values: ",
            "results/s50_referee.csv.")
end

# ============================================================================
# Export
# ============================================================================

# One CSV file for both generators: the export of the second appended to the first, header once.
function export_both(db, tee, f, file)
    path = joinpath(IntervalDStat.JCODE_ROOT, "results", file)
    tmp = tempname()
    try
        n1 = f(db, path; generator = GENERATORS[1])
        n2 = f(db, tmp; generator = GENERATORS[2])
        if n1 == 0
            mv(tmp, path; force = true)
        elseif n2 > 0
            a, b = read(path, String), read(tmp, String)
            ia, ib = findfirst('\n', a), findfirst('\n', b)
            a[1:ia] == b[1:ib] || error("the two exports of $file have different columns")
            open(io -> write(io, b[ib+1:end]), path, "a")
        end
        println(tee, "Exported $(n1 + n2) rows to $path")
    finally
        isfile(tmp) && rm(tmp)
    end
end

# The stored runs of s50 whose final point, or in study N whose path, is not theirs: a run is
# complete only when its result, point and path share one run_id. The export refuses while there
# is one. A run without the export flag repairs them.
function incomplete_runs(db)
    rows = DataFrame(DBI.execute(db, """
        SELECT r.config_hash, r.problem, r.dimension, r.init_point, r.run_id AS rid,
               q.run_id AS pid, i.generator FROM results r
        JOIN instances i ON i.problem = r.problem
        LEFT JOIN s50_points q ON q.config_hash = r.config_hash AND q.problem = r.problem
             AND q.dimension = r.dimension AND q.init_point = r.init_point
        WHERE i.generator IN (?, ?)
    """, GENERATORS))
    bad(x) = !isequal(x.rid, x.pid) ||
             (x.generator == GENERATORS[1] &&
              !paths_done(db, x.config_hash, x.problem, x.dimension, x.init_point))
    return [x for x in eachrow(rows) if bad(x)]
end

# The current paths of study N only (`paths_done`), with the method of each configuration. The
# table `paths` also holds those of s20, which are left out.
function export_paths(db, tee, file)
    path = joinpath(IntervalDStat.JCODE_ROOT, "results", file)
    df = IntervalDStat._in_transaction(db) do
        rows = DataFrame(DBI.execute(db, """
            SELECT c.method, p.* FROM paths p
            JOIN configs c ON c.config_hash = p.config_hash
            JOIN instances i ON i.problem = p.problem
            WHERE i.generator = ?
            ORDER BY p.problem, p.init_point, c.method, p.k
        """, (GENERATORS[1],)))
        nrow(rows) == 0 && return rows
        key(r) = (r.config_hash, r.problem, r.dimension, r.init_point)
        current = Set(k for k in unique(key.(eachrow(rows))) if paths_done(db, k...))
        filter(r -> key(r) in current, rows)
    end
    IntervalDStat.CSV.write(path, df)
    println(tee, "Exported $(nrow(df)) rows to $path")
end

# ============================================================================
# Main
# ============================================================================

function main()
    t_main = time()
    bad = [a for a in ARGS if !(a in FLAGS) && !startswith(a, "--study=") &&
                              !startswith(a, "--db=") && !startswith(a, "--cut=")]
    isempty(bad) || error("unknown arguments: $(join(bad, ", "))")
    quick, force = "--quick" in ARGS, "--force" in ARGS
    value(prefix) = (i = findfirst(a -> startswith(a, prefix), ARGS);
                     i === nothing ? nothing : String(split(ARGS[i], "="; limit = 2)[2]))
    s = value("--study=")
    chosen = s === nothing ? ["N", "G"] : [uppercase(s)]
    all(in(("N", "G")), chosen) || error("--study needs N or G")
    c = value("--cut=")
    cut = c === nothing ? 0 : something(tryparse(Int, c), -1)
    cut in 0:2 || error("--cut needs 0, 1 or 2")
    d = value("--db=")
    dbpath = d === nothing ? IntervalDStat.DB_PATH : d
    isempty(dbpath) && error("--db needs a path")
    cfg = (studies = chosen, quick = quick, cut = cut)

    logpath, tee, _ = setup_logging("s50_response_surface")
    db = open_db(dbpath)
    try
        create_tables!(db)
        check_data()
        check_identities(db)
        if "--export" in ARGS
            inc = incomplete_runs(db)
            if !isempty(inc)
                for x in first(inc, 10)
                    println(tee, "  incomplete: $(x.problem) from `$(x.init_point)`, ",
                            "configuration $(x.config_hash)")
                end
                error("not exported: $(length(inc)) runs lack their final point or path. Run ",
                      "the script without --export, which runs them again.")
            end
            export_both(db, tee, export_instance_runs_csv, "s50_runs.csv")
            export_both(db, tee, export_instance_referee_csv, "s50_referee.csv")
            export_paths(db, tee, "s50_paths.csv")
            return
        end
        if "--summary" in ARGS
            summary(db, tee, cfg)
            return
        end
        println(tee, "=" ^ 78)
        println(tee, "  s50: the response surface — $(Dates.now())")
        println(tee, "  Studies $(join(chosen, ", ")), ", quick ? "seed 101" :
                "seeds $(first(SEEDS))–$(last(SEEDS)), cut $cut", ". maxiter $MAXITER, ",
                "time limit $TIME_LIMIT s per run, referee limits ",
                "$(REFEREE_DEFAULTS.time_limit) s per call and $(REFEREE_DEFAULTS.solve_limit) ",
                "s per solve. Database $dbpath.")
        println(tee, "=" ^ 78)
        println(tee, "  Warm-up (3 iterations per method, not stored):")
        specs = [(s.name, s) for s in method_specs()]
        warmup!(MethodSpec[sp for (_, sp) in specs], warm_instances(); io = tee)
        # A random token, so that two invocations started in the same second differ.
        run_id = "s50-" * Dates.format(now(), "yyyymmdd-HHMMSS") * "-" *
                 string(rand(RandomDevice(), UInt32); base = 16, pad = 8)
        times = Dict{Symbol,Float64}()
        tally = Dict(:skipped => 0)
        for study in chosen
            items = study_items(study, quick, cut)
            println(tee, "\n--- Study $study: $(length(items)) ",
                    study == "N" ? "data sets" : "settings", ", up to 5 starts, ",
                    "$(length(specs)) methods ---")
            for (_, its) in items, (cd, seed) in its
                t0 = time()
                ins = build(cd, seed)
                run_instance!(db, tee, ins, specs, force, run_id, tally)
                g = forecast_group(ins)
                times[g] = get(times, g, 0.0) + (time() - t0)
            end
        end
        summary(db, tee, cfg)
        quick && length(chosen) == 2 &&
            forecast(tee, times, time() - t_main, tally[:skipped])
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
