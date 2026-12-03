# ============================================================================
# s40: The ranking application (Section 6.4)
# ============================================================================
#
# The methods on the ranking model of `ranking_problem`, from real and generated pairwise
# comparisons.
#   Model: Bonferroni-simultaneous 95% Clopper–Pearson intervals over the pairs of each instance,
#     κ = λ_L/36 with λ_L = λ_max(Dᵀ diag(ω) D), and B = κ + λ_L/4 = 10κ (B rule "laplacian").
#     κ is not passed to the referee, as in s30.
#   Study R, the SUSHI data: set A with all 5000 respondents, and with T = 1000 and T = 100
#     respondents (subset seeds 101–105: the first T of randperm(MersenneTwister(s), 5000), so the
#     T = 100 subset is nested in the T = 1000 one); set B with its top 20, 50 and 100 items (100
#     is all of set B), and set B with individual 95% intervals. 15 data sets.
#   Study P, the generator `synthetic_pairs`, one dial at a time around N = 100, cluster size 5,
#     span 2, jitter 0, degree 3 and counts drawn from the SUSHI set B pair counts. 13 settings,
#     seeds 101–105. Degree 0 and uniform counts are controls. N = 1000 measures cost only: the
#     referee refuses its levels above 4·10⁶ dense entries (`:too_large`).
# Starts, the same for the five methods: `zero` (every kink active), `+perm` (a random ranking,
# no kink active) and `blocks` (scores tied on random blocks of 5 objects), with the activity of
# each checked exactly before any run. Each data set also gets one referee call at x = 0 (table
# s40_start_checks). Where it passes at ε = 0, the `zero` runs are controls, shown apart in the
# summary. The final score vector of every run goes to the table s40_points, and the arguments of
# each data set to the table `instances`.
#
# κ and B come from `eigmax`, and κ is in the problem name. Another LAPACK may change their last
# bits. Then the script refuses the database, whose s40 problems it no longer builds, and the old
# rows are not mixed with new ones.
#
# Without --force, the runs already stored are skipped, and a run recorded with another B or
# start is refused. A stored run without its final point is run again. A quick run is a subset of
# the full run, and its runs count for it. After a quick run of both studies, the script prints
# the forecast of the runtime rule.
#
# Usage:  cd jcode && julia --project=. scripts/s40_ranking.jl [flags]
#   --quick      the seed 101 only, for the subsets of study R and the generator
#   --study=R    one study only (R or P; default both)
#   --cut=1      the runtime rule: N = 1000 runs the seeds 101–102. --cut=2: also the other P
#                settings run the seeds 101–103. Default 0, all five seeds.
#   --force      run again the runs and the start checks already stored
#   --summary    print the summary of the stored runs, then exit
#   --export     write results/s40_runs.csv (one row per run) and results/s40_referee.csv (one
#                row per run and ε level), both generators, then exit
#   --db=PATH    use the database at PATH instead of results/experiments.db
#
# Output: tables results, history, referee, instances, s40_points and s40_start_checks in
#         results/experiments.db, the console and results/logs/log_s40_ranking_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using DataFrames, Dates, LinearAlgebra, Printf, Random, SHA, Statistics

const DBI = IntervalDStat.DBInterface

const MAXITER = 1000               # the default cap of the drivers
const TIME_LIMIT = 60.0            # seconds per run
const B_RULE = "laplacian"
const LEVEL = 0.95
const SEEDS = 101:105              # subsets of R and the generator; not the seeds of the tests
const FULL_SEED = 101              # the start seed of the data sets that have no seed
const RESPONDENTS = 5000           # the orders of each SUSHI set
const SAMPLER = "first T of randperm(MersenneTwister(seed), 5000)"
const PERM_OFFSET = 10_000         # the start streams, apart from those of the data
const BLOCK_OFFSET = 20_000
const BLOCK_SIZE = 5
const RISE_TOL = 1e-9              # rise: f₋ rose by more than RISE_TOL·(1 + |f₋(x⁰)|)
const START_GROUPS = ("zero", "zero ctl", "+perm", "blocks")
const GENERATORS = ("sushi_pairs", "synthetic_pairs")
const EPS = Float64[Float64(ε) for ε in REFEREE_DEFAULTS.eps_list]
const FLAGS = ("--quick", "--force", "--summary", "--export")
const UNASSESSED = ("too_large", "invalid")

# ============================================================================
# The tables of s40
# ============================================================================

# s40_points: the final point of each run, n Float64 in machine byte order, with the run_id of the
# result row it belongs to. s40_start_checks: the referee at x = 0 of each data set, per level.
function create_tables!(db)
    DBI.execute(db, """
        CREATE TABLE IF NOT EXISTS s40_points (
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
        CREATE TABLE IF NOT EXISTS s40_start_checks (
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
        LEFT JOIN s40_points q ON q.config_hash = r.config_hash AND q.problem = r.problem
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
            INSERT OR REPLACE INTO s40_points
                (config_hash, problem, dimension, init_point, run_id, x, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (h, p.name, p.n, label, run_id, collect(reinterpret(UInt8, xs)), stamp()))
    end
end

# ============================================================================
# The data sets
# ============================================================================

function check_data()
    for set in (:a, :b)
        isfile(joinpath(IntervalDStat.SUSHI_DIR, "sushi3$(set).5000.10.order")) ||
            error("missing SUSHI set $set (data/README.md): both studies need it")
        _, orders = read_sushi_orders(set)
        length(orders) == RESPONDENTS ||
            error("SUSHI set $set has $(length(orders)) orders, not $RESPONDENTS")
    end
end

const _ORDER_SHA = Dict{Symbol,String}()
order_sha(set) = get!(_ORDER_SHA, set) do
    path = joinpath(IntervalDStat.SUSHI_DIR, "sushi3$(set).5000.10.order")
    bytes2hex(sha256(read(path)))
end

# The count pool of study P: the pair counts of SUSHI set B, all respondents and items.
const _POOL = Int[]
count_pool() = (isempty(_POOL) && append!(_POOL, sushi_pairs(:b).n); _POOL)

# κ = λ_L/36 and B = κ + λ_L/4 = 10κ. With κ = 0, `ranking_curvature_bound` is λ_L/4.
function ridge(d::PairwiseData)
    κ = ranking_curvature_bound(d; κ = 0.0) / 9
    (κ > 0 && isfinite(κ)) || error("$(d.name): λ_L is not positive and finite")
    return κ, ranking_curvature_bound(d; κ = κ)
end

rset(label, set; T = RESPONDENTS, subset_seed = nothing, top = nothing, simultaneous = true) =
    (study = "R", label = label, set = set, T = T, subset_seed = subset_seed, top = top,
     simultaneous = simultaneous)

# The 15 data sets of study R, or 7 with the seed 101 only.
# The descriptors differ in the types of subset_seed and top (nothing or Int), hence NamedTuple.
function r_datasets(seeds)
    v = NamedTuple[rset("A all", :a)]
    for T in (1000, 100), s in seeds
        push!(v, rset("A T=$T s$s", :a; T = T, subset_seed = s))
    end
    append!(v, [rset("B top$M", :b; top = M) for M in (20, 50, 100)])
    push!(v, rset("B top100 ind", :b; top = 100, simultaneous = false))
    return v
end

pset(label; N = 100, cluster_size = 5, span = 2.0, jitter_gap = 0.0, degree = 3,
     counts = :sushi) =
    (study = "P", label = label, N = N, cluster_size = cluster_size, span = span,
     jitter_gap = jitter_gap, degree = degree, counts = counts, simultaneous = true)

# The 13 settings of study P: the base, then one dial at a time.
p_settings() = vcat([pset("base")],
                    [pset("N=$N"; N = N) for N in (30, 300, 1000)],
                    [pset("cluster=$s"; cluster_size = s) for s in (1, 2, 3, 10)],
                    [pset("degree=$g"; degree = g) for g in (0, 10)],
                    [pset("uniform"; counts = :uniform), pset("span=20"; span = 20.0),
                     pset("jitter=0.1gap"; jitter_gap = 0.1)])

# The seeds of a setting of P: all five, or as cut by the runtime rule, or 101 for a quick run.
function p_seeds(c, quick::Bool, cut::Int)
    quick && return SEEDS[1:1]
    c.N == 1000 && cut >= 1 && return SEEDS[1:2]
    c.N != 1000 && cut >= 2 && return SEEDS[1:3]
    return SEEDS
end

instance(c, d, κ, B, seed, generator, version, args) =
    (c = c, d = d, p = ranking_problem(d; κ = κ, level = LEVEL, simultaneous = c.simultaneous),
     κ = κ, B = B, seed = seed, generator = generator, version = version, args = args)

function build_r(c)
    resp = c.subset_seed === nothing ? nothing :
           randperm(MersenneTwister(c.subset_seed), RESPONDENTS)[1:c.T]
    d = sushi_pairs(c.set; respondents = resp, top = c.top)
    κ, B = ridge(d)
    seed = c.subset_seed === nothing ? FULL_SEED : c.subset_seed
    args = (set = String(c.set), respondents = c.T, subset_seed = c.subset_seed,
            sampler = resp === nothing ? "all" : SAMPLER,
            respondents_sha256 = resp === nothing ? nothing : bytes2hex(sha256(join(resp, ","))),
            top = c.top, level = LEVEL, simultaneous = c.simultaneous, kappa = κ,
            B_over_kappa = B / κ, kappa_rule = "lambda_L/36", start_seed = seed)
    return instance(c, d, κ, B, seed, "sushi_pairs", order_sha(c.set), args)
end

function build_p(c, seed)
    pool = c.counts == :sushi ? count_pool() : nothing
    jit = c.jitter_gap == 0 ? 0.0 : c.jitter_gap * c.span / (cld(c.N, c.cluster_size) - 1)
    d = synthetic_pairs(; N = c.N, cluster_size = c.cluster_size, span = c.span, jitter = jit,
                        degree = c.degree, n_min = 10, n_max = 50, counts = pool,
                        seed = seed).data
    κ, B = ridge(d)
    args = (N = c.N, cluster_size = c.cluster_size, span = c.span, jitter = jit,
            degree = c.degree, n_min = 10, n_max = 50,
            counts = c.counts == :sushi ? "sushi3b pair counts" : "uniform",
            counts_sha256 = pool === nothing ? nothing : bytes2hex(sha256(join(pool, ","))),
            seed = seed, level = LEVEL, simultaneous = true, kappa = κ, B_over_kappa = B / κ,
            kappa_rule = "lambda_L/36", start_seed = seed)
    return instance(c, d, κ, B, seed, "synthetic_pairs", SYNTH_PAIRS_VERSION, args)
end

build(c, seed) = c.study == "R" ? build_r(c) : build_p(c, seed)

# The data sets of a study as (label, [(descriptor, seed)]): one per data set of R, and the seeds
# of each setting of P. Built one at a time, so that each is timed with its runs.
study_items(study, quick::Bool, cut::Int) = study == "R" ?
    [(c.label, [(c, nothing)]) for c in r_datasets(quick ? SEEDS[1:1] : SEEDS)] :
    [(c.label, [(c, s) for s in p_seeds(c, quick, cut)]) for c in p_settings()]

inst_label(ins) = ins.c.study == "R" ? ins.c.label : "$(ins.c.label) s$(ins.seed)"

# The s40 problems stored in the database must be among those of the full design now (a quick run
# or a cut builds a subset of them). Otherwise the database is refused.
function check_identities(db)
    want = Set(build(c, s).p.name for study in ("R", "P")
               for (_, its) in study_items(study, false, 0) for (c, s) in its)
    r = DataFrame(DBI.execute(db, "SELECT problem FROM instances WHERE generator IN (?, ?)",
                              GENERATORS))
    bad = nrow(r) == 0 ? String[] : setdiff(String.(r.problem), want)
    isempty(bad) || error("the database holds $(length(bad)) s40 problems that the design does " *
                          "not build now (another LAPACK?), for example $(first(bad)). Use a " *
                          "new database.")
    return nothing
end

# ============================================================================
# The starts
# ============================================================================

perm_start(N, s) = (rk = randperm(MersenneTwister(PERM_OFFSET + s), N);
                    Float64[(2rk[k] - N - 1) / (N - 1) for k in 1:N])

# Blocks of BLOCK_SIZE consecutive entries of a random order σ (the last may be smaller), and the
# score (2π(b) − G − 1)/(G − 1) on block b, for a random order π of the G blocks.
function block_start(N, s)
    G = cld(N, BLOCK_SIZE)
    G >= 2 || error("the start `blocks` needs N > $BLOCK_SIZE")
    rng = MersenneTwister(BLOCK_OFFSET + s)
    σ = randperm(rng, N)
    rk = randperm(rng, G)
    block = zeros(Int, N)
    for q in 1:N
        block[σ[q]] = cld(q, BLOCK_SIZE)
    end
    return Float64[(2rk[block[k]] - G - 1) / (G - 1) for k in 1:N], block
end

in_blocks(d, block) = [block[d.i[e]] == block[d.j[e]] for e in 1:npairs(d)]

# The three starts of an instance. The active kinks are checked exactly before any run: all at
# `zero`, none at `+perm`, and exactly the pairs inside the blocks at `blocks`.
function starts(ins)
    d, p, s = ins.d, ins.p, ins.seed
    xb, block = block_start(d.N, s)
    K = npairs(d)
    out = [("zero", zeros(d.N)), ("+perm", perm_start(d.N, s)), ("blocks", xb)]
    want = (trues(K), falses(K), in_blocks(d, block))
    for ((label, x0), w) in zip(out, want)
        iszero.(p.φ(x0)) == w || error("$(p.name) $label: the active kinks are not as built")
    end
    return out
end

# The connected components of the graph on objects 1:N with the pairs (I[e], J[e]).
function ncomponents(N, I, J)
    parent = collect(1:N)
    function root(a)
        while parent[a] != a
            parent[a] = parent[parent[a]]
            a = parent[a]
        end
        return a
    end
    c = N
    for (a, b) in zip(I, J)
        ra, rb = root(a), root(b)
        ra == rb && continue
        parent[ra] = rb
        c -= 1
    end
    return c
end

# ============================================================================
# The runs
# ============================================================================

lvl(passed::Bool, st) = string(st) in UNASSESSED ? "–" : passed ? "y" : "n"

# Whether the stored check of x = 0 is the one `start_check!` writes now: one row per level of
# EPS, from REFEREE_VERSION, with the default limits of the referee (as `_referee_matches`).
function start_checked(db, name)
    r = DataFrame(DBI.execute(db, """
        SELECT eps, referee_version, referee_time_limit, referee_solve_limit
        FROM s40_start_checks WHERE problem = ?
    """, (name,)))
    nrow(r) == length(EPS) || return false
    tl = Float64(REFEREE_DEFAULTS.time_limit) + 0.0
    sl = Float64(REFEREE_DEFAULTS.solve_limit)
    return sort!(Float64.(r.eps)) == sort(EPS) &&
           all(==(REFEREE_VERSION), r.referee_version) &&
           all(v -> isequal(v, tl), r.referee_time_limit) &&
           all(v -> isequal(v, sl), r.referee_solve_limit)
end

# The referee at x = 0, once per data set, with the limits of the runs. A stored check counts,
# even one that ran out of time, as for the runs (`is_complete`).
function start_check!(db, ins, force::Bool)
    name = ins.p.name
    !force && start_checked(db, name) && return nothing
    x0 = zeros(ins.p.n)
    res = make_result(converged = false, iterations = 0, f_evals = 0, cpu_time = 0.0,
                      x = copy(x0), flag = :start)
    rep = referee(ins.p, x0, res; B = ins.B)
    IntervalDStat._in_transaction(db; immediate = true) do
        DBI.execute(db, "DELETE FROM s40_start_checks WHERE problem = ?", (name,))
        for L in rep.levels
            DBI.execute(db, """
                INSERT INTO s40_start_checks
                    (problem, eps, referee_version, nactive, active_rank, passed, rho_minus,
                     rho_plus, rho_plus_status, lp_status, referee_time, referee_complete,
                     referee_time_limit, referee_solve_limit, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (name, L.eps, rep.version, L.nactive, L.rank, Int(L.passed), L.rho_minus,
                  L.rho_plus, string(L.rho_plus_status), string(L.lp_status), rep.time,
                  Int(rep.complete), rep.time_limit, rep.solve_limit, stamp()))
        end
    end
    return rep
end

passed0(rep) = (i = findfirst(L -> L.eps == 0, rep.levels); i === nothing ? missing :
                rep.levels[i].passed)
yesno(v) = ismissing(v) ? "—" : v ? "yes" : "no"

function run_instance!(db, tee, ins, specs, force::Bool, run_id::String, tally)
    p = ins.p
    record_instance!(db, p.name, ins.generator, ins.version, ins.args, ins.B)
    rep0 = start_check!(db, ins, force)
    rep0 === nothing ||
        @printf(tee, "  %s %-18s x = 0: N %d, K %d, referee %s (%.2f s)\n", ins.c.study,
                inst_label(ins), p.n, p.K,
                join([lvl(L.passed, L.rho_plus_status) for L in rep0.levels], "/"), rep0.time)
    for (label, x0) in starts(ins), (mlabel, spec) in specs
        h = config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT,
                            B_rule = B_RULE).hash
        fr = force
        if !force && point_state(db, h, p, label) == :stale
            # A stored run without its final point runs again, if its inputs are those of now.
            IntervalDStat._check_stored(db, spec, h, p, label, Float64(ins.B),
                                        start_fingerprint(x0))
            fr = true
        end
        out = run_and_record!(db, spec, p, x0, label; B = ins.B, B_rule = B_RULE,
                              maxiter = MAXITER, time_limit = TIME_LIMIT, run_id = run_id,
                              force = fr)
        if out.status == :skipped
            tally[:skipped] += 1
            @printf(tee, "  %s %-18s %-7s %-14s stored\n", ins.c.study, inst_label(ins), label,
                    mlabel)
            continue
        end
        store_point!(db, out.hash, p, label, run_id, out.result.x)
        r = out.result
        @printf(tee, "  %s %-18s %-7s %-14s %-17s %5d it %8.2f s  ref0 %-3s (%s)\n",
                ins.c.study, inst_label(ins), label, mlabel, string(r.flag), r.iterations,
                r.cpu_time, out.report === nothing ? "—" : yesno(passed0(out.report)),
                string(out.status))
        out.error === nothing || println(tee, "    error: ", out.error)
        flush(tee)
    end
end

# The group of an instance in the forecast of the runtime rule.
function forecast_group(ins)
    c = ins.c
    if c.study == "R"
        c.subset_seed === nothing && return :F
        return c.subset_seed == first(SEEDS) ? :R1 : :Rs
    end
    ins.seed == first(SEEDS) || return :Ps
    return c.N == 1000 ? :P1L : :P1
end

# T̂(n, n') = H + F + 5R₁ + n'P₁ + nP₁', with n seeds for N = 1000 and n' for the other P
# settings, from the wall times of a quick run, the referee and the recording included.
function forecast(tee, times, total, skipped)
    t(k) = get(times, k, 0.0)
    H = total - sum(values(times); init = 0.0)
    T(n, n2) = (H + t(:F) + 5t(:R1) + n2 * t(:P1) + n * t(:P1L)) / 3600
    println(tee, "\n--- The runtime rule ---")
    @printf(tee, "  Wall times: H %.0f s, F %.0f s, R₁ %.0f s, P₁ %.0f s, P₁' %.0f s.\n",
            H, t(:F), t(:R1), t(:P1), t(:P1L))
    @printf(tee, "  T̂(5, 5) = %.2f h, T̂(2, 5) = %.2f h, T̂(2, 3) = %.2f h.\n", T(5, 5),
            T(2, 5), T(2, 3))
    println(tee, "  If T̂(5, 5) > 10 h: --cut=1. If T̂(2, 5) > 10 h: --cut=2. If T̂(2, 3) > 10 h: ",
            "decide before the run.")
    skipped > 0 && println(tee, "  Not a valid forecast: $skipped runs were already stored and ",
                           "skipped. Run the quick run on a new database.")
end

# The warm-up instances: a SUSHI A subset of 100 respondents and a generated instance with
# N = 12, at `zero` and at a random ranking. Not stored.
function warm_instances()
    out = []
    dw = sushi_pairs(:a; respondents = randperm(MersenneTwister(1), RESPONDENTS)[1:100])
    dg = synthetic_pairs(N = 12, cluster_size = 4, seed = 3).data
    for d in (dw, dg)
        κ, B = ridge(d)
        for x0 in (zeros(d.N), perm_start(d.N, 1))
            push!(out, (problem = ranking_problem(d; κ = κ, level = LEVEL, x0 = x0), B = B,
                        kappa = nothing))
        end
    end
    return out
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

const _ROW = Printf.Format("  %-14s %-13s %-8s %3s %4s %4s %4s %4s %4s %4s %4s %4s %4s %5s " *
                           "%4s %4s %7s %-11s %-11s %4s %5s %7s %8s %8s %6s %8s %5s %5s\n")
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

start_rows(db, name) = DataFrame(DBI.execute(db, """
    SELECT eps, passed, rho_plus_status, referee_complete FROM s40_start_checks
    WHERE problem = ? ORDER BY eps
""", (name,)))

# Whether the referee passes x = 0 at ε = 0: true, false, or missing when not stored.
function start_pass0(db, name)
    s = start_rows(db, name)
    nrow(s) == 0 && return missing
    i = findfirst(==(0.0), s.eps)
    return i === nothing ? missing : isequal(s.passed[i], 1)
end

# One census line per data set (R) or setting (P, ranges over the seeds).
function census_line(db, tee, label, insts)
    K, comp, half, wsh, κs, Bs, Bκ, bA, bdep = (Float64[] for _ in 1:9)
    pass = zeros(Int, length(EPS))
    unas = nstored = 0
    for ins in insts
        d = ins.d
        ℓ, u = probability_intervals(d; level = LEVEL, simultaneous = ins.c.simultaneous)
        ω = d.n ./ sum(d.n)
        h = (ℓ .<= 0.5) .& (0.5 .<= u)
        _, block = block_start(d.N, ins.seed)
        A = in_blocks(d, block)
        push!(K, npairs(d))
        push!(comp, ncomponents(d.N, d.i, d.j))
        push!(half, count(h))
        push!(wsh, sum(ω[h]))
        push!(κs, ins.κ)
        push!(Bs, ins.B)
        push!(Bκ, ins.B / ins.κ)
        push!(bA, count(A))
        push!(bdep, count(A) - d.N + ncomponents(d.N, d.i[A], d.j[A]))
        s = start_rows(db, ins.p.name)
        nrow(s) == length(EPS) || continue
        nstored += 1
        for (j, ε) in enumerate(EPS)
            i = findfirst(==(ε), s.eps)
            i === nothing && continue
            string(s.rho_plus_status[i]) in UNASSESSED ? (unas += 1) :
                isequal(s.passed[i], 1) && (pass[j] += 1)
        end
    end
    N = insts[1].d.N
    @printf(tee, "\n  %s: N %d, K %s, components %s (rank of D = N − components), ∋½ %s ",
            label, N, span_of(K, "%.0f"), span_of(comp, "%.0f"), span_of(half, "%.0f"))
    @printf(tee, "(weight %s), κ %s, B %s, B/κ %s, x = 0 passes %s of %d stored (unassessed ",
            span_of(wsh, "%.3f"), span_of(κs, "%.3g"), span_of(Bs, "%.3g"), span_of(Bκ, "%.4g"),
            join(pass, "/"), nstored)
    @printf(tee, "levels %d), blocks |A| %s, |A| − rank %s\n", unas, span_of(bA, "%.0f"),
            span_of(bdep, "%.0f"))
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
         pt = q("SELECT run_id FROM s40_points WHERE $KEY"))
    end
end

# The rows of one data set or setting: one per method and start group. The `zero` runs of the data
# sets whose x = 0 passes the referee at ε = 0 are the group "zero ctl".
function summary_group(db, tee, label, insts, specs, tot)
    census_line(db, tee, label, insts)
    runs = Dict(g => [] for g in START_GROUPS)
    for ins in insts
        ctl = isequal(start_pass0(db, ins.p.name), true)
        for (s, x0) in starts(ins)
            g = s == "zero" && ctl ? "zero ctl" : s
            push!(runs[g], (ins = ins, label = s, x0 = x0, fl0 = endpoints(ins.p, x0)[1]))
        end
    end
    lev(f, ε) = (i = findfirst(==(ε), f.eps); i === nothing ? nothing : f[i, :])
    isdep(x) = x !== nothing && !ismissing(x.active_rank) && x.active_rank >= 0 &&
               x.nactive > x.active_rank
    yes(v) = count(x -> isequal(x, 1), v)
    for (mlabel, spec) in specs, g in START_GROUPS
        isempty(runs[g]) && continue
        h = config_identity(spec; maxiter = MAXITER, time_limit = TIME_LIMIT,
                            B_rule = B_RULE).hash
        R, F, L0 = DataFrame[], DataFrame[], Float64[]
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
                (nrow(got.pt) == 1 && isequal(got.pt.run_id[1], got.r.run_id[1])) ||
                    (tot[:nopoint] += 1)
            end
        end
        isempty(R) && continue
        r = vcat(R...)
        # A run that threw returns no point: its counters are not measured, and its referee
        # rows are at its start. It counts in N, other and the time only.
        ok = [!isequal(x.flag[1], "error") for x in R]
        rk, Fk, Lk = r[ok, :], F[ok], L0[ok]
        z = [lev(f, 0.0) for f in Fk]
        at0(col) = [x === nothing ? missing : x[col] for x in z]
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
        rises = [ismissing(v) || isnan(v) ? missing : v for v in at0(:rise_lower_step)]
        rise = count(i -> !ismissing(rises[i]) && rises[i] > RISE_TOL * (1 + abs(Lk[i])),
                     eachindex(rises))
        mr = collect(skipmissing(rises))
        dep = join([string(count(f -> isdep(lev(f, ε)), Fk)) for ε in EPS], "/")
        pdep = join([string(count(f -> (x = lev(f, ε); isdep(x) && isequal(x.passed, 1)), Fk))
                     for ε in EPS], "/")
        unas = sum(f -> count(st -> string(coalesce(st, "")) in UNASSESSED, f.rho_plus_status),
                   Fk; init = 0)
        it = [i for i in 1:nrow(rk) if !ismissing(rk.iterations[i]) && rk.iterations[i] > 0]
        lpit = [rk.lp_calls[i] / rk.iterations[i] for i in it]
        sit = [rk.cpu_time[i] / rk.iterations[i] for i in it]
        ranks = [v for v in at0(:active_rank) if !ismissing(v) && v >= 0]
        Printf.format(tee, _ROW, label, mlabel, g, string(nrow(r)), string(yes(at0(:passed))),
                      string(count(f -> any(x -> isequal(x, 1), f.passed), Fk)), below...,
                      string(count(==("passed"), r.flag)), string(count(==("maxiter"), r.flag)),
                      string(count(==("time_limit"), r.flag)),
                      string(count(==("cell_cap"), r.flag)),
                      string(count(fl -> !(fl in _OWN), r.flag)),
                      string(yes(at0(:lu_improves))), string(rise),
                      isempty(mr) ? "—" : @sprintf("%.1e", maximum(mr)), dep, pdep,
                      string(unas), show_or_dash(med(rk.iterations), "%.0f"),
                      show_or_dash(med(r.cpu_time), "%.3g"),
                      show_or_dash(med(rk.lp_calls), "%.0f"),
                      show_or_dash(med(rk.qp_calls), "%.0f"), show_or_dash(med(lpit), "%.3g"),
                      show_or_dash(med(sit), "%.3g"), show_or_dash(med(at0(:nactive)), "%.0f"),
                      show_or_dash(med(ranks), "%.0f"))
    end
end

function summary(db, tee, cfg)
    specs = [(s.name, s) for s in method_specs()]
    tot = Dict{Symbol,Any}(:notrun => 0, :other => 0, :noref => 0, :incomplete => 0,
                           :too_large => 0, :invalid => 0, :nopoint => 0,
                           :flags => Dict{String,Int}())
    println(tee, "\n--- Summary (s40: κ = λ_L/36, B = 10κ, starts zero, +perm and blocks; ",
            cfg.quick ? "seed 101" : "seeds $(first(SEEDS))–$(last(SEEDS)), cut $(cfg.cut)",
            ") ---")
    for study in cfg.studies
        println(tee, "\n  Study $study, ", study == "R" ? "the SUSHI data" :
                "the generator (synthetic_pairs $SYNTH_PAIRS_VERSION)")
        Printf.format(tee, _ROW, "data", "method", "start", "N", "ref0", "refε", "r-4", "r-6",
                      "r-8", "stop", "cap", "time", "ccap", "other", "LU", "rise", "maxrise",
                      "dep", "pass∧dep", "unas", "iter", "time s", "LP", "QP", "LP/it",
                      "s/it", "|A|", "rank")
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
            "$(tot[:nopoint]). Other flags: $others.")
    println(tee, "\n  Census: K pairs; ∋½ the intervals containing 1/2 and their share of the ",
            "weight ω; x = 0 passes: the data sets whose x = 0 the referee passes, per level ",
            "$(Tuple(EPS)); blocks: the active kinks of the start `blocks` and their dependence ",
            "|A| − rank = |A| − N + c(A), exact. Rows: N runs stored. ref0: the referee passes ",
            "at ε = 0. refε: at some level. r-4, r-6, r-8: the residual at ε = 0, ",
            "min(ρ₋, ρ₊)/scale, at most 1e-4, 1e-6, 1e-8 (as in s30). stop: the method's own ",
            "stop. cap: $MAXITER iterations. time: $TIME_LIMIT s. ccap: the sign-cell pattern ",
            "cap. other: any other flag, error included. LU: both endpoints no higher, one ",
            "lower. rise: f₋ rose by more than $(RISE_TOL)·(1 + |f₋(x⁰)|) at some step; maxrise ",
            "the largest raw rise. dep, pass∧dep: the final points on dependent kinks ",
            "(|A_ε| > rank_ε, rank ≥ 0), and those that also pass, per level. unas: levels not ",
            "evaluated (too_large, invalid), apart from non-passes. Medians: iterations, time, ",
            "LP and QP calls, LPs and seconds per iteration, and |A| and rank at ε = 0. A run ",
            "that threw counts in N, other and the time only. zero ctl: the `zero` runs of the ",
            "data sets whose x = 0 passes at ε = 0, controls. Controls by design: degree=0 and ",
            "uniform. N=1000 measures cost only. Per-level values: results/s40_referee.csv.")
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
    chosen = s === nothing ? ["R", "P"] : [uppercase(s)]
    all(in(("R", "P")), chosen) || error("--study needs R or P")
    c = value("--cut=")
    cut = c === nothing ? 0 : something(tryparse(Int, c), -1)
    cut in 0:2 || error("--cut needs 0, 1 or 2")
    d = value("--db=")
    dbpath = d === nothing ? IntervalDStat.DB_PATH : d
    isempty(dbpath) && error("--db needs a path")
    cfg = (studies = chosen, quick = quick, cut = cut)

    logpath, tee, _ = setup_logging("s40_ranking")
    db = open_db(dbpath)
    try
        create_tables!(db)
        check_data()
        check_identities(db)
        if "--export" in ARGS
            export_both(db, tee, export_instance_runs_csv, "s40_runs.csv")
            export_both(db, tee, export_instance_referee_csv, "s40_referee.csv")
            return
        end
        if "--summary" in ARGS
            summary(db, tee, cfg)
            return
        end
        println(tee, "=" ^ 78)
        println(tee, "  s40: the ranking application — $(Dates.now())")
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
        run_id = "s40-" * Dates.format(now(), "yyyymmdd-HHMMSS") * "-" *
                 string(rand(RandomDevice(), UInt32); base = 16, pad = 8)
        times = Dict{Symbol,Float64}()
        tally = Dict(:skipped => 0)
        for study in chosen
            items = study_items(study, quick, cut)
            println(tee, "\n--- Study $study: $(length(items)) ",
                    study == "R" ? "data sets" : "settings", ", 3 starts, ",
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
