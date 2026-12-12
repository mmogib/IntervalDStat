# benchmark.jl — Database infrastructure for experiment management
#
# Provides: SQLite DB setup, content-addressable config hashing, CRUD operations,
# CSV export, and summary printing. Shared across all scripts (s10–s70).
#
# DB file: results/experiments_v2.db (single file for ALL experiments)
# Storage: SQLite with WAL mode for concurrent read safety.
#
# Usage:
#   db = open_db()                                  # open or create DB
#   hash, input = make_config_hash("ALGO", "1.0.0", params, eps, maxiter)
#   ensure_config!(db, hash, "ALGO", "1.0.0", params, eps, maxiter, input)
#   is_done(db, hash, "P1", 10000, "v1")            # check if result exists
#   record_run!(db, hash, "P1", 10000, "v1", run_id, result)   # result, history: one transaction
#   insert_referee!(db, hash, "P1", 10000, "v1", report)      # after record_run!
#   export_results_csv(db, "results/export.csv")
#   print_summary(db, tee, ["ALGO1", "ALGO2"])

# Dependencies: loaded by the module file src/IntervalDStat.jl, which includes this file.

# ============================================================================
# Constants
# ============================================================================

# The results of release v1.0.0 stay in results/experiments.db. The measurement protocol of
# `PROTOCOL_VERSION` (experiments.jl) writes to its own file, so the two are never mixed.
const DB_PATH = joinpath(JCODE_ROOT, "results", "experiments_v2.db")

# ============================================================================
# Database Setup
# ============================================================================

"""
    open_db(path=DB_PATH) -> SQLite.DB

Open (or create) the experiments database. Creates tables if they don't exist.
Enables WAL mode for safe concurrent reads. A database whose existing tables lack current columns
is refused before anything is written to it, and its connection is closed.
"""
function open_db(path::String=DB_PATH)
    mkpath(dirname(path))
    db = SQLite.DB(path)
    try
        _check_schema(db)
        # The PRAGMA returns a row. Reading it finishes the statement, which would otherwise stay
        # in progress and block the next COMMIT.
        DataFrame(DBInterface.execute(db, "PRAGMA journal_mode=WAL"))
        _create_tables!(db)
    catch
        DBInterface.close!(db)
        rethrow()
    end
    return db
end

# Columns that the current code writes. A database created by older code lacks some of them, and
# CREATE TABLE IF NOT EXISTS does not add them, so it is refused with an explicit message. Tables
# that do not exist yet are skipped: they are created with the current columns.
const RESULT_COLUMNS  = ["f_lower", "f_upper", "grad_evals", "lp_calls", "qp_calls",
                         "scan_calls", "solver_failures", "stop_value", "B", "x0_hash",
                         "error_msg", "harness_version", "qp_fallbacks", "protocol",
                         "n_checkpoints", "dist_start", "dist_final", "dist_min",
                         "f_lower_star", "f_upper_star", "xstar_hash"]
const HISTORY_COLUMNS = ["f_lower", "f_upper", "trial_j", "repaired", "lp_calls", "qp_calls",
                         "scan_calls"]
# The referee columns, in the order of `_referee_values` (referee.jl writes the rows).
const REFEREE_COLUMNS = ["eps", "referee_version", "tol", "kappa", "max_cells", "start_grad_norm",
                         "scale", "nactive", "active_rank", "rho_minus", "rho_plus",
                         "rho_plus_status", "lp_case", "margin", "lp_status", "passed", "clarke",
                         "clarke_status", "nonstat", "nonstat_status", "cell_decision",
                         "cell_value", "cell_status", "df_lower", "df_upper", "lu_improves",
                         "rise_lower_step", "rise_lower_start", "rise_upper_step",
                         "rise_upper_start", "dist_bound", "dist_status",
                         "referee_time", "referee_time_limit", "referee_solve_limit",
                         "referee_solves", "referee_complete"]

# The columns of the table `stat_tests` (s10), in the order in which `insert_stat_tests!` writes
# them. The first eight are the key. `s_mode` is "free" (v drawn in ℝⁿ) or "range" (v ∈ range(Q)).
const STAT_COLUMNS = ["version", "study", "n", "m", "rank_q", "s_scale", "s_mode", "seed",
                      "data_hash",
                      "norm_a", "s_ratio", "clarke", "clarke_status", "clarke_time", "lp_case",
                      "lp_value", "margin", "lp_status", "lp_stationary", "decision",
                      "decision_basis", "lp_time",
                      "cell_status", "cell_decision", "cell_value", "cell_done", "cell_time",
                      "cell_limit", "run_id"]

# The columns of the table `paths` (s20) after the run key: the iterates of a run, k = 0 the start.
const PATH_COLUMNS = ["k", "x1", "x2", "f_lower", "f_upper", "run_id"]

# The columns of the table `instances` (s30): how each generated problem was made.
const INSTANCE_COLUMNS = ["problem", "generator", "version", "args_json", "B"]

# The columns of the table `checkpoints` after the run key, in the order of `CheckpointRow`
# (referee.jl).
const CHECKPOINT_COLUMNS = ["k", "eps", "elapsed", "nactive", "residual", "passed", "status"]

function _check_schema(db)
    for (table, cols) in (("results", RESULT_COLUMNS), ("history", HISTORY_COLUMNS),
                          ("referee", REFEREE_COLUMNS), ("stat_tests", STAT_COLUMNS),
                          ("paths", PATH_COLUMNS), ("instances", INSTANCE_COLUMNS),
                          ("checkpoints", CHECKPOINT_COLUMNS))
        info = DataFrame(DBInterface.execute(db, "PRAGMA table_info($table)"))
        nrow(info) == 0 && continue
        have = Set(String.(info.name))
        missing_cols = setdiff(cols, have)
        isempty(missing_cols) || error("database table `$table` predates the current schema " *
            "(missing $(join(missing_cols, ", "))). Move the old database aside or migrate it.")
    end
end

function _create_tables!(db)
    # Algorithm configuration identity
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS configs (
            config_hash TEXT PRIMARY KEY,
            method      TEXT NOT NULL,
            version     TEXT NOT NULL,
            params_json TEXT NOT NULL,
            eps         REAL NOT NULL,
            maxiter     INTEGER NOT NULL,
            hash_input  TEXT NOT NULL,
            created_at  TEXT NOT NULL
        )
    """)

    # One row per solver call
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS results (
            config_hash TEXT NOT NULL,
            problem     TEXT NOT NULL,
            dimension   INTEGER NOT NULL,
            init_point  TEXT NOT NULL,
            run_id      TEXT NOT NULL,
            converged   INTEGER NOT NULL,
            iterations  INTEGER,
            f_evals     INTEGER,
            cpu_time    REAL,
            flag        TEXT,
            created_at  TEXT NOT NULL,
            -- ── Project-specific columns ─────────────────────────────
            f_lower     REAL,
            f_upper     REAL,
            grad_evals  INTEGER,
            lp_calls    INTEGER,
            qp_calls    INTEGER,
            scan_calls  INTEGER,
            solver_failures INTEGER,
            stop_value  REAL,
            -- ── Run inputs and provenance (experiments.jl; NULL when not given) ──
            B           REAL,
            x0_hash     TEXT,
            error_msg   TEXT,
            harness_version TEXT,
            qp_fallbacks INTEGER,       -- QP solves by the fallback solver, part of qp_calls
            protocol    TEXT,           -- the measurement protocol (experiments.jl)
            n_checkpoints INTEGER,      -- rows of this run in `checkpoints`
            dist_start  REAL,           -- ‖x⁰ − x*‖, NULL when the problem has no planted x*
            dist_final  REAL,           -- ‖x̂ − x*‖
            dist_min    REAL,           -- the least ‖x^k − x*‖ along the run
            f_lower_star REAL,          -- f₋(x*)
            f_upper_star REAL,          -- f₊(x*)
            xstar_hash  TEXT,           -- the fingerprint of x*
            PRIMARY KEY (config_hash, problem, dimension, init_point),
            FOREIGN KEY (config_hash) REFERENCES configs(config_hash)
        )
    """)

    # Per-iteration history (only for tracked runs)
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS history (
            config_hash TEXT NOT NULL,
            problem     TEXT NOT NULL,
            dimension   INTEGER NOT NULL,
            init_point  TEXT NOT NULL,
            k           INTEGER NOT NULL,
            f_evals     INTEGER,
            elapsed     REAL,
            -- ── Project-specific tracking columns ────────────────────
            f_lower     REAL,
            f_upper     REAL,
            trial_j     INTEGER,
            repaired    INTEGER,
            lp_calls    INTEGER,
            qp_calls    INTEGER,
            scan_calls  INTEGER,
            PRIMARY KEY (config_hash, problem, dimension, init_point, k),
            FOREIGN KEY (config_hash, problem, dimension, init_point)
                REFERENCES results(config_hash, problem, dimension, init_point)
        )
    """)

    # The common referee at the final point of a run: one row per activity level ε. The run-level
    # columns (settings and time limits, LU improvement, distance bound, time, solves, whether the
    # budget sufficed) repeat on each row of the run.
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS referee (
            config_hash      TEXT NOT NULL,
            problem          TEXT NOT NULL,
            dimension        INTEGER NOT NULL,
            init_point       TEXT NOT NULL,
            eps              REAL NOT NULL,
            referee_version  TEXT NOT NULL,
            tol              REAL,
            kappa            REAL,
            max_cells        INTEGER,
            start_grad_norm  REAL,
            scale            REAL,
            nactive          INTEGER,
            active_rank      INTEGER,
            rho_minus        REAL,
            rho_plus         REAL,
            rho_plus_status  TEXT,
            lp_case          TEXT,
            margin           REAL,
            lp_status        TEXT,
            passed           INTEGER,
            clarke           REAL,
            clarke_status    TEXT,
            nonstat          REAL,
            nonstat_status   TEXT,
            cell_decision    INTEGER,
            cell_value       REAL,
            cell_status      TEXT,
            df_lower         REAL,
            df_upper         REAL,
            lu_improves      INTEGER,
            rise_lower_step  REAL,
            rise_lower_start REAL,
            rise_upper_step  REAL,
            rise_upper_start REAL,
            dist_bound       REAL,
            dist_status      TEXT,
            referee_time     REAL,
            referee_time_limit  REAL,
            referee_solve_limit REAL,
            referee_solves      INTEGER,
            referee_complete    INTEGER,
            created_at       TEXT NOT NULL,
            PRIMARY KEY (config_hash, problem, dimension, init_point, eps),
            FOREIGN KEY (config_hash, problem, dimension, init_point)
                REFERENCES results(config_hash, problem, dimension, init_point)
        )
    """)

    # The residual of the common check along a run (`checkpoints` of referee.jl): one row per
    # chosen iterate and activity level, with the arrival time of the iterate.
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS checkpoints (
            config_hash TEXT NOT NULL,
            problem     TEXT NOT NULL,
            dimension   INTEGER NOT NULL,
            init_point  TEXT NOT NULL,
            k           INTEGER NOT NULL,
            eps         REAL NOT NULL,
            elapsed     REAL,
            nactive     INTEGER,
            residual    REAL,
            passed      INTEGER,
            status      TEXT,
            PRIMARY KEY (config_hash, problem, dimension, init_point, k, eps),
            FOREIGN KEY (config_hash, problem, dimension, init_point)
                REFERENCES results(config_hash, problem, dimension, init_point)
        )
    """)

    # The test of stationarity on random first-order data (s10): one row per instance, keyed by
    # the data version, the study and the arguments of `clarke_critical_data`. A database whose
    # table `stat_tests` predates a column (`s_mode`, `decision`) is refused by `_check_schema`.
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS stat_tests (
            version       TEXT NOT NULL,
            study         TEXT NOT NULL,
            n             INTEGER NOT NULL,
            m             INTEGER NOT NULL,
            rank_q        INTEGER NOT NULL,
            s_scale       REAL NOT NULL,
            s_mode        TEXT NOT NULL,
            seed          INTEGER NOT NULL,
            data_hash     TEXT NOT NULL,
            norm_a        REAL,
            s_ratio       REAL,
            clarke        REAL,
            clarke_status TEXT,
            clarke_time   REAL,
            lp_case       TEXT,
            lp_value      REAL,
            margin        REAL,
            lp_status     TEXT,
            lp_stationary INTEGER,
            decision      INTEGER,
            decision_basis TEXT,
            lp_time       REAL,
            cell_status   TEXT,
            cell_decision INTEGER,
            cell_value    REAL,
            cell_done     INTEGER,
            cell_time     REAL,
            cell_limit    REAL,
            run_id        TEXT NOT NULL,
            created_at    TEXT NOT NULL,
            PRIMARY KEY (version, study, n, m, rank_q, s_scale, s_mode, seed)
        )
    """)

    # The iterates of a run with n ≤ 2, for the figures of s20 (`insert_paths!`): k = 0 the start,
    # then one row per step. x2 is NULL when n = 1. run_id is that of the result row the path
    # belongs to, so a path left by an earlier run of the same key is not taken for the current
    # one (`paths_done`). The `history` table does not store iterates.
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS paths (
            config_hash TEXT NOT NULL,
            problem     TEXT NOT NULL,
            dimension   INTEGER NOT NULL,
            init_point  TEXT NOT NULL,
            k           INTEGER NOT NULL,
            x1          REAL NOT NULL,
            x2          REAL,
            f_lower     REAL,
            f_upper     REAL,
            run_id      TEXT NOT NULL,
            PRIMARY KEY (config_hash, problem, dimension, init_point, k),
            FOREIGN KEY (config_hash, problem, dimension, init_point)
                REFERENCES results(config_hash, problem, dimension, init_point)
        )
    """)

    # The generated problems (s30, `record_instance!`): the generator, its version, its keyword
    # arguments as JSON, and B. The problem name ends with a hash of the data.
    DBInterface.execute(db, """
        CREATE TABLE IF NOT EXISTS instances (
            problem     TEXT PRIMARY KEY,
            generator   TEXT NOT NULL,
            version     TEXT NOT NULL,
            args_json   TEXT NOT NULL,
            B           REAL NOT NULL,
            created_at  TEXT NOT NULL
        )
    """)
end

# ============================================================================
# Config Hashing
# ============================================================================

"""
    make_config_hash(method, version, params, eps, maxiter)
    -> (hash::String, hash_input::String)

Content-addressable experiment ID. The SAME NamedTuple `params` must be
both hashed here AND splatted to the solver — zero divergence possible.

Input format: "METHOD|vVERSION|param1=val1|param2=val2|...|eps=X|maxiter=Y"
Output: first 12 hex chars of SHA-256.
"""
function make_config_hash(method::String, version::String, params::NamedTuple,
                          eps::Float64, maxiter::Int)
    parts = sort(["$k=$v" for (k, v) in pairs(params)])
    input = "$method|v$version|" * join(parts, "|") * "|eps=$eps|maxiter=$maxiter"
    hash = bytes2hex(sha256(input))[1:12]
    return (hash, input)
end

# ============================================================================
# Config Registry
# ============================================================================

"""
    ensure_config!(db, hash, method, version, params, eps, maxiter, hash_input)

Insert the config into the `configs` table if it is not there yet (INSERT OR IGNORE, so two
connections may insert it at once). Throws if the stored `hash_input` of `hash` differs from
`hash_input`, that is, if two inputs share the 12 characters of the hash.
"""
function ensure_config!(db, hash::String, method::String, version::String,
                        params::NamedTuple, eps::Float64, maxiter::Int,
                        hash_input::String)
    params_json = JSON3.write(Dict(pairs(params)))
    DBInterface.execute(db, """
        INSERT OR IGNORE INTO configs
            (config_hash, method, version, params_json, eps, maxiter, hash_input, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (hash, method, version, params_json, eps, maxiter, hash_input,
          Dates.format(now(), "yyyy-mm-dd HH:MM:SS")))
    stored = DBInterface.execute(db,
        "SELECT hash_input FROM configs WHERE config_hash = ?", (hash,)) |> DataFrame
    stored.hash_input[1] == hash_input ||
        error("config hash $hash is stored for another input: $(stored.hash_input[1])")
    return nothing
end

# ============================================================================
# Result CRUD
# ============================================================================

"""
    is_done(db, config_hash, problem, dimension, init_point) -> Bool

Check if a result row exists for this (config, problem, dim, init) combination.
"""
function is_done(db, hash::String, problem::String, dim::Int, init::String)
    r = DBInterface.execute(db,
        "SELECT 1 FROM results WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?",
        (hash, problem, dim, init)) |> DataFrame
    return nrow(r) > 0
end

# Delete the referee rows of one run, without opening a transaction.
function _delete_referee_rows!(db, hash, problem, dim, init)
    DBInterface.execute(db, """
        DELETE FROM referee
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (hash, problem, dim, init))
end

# Delete the checkpoint rows of one run, without opening a transaction.
function _delete_checkpoint_rows!(db, hash, problem, dim, init)
    DBInterface.execute(db, """
        DELETE FROM checkpoints
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (hash, problem, dim, init))
end

"""
    insert_result!(db, config_hash, problem, dimension, init_point, run_id, result;
                   B = nothing, x0_hash = nothing, error = nothing, harness = nothing)

Insert or replace a result row, in one transaction. `result` must be a `SolverResult` (or have
the same field names). The referee rows of the run are deleted in the same transaction, since
they judged the final point of the result being replaced. `record_run!` also replaces the history.
The keywords fill the columns `B`, `x0_hash`, `error_msg`, `harness_version`, `protocol` and
`n_checkpoints`, and `plant`, a named tuple `(dist_start, dist_final, dist_min, f_lower_star,
f_upper_star, xstar_hash)`, fills the six columns of the planted point. Each is NULL
when a keyword is `nothing`.
"""
function insert_result!(db, hash::String, problem::String, dim::Int,
                        init::String, run_id::String, result; kw...)
    _in_transaction(db) do
        _write_result_rows!(db, hash, problem, dim, init, run_id, result; kw...)
    end
end

_null(v) = v === nothing ? missing : v

# Delete the referee rows of one run and insert or replace its result row, without opening a
# transaction. Callers wrap it in one, so a failed insert also restores the deleted rows.
function _write_result_rows!(db, hash, problem, dim, init, run_id, result; B = nothing,
                             x0_hash = nothing, error = nothing, harness = nothing,
                             protocol = nothing, n_checkpoints = nothing, plant = nothing)
    pl = plant === nothing ? ntuple(_ -> missing, 6) :
         (plant.dist_start, plant.dist_final, plant.dist_min, plant.f_lower_star,
          plant.f_upper_star, plant.xstar_hash)
    _delete_referee_rows!(db, hash, problem, dim, init)
    _delete_checkpoint_rows!(db, hash, problem, dim, init)
    DBInterface.execute(db, """
        INSERT OR REPLACE INTO results
            (config_hash, problem, dimension, init_point, run_id,
             converged, iterations, f_evals, cpu_time, flag, created_at,
             f_lower, f_upper, grad_evals, lp_calls, qp_calls, scan_calls,
             solver_failures, stop_value, B, x0_hash, error_msg, harness_version,
             qp_fallbacks, protocol, n_checkpoints, dist_start, dist_final, dist_min,
             f_lower_star, f_upper_star, xstar_hash)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (hash, problem, dim, init, run_id,
          result.converged ? 1 : 0, result.iterations, result.f_evals,
          result.cpu_time, string(result.flag),
          Dates.format(now(), "yyyy-mm-dd HH:MM:SS"),
          result.f_lower, result.f_upper, result.grad_evals, result.lp_calls,
          result.qp_calls, result.scan_calls, result.solver_failures, result.stop_value,
          _null(B), _null(x0_hash), _null(error), _null(harness), result.qp_fallbacks,
          _null(protocol), _null(n_checkpoints), pl...))
end

# Replace the history rows of one run, without opening a transaction.
function _replace_history_rows!(db, hash, problem, dim, init, history)
    DBInterface.execute(db, """
        DELETE FROM history
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (hash, problem, dim, init))
    for h in history
        DBInterface.execute(db, """
            INSERT INTO history
                (config_hash, problem, dimension, init_point, k, f_evals, elapsed,
                 f_lower, f_upper, trial_j, repaired, lp_calls, qp_calls, scan_calls)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (hash, problem, dim, init, h.k, h.f_evals, h.elapsed,
              h.f_lower, h.f_upper, h.trial_j, h.repaired ? 1 : 0, h.lp_calls,
              h.qp_calls, h.scan_calls))
    end
end

# Run f() inside one SQLite transaction, rolled back on error, and return its value. The reads of
# f see one state of the database: in WAL mode (open_db) a transaction reads from one snapshot,
# and in the rollback journal its shared lock keeps other connections from committing. With
# `immediate`, the transaction takes the write lock at its start (BEGIN IMMEDIATE), so what f
# reads stays current until COMMIT.
function _in_transaction(f, db; immediate::Bool = false)
    DBInterface.execute(db, immediate ? "BEGIN IMMEDIATE" : "BEGIN")
    try
        v = f()
        DBInterface.execute(db, "COMMIT")
        return v
    catch
        DBInterface.execute(db, "ROLLBACK")
        rethrow()
    end
end

"""
    insert_history!(db, config_hash, problem, dimension, init_point, history)

Replace the per-iteration history of this combination, in one transaction. Old rows are deleted
even when the new history is empty, so a rerun without tracking leaves no stale trajectory.
"""
function insert_history!(db, hash::String, problem::String, dim::Int,
                         init::String, history::Vector{IterRecord})
    _in_transaction(db) do
        _replace_history_rows!(db, hash, problem, dim, init, history)
    end
end

"""
    record_run!(db, config_hash, problem, dimension, init_point, run_id, result;
                B = nothing, x0_hash = nothing, error = nothing, harness = nothing)

Insert or replace the result row and its history together, and delete the run's earlier referee
rows, in one transaction. The keywords are those of `insert_result!`.
"""
function record_run!(db, hash::String, problem::String, dim::Int, init::String,
                     run_id::String, result; kw...)
    _in_transaction(db) do
        _write_result_rows!(db, hash, problem, dim, init, run_id, result; kw...)
        _replace_history_rows!(db, hash, problem, dim, init, result.history)
    end
end

# The values of one referee row, in the order of REFEREE_COLUMNS. `rep` is a RefereeReport and `L`
# one of its levels. NaN is stored as NULL by SQLite.
_referee_values(rep, L) = (
    L.eps, rep.version, rep.tol, rep.kappa, rep.max_cells, rep.N, rep.scale, L.nactive, L.rank,
    L.rho_minus, L.rho_plus, string(L.rho_plus_status), string(L.lp_case), L.margin,
    string(L.lp_status), Int(L.passed), L.clarke, string(L.clarke_status), L.nonstat,
    string(L.nonstat_status), L.cell_decision, L.cell_value, string(L.cell_status),
    rep.df_lower, rep.df_upper, Int(rep.lu_improves), rep.rise_lower_step, rep.rise_lower_start,
    rep.rise_upper_step, rep.rise_upper_start,
    rep.dist_bound, string(rep.dist_status), rep.time, rep.time_limit, rep.solve_limit,
    rep.solves, Int(rep.complete))

"""
    insert_referee!(db, config_hash, problem, dimension, init_point, report)

Replace the referee rows of this run by those of `report` (a `RefereeReport`), one per activity
level, in one transaction.
"""
function insert_referee!(db, hash::String, problem::String, dim::Int, init::String, rep)
    _in_transaction(db) do
        _replace_referee_rows!(db, hash, problem, dim, init, rep)
    end
end

# Replace the referee rows of one run by those of `rep`, without opening a transaction.
function _replace_referee_rows!(db, hash, problem, dim, init, rep)
    cols = vcat(["config_hash", "problem", "dimension", "init_point"], REFEREE_COLUMNS,
                ["created_at"])
    sql = "INSERT INTO referee ($(join(cols, ", "))) VALUES ($(join(fill("?", length(cols)), ", ")))"
    stamp = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    _delete_referee_rows!(db, hash, problem, dim, init)
    for L in rep.levels
        DBInterface.execute(db, sql, (hash, problem, dim, init, _referee_values(rep, L)...,
                                      stamp))
    end
end

# Replace the checkpoint rows of one run by `rows` (`CheckpointRow`, referee.jl), without opening a
# transaction.
function _replace_checkpoint_rows!(db, hash, problem, dim, init, rows)
    cols = vcat(["config_hash", "problem", "dimension", "init_point"], CHECKPOINT_COLUMNS)
    sql = "INSERT INTO checkpoints ($(join(cols, ", "))) " *
          "VALUES ($(join(fill("?", length(cols)), ", ")))"
    _delete_checkpoint_rows!(db, hash, problem, dim, init)
    for c in rows
        DBInterface.execute(db, sql, (hash, problem, dim, init, c.k, c.eps, c.elapsed, c.nactive,
                                      c.residual, Int(c.passed), string(c.status)))
    end
end

"""
    export_checkpoints_csv(db, path; generator = nothing) -> Int

Export every checkpoint row, with the method, the version and eps of its configuration, to a CSV
file, or only those of the problems of the table `instances` made by `generator`. Returns the row
count.
"""
function export_checkpoints_csv(db, path::String; generator = nothing)
    where, key = generator === nothing ? ("", ()) :
                 ("WHERE k.problem IN (SELECT problem FROM instances WHERE generator = ?)",
                  (String(generator),))
    df = DBInterface.execute(db, """
        SELECT c.method, c.version, c.eps AS method_eps, k.*
        FROM checkpoints k
        JOIN configs c ON k.config_hash = c.config_hash
        $where
        ORDER BY c.method, k.problem, k.dimension, k.init_point, k.config_hash, k.k, k.eps
    """, key) |> DataFrame
    CSV.write(path, df)
    return nrow(df)
end

# ============================================================================
# The test of stationarity (s10)
# ============================================================================

"""
    stat_test_done(db, version, study, n, m, rank_q, s_scale, s_mode, seed) -> Bool

Whether the table `stat_tests` has the row with this key.
"""
function stat_test_done(db, version::String, study::String, n::Int, m::Int, rank_q::Int,
                        s_scale::Real, s_mode::String, seed::Int)
    r = DBInterface.execute(db, """
        SELECT 1 FROM stat_tests WHERE version=? AND study=? AND n=? AND m=? AND rank_q=?
            AND s_scale=? AND s_mode=? AND seed=?
    """, (version, study, n, m, rank_q, Float64(s_scale) + 0.0, s_mode, seed)) |> DataFrame
    return nrow(r) > 0
end

_stat_value(v::Symbol) = string(v)
_stat_value(v::Bool) = Int(v)
_stat_value(v) = v

"""
    insert_stat_tests!(db, rows) -> Int

Insert or replace rows of the table `stat_tests`, in one transaction. Each row is a NamedTuple
with a field for every name in `STAT_COLUMNS`. Symbols are stored as text, Bools as 0 or 1, and
NaN as NULL. Returns the number of rows.
"""
function insert_stat_tests!(db, rows)
    cols = vcat(STAT_COLUMNS, ["created_at"])
    sql = "INSERT OR REPLACE INTO stat_tests ($(join(cols, ", "))) " *
          "VALUES ($(join(fill("?", length(cols)), ", ")))"
    stamp = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    _in_transaction(db) do
        for row in rows
            vals = Tuple(_stat_value(getfield(row, Symbol(c))) for c in STAT_COLUMNS)
            DBInterface.execute(db, sql, (vals..., stamp))
        end
    end
    return length(rows)
end

"""
    export_stat_tests_csv(db, path) -> Int

Export the table `stat_tests` to a CSV file. Returns the row count.
"""
function export_stat_tests_csv(db, path::String)
    df = DBInterface.execute(db, """
        SELECT * FROM stat_tests ORDER BY version, study, n, m, rank_q, s_scale, s_mode, seed
    """) |> DataFrame
    CSV.write(path, df)
    return nrow(df)
end

# ============================================================================
# The paths of the illustrations (s20)
# ============================================================================

"""
    insert_paths!(db, config_hash, p, init_point, x0, result, run_id) -> Int

Replace the path of one run of `p` (n ≤ 2) in the table `paths`, in one transaction: k = 0 is
the start `x0`, with its endpoints, and k = 1, …, K are the iterates that the history of `result`
records (`IterRecord.x`), with the endpoints recorded there, K = `result.iterations`. The history
must hold the steps 1, …, K in order, each with its iterate, and the last iterate, or `x0` when
K = 0, must equal `result.x`. The result row of the key must be that of `result`: its run_id is
`run_id`, its iterations K and its start `x0` (`start_fingerprint`). That is checked inside the
write transaction, before anything is deleted. Returns K + 1.
"""
function insert_paths!(db, hash::String, p, init::String, x0::AbstractVector, result,
                       run_id::String)                # p untyped: problems.jl comes later
    n = p.n
    n <= 2 || throw(ArgumentError("the table `paths` holds n ≤ 2, not n = $n"))
    length(x0) == n || throw(DimensionMismatch("x0 must have length n = $n"))
    h, K = result.history, result.iterations
    (length(h) == K && all(i -> h[i].k == i && length(h[i].x) == n, 1:K)) ||
        throw(ArgumentError("the history must hold the iterate of every step 1, …, $K"))
    xs = Vector{Float64}(x0)
    isequal(K == 0 ? xs : h[K].x, result.x) ||
        throw(ArgumentError("the last iterate of the history is not the final point"))
    fl0, fu0 = endpoints(p, xs)
    rows = vcat([(0, xs, fl0, fu0)], [(r.k, r.x, r.f_lower, r.f_upper) for r in h])
    xh = start_fingerprint(xs)                        # from experiments.jl, resolved at the call
    _in_transaction(db; immediate = true) do
        cur = DBInterface.execute(db, """
            SELECT run_id, iterations, x0_hash FROM results
            WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
        """, (hash, p.name, n, init)) |> DataFrame
        (nrow(cur) == 1 && isequal(cur.run_id[1], run_id) && isequal(cur.iterations[1], K) &&
         isequal(cur.x0_hash[1], xh)) || throw(ArgumentError("the result row of $(p.name) " *
            "from `$init` is not that of the run given (run_id, iterations or start)"))
        DBInterface.execute(db, """
            DELETE FROM paths WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
        """, (hash, p.name, n, init))
        for (k, x, fl, fu) in rows
            DBInterface.execute(db, """
                INSERT INTO paths (config_hash, problem, dimension, init_point, k, x1, x2,
                                   f_lower, f_upper, run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (hash, p.name, n, init, k, x[1], n == 2 ? x[2] : missing, fl, fu, run_id))
        end
    end
    return K + 1
end

"""
    paths_done(db, config_hash, problem, dimension, init_point) -> Bool

Whether the run has its result row and a path in the table `paths` that belongs to it: K + 1 rows,
K the iterations of the result, all with its run_id.
"""
function paths_done(db, hash::String, problem::String, dim::Int, init::String)
    key = (hash, problem, dim, init)
    r = DBInterface.execute(db, """
        SELECT iterations, run_id FROM results
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, key) |> DataFrame
    (nrow(r) == 1 && !ismissing(r.iterations[1])) || return false
    q = DBInterface.execute(db, """
        SELECT count(*) AS n, sum(run_id = ?) AS mine FROM paths
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (r.run_id[1], key...)) |> DataFrame
    return q.n[1] == r.iterations[1] + 1 && isequal(q.mine[1], q.n[1])
end

"""
    export_paths_csv(db, path) -> Int

Export the current paths of the table `paths`, those for which `paths_done` holds, with the
method name of each configuration, to a CSV file. A path of an earlier run of the key, or an
incomplete one, is left out. The rows are read in one transaction. Returns the
row count.
"""
function export_paths_csv(db, path::String)
    df = _in_transaction(db) do
        rows = DBInterface.execute(db, """
            SELECT c.method, p.* FROM paths p JOIN configs c ON c.config_hash = p.config_hash
            ORDER BY p.problem, p.init_point, c.method, p.k
        """) |> DataFrame
        nrow(rows) == 0 && return rows
        key(r) = (r.config_hash, r.problem, r.dimension, r.init_point)
        current = Set(k for k in unique(key.(eachrow(rows))) if paths_done(db, k...))
        filter(r -> key(r) in current, rows)
    end
    CSV.write(path, df)
    return nrow(df)
end

# ============================================================================
# The generated instances (s30)
# ============================================================================

"""
    record_instance!(db, problem, generator, version, args, B)

Record how the problem named `problem` was generated: by `generator` at `version`, with the
keyword arguments `args` (a NamedTuple, stored as JSON with its keys sorted), and its B, finite
and positive. A row already stored under the name must be the same, or the call throws: the
generators end the name with a hash of the data, so another row means another call under the
same name.
"""
function record_instance!(db, problem::String, generator::String, version::String,
                          args::NamedTuple, B::Real)
    Bf = Float64(B)
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    json = JSON3.write(NamedTuple{Tuple(sort(collect(keys(args))))}(args))
    stamp = Dates.format(now(), "yyyy-mm-dd HH:MM:SS")
    _in_transaction(db; immediate = true) do
        DBInterface.execute(db, """
            INSERT OR IGNORE INTO instances (problem, generator, version, args_json, B, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (problem, generator, version, json, Bf, stamp))
        r = DBInterface.execute(db, """
            SELECT generator, version, args_json, B FROM instances WHERE problem = ?
        """, (problem,)) |> DataFrame
        (r.generator[1] == generator && r.version[1] == version && r.args_json[1] == json &&
         isequal(r.B[1], Bf)) || throw(ArgumentError("the instance $problem is recorded with " *
            "another generator, version, arguments or B"))
    end
    return nothing
end

"""
    export_instance_runs_csv(db, path; generator) -> Int

Export one row per run on a problem of the table `instances` made by `generator`: the method and
its configuration (with `maxiter` and the hash text), the generator arguments, the result row, the
referee row at ε = 0 (with its two time limits), and
`pass_eps`, the least ε at which the referee passes the run (empty if none). Returns the row count.
"""
function export_instance_runs_csv(db, path::String; generator::String)
    df = DBInterface.execute(db, """
        SELECT c.method, c.version AS method_version, c.params_json, c.eps AS method_eps,
               c.maxiter, c.hash_input,
               r.config_hash, r.problem, r.dimension, r.init_point,
               i.generator, i.version AS generator_version, i.args_json,
               r.converged, r.iterations, r.f_evals, r.cpu_time, r.flag,
               r.f_lower, r.f_upper, r.grad_evals, r.lp_calls, r.qp_calls, r.scan_calls,
               r.solver_failures, r.stop_value, r.B, r.x0_hash, r.error_msg,
               r.harness_version, r.qp_fallbacks, r.protocol, r.n_checkpoints, r.dist_start,
               r.dist_final, r.dist_min, r.f_lower_star, r.f_upper_star, r.run_id,
               f.referee_version, f.passed AS passed_eps0, f.nactive, f.active_rank,
               f.rho_minus, f.rho_plus, f.rho_plus_status, f.lp_case, f.clarke,
               f.lu_improves, f.rise_lower_step, f.rise_lower_start, f.rise_upper_step,
               f.rise_upper_start, f.referee_time,
               f.referee_time_limit, f.referee_solve_limit, f.referee_complete,
               (SELECT MIN(g.eps) FROM referee g
                WHERE g.config_hash = r.config_hash AND g.problem = r.problem
                  AND g.dimension = r.dimension AND g.init_point = r.init_point
                  AND g.passed = 1) AS pass_eps
        FROM results r
        JOIN instances i ON i.problem = r.problem
        JOIN configs c ON c.config_hash = r.config_hash
        LEFT JOIN referee f ON f.config_hash = r.config_hash AND f.problem = r.problem
             AND f.dimension = r.dimension AND f.init_point = r.init_point AND f.eps = 0
        WHERE i.generator = ?
        ORDER BY r.problem, r.init_point, c.method, r.config_hash
    """, (generator,)) |> DataFrame
    CSV.write(path, df)
    return nrow(df)
end

"""
    export_instance_referee_csv(db, path; generator) -> Int

Export every referee row of the runs on problems of the table `instances` made by `generator`: one
row per run and ε level, with the method and all the columns of the table `referee`. Returns the
row count. It gives the residuals at each enlarged level, beside those at ε = 0.
"""
function export_instance_referee_csv(db, path::String; generator::String)
    df = DBInterface.execute(db, """
        SELECT c.method, f.*
        FROM referee f
        JOIN instances i ON i.problem = f.problem
        JOIN configs c ON c.config_hash = f.config_hash
        WHERE i.generator = ?
        ORDER BY f.problem, f.init_point, c.method, f.config_hash, f.eps
    """, (generator,)) |> DataFrame
    CSV.write(path, df)
    return nrow(df)
end

# ============================================================================
# Export & Summary
# ============================================================================

"""
    export_results_csv(db, path) -> Int

Export all results (joined with configs) to a CSV file. Returns row count.
"""
function export_results_csv(db, path::String)
    df = DBInterface.execute(db, """
        SELECT c.method, c.version, c.params_json, c.eps, c.maxiter,
               r.problem, r.dimension, r.init_point,
               r.converged, r.iterations, r.f_evals, r.cpu_time, r.flag,
               r.f_lower, r.f_upper, r.grad_evals, r.lp_calls, r.qp_calls, r.scan_calls,
               r.solver_failures, r.stop_value, r.B, r.x0_hash, r.error_msg,
               r.harness_version, r.qp_fallbacks, r.protocol, r.n_checkpoints, r.dist_start,
               r.dist_final, r.dist_min, r.f_lower_star, r.f_upper_star, r.run_id, r.created_at
        FROM results r
        JOIN configs c ON r.config_hash = c.config_hash
        ORDER BY c.method, r.problem, r.dimension, r.init_point
    """) |> DataFrame
    CSV.write(path, df)
    return nrow(df)
end

"""
    export_referee_csv(db, path) -> Int

Export all referee rows, with the method and version of their configuration, to a CSV file.
Returns the row count.
"""
function export_referee_csv(db, path::String)
    df = DBInterface.execute(db, """
        SELECT c.method, c.version, f.*
        FROM referee f
        JOIN configs c ON f.config_hash = c.config_hash
        ORDER BY c.method, f.problem, f.dimension, f.init_point, f.eps
    """) |> DataFrame
    CSV.write(path, df)
    return nrow(df)
end

"""
    print_summary(db, tee, method_order)

Print aggregate statistics per method to the TeeIO stream.
"""
function print_summary(db, tee, method_order::Vector{String})
    println(tee, "\n" * "=" ^ 70)
    println(tee, "  Summary")
    println(tee, "=" ^ 70)

    @printf(tee, "\n  %-12s  %6s  %6s  %7s  %8s  %8s  %8s\n",
            "Method", "Total", "Conv", "Rate%", "Med_IT", "Med_FE", "Med_CPU")
    println(tee, "  " * "-" ^ 62)

    for m in method_order
        df = DBInterface.execute(db, """
            SELECT r.converged, r.iterations, r.f_evals, r.cpu_time
            FROM results r JOIN configs c ON r.config_hash = c.config_hash
            WHERE c.method = ?
        """, (m,)) |> DataFrame

        nrow(df) == 0 && continue
        n_total = nrow(df)
        conv = filter(r -> r.converged == 1, df)
        n_conv = nrow(conv)
        rate = 100.0 * n_conv / n_total
        med_it  = n_conv > 0 ? median(conv.iterations) : NaN
        med_fe  = n_conv > 0 ? median(conv.f_evals) : NaN
        med_cpu = n_conv > 0 ? median(conv.cpu_time) : NaN

        @printf(tee, "  %-12s  %6d  %6d  %6.1f%%  %8.0f  %8.0f  %8.4f\n",
                m, n_total, n_conv, rate, med_it, med_fe, med_cpu)
    end

    println(tee, "  " * "-" ^ 62)
    println(tee, "  DB: $(DB_PATH)")
end

# ============================================================================
# Attainment along a run
# ============================================================================

"""
    attainment(db, config_hash, problem, dimension, init_point, tol) -> Union{Float64,Missing}

The time at which the run reached the first of its checkpoints whose residual is at most `tol` at
one of the levels stored (0 or 10⁻⁶), and `missing` if none is. It is the first attainment
observed: between two checkpoints the residual is not known, and it need not decrease.
"""
function attainment(db, hash::String, problem::String, dim::Int, init::String, tol::Real)
    r = DBInterface.execute(db, """
        SELECT MIN(elapsed) AS t FROM checkpoints
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=? AND residual <= ?
    """, (hash, problem, dim, init, Float64(tol))) |> DataFrame
    return r.t[1]
end
