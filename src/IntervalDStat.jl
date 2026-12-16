module IntervalDStat

# === Imports ===
using LinearAlgebra, Printf, Random, Statistics, Dates, SparseArrays
using JuMP, HiGHS
using SQLite, SHA, DBInterface, JSON3, DataFrames, CSV

# Root of jcode/, used by benchmark.jl (DB path) and io_utils.jl (log dir)
const JCODE_ROOT = normpath(joinpath(@__DIR__, ".."))

# === Includes (dependency order) ===
include("types.jl")
include("io_utils.jl")
include("benchmark.jl")
include("problems.jl")
include("data.jl")              # parsers for the third-party data in data/
include("ranking.jl")           # ranking application: probability intervals, problem builder
include("response_surface.jl")  # response surface: least-squares coefficient intervals
include("synthetic.jl")         # synthetic problems with a planted LU d-stationary point
include("synthetic_pairs.jl")   # synthetic pairwise comparisons with clustered scores
include("synthetic_rs.jl")      # synthetic response surfaces from a simulated experiment
include("stationarity.jl")     # LP test of LU d-stationarity, stopping residuals, referee checks
include("radius_repair.jl")     # Algorithm 1 of the paper (radius repair)
include("prox_linear.jl")       # competitor: prox-linear method on m + γw
include("gh_steepest.jl")       # competitor: gH steepest descent (Mondal–Ghosh)
include("sign_cell.jl")         # competitor: sign-cell enumeration, Fliege–Svaiter subproblems
include("gebken_peitz.jl")      # competitor: Gebken–Peitz descent on (f₋, f₊)
include("referee.jl")           # common referee at the final point of any method
include("stat_tests.jl")        # s10: random first-order data at Clarke-critical points
include("spurious.jl")          # s35: problems with a known spurious Clarke-critical point
include("experiments.jl")       # run harness of the scripts: methods, identity, run and record
include("outcomes.jl")          # the outcome tables shared by the benchmark summaries

# === Exports ===
export
    # Types
    SolverResult, IterRecord, make_result,
    # Logging
    TeeIO, setup_logging, teardown_logging,
    # Experiment database
    open_db, make_config_hash, ensure_config!, is_done, insert_result!,
    insert_history!, record_run!, export_results_csv, print_summary, insert_referee!,
    export_referee_csv, export_checkpoints_csv, attainment,
    # Problems
    IntervalCoefficientProblem, midpoint, radius, endpoints, model_data,
    get_problem, list_problems,
    # Data
    PairwiseData, npairs, read_sushi_orders, top_items, pairwise_counts, sushi_pairs,
    read_nist_cvd,
    # Ranking application
    clopper_pearson, probability_intervals, incidence, problem_hash, ranking_problem,
    ranking_curvature_bound,
    # Response-surface application
    quadratic_terms, design_matrix, ols_fit, coefficient_intervals, response_surface_hash,
    response_surface_problem, response_surface_bound, response_surface_mu,
    response_surface_spectral_bound, nist_response_surface,
    # Synthetic problems
    SYNTHETIC_VERSION, synthetic_problem, SYNTH_PAIRS_VERSION, synthetic_pairs,
    SYNTH_RS_VERSION, synthetic_response_surface,
    # Stationarity
    PointData, LPTestResult, near_active, point_data, collinear_eta, lp_value, lp_test,
    rho_plus, rho_minus, clarke_residual, nonstat_value, sign_cell_reference,
    # Method
    RADIUS_REPAIR_VERSION, RADIUS_REPAIR_DEFAULTS, RRCounters, radius_repair, stop_test,
    lp_step, lp_repair, trial_pair,
    # Competitors
    PROX_LINEAR_VERSION, PROX_LINEAR_DEFAULTS, prox_linear, prox_linear_step,
    GH_STEEPEST_VERSION, GH_STEEPEST_DEFAULTS, gh_steepest_descent,
    SIGN_CELL_VERSION, SIGN_CELL_DEFAULTS, sign_cell_descent,
    GEBKEN_PEITZ_VERSION, GEBKEN_PEITZ_DEFAULTS, gebken_peitz_descent,
    # Referee
    REFEREE_VERSION, REFEREE_DEFAULTS, RefereeLevel, RefereeReport, referee,
    CHECKPOINT_LEVELS, CheckpointRow, checkpoint_iterates, checkpoints,
    # The test of stationarity on random first-order data (s10)
    STAT_TESTS_VERSION, STAT_TIE, clarke_critical_data, stat_test, stat_test_done,
    fuzzy_tri_decide,
    insert_stat_tests!,
    export_stat_tests_csv,
    # Problems with a spurious Clarke-critical point (s35)
    SPURIOUS_VERSION, spurious_problem, spurious_dependent_problem, spurious_starts,
    # The paths of the illustrations (s20)
    insert_paths!, paths_done, export_paths_csv,
    # The generated instances (s30)
    record_instance!, export_instance_runs_csv, export_instance_referee_csv,
    # Experiment harness
    EXPERIMENTS_VERSION, PROTOCOL_VERSION, MethodSpec, method_specs, with_params,
    config_identity, run_method,
    start_fingerprint, is_complete, run_and_record!, warmup!,
    # The outcome tables of the benchmarks (s30, s35, s40, s50)
    RISE_TOL, final_residual, rose, unassessed, outcome_table

end # module
