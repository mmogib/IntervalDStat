# experiments.jl — the run harness shared by the experiment scripts
#
# The comparison of the numerical experiments (Section 6.1):
# radius repair and five competitors, each with its own stopping rule, from
# the same starts, on the same data, under the same budget. After every run the common referee
# judges the final point (referee.jl). The scripts build the instances and the starts. This file
# runs one method from one start, and writes the result, its history and the referee rows.
#
# A method is a `MethodSpec`: its name, version, parameters and eps, whether it takes the problem
# constant B, and its driver. `method_specs()` gives the six methods with their defaults, and
# `with_params` gives a variant, for the sensitivity runs. A changed parameter is
# brought to the type of its default, so that equal values give one hash. The parameters may not
# use the keys that the harness passes or hashes itself.
#
# Identity in the database. A run is keyed by (config_hash, problem, dimension, init_point):
#   - config_hash covers the protocol version, the method name, its version, its parameters,
#     whether it takes B (`needs_B`), eps, maxiter, the time limit and `B_rule`, the label of the
#     rule that gave B
#     (for example "generator" or "kappa_half");
#   - problem is the instance name. The names of generated and application instances end with a
#     fingerprint of their data. The registry problems are fixed by their names;
#   - init_point is the label of the start, which the script maps to a point.
# The text that config_hash hashes determines the configuration. The parameter
# values are Bool, Int, finite Float64, a tuple of finite Float64 or `nothing`, whose texts show
# both kind and value. The keys are identifiers, and the method name, the version and the B rule
# use only letters, digits and `_ . + -`. So no part of the text contains `|` or `=`.
# `ensure_config!` refuses a hash stored with another text. Other values are refused by
# `MethodSpec`. The name and the version stand for the driver: a spec with
# another driver needs another name or version. A hand-built spec is identified by its values as
# given: only `with_params` brings them to the driver's form.
# The result row also stores B, a fingerprint of the start (`start_fingerprint`), the error
# message and the harness version. A run whose key is recorded with another B or another start is
# refused unless forced, since a label used for two inputs is an error of the script. So each
# method configuration keeps one hash, and the tables group by it.
#
# Every run is tracked (track = true), since the referee needs the history for the rises of f₋.
# B, κ and the length of x0 are checked before the run, so a caller's error costs no run and
# writes nothing. The stored B and start are checked before the run, in one read transaction with
# the check that the run is complete, and again in the write. The result, its
# history and its referee rows are written in one transaction, opened with BEGIN
# IMMEDIATE, which holds the write lock from its first read. So callers that overlap on one
# database cannot attach a report to the result of another run, nor replace a run with other
# inputs unless forced. The outcomes of `run_and_record!`:
#   - :done: the run returned, and the result, the history and the referee rows are written;
#   - :error: the driver threw. The run is recorded at the start with the flag :error, the error
#     message, the elapsed time and the endpoints there, and the referee judges the start. It
#     counts as done, so it runs again only when forced;
#   - :referee_error: the referee threw. The run is recorded with the message and without referee
#     rows, so it is not complete and runs again on resume;
#   - :skipped: the run is complete and `force` is false.
# An InterruptException is not caught. A run is complete when its result row is present and its
# referee rows are one per level of `REFEREE_DEFAULTS.eps_list`, from `REFEREE_VERSION`, with the
# requested κ and the requested referee time limits, and its checkpoint rows are all there (the
# result row stores their number). Otherwise it runs again,
# since the final point is not stored. A referee that ran out of time has still finished its
# budgeted attempt: the run is complete, and its rows say `referee_complete = 0`. Running it again
# with the same limits would repeat the same work, so a script that wants more raises the limits.
# The evaluation counts of an :error row are not measured, and are 0.

const EXPERIMENTS_VERSION = "2.1.1"     # 2.1.1: the planted point is recognized by its
                                        # fingerprint. 2.1.0: a run stored with another planted
                                        # point is not complete.
                                        # 2.0.0: `PROTOCOL_VERSION`, the checkpoints, the planted
                                        # point and the weighted sum.
                                        # 1.5.0: the methods, the referee and the harness measure
                                        # durations with `time_ns()`. 1.4.0: referee time
                                        # limits.
const _WARMUP_REFEREE_TIME = 10.0       # the referee's limit per call in the warm-up, in seconds

# The version of what is measured for a run besides the method itself: the referee at the final
# point, the checkpoints along the run, and the columns stored. It is part of the configuration
# hash, so a run measured by another protocol is another run.
const PROTOCOL_VERSION = "2.0"

# The keys that the harness passes or hashes itself. The parameters of a method may not use them.
const _HARNESS_KEYS = (:B, :eps, :maxiter, :time_limit, :track, :B_rule, :needs_B, :protocol)

# A label that enters the hash text: the method name, its version or the B rule.
_label_ok(s::AbstractString) =
    !isempty(s) && all(c -> isascii(c) && (isletter(c) || isdigit(c) || c in "_.+-"), s)

# The parameter values whose hash text shows both kind and value, and which the configs
# table can store as JSON, with −0.0 turned into 0.0.
_param_ok(v) = v isa Bool || v isa Int || (v isa Float64 && isfinite(v)) || v === nothing ||
               (v isa Tuple{Vararg{Float64}} && all(isfinite, v))
_param_norm(v::Float64) = v + 0.0
_param_norm(v::Tuple{Vararg{Float64}}) = map(x -> x + 0.0, v)
_param_norm(v) = v

"""
    MethodSpec(name, version, params, eps, needs_B, solve)

A method of the comparison. `params` is the NamedTuple that is both hashed and passed to `solve`.
Its keys are identifiers other than `B`, `eps`, `maxiter`, `time_limit`, `track`, `B_rule`,
`protocol` and
`needs_B`, which the harness passes or hashes itself. Its values are Bool, Int, finite Float64, a
tuple of finite Float64 or `nothing`, with −0.0 stored as 0.0. `name` and `version` use only
letters, digits and `_ . + -`, and they stand for `solve`: a spec with another driver needs
another name or version. So the hash text determines the spec. `eps` is the method's own stopping
tolerance, finite and at least 0, stored as Float64 (−0.0 becomes 0.0). With `needs_B`, `solve`
also gets the keyword `B`.
`solve(p, x0; [B], params..., eps, maxiter, time_limit, track)` returns a `SolverResult`.
"""
struct MethodSpec
    name::String
    version::String
    params::NamedTuple
    eps::Float64
    needs_B::Bool
    solve::Function

    function MethodSpec(name::AbstractString, version::AbstractString, params::NamedTuple,
                        eps::Real, needs_B::Bool, solve::Function)
        (_label_ok(name) && _label_ok(version)) || throw(ArgumentError(
            "name and version need letters, digits and _ . + - only: $(repr(name)), " *
            "$(repr(version))"))
        bad = [k for k in keys(params) if k in _HARNESS_KEYS]
        isempty(bad) || throw(ArgumentError(
            "the parameters of $name use the harness keys $(join(bad, ", "))"))
        for (k, v) in pairs(params)
            Base.isidentifier(k) || throw(ArgumentError("parameter name $(repr(k)) of $name " *
                                                        "is not an identifier"))
            _param_ok(v) || throw(ArgumentError("parameter `$k` of $name needs Bool, Int, " *
                "finite Float64, a tuple of finite Float64 or nothing, not $(repr(v))"))
        end
        ϵ = Float64(eps) + 0.0
        (ϵ >= 0 && isfinite(ϵ)) || throw(ArgumentError("need finite eps ≥ 0"))
        return new(String(name), String(version), map(_param_norm, params), ϵ, needs_B, solve)
    end
end

"""
    method_specs() -> Vector{MethodSpec}

The six methods with their defaults, in the order of the tables: radius repair (`eps` 10⁻⁸),
prox-linear on f₊ (γ = 1, `eps` 10⁻⁸), the weighted sum (prox-linear on m + w/2 = (f₋ + 3f₊)/4,
`eps` 10⁻⁸), Mondal–Ghosh gH steepest descent (`eps` 10⁻⁸), sign-cell
enumeration (`eps` 10⁻⁸), and Gebken–Peitz descent (Algorithm 4, `eps` 10⁻³). Each `eps` is the
default of its driver, so each method keeps its own stopping rule.
"""
method_specs() = [
    MethodSpec("radius_repair", RADIUS_REPAIR_VERSION, RADIUS_REPAIR_DEFAULTS, 1e-8, true,
               radius_repair),
    MethodSpec("prox_linear", PROX_LINEAR_VERSION, PROX_LINEAR_DEFAULTS, 1e-8, true,
               prox_linear),
    MethodSpec("weighted_sum", PROX_LINEAR_VERSION, merge(PROX_LINEAR_DEFAULTS, (gamma = 0.5,)),
               1e-8, true, prox_linear),
    MethodSpec("gh_steepest", GH_STEEPEST_VERSION, GH_STEEPEST_DEFAULTS, 1e-8, false,
               gh_steepest_descent),
    MethodSpec("sign_cell", SIGN_CELL_VERSION, SIGN_CELL_DEFAULTS, 1e-8, true,
               sign_cell_descent),
    MethodSpec("gebken_peitz", GEBKEN_PEITZ_VERSION, GEBKEN_PEITZ_DEFAULTS, 1e-3, false,
               gebken_peitz_descent),
]

# A changed parameter in the form of its default: Float64 for a Float64 default (−0.0 becomes
# 0.0), Int for an Int default, Bool for a Bool default, a tuple of Float64 for a tuple default
# (from a tuple or a vector), and `nothing` or Float64 for a default `nothing`. A value of
# another kind is refused. The driver still checks the domain.
function _normal_value(k::Symbol, d, v)
    bad() = throw(ArgumentError("parameter `$k` needs a value of the kind of its default " *
                                "$(repr(d)), not $(repr(v))"))
    isnum(x) = x isa Real && !(x isa Bool)
    if d isa Bool
        v isa Bool || bad()
        return v
    elseif d isa Integer
        (v isa Integer && !(v isa Bool) && typemin(Int) <= v <= typemax(Int)) || bad()
        return Int(v)
    elseif d isa AbstractFloat
        isnum(v) || bad()
        return Float64(v) + 0.0
    elseif d isa Tuple
        (v isa Union{Tuple,AbstractVector} && all(isnum, v)) || bad()
        return Tuple(Float64(x) + 0.0 for x in v)
    elseif d === nothing
        v === nothing && return nothing
        isnum(v) || bad()
        return Float64(v) + 0.0
    end
    return bad()
end

"""
    with_params(spec; eps = spec.eps, kw...) -> MethodSpec

A variant of `spec` with some parameters, or its `eps`, changed. Only existing parameters can be
changed, so a misspelled name is refused here rather than by the driver. Each new value is
brought to the type of its default (`gamma = 1` gives 1.0, a vector of radii gives a tuple of
Float64), and a value of another kind, or one that is not finite, is refused.
"""
function with_params(spec::MethodSpec; eps::Real = spec.eps, kw...)
    changed = Pair{Symbol,Any}[]
    for (k, v) in pairs(kw)
        haskey(spec.params, k) || throw(ArgumentError("$(spec.name) has no parameter `$k`"))
        push!(changed, k => _normal_value(k, getfield(spec.params, k), v))
    end
    return MethodSpec(spec.name, spec.version, merge(spec.params, (; changed...)), eps,
                      spec.needs_B, spec.solve)
end

"""
    config_identity(spec; maxiter, time_limit, B_rule) -> (hash, input, params)

The configuration hash of a run of `spec`, from `make_config_hash`, with `needs_B`, the time
limit (as Float64, finite and positive), the B rule and `PROTOCOL_VERSION` added to the hashed
parameters.
`params` is the NamedTuple that was hashed. `B_rule` uses only letters, digits and
`_ . + -`.
"""
function config_identity(spec::MethodSpec; maxiter::Int, time_limit::Real, B_rule::String)
    _label_ok(B_rule) ||
        throw(ArgumentError("B_rule needs letters, digits and _ . + - only: $(repr(B_rule))"))
    maxiter >= 0 || throw(ArgumentError("need maxiter ≥ 0"))
    tl = Float64(time_limit)
    0 < tl < Inf || throw(ArgumentError("need a finite time_limit > 0"))
    hp = merge(spec.params, (needs_B = spec.needs_B, time_limit = tl, B_rule = B_rule,
                             protocol = PROTOCOL_VERSION))
    h, input = make_config_hash(spec.name, spec.version, hp, spec.eps, maxiter)
    return (hash = h, input = input, params = hp)
end

"""
    start_fingerprint(x0) -> String

A 12-character fingerprint of the coordinates of a start, after conversion to Float64 (−0.0
becomes 0.0). Two different starts share it only by a hash collision.
"""
start_fingerprint(x0::AbstractVector) =
    bytes2hex(sha256(collect(reinterpret(UInt8, Float64[Float64(v) + 0.0 for v in x0]))))[1:12]

"""
    run_method(spec, p, x0; B, maxiter, time_limit) -> SolverResult

One tracked run of `spec` on `p` from `x0`. `B` is passed only to the methods that take it.
"""
function run_method(spec::MethodSpec, p::IntervalCoefficientProblem, x0::AbstractVector;
                    B::Real, maxiter::Int, time_limit::Real)
    kwB = spec.needs_B ? (B = B,) : NamedTuple()
    return spec.solve(p, x0; kwB..., spec.params..., eps = spec.eps, maxiter = maxiter,
                      time_limit = time_limit, track = true)
end

# The settings that the referee refuses, checked before the run, and the referee time limits,
# which the harness needs finite and positive. Returns B as Float64.
function _check_inputs(p::IntervalCoefficientProblem, x0::AbstractVector, B::Real, kappa,
                       ref_time::Real, ref_solve::Real)
    Bf = Float64(B)
    (Bf > 0 && isfinite(Bf)) || throw(ArgumentError("need finite B > 0 in Float64"))
    if kappa !== nothing
        κf = Float64(kappa)
        (κf > 0 && isfinite(κf)) || throw(ArgumentError("need finite κ > 0 in Float64"))
    end
    for (name, v) in (("referee_time_limit", ref_time), ("referee_solve_limit", ref_solve))
        vf = Float64(v)
        (vf > 0 && isfinite(vf)) || throw(ArgumentError("need finite $name > 0 in Float64"))
    end
    length(x0) == p.n || throw(DimensionMismatch("x0 must have length n = $(p.n)"))
    return Bf
end

# The B and the start fingerprint stored with a run, or `nothing` when it has no result row.
function _stored_inputs(db, hash::String, problem::String, dim::Int, init::String)
    r = DBInterface.execute(db, """
        SELECT B, x0_hash FROM results
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (hash, problem, dim, init)) |> DataFrame
    return nrow(r) == 0 ? nothing : (B = r.B[1], x0_hash = r.x0_hash[1])
end

# Refuses a run whose key is recorded with another B or another start.
function _check_stored(db, spec::MethodSpec, hash::String, p::IntervalCoefficientProblem,
                       init::String, Bf::Float64, xh::String)
    prev = _stored_inputs(db, hash, p.name, p.n, init)
    (prev === nothing || (isequal(prev.B, Bf) && isequal(prev.x0_hash, xh))) && return nothing
    throw(ArgumentError("$(spec.name) on $(p.name) from `$init` is recorded with another B " *
                        "or another start: give the start a new label, or force the run"))
end

# Whether the referee rows of a run are those that `run_and_record!` writes now: one per level of
# REFEREE_DEFAULTS.eps_list, from REFEREE_VERSION, with the κ requested (NULL for none) and the
# referee time limits requested, as Float64.
function _referee_matches(db, hash::String, problem::String, dim::Int, init::String, kappa,
                          ref_time::Real, ref_solve::Real)
    r = DBInterface.execute(db, """
        SELECT eps, referee_version, kappa, referee_time_limit, referee_solve_limit FROM referee
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (hash, problem, dim, init)) |> DataFrame
    want = sort!(Float64[Float64(ε) + 0.0 for ε in REFEREE_DEFAULTS.eps_list])
    nrow(r) == length(want) || return false
    κ = kappa === nothing ? missing : Float64(kappa)
    tl, sl = Float64(ref_time) + 0.0, Float64(ref_solve)
    return sort!(Float64.(r.eps)) == want && all(==(REFEREE_VERSION), r.referee_version) &&
           all(v -> isequal(v, κ), r.kappa) && all(v -> isequal(v, tl), r.referee_time_limit) &&
           all(v -> isequal(v, sl), r.referee_solve_limit)
end

# Whether the checkpoint rows of a run are all present: as many as its result row says.
function _checkpoints_present(db, hash::String, problem::String, dim::Int, init::String)
    key = (hash, problem, dim, init)
    r = DBInterface.execute(db, """
        SELECT n_checkpoints FROM results
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, key) |> DataFrame
    (nrow(r) == 1 && !ismissing(r.n_checkpoints[1])) || return false
    c = DBInterface.execute(db, """
        SELECT COUNT(*) AS c FROM checkpoints
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, key) |> DataFrame
    return c.c[1] == r.n_checkpoints[1]
end

# The values stored for a planted point x*: the distances ‖x⁰ − x*‖, ‖x̂ − x*‖ and the least one
# along the tracked run, the endpoints at x*, and the fingerprint of x*.
function _plant_values(p, x0, res::SolverResult, xstar)
    xs = Vector{Float64}(xstar)
    dist(x) = norm(x .- xs)
    d0, d1 = dist(Vector{Float64}(x0)), dist(res.x)
    dmin = minimum(h -> dist(h.x), res.history; init = min(d0, d1))
    fl, fu = endpoints(p, xs)
    return (dist_start = d0, dist_final = d1, dist_min = dmin, f_lower_star = fl,
            f_upper_star = fu, xstar_hash = start_fingerprint(xs))
end

# Whether a run is stored with the planted point `xstar`, by its fingerprint. Nothing is checked
# when no planted point is requested.
function _plant_matches(db, hash::String, problem::String, dim::Int, init::String, xstar)
    xstar === nothing && return true
    r = DBInterface.execute(db, """
        SELECT xstar_hash FROM results
        WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?
    """, (hash, problem, dim, init)) |> DataFrame
    return nrow(r) == 1 && isequal(r.xstar_hash[1], start_fingerprint(xstar))
end

"""
    is_complete(db, config_hash, problem, dimension, init_point; kappa = nothing,
                referee_time_limit, referee_solve_limit) -> Bool

Whether the run has its result row and its referee rows: one per level of
`REFEREE_DEFAULTS.eps_list`, from `REFEREE_VERSION`, with the κ given (none for `nothing`) and
the referee time limits given (by default those of `REFEREE_DEFAULTS`). Rows from a referee that
ran out of time count, since its budgeted attempt is finished (`referee_complete` says whether
the budget sufficed).
"""
is_complete(db, hash::String, problem::String, dim::Int, init::String; kappa = nothing,
            referee_time_limit::Real = REFEREE_DEFAULTS.time_limit,
            referee_solve_limit::Real = REFEREE_DEFAULTS.solve_limit) =
    is_done(db, hash, problem, dim, init) &&
    _referee_matches(db, hash, problem, dim, init, kappa, referee_time_limit,
                     referee_solve_limit) &&
    _checkpoints_present(db, hash, problem, dim, init)

"""
    run_and_record!(db, spec, p, x0, init; B, B_rule, maxiter, time_limit, run_id,
                    kappa = nothing, force = false, xstar = nothing, referee_time_limit,
                    referee_solve_limit)
        -> (status, hash, result, report, error)

Run `spec` on `p` from `x0`, the start labelled `init`, judge the final point with `referee`, and
write the result, the history and the referee rows in one transaction (BEGIN IMMEDIATE). The
referee gets `referee_time_limit` seconds per call and `referee_solve_limit` per solve, both
finite and positive, by default those of `REFEREE_DEFAULTS`. They are not part of the method's
configuration hash: the referee rows store them. B, κ, the referee limits and the length of x0
are checked first. A run whose key is recorded with another B or another
start is refused unless `force`, both before the run, in one read transaction with the check that
the run is complete, and inside the write transaction, which then rolls back. `status` is one of:
- `:skipped`: the run is complete and `force` is false. `result` and `report` are `nothing`;
- `:done`: the run returned and everything is written;
- `:error`: the driver threw. The run is recorded at the start with the flag `:error`, the
  elapsed time and the endpoints at the start, and the referee judges the start;
- `:referee_error`: the referee or the checkpoints threw. The run is recorded without the rows
  that are missing, so it runs again
  on resume, and `report` is `nothing`.
`error` holds the messages of the driver and the referee, which are also stored (`nothing` when
neither threw). `kappa` goes to the referee, for problems whose f₊ is κ-strongly convex. `xstar`,
if given, is the planted point of the problem: the distances to it at the start, at the end and
at the closest iterate, the endpoints there and its fingerprint are stored with the result. A run
stored without a planted point, or with another one, is run again. After the referee,
the residual along the run is computed (`checkpoints`) and stored, outside the method's time.
"""
function run_and_record!(db, spec::MethodSpec, p::IntervalCoefficientProblem,
                         x0::AbstractVector, init::String; B::Real, B_rule::String,
                         maxiter::Int, time_limit::Real, run_id::String, kappa = nothing,
                         force::Bool = false, xstar = nothing,
                         referee_time_limit::Real = REFEREE_DEFAULTS.time_limit,
                         referee_solve_limit::Real = REFEREE_DEFAULTS.solve_limit)
    Bf = _check_inputs(p, x0, B, kappa, referee_time_limit, referee_solve_limit)
    xstar === nothing || length(xstar) == p.n ||
        throw(DimensionMismatch("xstar must have length n = $(p.n)"))
    xstar === nothing || all(v -> isfinite(Float64(v)), xstar) ||
        throw(ArgumentError("need a finite xstar in Float64"))
    id = config_identity(spec; maxiter = maxiter, time_limit = time_limit, B_rule = B_rule)
    xh = start_fingerprint(x0)
    ensure_config!(db, id.hash, spec.name, spec.version, id.params, spec.eps, maxiter, id.input)
    if !force
        # Both checks read one state of the database.
        complete = _in_transaction(db) do
            _check_stored(db, spec, id.hash, p, init, Bf, xh)
            is_complete(db, id.hash, p.name, p.n, init; kappa = kappa,
                        referee_time_limit = referee_time_limit,
                        referee_solve_limit = referee_solve_limit) &&
                _plant_matches(db, id.hash, p.name, p.n, init, xstar)
        end
        complete && return (status = :skipped, hash = id.hash, result = nothing,
                            report = nothing, error = nothing)
    end

    msg = nothing
    c0 = time_ns()
    res = try
        run_method(spec, p, x0; B = Bf, maxiter = maxiter, time_limit = time_limit)
    catch err
        err isa InterruptException && rethrow()
        msg = sprint(showerror, err)
        nothing
    end
    elapsed = elapsed_since(c0)
    at_start(fl, fu) = make_result(converged = false, iterations = 0, f_evals = 0,
                                   cpu_time = elapsed, x = Vector{Float64}(x0), flag = :error,
                                   f_lower = fl, f_upper = fu)
    res === nothing && (res = at_start(NaN, NaN))

    rmsg = nothing
    rep = try
        referee(p, x0, res; B = Bf, kappa = kappa, time_limit = referee_time_limit,
                solve_limit = referee_solve_limit)
    catch err
        err isa InterruptException && rethrow()
        rmsg = sprint(showerror, err)
        nothing
    end
    (msg !== nothing && rep !== nothing) && (res = at_start(rep.f_lower, rep.f_upper))

    # After the run, and outside its time: the residual along the run, and the planted point.
    cps = try
        rep === nothing ? nothing : checkpoints(p, x0, res; B = Bf,
                                                solve_limit = referee_solve_limit)
    catch err
        err isa InterruptException && rethrow()
        rmsg = "checkpoints: " * sprint(showerror, err)
        nothing
    end
    plant = xstar === nothing ? nothing : _plant_values(p, x0, res, xstar)

    parts = String[]
    msg === nothing || push!(parts, msg)
    rmsg === nothing || push!(parts, "referee: " * rmsg)
    emsg = isempty(parts) ? nothing : join(parts, " | ")
    # One unit: the inputs checked again, then the result, its history and its referee rows.
    _in_transaction(db; immediate = true) do
        force || _check_stored(db, spec, id.hash, p, init, Bf, xh)
        _write_result_rows!(db, id.hash, p.name, p.n, init, run_id, res; B = Bf, x0_hash = xh,
                            error = emsg, harness = EXPERIMENTS_VERSION,
                            protocol = PROTOCOL_VERSION, plant = plant,
                            n_checkpoints = cps === nothing ? nothing : length(cps))
        _replace_history_rows!(db, id.hash, p.name, p.n, init, res.history)
        rep === nothing || _replace_referee_rows!(db, id.hash, p.name, p.n, init, rep)
        cps === nothing || _replace_checkpoint_rows!(db, id.hash, p.name, p.n, init, cps)
    end
    status = (rep === nothing || cps === nothing) ? :referee_error :
             msg === nothing ? :done : :error
    return (status = status, hash = id.hash, result = res, report = rep, error = emsg)
end

"""
    warmup!(specs = method_specs(), instances = nothing; io = nothing) -> Int

Run every method of `specs` on every instance for at most 3 iterations and 10 s, each followed by
a referee call limited to 10 s, before the timed runs. `instances` is a
vector of named tuples `(problem, B, kappa)`, run from `problem.x0`. By default it is
`spurious_clarke_2d` with B = 1. The results are discarded and nothing is written.

This compiles only the code paths that these runs reach. A script gives one small instance of
each family that it times: dense and sparse data, affine and nonlinear callbacks. A path that a
later run reaches first is still compiled inside that timed run. A warm-up run that throws is
skipped, since the timed run records its error. Returns the number of warm-up runs that threw.

With `io`, one line per run: the method and the instance when the run starts, then the time of
the method and the time of the referee as each ends, or the error. `io` is flushed after each
part, so a run that does not end shows where it is.
"""
function warmup!(specs::Vector{MethodSpec} = method_specs(), instances = nothing; io = nothing)
    if instances === nothing
        instances = [(problem = get_problem("spurious_clarke_2d"), B = 1.0, kappa = nothing)]
    end
    say(s) = io === nothing || (print(io, s); flush(io))
    failed = 0
    for ins in instances, spec in specs
        p = ins.problem
        say(@sprintf("    %-13s %-30s ", spec.name, p.name))
        try
            t = time()
            res = run_method(spec, p, p.x0; B = ins.B, maxiter = 3, time_limit = 10.0)
            say(@sprintf("method %7.2f s, ", time() - t))
            t = time()
            referee(p, p.x0, res; B = ins.B, kappa = ins.kappa,
                    time_limit = _WARMUP_REFEREE_TIME)
            say(@sprintf("referee %7.2f s\n", time() - t))
        catch err
            err isa InterruptException && rethrow()
            failed += 1
            say("threw: " * first(sprint(showerror, err), 80) * "\n")
        end
    end
    return failed
end
