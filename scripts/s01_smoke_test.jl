# ============================================================================
# s01: Smoke test — every method and the referee on one instance of each kind
# ============================================================================
#
# A sanity check before the long experiments.
#   Part 1: the six methods of `method_specs()` run on the registry problems and on one small
#           instance of each generator and application, after a warm-up on the same instances,
#           and the referee judges every final point. A run fails on an exception, the flag
#           :error or :numerical_failure, a flag that no driver documents, or a final point or
#           endpoints that are not finite. A cap or a failed line search is the method's own
#           stop, and is noted, as is a referee that ran out of time. Convergence is not
#           required, since each method keeps its own stopping rule. The NIST and SUSHI instances
#           are skipped when their data files are missing.
#   Part 2: configuration identity. The six methods have distinct hashes, and each parameter,
#           eps, maxiter, the time limit, the B rule and the version change the hash.
#   Part 3: the database round trip in a temporary database: run and record, skip, force.
# Nothing is written to results/experiments_v2.db.
#
# Usage:  cd jcode && julia --project=. scripts/s01_smoke_test.jl [--verbose]
#   --verbose   print the referee levels of every run
#
# Output: console + results/logs/log_smoke_test_<timestamp>.txt
# ============================================================================

push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using IntervalDStat
using Dates, Printf

# One referee level, for --verbose (a Format, since @printf needs a literal on one line).
const _LEVEL_FMT = Printf.Format(
    "      ε = %-7.0e |A| = %-4d rank = %-4d ρ₋ = %-10.3e ρ₊ = %-10.3e passed = %s\n")

# The smoke verdict of one run: "ok", "note" (a cap, a failed line search or a referee that ran
# out of time) or "FAIL".
const _OK_FLAGS   = (:passed, :maxiter, :time_limit, :stagnation)
const _NOTE_FLAGS = (:trial_cap, :cell_cap, :subgradient_cap, :direction_cap, :linesearch_failed)
function smoke_verdict(res, rep, n)
    (length(res.x) == n && all(isfinite, res.x) && isfinite(rep.f_lower) &&
     isfinite(rep.f_upper)) || return "FAIL"
    res.flag in _OK_FLAGS && return rep.complete ? "ok" : "note"
    res.flag in _NOTE_FLAGS && return "note"
    return "FAIL"
end

# A changed value of one parameter, for the hash-sensitivity check.
_perturb(v::Bool) = !v
_perturb(v::Integer) = v + 1
_perturb(v::Real) = v == 0 ? 0.01 : 1.01 * v
_perturb(v::Tuple) = (_perturb(first(v)), Base.tail(v)...)
_perturb(::Nothing) = 1.0

# The instances: (label, problem, B, B_rule, kappa). B_rule names the rule that gave B.
function smoke_instances(tee)
    inst = []
    for name in ("abs_1d", "spurious_clarke_2d", "not_closed_1d")
        push!(inst, (label = name, problem = get_problem(name), B = 1.0, B_rule = "unit",
                     kappa = nothing))
    end
    sp = synthetic_problem(n = 4, K = 8, nA = 6, rank_A = 2, seed = 7)
    push!(inst, (label = "synthetic", problem = sp.problem, B = sp.B, B_rule = "generator",
                 kappa = nothing))
    d, _ = synthetic_pairs(N = 12, cluster_size = 4, seed = 3)
    push!(inst, (label = "synth_pairs", problem = ranking_problem(d; κ = 1.0),
                 B = ranking_curvature_bound(d; κ = 1.0), B_rule = "laplacian", kappa = 1.0))
    rs = synthetic_response_surface(p = 4, seed = 3)
    push!(inst, (label = "synth_rs", problem = rs.problem, B = rs.B, B_rule = "generator",
                 kappa = nothing))
    if isfile(joinpath(IntervalDStat.DATA_ROOT, "nist", "IMPROVE-5_4_7_3.DAT"))
        nr = nist_response_surface(:uniformity)
        push!(inst, (label = "nist", problem = nr.problem, B = nr.B, B_rule = "analytic",
                     kappa = nothing))
    else
        println(tee, "  NIST data missing: the NIST instance is skipped")
    end
    if isfile(joinpath(IntervalDStat.SUSHI_DIR, "sushi3a.5000.10.order"))
        da = sushi_pairs(:a)
        push!(inst, (label = "sushi_a", problem = ranking_problem(da; κ = 1.0),
                     B = ranking_curvature_bound(da; κ = 1.0), B_rule = "laplacian",
                     kappa = 1.0))
    else
        println(tee, "  SUSHI data missing: the SUSHI instance is skipped")
    end
    return inst
end

function main()
    verbose = "--verbose" in ARGS
    logpath, tee, logfile = setup_logging("smoke_test")
    println(tee, "=" ^ 78)
    println(tee, "  Smoke test — $(Dates.now())")
    println(tee, "=" ^ 78)
    all_pass = true
    specs = method_specs()
    maxiter, time_limit = 200, 30.0

    # ══════════════════════════════════════════════════════════════════════
    # PART 1: every method on every instance, judged by the referee
    # ══════════════════════════════════════════════════════════════════════
    println(tee, "\n--- Part 1: methods and referee ---")
    instances = smoke_instances(tee)
    println(tee, "  Warm-up on every instance (3 iterations and 10 s per method, ",
            "10 s per referee):")
    nw = warmup!(specs, instances; io = tee)
    println(tee, nw == 0 ? "  Warm-up done" : "  Warm-up done ($nw warm-up runs threw)")
    println(tee)
    nnote = 0
    @printf(tee, "  %-13s %-19s %-18s %5s %11s %11s %4s %4s %8s %8s %5s\n", "Method", "Instance",
            "Flag", "Iter", "f_lower", "f_upper", "Ref0", "LU", "Time(s)", "Ref(s)", "Check")
    println(tee, "  " * "-" ^ 116)
    for ins in instances, spec in specs
        p = ins.problem
        x0 = copy(p.x0)
        # The method and the instance first, so that a run that does not end shows where it is.
        @printf(tee, "  %-13s %-19s ", spec.name, ins.label)
        flush(tee)
        try
            res = run_method(spec, p, x0; B = ins.B, maxiter = maxiter, time_limit = time_limit)
            rep = referee(p, x0, res; B = ins.B, kappa = ins.kappa)
            v = smoke_verdict(res, rep, p.n)
            all_pass &= v != "FAIL"
            nnote += v == "note"
            @printf(tee, "%-18s %5d %11.4e %11.4e %4s %4s %8.3f %8.3f %5s\n",
                    string(res.flag), res.iterations, rep.f_lower, rep.f_upper,
                    rep.levels[1].passed ? "yes" : "no", rep.lu_improves ? "yes" : "no",
                    res.cpu_time, rep.time, v)
            flush(tee)
            if verbose
                for L in rep.levels
                    Printf.format(tee, _LEVEL_FMT, L.eps, L.nactive, L.rank, L.rho_minus,
                                  L.rho_plus, L.passed)
                end
            end
        catch err
            all_pass = false
            msg = sprint(showerror, err)
            @printf(tee, "ERROR: %s\n", first(msg, 120))
            flush(tee)
        end
    end
    println(tee, "  " * "-" ^ 116)
    println(tee, "  Ref0: the referee's pass at ε = 0. LU: both endpoints at most their start",
            " values, one strictly lower.")
    println(tee, "  Time: the method's time. Ref: the referee's time, limited to ",
            "$(REFEREE_DEFAULTS.time_limit) s per point and $(REFEREE_DEFAULTS.solve_limit) s ",
            "per solve.")
    println(tee, "  Check: FAIL on an error, a numerical failure, an unknown flag or a value",
            " that is not finite. note: a cap, a failed line search or a referee out of time",
            " ($nnote runs).")

    # ══════════════════════════════════════════════════════════════════════
    # PART 2: configuration identity
    # ══════════════════════════════════════════════════════════════════════
    println(tee, "\n--- Part 2: configuration identity ---")
    ident(s; mi = maxiter, tl = time_limit, rule = "unit") =
        config_identity(s; maxiter = mi, time_limit = tl, B_rule = rule).hash
    hashes = [ident(s) for s in specs]
    for (s, h) in zip(specs, hashes)
        println(tee, "  $(rpad(s.name, 14)) v$(rpad(s.version, 7)) → $h")
    end
    distinct = allunique(hashes)
    all_pass &= distinct
    println(tee, "  Distinct across methods: $(distinct ? "PASS" : "FAIL")")
    for (s, h) in zip(specs, hashes)
        changed = String[]
        for k in keys(s.params)
            v = getfield(s.params, k)
            ident(with_params(s; NamedTuple{(k,)}((_perturb(v),))...)) == h && push!(changed, "$k")
        end
        ident(with_params(s; eps = 2 * s.eps)) == h && push!(changed, "eps")
        ident(s; mi = maxiter + 1) == h && push!(changed, "maxiter")
        ident(s; tl = 2 * time_limit) == h && push!(changed, "time_limit")
        ident(s; rule = "other") == h && push!(changed, "B_rule")
        sv = MethodSpec(s.name, "99.99.99", s.params, s.eps, s.needs_B, s.solve)
        ident(sv) == h && push!(changed, "version")
        all_pass &= isempty(changed)
        println(tee, "  $(rpad(s.name, 14)) sensitivity: ",
                isempty(changed) ? "PASS" : "FAIL (unchanged by $(join(changed, ", ")))")
    end

    # ══════════════════════════════════════════════════════════════════════
    # PART 3: database round trip in a temporary database
    # ══════════════════════════════════════════════════════════════════════
    println(tee, "\n--- Part 3: database round trip ---")
    mktempdir() do dir
        db = open_db(joinpath(dir, "smoke.db"))
        try
            p = get_problem("spurious_clarke_2d")
            go(id; force = false) = run_and_record!(db, specs[1], p, p.x0, "x0"; B = 1.0,
                B_rule = "unit", maxiter = maxiter, time_limit = time_limit, run_id = id,
                force = force)
            o1, o2, o3 = go("smoke-1"), go("smoke-2"), go("smoke-3"; force = true)
            ok = o1.status == :done && o2.status == :skipped && o3.status == :done &&
                 is_complete(db, o1.hash, p.name, p.n, "x0")
            all_pass &= ok
            println(tee, "  run, skip, force: $(ok ? "PASS" : "FAIL") " *
                    "($(o1.status), $(o2.status), $(o3.status))")
        finally
            IntervalDStat.DBInterface.close!(db)
        end
    end

    println(tee, "\n" * "=" ^ 78)
    println(tee, all_pass ? "  ALL CHECKS PASSED" : "  SOME CHECKS FAILED")
    println(tee, "=" ^ 78)
    teardown_logging(tee, logpath)
    return all_pass
end

main()
