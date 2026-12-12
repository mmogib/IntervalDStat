# outcomes.jl — the outcome tables shared by the benchmark summaries (s30, s35, s40, s50)
#
# One definition of each outcome for every benchmark, read from the stored runs:
#   - the common check at the final point at the activity level ε = 10⁻⁶, and the residual there;
#   - the rises of f₋ and f₊ along the run, above one relative threshold;
#   - the first observed time at which the residual along the run is at most 10⁻⁴, 10⁻⁶ and 10⁻⁸;
#   - the termination flags of each method against the residual of the final point.

const RISE_TOL = 1e-9                         # a rise counts above RISE_TOL·(1 + |f(x⁰)|)
const ATTAIN_LEVELS = (1e-4, 1e-6, 1e-8)
const _OUT_EPS = 1e-6                         # the activity level of the table

"""
    final_residual(x) -> Union{Float64,Missing}

The final residual of a row `x` of the table `referee`: min(ρ₋, ρ₊)/scale, with ρ₊ only when its
QP ended `ok`. `missing` for `x = nothing`, or when neither is available.
"""
function final_residual(x)
    x === nothing && return missing
    v = Float64[]
    !ismissing(x.rho_minus) && isfinite(x.rho_minus) && push!(v, x.rho_minus)
    isequal(x.rho_plus_status, "ok") && !ismissing(x.rho_plus) && isfinite(x.rho_plus) &&
        push!(v, x.rho_plus)
    return isempty(v) ? missing : minimum(v)
end

"""
    rose(Δ, f0) -> Bool

Whether the rise `Δ` of an endpoint counts: it is stored, finite and above `RISE_TOL`·(1 + |f0|),
with `f0` the endpoint at the start.
"""
rose(Δ, f0) = !ismissing(Δ) && isfinite(Δ) && Δ > RISE_TOL * (1 + abs(f0))

"""
    unassessed(x) -> Bool

Whether the common check gives no verdict in the row `x` of the table `referee`: there is no row,
or it does not pass and the solve for ρ₊ did not end `ok`. Such a point is neither a pass nor a
rejection.
"""
unassessed(x) = x === nothing || (!isequal(x.passed, 1) && !isequal(x.rho_plus_status, "ok"))

# The band of a residual in the flag table: 1–3 for at most 10⁻⁸, 10⁻⁶, 10⁻⁴, 4 above, 5 missing.
_band(v) = ismissing(v) ? 5 : v <= 1e-8 ? 1 : v <= 1e-6 ? 2 : v <= 1e-4 ? 3 : 4

const _OUT_ROW = Printf.Format("  %-26s %-23s %4s %4s %4s %4s %4s %4s %5s %8s %5s %8s " *
                               "%4s %8s %4s %8s %4s %8s\n")
const _FLAG_ROW = Printf.Format("  %-23s %-18s %5s | %5s %5s %5s %5s %5s | %5s %5s %5s %5s %5s\n")

"""
    outcome_table(db, io, rows) -> NamedTuple

Print the outcome tables of the stored runs. `rows` is a vector of named tuples
`(label, method, runs)`, one printed row each, with `runs` a vector of
`(hash, problem, init, x0, B)`. A run that is not stored, or is stored with another B or start, is
left out. A run that threw counts in N and in the flag table only. Returns the rows as printed
numbers, `(table, flags)`, for tests.
"""
function outcome_table(db, io::IO, rows)
    key = "WHERE config_hash=? AND problem=? AND dimension=? AND init_point=?"
    med(v) = isempty(v) ? missing : median(v)
    fmt(v, f) = ismissing(v) ? "—" : Printf.format(Printf.Format(f), v)
    table, flags, order = [], Dict{Tuple{String,String},Matrix{Int}}(), Tuple{String,String}[]
    println(io, "\n  Outcomes at the level ε = 1e-6")
    Printf.format(io, _OUT_ROW, "setting", "method", "N", "ref6", "unas", "r-4", "r-6", "r-8",
                  "rise-", "max-", "rise+", "max+", "a-4", "t-4", "a-6", "t-6", "a-8", "t-8")
    for row in rows
        N = ref6 = unas = 0
        res = Union{Float64,Missing}[]
        lo, up = Tuple{Bool,Float64}[], Tuple{Bool,Float64}[]
        times = [Float64[] for _ in ATTAIN_LEVELS]
        for u in row.runs
            k = (u.hash, u.problem.name, u.problem.n, u.init)
            r, f = _in_transaction(db) do
                (DBInterface.execute(db, "SELECT flag, B, x0_hash FROM results $key", k) |>
                 DataFrame,
                 DBInterface.execute(db, "SELECT eps, passed, rho_minus, rho_plus, " *
                                         "rho_plus_status, rise_lower_step, rise_upper_step " *
                                         "FROM referee $key", k) |> DataFrame)
            end
            (nrow(r) == 1 && isequal(r.B[1], u.B) &&
             isequal(r.x0_hash[1], start_fingerprint(u.x0))) || continue
            N += 1
            at(ε) = (i = findfirst(==(ε), f.eps); i === nothing ? nothing : f[i, :])
            threw = isequal(r.flag[1], "error")
            x0, x6 = threw ? (nothing, nothing) : (at(0.0), at(_OUT_EPS))
            fk = (row.method, String(r.flag[1]))
            haskey(flags, fk) || (push!(order, fk); flags[fk] = zeros(Int, 2, 5))
            flags[fk][1, _band(final_residual(x0))] += 1
            flags[fk][2, _band(final_residual(x6))] += 1
            threw && continue
            push!(res, final_residual(x6))
            x6 !== nothing && isequal(x6.passed, 1) && (ref6 += 1)
            unassessed(x6) && (unas += 1)
            if x6 !== nothing
                fl, fu = endpoints(u.problem, u.x0)
                for (v, Δ, f0) in ((lo, x6.rise_lower_step, fl), (up, x6.rise_upper_step, fu))
                    (ismissing(Δ) || !isfinite(Δ)) || push!(v, (rose(Δ, f0), Float64(Δ)))
                end
            end
            for (j, level) in enumerate(ATTAIN_LEVELS)
                t = attainment(db, k..., level)
                ismissing(t) || push!(times[j], t)
            end
        end
        N == 0 && continue
        below = [count(v -> !ismissing(v) && v <= t, res) for t in ATTAIN_LEVELS]
        big(v) = isempty(v) ? missing : maximum(last, v)
        out = (label = row.label, method = row.method, N = N, ref6 = ref6, unassessed = unas,
               below = below, rise_lower = count(first, lo), max_lower = big(lo),
               rise_upper = count(first, up), max_upper = big(up), attained = length.(times),
               attain_time = med.(times))
        push!(table, out)
        at_cols = vcat([[string(out.attained[j]), fmt(out.attain_time[j], "%.3g")]
                        for j in eachindex(times)]...)
        Printf.format(io, _OUT_ROW, out.label, out.method, string(N), string(ref6), string(unas),
                      string.(below)..., string(out.rise_lower), fmt(out.max_lower, "%.1e"),
                      string(out.rise_upper), fmt(out.max_upper, "%.1e"), at_cols...)
    end
    println(io, "\n  Termination flags against the residual of the final point")
    bands = ("≤1e-8", "≤1e-6", "≤1e-4", "above", "none")
    Printf.format(io, _FLAG_ROW, "method", "flag", "runs", bands..., bands...)
    for fk in sort!(order)
        M = flags[fk]
        Printf.format(io, _FLAG_ROW, fk..., string(sum(M[1, :])), string.(M[1, :])...,
                      string.(M[2, :])...)
    end
    println(io, "\n  ref6: the common check passes the final point at ε = 1e-6. unas: it gives no ",
            "verdict there. r-4, r-6, r-8: the residual there, min(ρ₋, ρ₊)/scale, is at most ",
            "1e-4, 1e-6, 1e-8. rise-, rise+: f₋, f₊ rose at some step by more than ",
            "$(RISE_TOL)·(1 + |f(x⁰)|); max-, max+: the largest raw rise. a-4, a-6, a-8: the runs ",
            "with a checkpoint whose residual is at most that level, at ε = 0 or 1e-6; t-4, t-6, ",
            "t-8: the median time of the first one, over those runs. Flag table: the residual at ",
            "ε = 0 on the left, at ε = 1e-6 on the right, each run in one band; none: not ",
            "available. A run that threw counts in N and in the flag table only.")
    return (table = table, flags = flags)
end
