# data.jl — Parsers for the third-party data in jcode/data/
#
# Sources, terms and download steps are in data/README.md. Nothing here downloads or writes data;
# every function only reads the files placed there.

const DATA_ROOT = joinpath(JCODE_ROOT, "data")

# ============================================================================
# SUSHI preference data (Kamishima)
# ============================================================================

const SUSHI_DIR = joinpath(DATA_ROOT, "sushi", "sushi3-2016")

"""
    PairwiseData

Pairwise-comparison counts over `N` objects, one entry per observed pair. Pair `e` joins objects
`i[e] < j[e]`. It was compared `n[e] > 0` times, and `wins[e]` of those comparisons went to
`i[e]`. `items[k]` is the source's item ID (0-based, as in the SUSHI readme) of object `k`.
"""
struct PairwiseData
    name::String
    N::Int
    i::Vector{Int}
    j::Vector{Int}
    n::Vector{Int}
    wins::Vector{Int}
    items::Vector{Int}
end

npairs(d::PairwiseData) = length(d.n)

"""
    read_sushi_orders(set::Symbol; dir = SUSHI_DIR) -> (N, orders)

Read `sushi3a.5000.10.order` (`set = :a`, 10 items, each respondent ranks all 10) or
`sushi3b.5000.10.order` (`set = :b`, 100 items, each respondent ranks 10 of them). Returns the
number of items `N` from the header line, and one order per respondent as 1-based item indices,
most preferred first. Line format (README-en.txt): `0 <length> <1st item ID> ... <last item ID>`.
"""
function read_sushi_orders(set::Symbol; dir::AbstractString = SUSHI_DIR)
    set in (:a, :b) || throw(ArgumentError("set must be :a or :b"))
    path = joinpath(dir, "sushi3$(set).5000.10.order")
    isfile(path) || error("missing $path; see data/README.md")
    lines = readlines(path)
    N = parse(Int, first(split(lines[1])))
    orders = Vector{Vector{Int}}(undef, length(lines) - 1)
    for t in 2:length(lines)
        f = parse.(Int, split(lines[t]))
        (length(f) >= 2 && length(f) == f[2] + 2) ||
            error("malformed order on line $t of $path")
        o = f[3:end] .+ 1
        (all(1 .<= o .<= N) && allunique(o)) || error("bad item IDs on line $t of $path")
        orders[t - 1] = o
    end
    return N, orders
end

"""
    top_items(orders, N, M) -> Vector{Int}

The `M` items that appear in the most orders, in increasing index order. Ties in the number of
appearances are broken by the smaller index.
"""
function top_items(orders::AbstractVector{<:AbstractVector{Int}}, N::Int, M::Int)
    1 <= M <= N || throw(ArgumentError("need 1 ≤ M ≤ N"))
    cnt = zeros(Int, N)
    for o in orders, it in o
        cnt[it] += 1
    end
    ord = sortperm(1:N; by = k -> (-cnt[k], k))
    return sort(ord[1:M])
end

"""
    pairwise_counts(orders, N; respondents, items, name) -> PairwiseData

Count, for every pair of `items`, how often each was ranked above the other by the given
`respondents` (indices into `orders`). An order restricted to `items` keeps its relative order, so
each respondent contributes one comparison for every pair of selected items it ranked. Objects are
renumbered 1, …, length(items) in the order of `items`. Pairs never compared are left out.
"""
function pairwise_counts(orders::AbstractVector{<:AbstractVector{Int}}, N::Int;
                         respondents = eachindex(orders),
                         items::AbstractVector{Int} = 1:N,
                         name::AbstractString = "")
    allunique(items) && all(1 .<= items .<= N) || throw(ArgumentError("bad item list"))
    pos = zeros(Int, N)
    for (k, it) in enumerate(items)
        pos[it] = k
    end
    M = length(items)
    beat = zeros(Int, M, M)            # beat[a, b] = times a was ranked above b
    for t in respondents
        o = [pos[it] for it in orders[t] if pos[it] > 0]
        for p in 1:length(o) - 1, q in p + 1:length(o)
            beat[o[p], o[q]] += 1
        end
    end
    I, J, n, w = Int[], Int[], Int[], Int[]
    for a in 1:M - 1, b in a + 1:M
        tot = beat[a, b] + beat[b, a]
        tot > 0 || continue
        push!(I, a); push!(J, b); push!(n, tot); push!(w, beat[a, b])
    end
    return PairwiseData(String(name), M, I, J, n, w, collect(items) .- 1)
end

"""
    sushi_pairs(set; respondents = nothing, top = nothing) -> PairwiseData

Pairwise counts from SUSHI set `:a` or `:b`, optionally from a subset of respondents and restricted
to the `top` most frequently ranked items.
"""
function sushi_pairs(set::Symbol; respondents = nothing, top = nothing,
                     dir::AbstractString = SUSHI_DIR)
    N, orders = read_sushi_orders(set; dir = dir)
    resp = respondents === nothing ? eachindex(orders) : respondents
    items = top === nothing ? (1:N) : top_items(orders[resp], N, top)
    # The tag records the respondents by count and by a short hash of their indices.
    tag = "sushi3$(set)" * (top === nothing ? "" : "_top$(top)") *
          (respondents === nothing ? "" :
           "_T$(length(resp))_" * bytes2hex(sha256(join(resp, ",")))[1:6])
    return pairwise_counts(orders, N; respondents = resp, items = items, name = tag)
end

# ============================================================================
# NIST/SEMATECH e-Handbook, Section 5.4.7.3: CVD tungsten deposition experiment
# ============================================================================

"""
    read_nist_cvd(; path) -> NamedTuple

Read `IMPROVE-5_4_7_3.DAT`: 25 header lines, then one row per run with the columns Run, Pressure,
H2/WF6, Uniformity, Stress, coded Pressure, coded H2/WF6. Returns
`(run, pressure, ratio, uniformity, stress, z)` with `z` the runs × 2 matrix of coded levels.
"""
function read_nist_cvd(; path::AbstractString = joinpath(DATA_ROOT, "nist", "IMPROVE-5_4_7_3.DAT"))
    isfile(path) || error("missing $path; see data/README.md")
    lines = readlines(path)
    length(lines) > 25 || error("$path is shorter than its 25-line header")
    rows = Vector{Vector{Float64}}()
    for t in 26:length(lines)
        s = strip(lines[t])
        isempty(s) && continue
        v = tryparse.(Float64, split(s))
        (length(v) == 7 && !any(isnothing, v)) || error("malformed row on line $t of $path")
        push!(rows, Float64.(v))
    end
    X = reduce(vcat, permutedims.(rows))
    return (run = Int.(X[:, 1]), pressure = X[:, 2], ratio = X[:, 3],
            uniformity = X[:, 4], stress = X[:, 5], z = X[:, 6:7])
end
