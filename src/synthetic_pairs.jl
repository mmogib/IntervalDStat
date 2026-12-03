# synthetic_pairs.jl — Synthetic pairwise-comparison data with clustered scores
#
# The scaled ranking benchmark of the numerical experiments (Section 6.4, the ranking
# application): a seeded generator with clustered scores and binomial counts scales the problem
# to N = 1000. The output is a `PairwiseData`, so `ranking_problem` and `ranking_curvature_bound`
# apply unchanged.
#
# The model. N objects fall into C = ⌈N/s⌉ clusters of size s = `cluster_size` (the last may be
# smaller), assigned by a random permutation of the objects. Cluster c has the score
#   θ_c = gap·(c − (C + 1)/2),   gap = span/(C − 1)  (gap = 0 if C = 1),
# so the cluster scores fill [−span/2, span/2] whatever N is. Every object of the
# cluster has that score, plus jitter·(2v − 1) with v uniform on [0, 1) when jitter > 0. With
# jitter = 0 the objects of a cluster are tied, so P(i beats j) = 1/2 within a cluster.
#
# The comparison graph.
#   - Every pair inside a cluster is compared. A tied cluster of size s gives s(s − 1)/2 kinks
#     whose gradients have rank s − 1, with (s − 1)(s − 2)/2 independent cycles, so the active
#     gradients are dependent.
#   - The first objects of consecutive clusters are compared, so the graph is connected.
#   - When C > 1, each object draws `degree` partners uniformly among the objects outside its
#     cluster. A pair already present is not added again, so there are at most N·degree such
#     pairs.
# The pairs are sorted by (i, j), with i < j.
#
# The counts. Pair e is compared n_e times, with n_e uniform on n_min:n_max, or drawn uniformly
# with replacement from the vector `counts` when it is given, for example the pair counts of the
# SUSHI data. Each comparison is won by i with the Bradley–Terry probability
# p_e = logistic(θ_i − θ_j), drawn as v < p_e with v uniform on [0, 1). So wins_e is
# Binomial(n_e, p_e), up to the grid of v: the success probability is p_e rounded up to a
# multiple of 2⁻⁵³.
#
# Random draws. The SplitMix64 generator of synthetic.jl, seeded by `seed`. A uniform v is the
# top 53 bits of a draw times 2⁻⁵³. The draws are fixed by the arguments. p_e and the jittered
# scores are ordinary floating-point computations, so a different `exp` could change an outcome
# only where a draw lies within rounding of p_e. The name ends with a 10-character hash of the
# data and of `SYNTH_PAIRS_VERSION`, a fingerprint: two different data sets share a name only by
# a hash collision. The version changes whenever the draws or the construction change.

const SYNTH_PAIRS_VERSION = "1.1.0"

# A uniform number on [0, 1): the top 53 bits of a draw, times 2⁻⁵³ (exact).
_randfloat!(g::_SplitMix64) = ldexp(Float64(_next!(g) >> 11), -53)

"""
    synthetic_pairs(; N, cluster_size = 5, span = 2.0, jitter = 0.0, degree = 3, n_min = 10,
                    n_max = 50, counts = nothing, seed = 1) -> (data, truth)

Pairwise-comparison data over `N` objects with clustered Bradley–Terry scores, as described at
the top of this file. `data` is a `PairwiseData` whose name ends with a hash of the data. `truth`
holds `theta` (the score of each object), `cluster` (its cluster, 1 to C, ordered by score) and
`gap` (the distance between consecutive cluster scores).

Arguments: 2 ≤ N ≤ 10000, 1 ≤ cluster_size ≤ min(N, 100), 0 ≤ span ≤ 10⁴, 0 ≤ jitter ≤ 10,
0 ≤ degree ≤ 100, 1 ≤ n_min ≤ n_max ≤ 1000, `counts` either `nothing` or a nonempty vector of
integers in 1:1000 (then n_min and n_max are not used), and 0 ≤ seed ≤ typemax(UInt64). span and
jitter are converted to Float64 first, then checked and used as converted. There are at most
N(cluster_size − 1)/2 + N·degree + N − 1 < 1.6·10⁶ pairs.
"""
function synthetic_pairs(; N::Integer, cluster_size::Integer = 5, span::Real = 2.0,
                         jitter::Real = 0.0, degree::Integer = 3, n_min::Integer = 10,
                         n_max::Integer = 50,
                         counts::Union{Nothing,AbstractVector{<:Integer}} = nothing,
                         seed::Integer = 1)
    sp, jt = Float64(span), Float64(jitter)
    2 <= N <= 10000 || throw(ArgumentError("need 2 ≤ N ≤ 10000"))
    1 <= cluster_size <= min(N, 100) ||
        throw(ArgumentError("need 1 ≤ cluster_size ≤ min(N, 100)"))
    0 <= sp <= 1e4 || throw(ArgumentError("need 0 ≤ span ≤ 10⁴"))
    0 <= jt <= 10 || throw(ArgumentError("need 0 ≤ jitter ≤ 10"))
    0 <= degree <= 100 || throw(ArgumentError("need 0 ≤ degree ≤ 100"))
    1 <= n_min <= n_max <= 1000 || throw(ArgumentError("need 1 ≤ n_min ≤ n_max ≤ 1000"))
    (counts === nothing || (!isempty(counts) && all(c -> 1 <= c <= 1000, counts))) ||
        throw(ArgumentError("need counts = nothing or a nonempty vector of integers in 1:1000"))
    0 <= seed <= typemax(UInt64) || throw(ArgumentError("need 0 ≤ seed ≤ typemax(UInt64)"))
    N, s, deg = Int(N), Int(cluster_size), Int(degree)
    pool = counts === nothing ? nothing : Int[c for c in counts]
    g = _SplitMix64(UInt64(seed))

    # Clusters: positions (c − 1)s + 1 … min(cs, N) of a random order of the objects.
    order = collect(1:N)
    for i in N:-1:2
        j = _randint!(g, 1, i)
        order[i], order[j] = order[j], order[i]
    end
    C = cld(N, s)
    first_pos(c) = (c - 1) * s + 1
    last_pos(c) = min(c * s, N)
    cluster = zeros(Int, N)
    for c in 1:C, q in first_pos(c):last_pos(c)
        cluster[order[q]] = c
    end
    gp = C > 1 ? sp / (C - 1) : 0.0
    θ = [gp * (cluster[k] - (C + 1) / 2) for k in 1:N]
    if jt > 0
        for k in 1:N
            θ[k] += jt * (2 * _randfloat!(g) - 1)
        end
    end

    # The graph: pairs (i, j) with i < j, kept in a vector in the order found, with a set for
    # membership only.
    pairs = Tuple{Int,Int}[]
    seen = Set{Tuple{Int,Int}}()
    function add!(a, b)
        e = a < b ? (a, b) : (b, a)
        e in seen && return
        push!(seen, e)
        push!(pairs, e)
    end
    for c in 1:C, q1 in first_pos(c):last_pos(c), q2 in q1+1:last_pos(c)
        add!(order[q1], order[q2])
    end
    for c in 1:C-1
        add!(order[first_pos(c)], order[first_pos(c + 1)])
    end
    if C > 1
        for k in 1:N
            c = cluster[k]
            lo, hi = first_pos(c), last_pos(c)
            outside = N - (hi - lo + 1)
            for _ in 1:deg
                t = _randint!(g, 1, outside)
                add!(k, order[t < lo ? t : t + (hi - lo + 1)])
            end
        end
    end
    sort!(pairs)

    # The counts, in the sorted order.
    K = length(pairs)
    ii, jj = first.(pairs), last.(pairs)
    n = zeros(Int, K)
    wins = zeros(Int, K)
    for e in 1:K
        n[e] = pool === nothing ? _randint!(g, Int(n_min), Int(n_max)) :
               pool[_randint!(g, 1, length(pool))]
        pe = logistic(θ[ii[e]] - θ[jj[e]])
        for _ in 1:n[e]
            wins[e] += _randfloat!(g) < pe ? 1 : 0
        end
    end

    bytes = vcat(Vector{UInt8}(codeunits(SYNTH_PAIRS_VERSION)),
                 reinterpret(UInt8, vcat([N], ii, jj, n, wins)))
    hash = bytes2hex(sha256(bytes))[1:10]
    name = "synthpairs_N$(N)_s$(s)_" * hash
    data = PairwiseData(name, N, ii, jj, n, wins, collect(0:N-1))
    return (data = data, truth = (theta = θ, cluster = cluster, gap = gp))
end
