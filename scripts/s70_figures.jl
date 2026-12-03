# ============================================================================
# s70_figures: the figures of Section 6, from the saved results
# ============================================================================
#
# Every figure of Section 6 from results/experiments.db, read-only, with no method run again. The
# shared rules are in s70_common.jl. The only new computations are endpoint values on plotting
# grids, for the examples of s20 and for NIST, whose models are rebuilt from the local data and
# checked against the stored instances.
#   `cost` (s10): the LP time and the enumeration time against m; a cut enumeration is a lower
#     bound at its cap, with its cells done.
#   `example_ridge`, `example_spurious`, `example_not_closed` (s20): per example, the contours of
#     f₋ and f₊, the kinks, the five paths and the paths in the (f₋, f₊) plane; for not_closed_1d
#     the stationary set (−∞, 0) ∪ [1, ∞).
#   `residual_time` (s30, s40, s50): the final residual at ε = 0 against the elapsed time.
#   `endpoint_changes` (s30, s40, s50): the endpoint changes, relative and on a signed log scale.
#   `nist_paths` (s50, an additional output, not in the paper): the NIST paths with the Bonferroni
#     intervals, one panel per start, three per row, each response from a new row. The log gives
#     μ of each response.
# The residual and endpoint figures show every run of the main cohorts: the controls, N = 1000 of
# s40, the variants of s30 S and any run that threw are left out, and the log counts them. The
# file names and every label are in the words of the paper.
#
# Usage:  cd jcode && julia --project=. scripts/s70_figures.jl [flags]
#   --only=s10,s20,s30,s40,s50   the figures of these scripts only (default all five). The
#                                residual and endpoint figures need s30, s40 and s50 together.
#   --db=PATH                    read the database at PATH instead of results/experiments.db
#   --out=DIR                    write every output, the log included, under DIR instead
#
# Output: output/figures/*.pdf (the names above), the console and
#         results/logs/log_s70_figures_<timestamp>.txt.
# ============================================================================

include(joinpath(@__DIR__, "s70_common.jl"))
using Dates, Plots, LaTeXStrings
gr()
# Every figure is saved at its printed size: W points wide, the text width of the paper. GR draws
# a font of size s with capitals 1.08s pt high (Plots, gr_point_mult), so Computer Modern prints
# at about 1.58s pt: sizes 4 and 5 print at about 6.3 and 7.9 pt. The margins keep the
# LaTeX axis labels inside the page.
const W = 430
const FS = 4                       # the small font: ticks, legends and annotations
default(fontfamily = "Computer Modern", framestyle = :box, grid = false, legendfontsize = FS,
        guidefontsize = 5, tickfontsize = FS, titlefontsize = 5, left_margin = 3Plots.mm,
        bottom_margin = 3Plots.mm)

const COLOR = Dict("radius_repair" => :black, "prox_linear" => :darkorange,
                   "gh_steepest" => :dodgerblue, "sign_cell" => :forestgreen,
                   "gebken_peitz" => :mediumvioletred)
const MARKER = Dict("radius_repair" => :circle, "prox_linear" => :rect,
                    "gh_steepest" => :diamond, "sign_cell" => :utriangle,
                    "gebken_peitz" => :dtriangle)
# The LaTeX en dash "--" is the character U+2013 in GR's Computer Modern.
const LABEL = Dict(m => replace(METHOD_TEX[m], "--" => "–") for m in METHODS)
const FLAG_SHAPE = [("passed", :circle), ("time_limit", :rect), ("maxiter", :diamond),
                    ("numerical_failure", :utriangle), ("stagnation", :dtriangle)]
flag_shape(f) = (i = findfirst(p -> p[1] == f, FLAG_SHAPE); i === nothing ? :star5 :
                 FLAG_SHAPE[i][2])
flag_legend(f) = f == "stagnation" ? "stagnation" : flag_word(f)
const FLOOR = 1e-17                # a computed zero residual is drawn here, with its own marker
const START_ORDER = ["centre", "+u", "-u", "axis_sig", "axis_ns"]
const START_NAME = Dict("centre" => "centre", "+u" => "+u", "-u" => "-u",
                        "axis_sig" => "axis, significant", "axis_ns" => "axis, not significant")

function save(tee, plt, name, cohort)
    mkpath(figures_dir())
    path = joinpath(figures_dir(), name * ".pdf")
    b, e = splitext(path)
    savefig(plt, b * ".tmp" * e)
    mv(b * ".tmp" * e, path; force = true)
    println(tee, "  ", path, ": ", cohort)
end

blank() = plot(framestyle = :none, showaxis = false, ticks = false, legend = false)

# A panel that only holds a legend: the methods, and optionally the flags with the zero marker,
# what a filled and an open marker mean (`fill`, two labels), and the start. It is drawn by
# hand, one marker and one text per row: GR sizes the marker column of its own legend with the
# panel width, so in a narrow panel the markers covered the text and the text left the panel.
# The markers are 0.8 FS, as in GR's legend. The rows fill the panel, at most 0.12 of it apart.
function legend_panel(; flags::Bool = false, fill = nothing, start::Bool = false)
    E = Tuple[]                                     # (marker, fill, stroke, size, text)
    for m in METHODS
        push!(E, (flags ? :circle : MARKER[m], COLOR[m], COLOR[m], 3, LABEL[m]))
    end
    if flags
        for (f, sh) in FLAG_SHAPE
            push!(E, (sh, :white, :gray30, 3, flag_legend(f)))
        end
        push!(E, (:star5, :white, :gray30, 3, "other termination"))
        push!(E, (:xcross, :gray30, :gray30, 3, "computed residual 0"))
    end
    if fill !== nothing
        push!(E, (:circle, :gray50, :gray50, 3, fill[1]))
        push!(E, (:circle, :white, :gray50, 3, fill[2]))
    end
    start && push!(E, (:star5, :white, :black, 4, "start"))
    lp = plot(framestyle = :none, showaxis = false, ticks = false, legend = false,
              xlims = (0, 1), ylims = (0, 1))
    dy = min(1 / length(E), 0.12)
    for (i, (sh, c, s, ms, t)) in enumerate(E)
        y = 1 - (i - 0.5) * dy
        scatter!(lp, [0.05], [y]; marker = sh, color = c, markerstrokecolor = s, ms = ms)
        annotate!(lp, 0.13, y, text(t, "Computer Modern", FS, :left))
    end
    return lp
end

# Ticks at a round step in [lo, hi], at most five, for the narrow panels of Figure 2. The ticks
# built are counted, not the quotients, which round apart.
function few_ticks(lo, hi)
    for s in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0)
        t = collect(s * ceil(lo / s):s:hi)
        length(t) ≤ 5 && return t
    end
    error("few_ticks: no step for [$lo, $hi]")
end

# Ticks at the powers of 10 in [lo, hi] whose exponent is a multiple of `step`.
function decades(lo, hi; step = 1)
    ks = [k for k in ceil(Int, log10(lo)):floor(Int, log10(hi)) if k % step == 0]
    return (10.0 .^ ks, [k == 0 ? "1" : latexstring("10^{$k}") for k in ks])
end

# ============================================================================
# Figure 1, s10 study B
# ============================================================================

function figure1(tee, db)
    d = q(db, "SELECT m, lp_time, lp_status, cell_status, cell_time, cell_limit, cell_done " *
              "FROM stat_tests WHERE version = ? AND study = 'B'", (STAT_TESTS_VERSION,))
    ms = sort(unique(d.m))
    plt = plot(xlabel = L"m = |A|", ylabel = "time (s)", yscale = :log10, legend = :topleft,
               size = (W, 260))
    lp = [collect(skipmissing(d.lp_time[(d.m .== m) .& isequal.(d.lp_status, "ok")]))
          for m in ms]
    all(!isempty, lp) || error("s10 B: an m without a finished LP")
    lmed, llo, lhi = median.(lp), minimum.(lp), maximum.(lp)
    plot!(plt, ms, lmed; ribbon = (lmed .- llo, lhi .- lmed), fillalpha = 0.2, color = :black,
          marker = :circle, ms = 3, label = "LP test (median, range)")
    done, emed, elo, ehi = Int[], Float64[], Float64[], Float64[]
    cut_m, cut_t, cut_s = Int[], Float64[], String[]
    for m in ms
        g = d[d.m .== m, :]
        ok = isequal.(g.cell_status, "ok")
        cut = [string(coalesce(s, "")) in BUDGET for s in g.cell_status]
        if all(ok)
            t = Float64.(g.cell_time)
            push!(done, m); push!(emed, median(t)); push!(elo, minimum(t)); push!(ehi, maximum(t))
        elseif all(ok .| cut)
            push!(cut_m, m)
            push!(cut_t, maximum(skipmissing(g.cell_limit)))
            push!(cut_s, "$(count(cut))/$(nrow(g)) cut, $(minimum(g.cell_done))/$(2^m)")
        else
            println(tee, "    m = $m: an enumeration failed, not drawn")
        end
    end
    scatter!(plt, done, emed; yerror = (emed .- elo, ehi .- emed), color = :darkorange,
             marker = :rect, ms = 3, label = "enumeration (median, range)")
    scatter!(plt, cut_m, cut_t; color = :darkorange, marker = :utriangle, ms = 4,
             label = "enumeration cut at its cap (lower bound)")
    for (m, t, s) in zip(cut_m, cut_t, cut_s)     # below the triangle, inside the frame
        annotate!(plt, m, t / 1.6, text(s, "Computer Modern", FS, :right, rotation = 90))
    end
    save(tee, plt, "cost", "s10 study B, $(nrow(d)) rows, $(length(cut_m)) values of m cut")
end

# ============================================================================
# Figure 2, s20
# ============================================================================

function toy_runs(db, R, prob)
    sel = R[R.problem .== prob, :]
    return [(x = x, pa = stored_path(db, x)) for m in METHODS for x in eachrow(sel)
            if x.method == m]
end

pad(lo, hi) = (s = max(hi - lo, 1.0); (lo - 0.1s, hi + 0.1s))

function figure2_2d(tee, db, R, prob)
    p = get_problem(prob)
    runs = toy_runs(db, R, prob)
    x1 = vcat([r.pa.x1 for r in runs]...)
    x2 = vcat([Float64.(r.pa.x2) for r in runs]...)
    xl, yl = pad(extrema(x1)...), pad(extrema(x2)...)
    xs, ys = range(xl...; length = 241), range(yl...; length = 241)
    FL = [endpoints(p, [x, y])[1] for y in ys, x in xs]
    FU = [endpoints(p, [x, y])[2] for y in ys, x in xs]
    cp = plot(xlabel = L"x_1", ylabel = L"x_2", xlims = xl, ylims = yl, legend = false,
              xticks = few_ticks(xl...))
    contour!(cp, xs, ys, FU; levels = 12, color = :gray45, lw = 0.6, colorbar = false)
    contour!(cp, xs, ys, FL; levels = 12, color = :gray70, ls = :dash, lw = 0.6,
             colorbar = false)
    for k in 1:p.K
        Φ = [Float64(p.φ([x, y])[k]) for y in ys, x in xs]
        minimum(Φ) < 0 < maximum(Φ) &&
            contour!(cp, xs, ys, Φ; levels = [0.0], color = :black, lw = 1.4, colorbar = false)
    end
    fp = plot(xlabel = L"f_-", ylabel = L"f_+", legend = false,
              xticks = few_ticks(extrema(vcat([r.pa.f_lower for r in runs]...))...))
    for r in runs
        m = r.x.method
        plot!(cp, r.pa.x1, Float64.(r.pa.x2); color = COLOR[m], marker = MARKER[m], ms = 2.5,
              lw = 1)
        plot!(fp, r.pa.f_lower, r.pa.f_upper; color = COLOR[m], marker = MARKER[m], ms = 2.5,
              lw = 1)
    end
    s = runs[1].pa
    scatter!(cp, [s.x1[1]], [Float64(s.x2[1])]; marker = :star5, color = :white,
             markerstrokecolor = :black, ms = 6)
    scatter!(fp, [s.f_lower[1]], [s.f_upper[1]]; marker = :star5, color = :white,
             markerstrokecolor = :black, ms = 6)
    name = prob == "mondal_ghosh_2d" ? "example_ridge" : "example_spurious"
    save(tee, plot(cp, fp, legend_panel(start = true);
                   layout = grid(1, 3; widths = [0.38, 0.32, 0.30]), size = (W, 180)), name,
         "s20 $prob, $(length(runs)) runs")
end

# not_closed_1d: the stationary set (−∞, 0) ∪ [1, ∞), open at 0 and closed at 1.
function figure2_1d(tee, db, R)
    prob = "not_closed_1d"
    p = get_problem(prob)
    runs = toy_runs(db, R, prob)
    xs = range(-1.5, 2.0; length = 701)
    fl = [endpoints(p, [x])[1] for x in xs]
    fu = [endpoints(p, [x])[2] for x in xs]
    lo, hi = min(minimum(fl), minimum(fu)), max(maximum(fl), maximum(fu))
    yl = (lo - 0.12(hi - lo), hi + 0.05(hi - lo))
    plt = plot(xlabel = L"x", ylabel = "endpoint value", legend = :outertopright, ylims = yl,
               size = (W, 200))
    vspan!(plt, [-1.5, 0.0]; color = :gray, alpha = 0.15, label = "LU d-stationary")
    vspan!(plt, [1.0, 2.0]; color = :gray, alpha = 0.15, label = "")
    plot!(plt, xs, fl; color = :gray40, ls = :dash, label = L"f_-")
    plot!(plt, xs, fu; color = :gray20, label = L"f_+")
    # The ends of the stationary set, on the x-axis in gray, away from the method markers: open
    # at 0, closed at 1.
    yb = yl[1] + 0.05(hi - lo)
    scatter!(plt, [0.0], [yb]; color = :white, markerstrokecolor = :gray40, ms = 3.5, label = "")
    scatter!(plt, [1.0], [yb]; color = :gray40, markerstrokecolor = :gray40, ms = 3.5, label = "")
    for r in runs
        m = r.x.method
        sh = r.x.init_point == "x=-1" ? :circle : :rect
        plot!(plt, r.pa.x1, r.pa.f_upper; color = COLOR[m], marker = sh, ms = 3, lw = 0.8,
              label = "")
    end
    for m in METHODS
        scatter!(plt, [NaN], [NaN]; color = COLOR[m], marker = :circle, label = LABEL[m])
    end
    scatter!(plt, [NaN], [NaN]; color = :white, markerstrokecolor = :gray30, marker = :circle,
             label = L"x^0=-1")
    scatter!(plt, [NaN], [NaN]; color = :white, markerstrokecolor = :gray30, marker = :rect,
             label = L"x^0=0")
    save(tee, plt, "example_not_closed", "s20 $prob, $(length(runs)) runs")
end

# ============================================================================
# Figures 3 and 4, s30, s40, s50
# ============================================================================

const PANELS = [("s30", "synthetic"), ("s40", "ranking"), ("s50", "response surface")]

main_cohort(R) = R[[!x.control && !x.costonly && x.study != "S" && !x.errored
                    for x in eachrow(R)], :]

const RES_TICKS = ([FLOOR, 1e-15, 1e-12, 1e-9, 1e-6, 1e-3, 1.0],
                   ["0", L"10^{-15}", L"10^{-12}", L"10^{-9}", L"10^{-6}", L"10^{-3}", "1"])

function figure3(tee, Rs)
    panels, counts = Any[], String[]
    # One time axis and one residual axis for the three panels, from the data.
    Cs = [main_cohort(Rs[bench]) for (bench, _) in PANELS]
    ts = [max(v, 1e-6) for C in Cs for v in C.cpu_time]
    rs = [v for C in Cs for v in skipmissing(C.res0)]
    xl = (10.0^floor(log10(minimum(ts))), 10.0^ceil(log10(1.2maximum(ts))))
    yl = (FLOOR / 5, 3max(1.0, maximum(rs; init = 1.0)))
    for (j, (bench, title)) in enumerate(PANELS)
        C = Cs[j]
        nun = count(ismissing, C.res0)
        plt = plot(xscale = :log10, yscale = :log10, xlims = xl, ylims = yl,
                   xticks = decades(xl...; step = 2), yticks = RES_TICKS,
                   xlabel = "elapsed time (s)", ylabel = "residual at level 0",
                   title = "$title ($(nrow(C)) runs" * (nun > 0 ? ", $nun unavailable)" : ")"),
                   legend = false)
        hline!(plt, [1e-4, 1e-6, 1e-8]; color = :gray, ls = :dash, lw = 0.6)
        vline!(plt, [TIME_LIMIT]; color = :gray, ls = :dot, lw = 0.8)
        A = C[.!ismissing.(C.res0), :]
        for m in METHODS, g in groupby(A[A.method .== m, :], [:flag, :pass_0])
            f, ps = g.flag[1], g.pass_0[1]
            t = [max(v, 1e-6) for v in g.cpu_time]
            z = Bool[v == 0 for v in g.res0]
            any(.!z) && scatter!(plt, t[.!z], g.res0[.!z]; marker = flag_shape(f), ms = 2.5,
                                 markercolor = ps ? COLOR[m] : :white,
                                 markerstrokecolor = COLOR[m], markerstrokewidth = 0.6)
            any(z) && scatter!(plt, t[z], fill(FLOOR, count(z)); marker = :xcross, ms = 3,
                               color = COLOR[m])
        end
        push!(panels, plt)
        push!(counts, "$bench $(nrow(C)) of $(nrow(Rs[bench])) ($nun unavailable)")
    end
    lp = legend_panel(flags = true, fill = ("filled: passes at level 0",
                                            "open: no pass at level 0"))
    plt = plot(panels..., lp; layout = grid(2, 2), size = (W, 360))
    save(tee, plt, "residual_time", join(counts, ", "))
end

# The signed log scale of Figure 4: sign(t)·log₁₀(1 + |t|/10⁻⁹), so |t| ≤ 10⁻⁹ maps into
# [−log₁₀ 2, log₁₀ 2].
slog(t) = sign(t) * log10(1 + abs(t) / RISE_TOL)

function figure4(tee, Rs)
    panels, counts = Any[], String[]
    band = log10(2.0)
    for (bench, title) in PANELS
        C = main_cohort(Rs[bench])
        okr = [finite(x.df_lower) && finite(x.df_upper) && finite(x.fl0) && finite(x.fu0)
               for x in eachrow(C)]
        D = C[okr, :]
        X = slog.(D.df_lower ./ (1 .+ abs.(D.fl0)))
        Y = slog.(D.df_upper ./ (1 .+ abs.(D.fu0)))
        lo = min(minimum(X; init = 0.0), minimum(Y; init = 0.0)) - 0.5
        hi = max(maximum(X; init = 0.0), maximum(Y; init = 0.0)) + 0.5
        plt = plot(xlabel = L"T(\Delta f_-)", ylabel = L"T(\Delta f_+)",
                   title = "$title ($(nrow(D)) runs)", legend = false, xlims = (lo, hi),
                   ylims = (lo, hi))
        plot!(plt, Shape([lo, 0, 0, lo], [lo, lo, 0, 0]); color = :gray, alpha = 0.12, lw = 0)
        vline!(plt, [0.0]; color = :gray40, lw = 0.6)
        hline!(plt, [0.0]; color = :gray40, lw = 0.6)
        vline!(plt, [-band, band]; color = :gray, ls = :dot, lw = 0.6)
        hline!(plt, [-band, band]; color = :gray, ls = :dot, lw = 0.6)
        for m in METHODS
            i = findall(==(m), D.method)
            isempty(i) && continue
            scatter!(plt, X[i], Y[i]; marker = MARKER[m], ms = 2.2,
                     markercolor = [D.lu[j] ? COLOR[m] : :white for j in i],
                     markerstrokecolor = COLOR[m], markerstrokewidth = 0.6)
        end
        push!(panels, plt)
        push!(counts, "$bench $(nrow(D)) of $(nrow(Rs[bench]))")
    end
    lp = legend_panel(fill = ("filled: lower than the start in the LU order",
                              "open: not lower in the LU order"))
    plt = plot(panels..., lp; layout = grid(2, 2), size = (W, 360))
    save(tee, plt, "endpoint_changes", join(counts, ", "))
end

# ============================================================================
# Figure 5, NIST (an additional output, not in the paper)
# ============================================================================

# The NIST model of a response with the Bonferroni intervals, rebuilt from the local data as s50
# built it, and refused unless its name (which hashes the coefficients and terms), μ, sense and B
# are those stored.
function nist_problem(sel, resp::Symbol)
    x = sel[1, :]
    a = x.args
    all(==(x.problem), sel.problem) || error("NIST $resp: more than one stored problem")
    t2 = quadratic_terms(2)
    iv = nist_response_surface(resp; level = a.level, simultaneous = true).intervals
    m = response_surface_mu(iv.c, iv.r, t2, 2; sense = :min, margin = a.mu_margin)
    nr = nist_response_surface(resp; level = a.level, simultaneous = true, μ = m.mu,
                               sense = :min)
    B = response_surface_spectral_bound(iv.c, iv.r, t2, 2; μ = m.mu)
    (nr.problem.name == x.problem && m.mu == a.mu && B == x.inst_B && a.sense == "min") ||
        error("NIST $resp: the rebuilt model is not the stored one (another LAPACK?)")
    return nr.problem, m.mu
end

function figure5(tee, db, R)
    panels, n = Any[], 0
    for resp in (:uniformity, :stress)
        sel = R[[x.generator == "nist_cvd" && x.args.response == String(resp) &&
                 x.args.simultaneous for x in eachrow(R)], :]
        p, μ = nist_problem(sel, resp)
        println(tee, "    $resp: μ = $μ (for the caption)")
        paths = Dict((x.init_point, x.method) => (x = x, pa = stored_path(db, x))
                     for x in eachrow(sel))
        z1 = vcat([v.pa.x1 for v in values(paths)]..., [-1.0, 1.0])
        z2 = vcat([Float64.(v.pa.x2) for v in values(paths)]..., [-1.0, 1.0])
        xl, yl = pad(extrema(z1)...), pad(extrema(z2)...)
        xs, ys = range(xl...; length = 241), range(yl...; length = 241)
        FL = [endpoints(p, [u, v])[1] for v in ys, u in xs]
        FU = [endpoints(p, [u, v])[2] for v in ys, u in xs]
        np = 0                              # panels of this response
        for s in START_ORDER
            any(sel.init_point .== s) || continue
            np += 1
            # The response only in its first title, no axis labels (z₁ and z₂ in the caption),
            # and three ticks: the panels are narrow. ±u in math, so that − is a minus sign.
            tl = np == 1 ? "$resp: " * START_NAME[s] :
                 s in ("+u", "-u") ? latexstring(s) : START_NAME[s]
            plt = plot(title = tl, xlims = xl, ylims = yl, xticks = [-1, 0, 1],
                       yticks = [-1, 0, 1], legend = false, left_margin = 1Plots.mm,
                       bottom_margin = 1Plots.mm)
            contour!(plt, xs, ys, FU; levels = 12, color = :gray45, lw = 0.5, colorbar = false)
            contour!(plt, xs, ys, FL; levels = 12, color = :gray70, ls = :dash, lw = 0.5,
                     colorbar = false)
            for k in 1:p.K
                Φ = [Float64(p.φ([u, v])[k]) for v in ys, u in xs]
                minimum(Φ) < 0 < maximum(Φ) &&
                    contour!(plt, xs, ys, Φ; levels = [0.0], color = :black, lw = 0.8,
                             colorbar = false)
            end
            plot!(plt, [-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1]; color = :black, ls = :dash,
                  lw = 0.8)
            for m in METHODS
                haskey(paths, (s, m)) || continue
                v = paths[(s, m)]
                z2p = Float64.(v.pa.x2)
                plot!(plt, v.pa.x1, z2p; color = COLOR[m], lw = 1, marker = MARKER[m], ms = 1.8)
                scatter!(plt, [v.pa.x1[end]], [z2p[end]]; marker = MARKER[m], ms = 4,
                         markercolor = isequal(v.x.pass_0, true) ? COLOR[m] : :white,
                         markerstrokecolor = COLOR[m])
                n += 1
            end
            push!(panels, plt)
        end
        append!(panels, fill(nothing, 3cld(np, 3) - np))    # each response starts a new row
    end
    # Three panels per row, the legend in the first empty place.
    # The check assesses only the final point, drawn large; the small markers are the iterates.
    lp = legend_panel(fill = ("filled final point: passes at level 0",
                              "open final point: no pass at level 0"))
    i = findfirst(isnothing, panels)
    i === nothing ? append!(panels, [lp, nothing, nothing]) : (panels[i] = lp)
    panels = [v === nothing ? blank() : v for v in panels]
    rows = length(panels) ÷ 3
    save(tee, plot(panels...; layout = grid(rows, 3), size = (W, 115rows)), "nist_paths",
         "s50 N with Bonferroni intervals, $n runs")
end

# ============================================================================
# Main
# ============================================================================

function main()
    a = parse_args(ARGS)
    logpath, tee, _ = setup_logging("s70_figures"; logdir = log_dir())
    db = open_readonly(a.db)
    try
        println(tee, "=" ^ 78)
        println(tee, "  s70: the figures of Section 6 — $(Dates.now())")
        println(tee, "  Database $(a.db), read-only. Figures of $(join(a.only, ", ")).")
        println(tee, "=" ^ 78)
        cfg = expected_configs()
        check_configs(db, cfg)
        if "s10" in a.only
            n = q(db, "SELECT COUNT(*) AS n FROM stat_tests WHERE version = ?",
                  (STAT_TESTS_VERSION,)).n[1]
            n == TOTALS["s10"] || error("s10: $n rows, the design has $(TOTALS["s10"])")
        end
        Rs = Dict{String,DataFrame}()
        for bench in ("s20", "s30", "s40", "s50")
            bench in a.only || continue
            R = run_table(db, bench, cfg)
            check_cohort(db, R, bench)
            Rs[bench] = R
        end
        "s10" in a.only && figure1(tee, db)
        for bench in ("s20", "s30", "s40", "s50")
            haskey(Rs, bench) && log_groups(tee, Rs[bench], bench)
        end
        if haskey(Rs, "s20")
            figure2_2d(tee, db, Rs["s20"], "mondal_ghosh_2d")
            figure2_2d(tee, db, Rs["s20"], "spurious_clarke_2d")
            figure2_1d(tee, db, Rs["s20"])
        end
        if all(b -> haskey(Rs, b), ("s30", "s40", "s50"))
            figure3(tee, Rs)
            figure4(tee, Rs)
        end
        haskey(Rs, "s50") && figure5(tee, db, Rs["s50"])
        println(tee, "  Done.")
    finally
        IntervalDStat.DBInterface.close!(db)
        teardown_logging(tee, logpath)
    end
end

main()
