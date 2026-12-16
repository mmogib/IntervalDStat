# IntervalDStat

Julia code for the paper

> M. Alshahrani and I. Ahmad, *Directional stationarity in interval-valued optimization with
> interval coefficients: a polynomial-time test and a descent method* (submitted).

It regenerates every table and figure of Section 6 (Numerical experiments) of the paper and of
its supplementary material.

## What the code does

The paper studies one interval-valued objective built from interval coefficients,

    G(x) = h(x) + Σ_k [c_k − r_k, c_k + r_k] φ_k(x) = [f₋(x), f₊(x)],

with lower and upper endpoints f₋ and f₊. A point is LU d-stationary if no direction decreases
both endpoints. The package `IntervalDStat` implements:

- the test of LU d-stationarity by one linear program (`lp_test`), and its extension to
  triangular fuzzy coefficients (`fuzzy_tri_decide`);
- **radius repair**, the descent method of the paper (`radius_repair`);
- the five methods it is compared with: the prox-linear method on f₊ (`prox_linear`) and on the
  weighted sum m + w/2 of the endpoints (`prox_linear` with γ = 1/2, the run label
  `weighted_sum`), gH steepest descent (`gh_steepest_descent`), sign-cell enumeration
  (`sign_cell_descent`) and the descent method of Gebken and Peitz (`gebken_peitz_descent`);
- a common check of the final point of every method (`referee`);
- the test problems: the examples of the paper, generated problems, problems built around
  spurious points, a ranking problem on the SUSHI preference data and response surfaces,
  including one on the NIST CVD experiment.

## Requirements

- **Julia 1.10.** The results of the paper were computed with Julia 1.10.12 on one thread. Use
  it: under later versions `randperm` draws other respondent subsets for the SUSHI problems of
  `s40` and `s45`, which then refuse the published database. With
  [juliaup](https://github.com/JuliaLang/juliaup): `juliaup add 1.10`, then start Julia as
  `julia +1.10`.
- The Julia packages, pinned in `Manifest.toml`. The LPs and QPs are solved by HiGHS 1.16.0
  through JuMP.
- The two data sets below, which are not included.

## Installation

From the root of this repository:

```
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. test/runtests.jl
```

The first command installs the packages. The second runs the test suite, which should end with
every test passed, in a few minutes. Every command in this README is run from the root of the
repository, with `--project=.`.

## Data

The experiments read two public data sets, which are not bundled with this repository. Download
them from their sources as described in [`data/README.md`](data/README.md). The terms of the
SUSHI data do not allow redistribution without the permission of its authors.

| Data set | Needed by | Put it in |
|---|---|---|
| SUSHI preference data (Kamishima) | `s40`, `s45` (and `s01`, which skips it if missing) | `data/sushi/sushi3-2016/` |
| NIST CVD tungsten deposition experiment | `s50` (and `s01`, which skips it if missing) | `data/nist/IMPROVE-5_4_7_3.DAT` |

`s70_tables.jl` and `s70_figures.jl` read only the results databases.

## Reproducing the tables and figures

There are two ways. Both end with the two scripts `s70_tables.jl` and `s70_figures.jl`, which
read the results database and run no method.

### A. From the published results (minutes)

1. Download from the **Releases** page of this repository `experiments_v2.db.zip` (the runs of
   `s20` to `s50`) and `experiments.db.zip` (the runs of `s10`), and unzip them so that the files
   are `results/experiments_v2.db` and `results/experiments.db`.
2. Run

   ```
   julia --project=. scripts/s70_tables.jl
   julia --project=. scripts/s70_figures.jl
   julia --project=. scripts/s70_tables.jl --only=s10 --db=results/experiments.db
   julia --project=. scripts/s70_figures.jl --only=s10 --db=results/experiments.db
   ```

The tables are written to `output/tables/` and the figures to `output/figures/`. The fuzzy test
of Section 6.5 rebuilds the SUSHI problems, so it also needs the SUSHI data (seconds):

```
julia --project=. scripts/s45_fuzzy_ranking.jl
```

### B. Running all experiments again (about 22 hours)

Run the scripts in this order. The experiment scripts `s10` to `s50` add their runs to
`results/experiments_v2.db`. `s01` is an optional check and `s45` a test at fixed points, and
neither writes there. Then run the two `s70` scripts once with `--only=s10` and once without.
Sections S1–S6 are those of the supplementary material.

| Script | Experiment | Section of the paper | Time on our machine |
|---|---|---|---|
| `scripts/s01_smoke_test.jl` | optional check that every method and the referee run | — | short |
| `scripts/s10_stationarity_test.jl` | the LP test against Clarke criticality and against enumeration of sign cells | 6.2, S2 | 1 h 46 min |
| `scripts/s20_illustrations.jl` | the six methods on the three examples | 6.3, S3 | under 1 min |
| `scripts/s30_synthetic_benchmark.jl` | benchmark on generated problems | 6.4, S5 | about 3.5 h |
| `scripts/s35_spurious_points.jl` | the methods from planted spurious points | 6.3, S4 | about 3 h |
| `scripts/s40_ranking.jl` | ranking: SUSHI and generated comparison graphs | 6.4, S5 | about 9.5 h |
| `scripts/s45_fuzzy_ranking.jl` | the fuzzy test on the SUSHI problems of `s40` (run after it) | 6.5, S6 | under 1 min |
| `scripts/s50_response_surface.jl` | response surfaces: NIST and generated designs | 6.4, S5 | about 4.5 h |
| `scripts/s70_tables.jl`, `scripts/s70_figures.jl` | the tables and figures, from the database | 6, S2–S5 | minutes |

For example:

```
julia --project=. scripts/s10_stationarity_test.jl
```

The machine was an Intel Core i9-9900K at 3.6 GHz with 32 GB of memory, running Windows 11.

**Flags.** The experiment scripts `s10` to `s50` accept:

- `--quick` (not `s20`, which is short): a small part of the runs, to try a script first;
- `--summary`: print the summary of the stored runs, then exit;
- `--export`: write the stored runs to CSV files in `results/`, then exit;
- `--force`: run again the runs already stored;
- `--db=PATH`: use another database file.

Without `--force`, runs already stored are skipped, so an interrupted script can be started again
and continues where it stopped. One exception: if `s20` was interrupted between storing a run and
storing its path, it says so on the next start, and must then be run with `--force`. The header
of each script lists its flags. `s70_tables.jl` and `s70_figures.jl` accept
`--only=s10,s20,s30,s35,s40,s50` (the outputs of these experiments only, by default all but
`s10`), `--db=PATH` and `--out=DIR` (write the outputs under `DIR`).

**What can differ on another machine.** The test problems and the starting points are generated
from fixed seeds. Each benchmark run has a time limit of 60 s. The times, and the runs that end
at that limit, depend on the machine, so the counts in the tables that involve the time limit can
differ slightly from the paper. The response surfaces are fitted by least squares through LAPACK,
and another LAPACK can change the last bits of a fitted model and with them the name of its
problem. `s50` checks this and refuses a database whose problems it no longer builds (run it with
a new database, `--db=PATH`).

## Outputs

| In the paper or the supplement | File | Script |
|---|---|---|
| Figure 1 | `output/figures/cost.pdf` | s10 |
| Table 1 | `output/tables/spurious.tex` | s35 |
| Table 2 | `output/tables/totals.tex` | s30, s40, s50 |
| Section 6.5, S6 | `output/tables/fuzzy_ranking.csv` | s45 |
| Table S1 | `output/tables/stationarity_full_rank.tex` | s10 |
| Table S2 | `output/tables/examples.tex` | s20 |
| Figure S1 | `output/figures/example_ridge.pdf`, `example_spurious.pdf`, `example_not_closed.pdf` | s20 |
| Table S3 | `output/tables/benchmarks.tex` | s30, s40, s50 |
| Figure S2 | `output/figures/residual_time.pdf` | s30, s40, s50 |
| Table S4 | `output/tables/flags.tex` | s30, s35, s40, s50 |
| Figure S3 | `output/figures/endpoint_changes.pdf` | s30, s40, s50 |

The tables are LaTeX fragments for `\input`, using the package `booktabs` and, for
`benchmarks.tex`, `longtable`, which holds its own caption. Each script also writes a log to
`results/logs/` (with `--out=DIR`, s70 writes it to `DIR/logs/`).

## Using the methods on your own problem

A problem is an `IntervalCoefficientProblem(name, n, K, h, ∇h, φ, Jφ, c, r, x0)`: `h` and its
gradient, `φ(x)` the vector (φ₁(x), …, φ_K(x)) with its K×n Jacobian `Jφ`, the centres `c` and
radii `r` of the interval coefficients, and a starting point `x0`. The examples of the paper are
in a registry:

```julia
using IntervalDStat
p = get_problem("spurious_clarke_2d")      # list_problems() gives all names
res = radius_repair(p, p.x0; B = 1.0)      # B bounds the curvature (Section 5 of the paper)
res.flag, res.x, res.f_lower, res.f_upper  # how it stopped, the final point, f₋ and f₊ there
```

Each method and the referee have a docstring (`?radius_repair` in the Julia REPL).

## Repository layout

```
src/        the module IntervalDStat
  problems.jl            the problem type, endpoints, first-order data, registry of examples
  stationarity.jl        the LP test, the stopping residuals and the Clarke residual
  radius_repair.jl       radius repair (Algorithm 1 of the paper)
  prox_linear.jl, gh_steepest.jl, sign_cell.jl, gebken_peitz.jl   the other methods
  referee.jl             the common check of final points
  synthetic.jl, synthetic_pairs.jl, synthetic_rs.jl, spurious.jl  problem generators
  ranking.jl, response_surface.jl, data.jl                        the applications and data
  stat_tests.jl          the random first-order data of s10
  experiments.jl, benchmark.jl, outcomes.jl, types.jl, io_utils.jl   run harness, database, logs
scripts/    s01 to s70, described above
test/       the test suite (runtests.jl)
data/       the third-party data, downloaded by you (see data/README.md)
results/    the databases and logs/, written by the scripts
output/     tables/ and figures/, written by s70_tables.jl and s70_figures.jl
```

## License

The code is released under the MIT License (see `LICENSE`). The data sets keep their own terms
(see `data/README.md`).

## Citation

If you use this code, please cite the paper above.
