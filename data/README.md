# Data

The experiments read two public data sets. They are not bundled with this repository, so this
directory holds only this file: download each data set from its source as below. The code only
reads the files.

| Folder | Data set | Needed by | Source | Terms |
|---|---|---|---|---|
| `sushi/` | SUSHI preference data, All Data Set (`sushi3-2016.zip`) | ranking application `s40` (and `s01`, which skips it if missing) | https://www.kamishima.net/sushi/ | research use, no redistribution without the authors' permission, citation of their paper requested |
| `nist/` | CVD tungsten deposition experiment (`IMPROVE-5_4_7_3.DAT`) | response-surface application `s50`, the additional figure `nist_paths` of `s70_figures.jl` (and `s01`, which skips it if missing) | https://www.itl.nist.gov/div898/handbook/pri/section4/pri473.htm | from the NIST/SEMATECH e-Handbook of Statistical Methods, see the notice on the source page. The data originate in Buckner, Cammenga and Weber (1997) |

## sushi/

Download https://www.kamishima.net/asset/sushi3-2016.zip into `sushi/` and unzip it there, which
gives `sushi/sushi3-2016/`. Its `README-en.txt` states the terms of use. The files read are:

- `sushi3a.5000.10.order`: 10 items, each of 5000 respondents ranks all 10;
- `sushi3b.5000.10.order`: 100 items, each of 5000 respondents ranks 10 of them.

They are parsed by `read_sushi_orders`, `pairwise_counts` and `sushi_pairs` in `src/data.jl`.

## nist/

Download https://www.itl.nist.gov/div898/handbook/datasets/IMPROVE-5_4_7_3.DAT into `nist/`. It is
a text file with a 25-line header followed by the data. The columns are Run, Pressure, H2/WF6,
Uniformity, Stress, coded Pressure and coded H2/WF6: 11 runs of a central composite design in two
factors. It is parsed by `read_nist_cvd` in `src/data.jl`.

## Layout after the download

```
data/
├── README.md
├── nist/
│   └── IMPROVE-5_4_7_3.DAT
└── sushi/
    ├── sushi3-2016.zip          (may be deleted after unzipping)
    └── sushi3-2016/
        ├── README-en.txt
        ├── sushi3a.5000.10.order
        ├── sushi3b.5000.10.order
        └── ...
```

Both data sets were downloaded on 2026-11-13 for the results of the paper.
