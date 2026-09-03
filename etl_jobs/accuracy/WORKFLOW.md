# Accuracy pipeline — workflow

Three files, one job each: turn what the label-source producers already published about
their own accuracy into something the fusion model and the reports can use, without
inventing a number nobody measured.

- `published_accuracy.json` — every number, cited to a page/table
- `build_priors.py` — turns citations into Dawid-Skene reliability priors
- `figures/make_figures.py` — renders the same JSON as static PNG/PDF figures

## Flow

```mermaid
flowchart LR
    A["5 producer manuals\nreads/*.pdf, Esri_manual.md"] -->|read + transcribe| B["Manual extraction\n(this session, verbatim)"]
    B -->|write once, cited| C["published_accuracy.json\n(source of truth)"]

    C -->|load| D["build_priors.py"]
    C -->|load| G["make_figures.py\n(no logic of its own)"]

    D -->|class measured by source| E["prior dict\nconditional matrix (Copernicus)\nBeta(α,β) (ACI)"]
    D -->|class NOT measured| F["None\n(no fabricated precision)"]

    E -.->|planned, not wired| H["label_reliability.py\nDawid-Skene fusion"]
    F --> I["label_reliability.py\nmeasure empirically vs\n40k in-situ points"]

    G -->|render| J["PNG + PDF figures"]
    J --> K["reports / manuscripts / slides"]
```

## Thought process

**1. Separate the citation from the arithmetic.**
`published_accuracy.json` holds only what a document says, tagged with the PDF and table
it came from. Every derived number (PA, UA, the 8-class aggregation) lives in a clearly
separate block, never overwriting the source figure. Fix a citation without re-deriving
anything by hand.

**2. Two sources, two different shapes of evidence.**
Copernicus publishes a full confusion matrix → enough to compute an exact
`P(source says j | truth is i)`. ACI publishes one accuracy scalar per province per year →
not enough for a matrix, only enough for a distribution over what accuracy plausibly is.
`build_priors.py` keeps that distinction: a conditional matrix for Copernicus, a
`Beta(alpha, beta)` prior for ACI. Treating both the same way would either throw away
Copernicus's precision or invent precision ACI never published.

**3. The gap rule: measure, don't assume.**
ACI's "non-agriculture" scalar blends 6 of our 8 classes into one number; Copernicus
structurally has no equivalent of classes 1 or 7. Both functions return `None` for a class
they can't honestly speak to, instead of splitting a blended number across classes or
projecting a scalar onto a class it was never measured on. Downstream, `None` is the
signal to fall back to empirical measurement against the in-situ points.

**4. Figures are a read-only view, not a fork.**
`make_figures.py` has no logic of its own — it loads the same JSON and renders it. Correct
a citation once, and both the priors and the figures update from that one edit.

## Input → output

| | |
|---|---|
| **Input** | `reads/*.pdf`, `Esri_manual.md` — the five producers' own validation docs, read once by hand this session, not re-parsed automatically |
| | `published_accuracy.json` — the only thing either script reads at run time |
| | `--year`, `--province` (build_priors.py CLI) — which label year, and for ACI which province's number, to use |
| **Output** | `prior dict` — `{classes, p_source_given_truth}` for Copernicus, or `{classes: {alpha, beta}}` for ACI, plus an explicit `classes_with_no_prior` list |
| | `aci_accuracy_trend.png` / `.pdf` — ACI accuracy by year, crop vs non-agriculture |
| | `copernicus_confusion_matrix.png` / `.pdf` — 8-class re-aggregated confusion matrix, row-normalized |

## Where the output goes

| Status | Consumer |
|---|---|
| Ready now | Reports / slides / manuscripts — drop the PNG/PDF in as-is, regenerate with `python make_figures.py` when the JSON changes |
| Ready now | Manual reliability lookups — `python build_priors.py --source aci --year 2020 --province Saskatchewan` for a one-off sanity check |
| Planned, not wired | `label_reliability.py`'s Dawid-Skene fusion — the natural consumer, but that file lives in a different part of the project (`3_custom_luc_datacube`); wiring them together is a separate decision, not done here |
| Planned, not wired | NRCan / Esri priors — both currently stub to "not published, measure empirically." Once a NALCMS validation report or the Karra et al. 2021 Esri figures land in `reads/`, the same JSON + `build_priors.py` shape extends to them with no structural change |

## Decisions made, and why

- **Kept `label_reliability.py` untouched.** It belongs to `3_custom_luc_datacube`, a
  different part of the project than the existing-dataset harmonization work this pipeline
  supports. An earlier pass wired a `--show-priors` flag into it; reverted once that
  boundary was pointed out.
- **Moved this whole pipeline out of `3_custom_luc_datacube/accuracy/`** into
  `etl_jobs/accuracy/`, for the same reason — sibling to `1_harmonizing` and
  `2_zarr_compilation`, not nested inside the other project.
- **No pandas/rasterio dependency in this folder.** `build_priors.py` and
  `make_figures.py` only need `json` + stdlib, and `numpy`/`matplotlib` for the figures —
  so they run even in an environment where the rest of the pipeline's numpy/pyarrow stack
  is broken (as it was, mid-session, in this repo's conda env).
