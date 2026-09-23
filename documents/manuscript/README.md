# Manuscript

LaTeX source for *A Scalable Framework for Modeling Agricultural Land-Use
Trajectories in Canada: Pilot Application in Ontario*.

```
main.tex            the manuscript
ref.bib             references
dataset.bib         dataset citations
report.tex          standalone progress report
bullet_point.tex    working notes
figures/            29 figure assets (pdf / png / svg)
planning/           roadmaps and progress reports (historical, not built)
archive/            Springer Nature template scaffolding -- see below
```

Build with `latexmk -pdf main.tex`. `main.tex` uses `\documentclass{article}`
and is self-contained: it needs nothing from `archive/`.

## Provenance

Copied 2026-09-23 from
`lulc_project/documents/latex/manuscript/article/main/`, which was itself the
descendant of a sibling folder `sn-article-template/`. Both originals were left
in place.

The two folders were near-duplicates and `main/` superseded the template folder
outright:

| | `main/` | `sn-article-template/` |
|---|---|---|
| Last edited | 2026-04-23 | 2025-12-04 |
| `main.tex` | 5,182 words | 1,775 words |
| Document class | `article` | `sn-jnl` |
| Sections | 16, incl. Discussion and Conclusions | 6, several stubs |
| Figures | 31 | 15 |
| Build | clean | — |

`main/` is a descendant rather than a sibling: the template's "study area"
section survives in `main.tex` as "Study Extent" with the same figures
(25,252,348 ha total; 4,390,700 ha agricultural in 2000), lightly edited. The
title widened from *"Modeling Agricultural Land-Use Trajectories in Ontario
Under Multiple Development Scenarios"* to the current one.

Nothing unique was lost in the move:

- The template's `ref.bib` held 22 entries against main's 11, but the surplus is
  Springer placeholder stubs (`bib1`–`bib13`) and Zotero duplicate exports
  (`rakotoarinia_future_2023-1/-2/-3`). Only three keys were genuinely unique,
  and `main.tex` cites none of them.
- Every shared figure differs slightly between the folders; `main/`'s are the
  regenerated, newer versions.
- `main.log` shows no undefined citations or references.

## archive/sn-article-template

`sn-jnl.cls`, `bst/`, `sn-article.tex`, `user-manual.pdf` and
`sn-bibliography.bib` — the official Springer Nature article template.

Kept only because it is not trivially reconstructible and would be needed to
retarget the manuscript at a Springer journal. The current `main.tex` does not
reference any of it. Delete the whole directory if that submission route is
ruled out.

## A note on figure sizes

`figures/` is 34 MB, dominated by four files:

| File | Size |
|---|---|
| `driving_factors.pdf` | 11 MB |
| `ds_struc.png` | 8.2 MB |
| `landuse_maps.pdf` | 5.8 MB |
| `agricultural_suitability_map.pdf` | 3.1 MB |

These are vector PDFs carrying full-resolution raster layers, and they change
wholesale on every regeneration. If the repository starts to feel heavy, the fix
is to rasterise the map figures at publication DPI rather than to drop them from
version control — a figure that cannot be rebuilt from a tracked script has to
live somewhere.
