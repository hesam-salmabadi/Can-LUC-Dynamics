# Cropland trend estimation

Answers one question: **has cropland area changed, and can we demonstrate it?**

Run order, cropland:

| Script | What it does |
|---|---|
| `00_toy_two_thermometers.py` | Six-number walkthrough of the method, every step printed. Read this first. |
| `03_state_space_trend.py` | The model. One geography per run. Everything else imports it. |
| `04_state_space_explainer.py --all` | 16 four-panel figures (2 product sets x Canada + 7 zones). |
| `05_pair_trend_tables.py` | The four result tables. |
| `06_leverage_and_loo.py` | Who actually carries the slope, and leave-one-out. |
| `07_vintage_sensitivity.py` | Drops AAFC 2000/2005 singly and together. |

Urban is a separate, **unfinished** track: `01b_pymc_urban.py` then
`02b_pymc_urban_plot.py`. See the warning at the bottom before using either.

## Decisions, and why

**Products: AAFC + ESRI.** Two independent lineages, neither derived from the
other.

- *ACI* is excluded. Its national series falls 6.1 Mha to a floor in 2017-18
  then climbs 4.8 Mha, so a fitted slope reports where the series was cut. It is
  fine for a single-year snapshot and unusable for a trend at any start year.
- *Copernicus* is excluded for the opposite reason. Its series barely moves, so
  the model scores it as the most precise product and hands it the most weight,
  when CGLS-LC100 suppresses inter-annual change by design. Including it
  produced a national decrease that vanished when it was removed.
- *NRCan* is not used in the headline. It publishes 2010, 2015 and 2020 -- all
  of which AAFC already publishes -- so it contributes no new vintage and can
  only disagree. It is run as a reported sensitivity test under an explicit
  shared-error term (`--products AAFC NRCan ESRI`), which answers the
  circularity objection: AAFC Land Use is built from NRCan, so entering both as
  independent readings would count one error twice. It changes no verdict.

**Record: 2000 onward.** AAFC's 2000 and 2005 vintages were suspected of being
unreliable, on the evidence of an implausible step in mapped *urban* area
between 2005 and 2010. That step is real -- 8.7% to 27.1% in every province,
five times any other step -- but it does not reach cropland, where the same
transition moves -1.3% to +0.6%. The two vintages are also distinct maps, not
copies (Ontario differs by 16,511 ha). `07_vintage_sensitivity.py` reports the
2010-onward fit alongside the full one regardless, because dropping them
triples the intervals and that cost should be visible.

## What the analysis found

No zone has a trend that survives every test.

- **Ontario** declines, -0.0076 Mha/yr, -0.19 Mha over 25 years. It survives
  leave-one-out and the three-product fit. It does *not* survive dropping AAFC
  2000 and 2005 together -- but the estimate barely moves (-0.0062), the
  interval merely triples. The decline is not an artifact of those vintages; it
  cannot be *demonstrated* without them.
- **Everywhere else, including all three Prairie provinces**: no detectable
  change.
- **The national point estimate must not be quoted.** Its sign flips when any of
  four AAFC vintages is dropped. Only the verdict -- no detectable change --
  is stable, and it holds for every variant.

AAFC carries 67.6% (Quebec) to 96.8% (Saskatchewan) of the slope information.
Only Quebec and Ontario have genuine two-product support, and they are also the
only zones where the two products agree on sign.

## Note on the urban track

`01b_pymc_urban.py` fits 2000-2020, which spans the 2005-2010 urban artifact
described above. Any trend, logistic growth rate or carrying capacity fitted
across it is partly fitting that step. **Urban work should start at 2010.** The
scripts are left as they are pending that revision; `bays_urban.pdf` in the
manuscript is affected.

Sampler traces are gitignored: rerun the fit rather than looking for them.
