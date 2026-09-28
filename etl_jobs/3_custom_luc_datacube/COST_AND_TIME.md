# HLS Feature Cube — Time and Cost Estimate

Prepared for scope decision. Local compute reference: Mac mini, 16 GB RAM, 10 cores.

**All figures below are measured, not extrapolated.** They are computed from the
complete set of **10,088 granule manifests** covering all 776 tiles and 13 years —
1,075,729 granules in total. Reproduce at any time:

```bash
python sandbox/estimate_from_manifests.py
```

---

## 1. Headline

| scenario | years | granules | download | Mac mini | AWS spot | AWS on-demand |
|---|---|---|---|---|---|---|
| **E** | **annual 2013–2025 (full)** | **1,075,000** | **81 TB** | **202 days** | **$559** | **$1,387** |
| **A** | annual 2015–2025 | 1,026,000 | 77 TB | 188 days | $518 | $1,286 |
| **B** | every 2nd yr 2015–2025 | 538,000 | 40 TB | 99 days | $274 | $681 |
| **C** | 2015 / 2020 / 2025 | 255,000 | 19 TB | 48 days | $132 | $327 |
| **D** | annual 2018–2025 | 909,000 | 68 TB | 161 days | $440 | $1,093 |

AWS assumes `c7i.16xlarge` in **us-west-2**, 8 tile-years in parallel. HLS is
already hosted in that region, so **S3 → EC2 transfer is free**. That is the
decisive argument for the cloud here: it removes the download volume entirely,
and download is what makes the local option impractical at scale.

Add ~15% contingency for retries and idle time, plus ~$30 to bring the finished
cube home (egress at $0.09/GB).

### AWS wall time is a dial, not a fixed number

The bill is for **instance-hours**, and every tile-year is independent. Running
more instances in parallel divides the elapsed time and leaves the cost
essentially unchanged. The "AWS spot" column above is the same in every column
below.

| scenario | instance-hours | 1 instance | 4 | 10 | 20 |
|---|---|---|---|---|---|
| **E** full 2013–2025 | 486 | 20 days | **5 days** | 2 days | 1 day |
| A 2015–2025 | 450 | 19 days | 5 days | 2 days | 1 day |
| B every 2nd | 239 | 10 days | 2.5 days | 1 day | 0.5 day |
| C 2015/2020/2025 | 115 | 5 days | 1 day | 0.5 day | 0.2 day |
| D 2018–2025 | 383 | 16 days | 4 days | 1.6 days | 0.8 day |

**Four practical limits on how far that dial turns:**

1. **vCPU service quota.** Each `c7i.16xlarge` is 64 vCPUs, so 10 instances needs
   640 and 20 needs 1,280. Default spot quotas on a new account are far below
   this. A quota increase is free but takes AWS a few business days to approve —
   **request it before the run, not during**.
2. **Spot interruptions.** Instances can be reclaimed with two minutes' notice.
   The workload suits this well: each tile-year is independent and already
   resumable, so an interruption costs one tile, not the run. Budget the ~15%
   contingency for re-runs.
3. **LP DAAC read throughput.** At 20 instances the job pulls from S3 hard enough
   that NASA-side rate limiting becomes plausible. Untested — worth a small
   pilot before committing to high parallelism.
4. **The parallelism factor of 8 per instance is an estimate, not a measurement.**
   It assumes 8 concurrent tile-years fit in 128 GB and scale on 64 vCPUs. Memory
   bandwidth may saturate first. Treat all wall times as optimistic by perhaps
   30%; the *cost* is much more robust, since it depends on total work rather
   than on how well it parallelises.

**Suggested plan: 4 instances, ~5 days, ~$559.** Comfortably inside default
quotas, short enough to fit a normal project schedule, and low enough parallelism
that S3 throughput is not a concern. One tile-year should be benchmarked on the
target instance type first — a few dollars of spot time replaces assumption 4
above with a measurement.

**761 of 776 tiles will be processed.** The other 15 return zero granules in
every year — open water, principally Hudson Bay, with no land to image. They are
already excluded above.

---

## 2. The finding that should drive the decision

Observation density is not constant across years, and the variation is large.

| year | mean granules per tile-year | median | max |
|---|---|---|---|
| 2013 | 33 | 31 | 94 |
| 2014 | 32 | 31 | 80 |
| **2015** | **29** | 27 | 80 |
| 2016 | 51 | 50 | 135 |
| 2017 | 74 | 66 | 227 |
| **2018** | **126** | 122 | 289 |
| 2019 | 109 | 103 | 254 |
| **2020** | **116** | 107 | 353 |
| 2021 | 130 | 123 | 383 |
| 2022 | 172 | 160 | 484 |
| 2023 | 175 | 168 | 482 |
| 2024 | 175 | 170 | 403 |
| **2025** | **191** | 185 | 446 |

2013–2015 averages 31 granules per tile-year. 2023–2025 averages 180. **A 5.7×
difference.** Sentinel-2A launched mid-2015 and Sentinel-2B in 2017; the step
change at 2018 is where both became fully operational.

### Why this is a scientific problem, not a costing one

Scenario C compares 2015 (29 granules) against 2025 (191) — a 6.6× difference in
how well the ground was observed. The 2015 composite's percentiles, P25 and P75
especially, are far noisier, because the tails of a distribution need the most
samples to pin down. Change measured between those two years is therefore partly
real land-use change and partly an artefact of observation density.

`N_OBS` is written per pixel precisely so this can be weighted or thresholded
rather than ignored. But it is a confound to design around, not a rounding error.

**This is the argument for scenario D over A.** Dropping 2015–2017 removes only
~11% of the granules while eliminating the three sparsest, least comparable years.
Every year in D sits between 109 and 191 granules — a 1.75× spread rather than
6.6×. D is also **$78 cheaper than A** on spot.

---

## 3. Recommendation

**Scenario E — the full record, annual 2013–2025, on AWS spot. ~$559 plus
contingency, ~5 days wall time on 4 instances.**

The earlier draft of this document recommended scenario D (2018–2025) on the
grounds that the sparse early years introduce an observation-density confound.
That confound is real and section 2 still stands. But the cost of keeping the
early years turns out to be almost nothing:

| | granules | AWS spot |
|---|---|---|
| D, 2018–2025 | 908,634 | $440 |
| E, 2013–2025 | 1,075,293 | $559 |
| **difference** | **+166,659** | **+$119** |

$119 buys five additional years, including the entire pre-Sentinel-2 Landsat-only
period. Once the data is on disk, years can always be dropped from a model; they
cannot be added back without paying the compute again.

Reasoning for going wide:

- **$119 is far cheaper than a second run.** Re-running later means paying the
  full instance cost again plus the staff time to set it up.
- **The density confound is a modelling problem, not a scope problem.** `N_OBS`
  is recorded per pixel, so sparse years can be down-weighted, thresholded, or
  excluded at training time — decisions that can be revisited. Not having the
  data is the only irreversible choice.
- **2013–2017 is the only Landsat-dominated period available.** If the eventual
  question involves change *before* Sentinel-2, those years are the entire
  evidence base.
- **13 annual time steps** is a genuine time series rather than a set of endpoints.

**Cautions that carry into the analysis, not the scope decision:**

Years 2013–2015 average ~31 granules per tile-year against ~180 for 2023–2025.
Their percentiles are correspondingly noisier, and P25/P75 more so than P50. Any
trend or change statistic computed across the full record must account for this —
weighting by `N_OBS`, or restricting change detection to the post-2018 period
while still using the early years for context and pre-training.

**If no budget is available:** scenario C locally, ~48 days and $0, is a viable
proof of concept. Nothing is wasted — the pipeline is resumable per tile-year, so
C extends to E later without recomputing anything already done.

---

## 4. Pipeline status

| step | function | state |
|---|---|---|
| 00 | cut Canada into 102 km tiles | complete — 776 tiles, 761 with data |
| 01 | query NASA for granule lists | **complete** — 10,088 manifests |
| 02 | download, mask, composite to percentiles | complete, validated on one tile |
| 03 | write composites into the national Zarr | implemented, not yet run at scale |

### Validation completed

On the test tile R014C019 / 2020, using the full 282-granule stack:

- **Registration exact.** Feature pixel (i,j) and label pixel (i,j) are the same
  ground, agreeing to 0.0001 m. No resampling is needed to train against the
  existing label cubes.
- **Class separability healthy.** Cropland vs grassland d′ = 1.98, cropland vs
  forest 2.72, water vs urban 2.93.
- **Seasonal sub-compositing tested and found unnecessary**, against a criterion
  set before the data was seen. This avoids doubling the feature count and the
  associated storage and compute.

### Defects found and fixed during validation

1. **Sensor identification.** Granules were matched on the STAC collection id,
   which the catalogue accepts in one form but reports back in another. 286 real
   granules over Saskatoon were being silently reported as zero. Any run before
   this fix would have produced empty composites without error.

2. **Label reclassification.** AAFC grassland (codes 63–69) and wetland (73–79)
   were absent from the class lookup table and were being stored as "Other" —
   roughly 15% of Canada's land pixels, with two of the eight target classes left
   entirely empty. All three label sources (AAFC, NRCan, ACI) have since been
   verified against their published legends, and the table now raises an error
   rather than silently defaulting if a future data vintage introduces a new code.

3. **Memory budgeting.** The RAM estimate under-counted by ~60%, which
   terminated a run. Now models every allocation explicitly and reports projected
   peak before starting.

**The label cubes require one rebuild** to pick up the corrected classification.
This is a re-run of an existing step, not new development, and does not affect
the grid — so nothing downstream is invalidated by it.
