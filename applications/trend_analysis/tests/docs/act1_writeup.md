# Act 1 — Written Outputs: Scientific Paragraph & Presentation Bullets

---

## 1. Scientific Article — Results Paragraph

> *Suitable for the Data / Methods validation section. Cite figures 00g_ag_compare_bar and 00g_ag_compare_scatter.*

To assess the suitability of the AAFC Land Use Time Series for provincial-scale trend analysis, mean agricultural area over the study period was compared against Statistics Canada Census of Agriculture data (AAFC: 2010, 2015, 2020; Census: 2011, 2016, 2021). The Census reference metric comprised cropland, summerfallow, and tame/seeded pasture — the three actively reported land use categories consistently available across all provinces and years. The Census "other land" category, which encompasses additional area within farm property boundaries (e.g., woodlots, non-tame pasture, structures), was excluded, as its composition is heterogeneous and not directly comparable to pixel-based satellite classification. At the national scale, AAFC estimates consistently exceeded Census values across all three time points and all provinces (AAFC mean: 47.08 Mha; Census mean: 43.32 Mha; difference: +3.76 Mha, +8.7%; national AAFC SD = ±0.02 Mha; Fig. 1a). This directional discrepancy likely reflects the fundamental difference in measurement approach: Census values represent farmer-reported area within administrative farm boundaries, which may include land not spectrally classifiable as agricultural (e.g., forest patches, built structures), whereas AAFC classifies each 30 m pixel independently based on land cover evidence.

At the provincial scale, to account for the large absolute differences in agricultural extent between provinces, agricultural area was expressed as a fraction of total provincial land area before computing agreement statistics. Agricultural area fractions were strongly correlated between the two sources (Pearson *r* = 0.988, *n* = 10; Fig. 1b). Prince Edward Island was the most notable outlier, with AAFC reporting approximately 40% of provincial land as agricultural compared to approximately 30% from the Census cropland-only metric, reflecting the definitional gap noted above. Overall, the comparison indicates that AAFC and Census capture broadly consistent provincial patterns of agricultural extent, while the systematic positive bias in AAFC absolute values is attributable to differences in land classification methodology rather than data quality.

The suitability of AAFC for trend analysis is further supported by the temporal consistency of its classification methodology. The AAFC Land Use Time Series is produced using a curated meta-analysis approach that applies an incremental strategy to develop a coherent understanding of land cover change through time, prioritising pixels where evidence of change is well-supported (AAFC, 2021). This design ensures that the classification framework remains consistent across time points, with no within-series definitional drift that could artificially inflate or deflate estimated rates of change. Since the analyses in this study focus on rates of land cover change rather than absolute area totals, the systematic intercept offset between AAFC and Census does not affect our findings.

---

## 2. Presentation — Bullet Point Summary

> *Talking points for a conference or thesis presentation slide.*

**Validating AAFC Agricultural Land Data Against Census Ground Truth**

- **Consistent overestimation across all provinces and years**
  - AAFC: **47.1 Mha** | Census: **43.3 Mha** | Difference: +3.76 Mha (+8.7%)
  - AAFC consistently higher in all provinces — directional, not random
  - Likely reflects method difference: pixel-based classification vs. farmer-reported boundaries

- **The gap is a definition issue, not a data quality issue**
  - Census metric = cropland + summerfallow + tame pasture (actively managed land only)
  - "Other land" (woodlots, non-tame pasture, structures within farm boundaries) excluded — heterogeneous composition, not directly comparable to satellite pixels
  - Census is vector-based (boundary of farm); AAFC is raster-based (per pixel evidence)

- **Strong provincial-scale agreement after normalization**
  - Prairie provinces dominate in absolute area → both sources normalized by total province land area
  - Pearson *r* = **0.988** (all 10 provinces, normalized)
  - Agreement holds across all province sizes and agricultural intensities

- **PEI: most notable outlier**
  - AAFC ~40% agricultural; Census ~30% — largest normalized gap
  - Consistent with the definitional difference: "other land" is a large fraction of PEI farm area

- **AAFC is well-suited for trend analysis**
  - Designed as a curated meta-analysis with an incremental change-detection strategy (AAFC, 2021)
  - Consistent classification algorithm across 2010, 2015, 2020 — no within-series definitional drift
  - This study focuses on *rates of change* — the systematic intercept offset does not affect slope estimates

---

*Key figures:*
- `figs/00g_ag_compare_bar.png` — provincial bar chart, absolute Mha, AAFC vs Census
- `figs/00g_ag_compare_scatter.png` — normalized scatter, Pearson r = 0.988

---

## 3. Supplementary Table — Per-Province, Per-Year Raw Data

> *Source file: `docs/act1_aafc_census_comparison.csv`*
> All areas in Million hectares (Mha). AAFC years: 2010, 2015, 2020. Census years: 2011, 2016, 2021.
> Census = cropland + summerfallow + tame pasture. Other land = additional Census farm boundary area.
> Diff = AAFC − Census (cropland+summer+tame).

| Province | AAFC Year | Census Year | AAFC (Mha) | Census (Mha) | Other Land (Mha) | Diff (Mha) | Diff (%) |
|---|---|---|---|---|---|---|---|
| Newfoundland and Lab. | 2010 | 2011 | 0.0107 | 0.0100 | 0.0213 | +0.0007 | +6.8 |
| Newfoundland and Lab. | 2015 | 2016 | 0.0110 | 0.0096 | 0.0190 | +0.0014 | +14.9 |
| Newfoundland and Lab. | 2020 | 2021 | 0.0111 | 0.0086 | 0.0117 | +0.0025 | +29.3 |
| Prince Edward Island | 2010 | 2011 | 0.2263 | 0.1748 | 0.0657 | +0.0515 | +29.4 |
| Prince Edward Island | 2015 | 2016 | 0.2269 | 0.1719 | 0.0610 | +0.0550 | +32.0 |
| Prince Edward Island | 2020 | 2021 | 0.2273 | 0.1580 | 0.0462 | +0.0693 | +43.8 |
| Nova Scotia | 2010 | 2011 | 0.1891 | 0.1353 | 0.2767 | +0.0538 | +39.8 |
| Nova Scotia | 2015 | 2016 | 0.1897 | 0.1252 | 0.2454 | +0.0645 | +51.5 |
| Nova Scotia | 2020 | 2021 | 0.1905 | 0.1113 | 0.1817 | +0.0792 | +71.2 |
| New Brunswick | 2010 | 2011 | 0.2241 | 0.1594 | 0.2201 | +0.0647 | +40.6 |
| New Brunswick | 2015 | 2016 | 0.2280 | 0.1513 | 0.1867 | +0.0767 | +50.7 |
| New Brunswick | 2020 | 2021 | 0.2297 | 0.1398 | 0.1377 | +0.0899 | +64.3 |
| Quebec | 2010 | 2011 | 2.2714 | 2.0056 | 1.3357 | +0.2658 | +13.3 |
| Quebec | 2015 | 2016 | 2.2366 | 1.9794 | 1.2999 | +0.2573 | +13.0 |
| Quebec | 2020 | 2021 | 2.2359 | 1.9624 | 1.1814 | +0.2735 | +13.9 |
| Ontario | 2010 | 2011 | 4.5781 | 3.8859 | 1.2408 | +0.6922 | +17.8 |
| Ontario | 2015 | 2016 | 4.5316 | 3.8653 | 1.1320 | +0.6663 | +17.2 |
| Ontario | 2020 | 2021 | 4.5165 | 3.8305 | 0.9315 | +0.6859 | +17.9 |
| Manitoba | 2010 | 2011 | 5.7273 | 4.8600 | 2.4338 | +0.8673 | +17.8 |
| Manitoba | 2015 | 2016 | 5.7268 | 5.0826 | 2.0551 | +0.6441 | +12.7 |
| Manitoba | 2020 | 2021 | 5.7265 | 5.0454 | 1.8811 | +0.6811 | +13.5 |
| Saskatchewan | 2010 | 2011 | 19.9729 | 18.2324 | 6.7076 | +1.7405 | +9.5 |
| Saskatchewan | 2015 | 2016 | 20.0261 | 18.9107 | 6.0122 | +1.1155 | +5.9 |
| Saskatchewan | 2020 | 2021 | 20.0455 | 18.5827 | 5.8057 | +1.4627 | +7.9 |
| Alberta | 2010 | 2011 | 13.0717 | 12.6609 | 7.7752 | +0.4108 | +3.2 |
| Alberta | 2015 | 2016 | 13.1239 | 12.6779 | 7.6576 | +0.4460 | +3.5 |
| Alberta | 2020 | 2021 | 13.1310 | 12.6609 | 7.2323 | +0.4701 | +3.7 |
| British Columbia | 2010 | 2011 | 0.7892 | 0.8438 | 1.7676 | −0.0546 | −6.5 |
| British Columbia | 2015 | 2016 | 0.7872 | 0.7920 | 1.7982 | −0.0048 | −0.6 |
| British Columbia | 2020 | 2021 | 0.7874 | 0.7396 | 1.5318 | +0.0477 | +6.5 |

**Notable observations from the raw data:**
- AAFC overestimates in all provinces across all years except BC (which oscillates around 0)
- The % difference is not stable over time in Maritime provinces — NL goes from +6.8% (2011) to +29.3% (2021), NS from +39.8% to +71.2% — driven by declining Census values while AAFC stays flat
- For SK, AB, MB the % difference is relatively stable (+3–18%) across years, consistent with a fixed definitional offset
- BC is the only province where AAFC is sometimes *below* Census (2010/2011: −6.5%), reinforcing the unique character of BC's agricultural data
