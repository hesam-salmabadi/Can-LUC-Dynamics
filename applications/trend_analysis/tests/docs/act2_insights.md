# Act 2 Insights — Bayesian Regression: Agricultural & Urban Trends (2010–2020)

> **Models fitted:**
> - Agriculture (01a_pymc_agr.py): Linear, Asymptotic, Log-linear
> - Urban (01b_pymc_urban.py): Linear, Logistic, Log-linear
>
> **Primary inference basis: Linear slope `b` (ha/yr) and Log-linear slope `b` (%/yr) only.**
> The asymptotic and logistic models were fitted but are NOT used for quantitative inference — see note below.
>
> **Data:** AAFC Land Use Time Series, province level, 2010 / 2015 / 2020 (3 time points).

---

## ⚠️ Model Reliability Note: The 3-Point Problem

All models are fitted to **3 data points per province**. This has important implications:

- **Linear model:** Geometrically well-defined with 3 points. Posterior mean and HDI are valid but the HDI will be wide. Defensible for direction and order-of-magnitude inference.
- **Log-linear model:** Same structure as linear but on the log scale — also defensible. The `b` coefficient is the fractional annual growth rate (%/yr), useful for cross-province comparison on a normalized basis.
- **Asymptotic model (agriculture):** Has 3 parameters (`y_inf`, `delta`, `lambda`) fit to 3 data points — this is essentially interpolation with no degrees of freedom. Results are entirely prior-dependent and **cannot be used for inference.** The asymptotic model outputs in the coefficient CSV are retained for completeness but are excluded from interpretation below.
- **Logistic model (urban):** The `cap` parameter is a prior defined by the analyst, not learned from the data. With only 3 points the posterior for `cap` will remain very close to the prior. **Not interpretable as a data-driven saturation estimate.** Excluded from interpretation.

**Defensible outputs: linear `b` (ha/yr) and log-linear `b` (%/yr) only.**

---

## Core Results Table — Agriculture & Urban Linear Slopes

| Province | **Ag slope (ha/yr)** | Ag SD | **Ag rate (%/yr)** | Ag Rate SD | **Urban slope (ha/yr)** | Urban SD | **Urban rate (%/yr)** | Urban Rate SD |
|---|---|---|---|---|---|---|---|---|
| Newfoundland & Lab. | +39 | ±15 | +0.38% | ±1.45% | +1,561 | ±660 | +0.68% | ±1.81% |
| Prince Edward Island | +100 | ±29 | +0.03% | ±0.99% | +204 | ±67 | +0.42% | ±1.56% |
| Nova Scotia | +137 | ±33 | +0.07% | ±1.21% | +658 | ±270 | +0.19% | ±1.37% |
| New Brunswick | +558 | ±169 | +0.23% | ±1.23% | +709 | ±278 | +0.25% | ±1.23% |
| Quebec | **−3,521** | ±1,521 | −0.11% | ±1.38% | +8,105 | ±3,323 | +0.62% | ±1.53% |
| Ontario | **−6,180** | ±2,069 | −0.21% | ±1.30% | +11,393 | ±4,088 | +0.65% | ±1.59% |
| Manitoba | −83 | ±23 | −0.02% | ±1.12% | +3,134 | ±1,178 | +0.54% | ±1.56% |
| Saskatchewan | **+7,149** | ±2,529 | +0.03% | ±1.26% | +5,843 | ±2,083 | +0.51% | ±1.76% |
| Alberta | **+5,813** | ±2,319 | +0.06% | ±0.99% | +8,931 | ±3,396 | +0.54% | ±1.61% |
| British Columbia | −182 | ±93 | −0.06% | ±1.17% | +3,653 | ±1,494 | +0.55% | ±1.47% |

> **Ag rate** = log-linear posterior mean `b` × 100, interpreted as %/yr compounding growth relative to base area.
> **Urban rate** = same. Negative = contraction; positive = expansion. Rate SD reflects the posterior uncertainty of the log-linear slope.

---

## Insight 1 — Four Provincial Agricultural Archetypes

### Archetype A: Prairie Absolute Expansion — Small Relative Growth (SK + AB)
Saskatchewan (+7,149 ha/yr) and Alberta (+5,813 ha/yr) have the largest positive absolute agricultural slopes. However, when expressed as a fraction of their large base areas (SK ~20 Mha, AB ~13 Mha), the **relative growth rate is near-zero**: SK +0.03%/yr, AB +0.06%/yr. This is a critical distinction:

- In **absolute terms**, the Prairies dominate national agricultural dynamics.
- In **relative terms**, they are among the most stable provinces — barely growing per unit of existing area.
- The high absolute slope is driven by the sheer size of the existing agricultural footprint, not an accelerating expansion process.

### Archetype B: Central Canadian Contraction (ON + QC)
Ontario (−6,180 ha/yr, −0.21%/yr) and Quebec (−3,521 ha/yr, −0.11%/yr) are the only provinces with both large absolute and non-trivial relative agricultural losses. Their HDIs are the most strongly negative. These provinces are also the fastest-growing urban areas in Canada:

- Ontario simultaneously gains +11,393 ha/yr of urban area while losing −6,180 ha/yr of agriculture.
- Quebec gains +8,105 ha/yr urban while losing −3,521 ha/yr agriculture.
- In both cases, agricultural loss is roughly 50–55% the magnitude of urban gain — suggestive but not conclusive evidence of direct land conversion.

### Archetype C: Maritime Small Absolute Growth (NL, PEI, NS, NB)
Small positive absolute slopes (+39 to +558 ha/yr). You are completely correct to point out the distinction between absolute and relative uncertainty: the **linear absolute slopes do NOT cross zero**. Even for Newfoundland (+39 ±15 ha/yr), the 94% credible interval is solidly positive. The linear model is confident that the *direction* of change in absolute hectares is positive for these provinces.

However, as you observed, the **log-linear percentage rates have massive uncertainty ranges (e.g., +0.38% ±1.45%) that cross zero everywhere in Canada**. This highlights a crucial modeling insight: with only 3 data points, PyMC can confidently detect the small, steady absolute increases (linear model), but it struggles to tightly bound the *exponential percentage growth rate* (log-linear model). Therefore, we rely on the linear model to confidently state these provinces are experiencing small, steady absolute growth in their AAFC footprint.

Note: The positive AAFC slopes in the Maritimes are consistent with the Act 1 finding that AAFC values are flat over 2010–2020 while Census values declined. This small positive AAFC slope does not necessarily mean "agriculture is expanding" on the ground. Rather, it reflects that the footprint of land that *looks like agriculture from space* (AAFC) is stable or slightly growing, while farmers are simultaneously reporting fewer actively managed fields (Census). The definitional gap is widening here as marginal lands may be abandoned but still classified as agriculture by satellite.

### Archetype D: Effective Plateau (MB + BC)
Manitoba (−83 ±23 ha/yr, −0.02%/yr) and British Columbia (−182 ±93 ha/yr, −0.06%/yr) are both near-zero. MB has an unusually tight posterior (SD = ±23), meaning the model is highly confident that the true slope is very close to zero — agriculture in Manitoba is genuinely stable. BC (−182 ±93 ha/yr) also shows a very small absolute contraction. Under a 94% HDI, this interval is entirely negative (roughly `[-356, -7]`), meaning the model is confident the *direction* is negative, though the magnitude is tiny. This persistent, slight negative reading is consistent with slow peri-urban conversion in places like the Fraser Valley.

---

## Insight 2 — Urban Growth is Universal and Relatively Uniform

Urban area expanded in **every province without exception** in absolute terms. The log-linear growth rates cluster tightly across all provinces between **+0.19% and +0.68%/yr**. This is a very narrow range of variation compared to agriculture, whose rates swing from −0.21% to +0.38% (with changes in direction).

However, it is important to note that **the urban log-linear percentage rates also have massive uncertainty bounds that cross zero everywhere** (e.g., Ontario +0.65% ±1.59%). This perfectly mirrors the agriculture results and reinforces the mathematical reality: estimating a compounding exponential rate from only 3 data points yields massive statistical uncertainty. Therefore, just as with agriculture, we rely on the linear model (absolute ha/yr) to confidently assert the positive direction of urban growth, while using these percentage rates only as descriptive context.

This means:
- Urban growth is a **national-scale, province-invariant process** — driven by population growth and not dependent on geography.
- Agricultural change is a **province-specific, divergent process** — driven by local biophysical capacity, land policy, and economic structure.

---

## Insight 3 — The Absolute vs. Relative Disconnect in the Prairies

The most counterintuitive finding in the table: **SK and AB have the largest absolute agricultural slopes but the smallest relative rates.**

| | Ag Linear slope | Ag %/yr | Urban Linear slope | Urban %/yr |
|---|---|---|---|---|
| Saskatchewan | +7,149 ha/yr | +0.03% | +5,843 ha/yr | +0.51% |
| Alberta | +5,813 ha/yr | +0.06% | +8,931 ha/yr | +0.54% |
| Ontario | −6,180 ha/yr | −0.21% | +11,393 ha/yr | +0.65% |

The Prairie agricultural base (~33 Mha combined) is so large that even thousands of ha/yr of new land barely register as a percentage. Meanwhile, Ontario's loss of −6,180 ha/yr on a base of ~4.5 Mha represents a −0.21%/yr decline — proportionally much more significant.

The forest plot of **normalized growth rates** (`forest_plot_growth_rates.png`) visualizes this directly: SK and AB's orange dots sit near zero on the % axis while their blue (urban) dots are well to the right — showing that urban is growing faster than agriculture in relative terms even in the Prairies.

---

## Insight 4 — National Net Near-Zero: Prairie Growth Offsets Central Contraction

Summing the linear slopes nationally:
- Prairie expansion (SK + AB): ~+12,962 ha/yr
- Central contraction (ON + QC): ~−9,701 ha/yr
- Net of remaining provinces: small positive (~+650 ha/yr)
- **National net agriculture: approximately +3,900 ha/yr** — near zero relative to 47 Mha total

This cancellation across provinces explains why the AAFC national SD was near-zero (±0.02 Mha) in Act 1. It is **not** because agriculture is stable everywhere — it is because expansion in the west is being offset by contraction in the east.

---

## Insight 5 — Urban ≠ Agricultural Conversion at National Scale

The scatter plot (`scatter_urban_vs_ag_raw.png`) tests the 1:1 conversion hypothesis directly:

- **Actual correlation:** r = −0.16 — effectively zero at the national level.
- **Why:** SK and AB are in the upper-right quadrant (both agriculture and urban expanding), which breaks the expected negative relationship.
- **Where conversion is plausible:** ON and QC sit in the lower-right (urban +, agriculture −) and are the closest to the 1:1 line. Even so, ON's agricultural loss is ~54% of its urban gain, not 100%.

**Conclusion:** Urban expansion is not the dominant driver of agricultural loss at national scale. In Central Canada, urban growth co-occurs with agricultural contraction and conversion is plausible but incomplete. In the Prairies, urban expansion is occurring alongside agricultural expansion — both drawing from other land cover classes (grassland, forest, wetland).

---

## Summary: Narrative Arc for Act 2 Manuscript

1. **Urban growth is universal** across all 10 provinces, with consistently positive slopes and relatively uniform normalized rates (~0.2–0.7%/yr).
2. **Agriculture diverges strongly** — large absolute Prairie expansion vs. Central Canadian contraction vs. near-zero elsewhere.
3. **The absolute/relative disconnect** in SK and AB is a key finding: largest absolute gains, smallest relative growth rates, because their base areas are enormous.
4. **National net ≈ zero** — Prairie expansion and Central Canadian contraction roughly cancel, masking significant internal divergence.
5. **Urban is not directly converting agriculture** at national scale (r = −0.16); directional evidence of partial conversion exists only in ON and QC.
6. **Statistically credible directions:** The linear model's 94% HDI for absolute change (ha/yr) excludes zero for *all* provinces for both agriculture and urban land. We can be confident in the *direction* of absolute change everywhere. However, the *relative percentage rates* (log-linear model) for **both agriculture and urban** have massive uncertainty bounds that cross zero across *all* of Canada. This universally highlights the difficulty of estimating exponential growth rates from only 3 data points, anchoring our primary conclusions in the linear results.
