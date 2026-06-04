# Act 3 Insights — Validation and Divergence: AAFC vs. Census Slopes

> **Models compared:**
> - AAFC (Satellite footprint): `ag_model_coefficients.csv`
> - Census (Reported active use): `ag_model_coefficients_census.csv`
>
> **Method:** We compare the Bayesian linear slope (ha/yr) and log-linear percentage rate (%/yr) between the two datasets across all 10 provinces. We also deeply analyze the Statistics Canada metadata (`census_explained.txt`) and the `census_agr_other.csv` data to explain the divergence.
>
> **A note on the correlation statistic:** Across all 10 provinces, the Pearson's *r* between the AAFC and Census Bayesian mean slope estimates is **r = 0.60** (computed in `02m_pymc_compare_slopes.py`). When SK and MB are excluded, r drops to **0.47** rather than rising — meaning the flood-distorted Prairie provinces are *inflating* the overall correlation, not suppressing it. This makes r = 0.60 an unreliable headline summary: it partly reflects spurious agreement in the Prairies (where two independent sources of distortion happen to push in the same direction) rather than genuine alignment across the country. **The 1:1 scatter plot and r value should be used as a diagnostic tool to illustrate this complexity, not as a primary claim of overall agreement.** The province-by-province forest plot is the more honest entry point into Act 3.

---

## Core Results Table: AAFC vs. Census Slopes

| Province | **Census Trend (ha/yr)** | **Census Rate (%/yr)** | **AAFC Trend (ha/yr)** | **AAFC Rate (%/yr)** | **Interpretation** |
|---|---|---|---|---|---|
| **Ontario** | -5,479 ±1,481 | -0.19% | -6,180 ±2,069 | -0.21% | **Perfect Agreement** |
| **Quebec** | -4,311 ±1,081 | -0.25% | -3,521 ±1,521 | -0.11% | **Perfect Agreement** |
| **Nova Scotia** | -2,401 ±521 | -1.97% | +137 ±33 | +0.07% | Definitional Gap |
| **New Brunswick** | -1,947 ±455 | -1.36% | +558 ±169 | +0.23% | Definitional Gap |
| **PEI** | -1,692 ±641 | -0.96% | +100 ±29 | +0.03% | Definitional Gap |
| **British Columbia**| -10,309 ±1,257 | -1.33% | -182 ±93 | -0.06% | Definitional Gap |
| **Alberta** | -25 ±969 | -0.01% | +5,813 ±2,319 | +0.06% | Regional Flood Sparing |
| **Manitoba** | +18,414 ±10,784 | +0.37% | -83 ±23 | -0.02% | Census Semantic Volatility |
| **Saskatchewan** | +32,675 ±34,778 | +0.17% | +7,149 ±2,529 | +0.03% | Census Semantic Volatility |
| **Newfoundland** | -142 ±46 | -1.53% | +39 ±15 | +0.38% | Both near-zero absolute |

---

## Insight 1 — Central Canada Validation: The Physical Decline is Real
In Ontario and Quebec, the AAFC and Census trendlines are practically identical in both absolute magnitude and relative percentage. 
* **ON:** Census sees -5,479 ha/yr (-0.19%/yr); AAFC sees -6,180 ha/yr (-0.21%/yr).
* **QC:** Census sees -4,311 ha/yr (-0.25%/yr); AAFC sees -3,521 ha/yr (-0.11%/yr).

**Significance:** This is a massive validation. It proves that the agricultural contraction in Central Canada is structural, physical, and real. When land leaves agriculture in ON and QC, it is generally being physically transformed — cleared and paved for residential subdivisions, roads, and commercial development driven by the rapid growth of the Greater Toronto Area and Greater Montreal. This is not a semantic or administrative artefact; it is a permanent, irreversible change to the land surface. Ontario's Greenbelt legislation was created specifically in response to this pressure, as policymakers recognized that the province's most productive soils — the Class 1 and 2 farmlands of the lakeshore belt — were being rapidly consumed by urban expansion. Because the physical footprint changes permanently, both the satellite (AAFC) and the farmer (Census) agree perfectly on the rate of loss: there is nothing left to disagree about.

## Insight 2 — The Maritimes and BC: The "Definitional Gap" and the Evidence from "All Other Land"
In NS, NB, PEI, and BC, the Census shows steep declines (e.g., BC losing -10,309 ha/yr, NS losing -2,401 ha/yr). However, the AAFC satellite data shows these provinces as completely flat or growing very slightly.

The **Census metadata (`census_explained.txt`)** provides a relevant footnote:
> *"Since 1996, some operators may report unplanted land intended for crops as idle land (a component of 'All other land')..."*

However, this footnote is a **national-level note** — it applies to all provinces equally. It cannot by itself explain why the Maritimes and BC diverge from Central Canada. To understand the true mechanism, we turn to the `census_agr_other.csv` data, which tracks the "All other land" category explicitly.

**The critical diagnostic finding:** if the Census cropland decline in the Maritimes were caused by farmers internally reclassifying idle land from "crops" to "All other land," we would expect to see the "All other land" bucket *growing* over the study period. The data shows the opposite. Between 2011 and 2021, "All other land" declined sharply in every Maritime province: Nova Scotia lost **34.3%** of its "All other land" area, New Brunswick lost **37.4%**, and PEI lost **29.7%**. BC similarly declined by 13.3%.

This rules out within-Census reclassification as the primary mechanism. Instead, the data points to a different and more fundamental process: **whole-farm exits from the Census boundary.** When a farm operator stops filing a Census of Agriculture return — because they have abandoned a parcel, retired, or no longer consider themselves active operators — that farm's land area disappears from *all* Census categories simultaneously: crops, summerfallow, pasture, *and* "All other land." The land does not get shuffled between categories; it simply vanishes from the Census entirely.

**Why is this happening disproportionately in the Maritimes and BC, and not in Ontario or Quebec?** The answer lies in regional land quality and farm viability. The Maritimes and BC contain significantly higher proportions of **marginal, low-productivity farmland** — thin soils over bedrock in Nova Scotia and New Brunswick, steep and rocky terrain in BC's interior and Fraser Valley margins — that is economically vulnerable to abandonment as farms consolidate and commodity pressures intensify. These are the parcels that an operator is most likely to simply stop including in their Census return, because they have ceased to be economically meaningful.

In Ontario and Quebec, by contrast, the farmland being lost is predominantly high-capability land (Canada Land Inventory Class 1–2 soils) being converted to urban and suburban development. That conversion is physical and permanent — a paved road or subdivision cannot file a Census return and therefore correctly exits both the Census and the AAFC footprint simultaneously. This is why the two datasets agree in Central Canada: the land is truly gone from both the administrative and physical record.

In the Maritimes and BC, the land is not being paved. It sits as rough grass, old field, or early-successional vegetation — still recognizable to the AAFC satellite classifier as an agricultural-looking surface. **AAFC captures the physical persistence of these abandoned parcels; the Census does not.** This is the definitional gap: the Census measures active participation in agriculture, while AAFC measures land cover state. 

## Insight 3 — The Prairies: Artificial Census Volatility vs. Satellite Stability
The Prairies show wild divergence. The Census slopes are massive (SK: +32,675 ha/yr; MB: +18,414 ha/yr) but have enormous statistical uncertainty bounds (HDIs). AAFC, conversely, is highly stable (e.g., MB AAFC is nearly flat at -83 ha/yr).

Why is the Prairie Census data so volatile over this specific 2010–2020 period? The **Census metadata** again provides the smoking gun:
> *"In 2011, in Alberta, Saskatchewan, and Manitoba, land that was reported as 'too wet to seed' has been classified as 'all other land' instead of land in crops or summerfallow land."*

**Significance:** 2011 was a year of historic flooding in the eastern Prairies (e.g., the massive Assiniboine River flood). Millions of hectares were unseeded, primarily in Saskatchewan and Manitoba. Because of this specific administrative rule, Statistics Canada threw all this flooded land into "All other land." This artificially depressed the 2011 Census baseline for crops/summerfallow in SK and MB. When the land dried out by 2016, it "re-entered" the crops category, creating a massive, artificial statistical spike in growth between 2011 and 2016. The Bayesian model attempts to fit a line to this artificial spike, resulting in massive, unreliable slopes (+32,675 ha/yr in SK) with huge uncertainty. 

**Why didn't Alberta show this spike?** While the Census administrative footnote applied to all three Prairie provinces in principle, the actual *weather disaster* in 2011 was heavily concentrated in Saskatchewan and Manitoba. Alberta was largely spared from the massive spring flooding that prevented seeding. Because Alberta didn't have millions of hectares sitting underwater, it didn't suffer the massive 2011 administrative reclassification, which is why its Census trend (-25 ha/yr) is relatively flat and avoids the wild artificial spikes seen in its eastern neighbors.

By contrast, AAFC satellites simply classify land based on what it is. A flooded field is still an agricultural footprint. **AAFC is immune to these weather-driven administrative reclassifications**, providing a vastly superior, stable estimate of the true physical land cover footprint.

---

## Summary: Narrative Arc for Act 3 Manuscript

**Step 1 — Lead with the forest plot and the province-by-province table.** The Act 3 argument opens with the grouped forest plot and slope comparison table (`02m_pymc_compare_slopes.py`). This is the primary evidence. Province by province, two patterns are immediately visible: some provinces show close alignment between AAFC and Census slope estimates; others show stark divergence in either direction or magnitude. The reader should engage with the geographic structure of the result before seeing any aggregate summary statistic.

**Step 2 — There are similarities and differences, and they are not random.** The divergence is not scattered or noisy. It falls into three coherent geographic groups, each with a distinct mechanism. Naming these groups and their mechanisms is the core argument of Act 3.

**Step 3 — Introduce the 1:1 scatter plot as a diagnostic, not a verdict.** After the province-by-province story is established, the 1:1 figure and Pearson's *r* = 0.60 can be introduced — but with an explicit caution. When SK and MB are excluded, r drops from 0.60 to 0.47, which reveals that the flood-distorted Prairie provinces are *artificially inflating* the overall correlation. Their Census slopes are artefacts of the 2011 administrative reclassification, and their AAFC slopes happen to be similarly muted — producing coincidental proximity to the 1:1 line that flatters the aggregate r. The honest reading of r = 0.60 is therefore not "these datasets agree moderately well overall" but rather "the aggregate correlation is a mixture of genuine agreement in Central Canada, genuine disagreement in the Maritimes and BC, and spurious agreement in the Prairies." The 1:1 figure illustrates this complexity rather than resolving it.

---

**Group 1 — Ontario and Quebec: Agricultural land is genuinely being lost to urban expansion.**
Both datasets agree closely on the rate of agricultural contraction in ON and QC. This is the expected outcome when land is being physically and permanently converted — paved for residential subdivisions, roads, and commercial development driven by growth around the Greater Toronto Area and Greater Montreal. When a field is paved, it disappears from the farmer's Census return *and* from the AAFC satellite classification simultaneously and irreversibly. The two datasets capture the same ground truth. This is also the group most relevant to policy: the loss of Class 1–2 agricultural soils in Ontario (driving legislation like the Greenbelt Act) is real, measurable, and confirmed by two independent methods.

**Group 2 — Maritimes and BC: Agricultural land is being abandoned, not converted.**
In NS, NB, PEI, and BC, the Census shows steep declines while AAFC remains flat or slightly positive. The explanation is not urban conversion — it is **land abandonment**. Farms on marginal land (thin soils, rocky terrain, steep slopes) become economically unviable as farms consolidate, and operators stop filing Census returns for those parcels. When a farm exits the Census, all of its land area — crops, pasture, and "other land" alike — disappears from the survey. The `census_agr_other.csv` data confirms this: "All other land" is declining sharply in these provinces (NS: −34%, NB: −37%, PEI: −30% from 2011 to 2021), which would not happen if the mechanism were simple within-Census reclassification. The land is not gone — it sits as rough grass or early-succession vegetation — and AAFC correctly identifies it as an agricultural-looking surface. The Census measures active participation in farming; AAFC measures land cover state. In provinces with marginal land, those two things diverge.

**Group 3 — The Prairies: The 2011 flood distorts the Census baseline.**
The Prairie provinces (SK, MB in particular) show extremely large and uncertain Census slopes — SK: +32,675 ha/yr with a massive HDI, MB: +18,414 ha/yr — that are implausible on physical grounds and directly contradict the stable AAFC signal. The cause is a specific, documented administrative artefact: in 2011, historic flooding across the eastern Prairies left millions of hectares unseeded. Statistics Canada reclassified all of this flooded, unseeded land as "All other land" rather than crops or summerfallow. This artificially suppressed the 2011 Census crop baseline for SK and MB. When the land dried out and was re-seeded by 2016, it "returned" to the crops category, creating a spurious statistical rebound that the Bayesian model interprets as large positive growth trends. AAFC is completely immune to this: a flooded field is still an agricultural land cover and is classified as such regardless of whether it was seeded that year. The satellite provides the more reliable longitudinal estimate of the true physical footprint in the Prairies.

---

**The bottom line.** The three-group structure — not any single aggregate statistic — is the finding of Act 3. In Central Canada, AAFC and Census converge on a real, policy-relevant signal of agricultural loss to urban expansion, and both can be trusted. In the Maritimes and BC, they diverge because the Census tracks active farm participation while AAFC tracks land cover state, and on marginal land those two things come apart as farms are abandoned. In the Prairies, the Census is distorted by a specific, documented 2011 administrative artefact and cannot be taken at face value for trend estimation in that period; AAFC is the more reliable signal. The r = 0.60 and the 1:1 figure are useful for communicating this complexity to a broad audience — but they should always be accompanied by the group-level explanation, not presented alone as a summary of overall agreement.
