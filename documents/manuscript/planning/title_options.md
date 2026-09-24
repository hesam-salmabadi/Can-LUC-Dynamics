# Title options

**Decided:**

> Projecting Agricultural Land-Use Change Across Canada

Chosen without a subtitle. It names the payload (projection), the object
(agricultural land-use change) and the extent (Canada), and stops there.
"Agricultural" alone is defensible even though urban is modelled throughout,
because urban enters the model as the competing pressure on agricultural land
rather than as a subject in its own right.

The rest of this file records how that was reached and what the alternatives
were, in case the framing is revisited.

Previous title, before the Ontario subtitle was removed:

> A Scalable Framework for Modeling Agricultural Land-Use Trajectories in
> Canada: Pilot Application in Ontario

## The scope question is settled

The paper is the Canada-wide version of Rakotoarinia et al. (2023, *Environ
Monit Assess* 195:815; Lapen is a co-author on both), which applied Dyna-CLUE to
38,761 km2 of eastern Ontario: four land-use classes, ACI 2014--2020, logistic
regression for location suitability, neighbourhood enrichment, a conversion
matrix with elasticities, five scenarios, three horizons, thirty simulations per
scenario, concordance-matrix validation.

So the scenario and projection half stays. It is the point of the paper, not an
unfinished appendage, and the title should say that the work projects land use
under scenarios rather than only that it models trajectories.

## What this reframes

The trend analysis is not a parallel contribution. It is the **demand module**,
rebuilt. Rakotoarinia et al. derive demand from "parsimonious linear
relationships (linear regression) between the surface areas of the two main land
uses (urban and agriculture) and time", fitted to a single product over seven
years.

That is defensible over 38,761 km2 and seven consecutive ACI vintages. It is not
defensible over Canada, and the reason is now documented rather than asserted:

- The Annual Crop Inventory's national series falls 6.1 Mha and then rises
  4.8 Mha over the same period, so a line fitted to it returns the position of
  the window rather than a rate of change.
- No single product survives comparison with the Census; every pair disputes
  between a sixth and a third of the cropland pixels.
- Fitting the five products separately gives national trends from -0.020 to
  +0.168 Mha/yr, of opposite sign.
- Even done jointly and carefully, the national point estimate is not quotable:
  its sign turns on which AAFC vintages exist.

**A regional method that breaks at national scale, and what replaces it, is the
methodological spine of the paper.** That is a stronger framing than either
"framework" or "measurement study" on its own, and it is what the title should
carry.

It also has a structural consequence for Section~3.3: demand must be stated as
the Dyna-CLUE input it is, taking its trends from the joint estimation, with the
scenarios as departures from that baseline.

## Options

**A. Current**

> A Scalable Framework for Modeling Agricultural Land-Use Trajectories in Canada

Accurate but says nothing about scenarios or projection, which is the payload,
and nothing about scale being the difficulty.

**B. Names the payload (recommended)**

> Projecting Agricultural Land-Use Change Across Canada: A Scenario-Based
> Framework Built on Harmonized Earth Observation Products

Says what the reader gets (projections under scenarios), over what extent
(Canada), and on what basis (several products reconciled, not one trusted). The
subtitle earns its place by naming the input problem that the Ontario-scale
version did not face.

**C. Leads with the scale-up**

> From Region to Nation: Scenario-Based Projection of Agricultural Land-Use
> Change Across Canada

Most explicit that this extends a regional method, and positions the paper
against Rakotoarinia et al. directly. Strongest if that paper is the intended
point of comparison; weaker as a standalone title, since it describes the
paper's relationship to another work before describing the paper.

**D. Keeps the current phrasing, adds the horizon**

> A Scalable Framework for Projecting Agricultural Land-Use Trajectories Across
> Canada to 2060

Smallest change that fixes the main omission: "Modeling" becomes "Projecting",
"in" becomes "Across", and the horizon appears. Use this if the current title
has already circulated and continuity matters.

## Outcome

**B** without its subtitle. The head of this file has the final wording. The
subtitle named the input problem -- five products, none trustworthy alone --
which Section 3.3 and the results now carry in full, so the title does not need
to.
