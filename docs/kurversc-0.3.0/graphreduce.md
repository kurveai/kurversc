# What GraphReduce adds to KurveRSC

GraphReduce turns a connected history into features for one entity at one forecast time. Two customers can each have four reviews and the same last review date. One posts regularly. The other posted three times in a burst, then disappeared for weeks. The features preserve that difference.

## Three capabilities used in the churn experiments

- **Linked attributes.** Follow a relationship and summarize the records on the other side. For a customer, that can mean the prices of products they reviewed. For a product, the same operation can describe its reviewers. GraphReduce reuses its existing SQL feature families on rows KurveRSC has aligned to each forecast cutoff.
- **Event tempo.** Measure how concentrated events are and how their frequency changes over several time scales. This distinguishes sustained activity from a short burst.
- **Time to return.** Compare the current wait with completed gaps that lasted at least as long. GraphReduce reports how often an event followed within the forecast horizon and how many gaps qualified. The unfinished wait stays out of that count.

The local GraphReduce research code also adds tools for tracking changes in group membership, summarizing prior interactions, measuring how fresh the evidence is, and comparing rates across different exposure levels. These are reusable capabilities. The churn experiment does not establish a separate gain for each one.

## What changed in KurveRSC

All 43 GraphReduce source files match across the December 19 and 20 run snapshots. The latest change is **how KurveRSC uses those features**. It chooses a training window using distinct entities, class balance and date coverage. It compares the existing forecast with two equal-weight blends, one using a plain second model and one using the additional GraphReduce features. A blend must improve both earlier periods and pass an adjusted statistical check. The original forecast remains the fallback.

[Worked example](../../output/figures/kurversc-graphreduce.png) · [Feature assembly](../../kurversc/request_families.py) · [Window selection](../../kurversc/adaptive_support.py) · [Forecast decision](../../kurversc/support_policy.py)
