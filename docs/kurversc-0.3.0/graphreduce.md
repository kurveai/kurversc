# What GraphReduce adds to KurveRSC

GraphReduce turns a connected history into features for one entity at one forecast time. Two customers can each have four reviews and the same last review date. One posts regularly. The other posted three times in a burst, then disappeared for weeks. The features preserve that difference.

## Three capabilities used in the churn experiments

- **Linked attributes.** Follow a relationship and summarize the records on the other side. For a customer, that can mean the prices of products they reviewed. For a product, the same operation can describe its reviewers. GraphReduce reuses its existing SQL feature families on rows KurveRSC has aligned to each forecast cutoff.
- **Event tempo.** Measure how concentrated events are and how their frequency changes over several time scales. This distinguishes sustained activity from a short burst.
- **Time to return.** Compare the current wait with completed gaps that lasted at least as long. GraphReduce reports how often an event followed within the forecast horizon and how many gaps qualified. The unfinished wait stays out of that count.

The local GraphReduce research code also adds tools for tracking changes in group membership, summarizing prior interactions, measuring how fresh the evidence is, and comparing rates across different exposure levels. These are reusable capabilities. The churn experiment does not establish a separate gain for each one.

## Where the operations live

GraphReduce now owns request-time joins, ancestor availability, direct and
linked reductions, payload selection, event timing, peer rates, relationship
state and propagation. Its `request_graph` and `request_families` modules
provide these operations to other callers. Under a field limit, a bounded
training sample ranks eligible payloads by observed coverage and variation.
Unresolved ties at the boundary are omitted. If the ranked fields miss
an entire varying role, GraphReduce shares the slots across roles while
retaining selected keys. Newly admitted text trades positive length counts
and rates for distinct counts and rates. The direct reduction keeps its
feature budget. [GraphReduce #42](https://github.com/wesmadrigal/GraphReduce/pull/42)
contains the implementation and output-width test.

KurveRSC owns task masking, training supports, historical refits, learner
adapters and forecast selection. [The run guide](README.md) identifies the
companion implementation and explains how to generate the historical evidence.

## Earlier benchmark snapshots

The December 19 and early December 20 research runs shared the same GraphReduce code. The current run uses the extracted request operations and bounded field selection described above. Those runs differed in **how KurveRSC used those features**. It chooses a training window using distinct entities, class balance and date coverage. It compares the existing forecast with two equal-weight blends, one using a plain second model and one using the additional GraphReduce features. A blend must improve both earlier periods and pass an adjusted statistical check. The original forecast remains the fallback.

[Worked example](../../output/figures/kurversc-graphreduce.png) · [Historical comparisons](../../kurversc/history_generation.py) · [Window selection](../../kurversc/adaptive_support.py) · [Forecast decision](../../kurversc/support_policy.py)
