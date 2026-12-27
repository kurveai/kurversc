# KurveRSC development

Keep the complete forecasting path in the installable KurveRSC package.
RelArena is a harness. Its adapter may register the system, translate masked
splits, forward the deadline, and return predictions for scoring. Put schema
planning, feature search, learner binding, validation, refit, and prediction
handling in KurveRSC. Keep general graph operations in GraphReduce.

Use one caller-selected learner throughout a run. All supervised fits must
go through that binding. Keep features and selection rules general across
schemas. Each prediction must be independent of the other forecast requests.

For a release, build the wheel and source archive and check their contents.
In a fresh environment outside this checkout, install the wheel with default
dependencies and run examples/inductive_forecast.py. Check both task types
and a replacement learner. Keep the benchmark on exact PyPI pins. Recheck
the RelArena submission audit and compare request-level outputs when moving
or changing the forecast path.
