# Decision Log — Power-Grid Fault Classification and Contrastive Explanations

**Xirui Li, Ruoxi Wang, and Gengchen Ding**  
Lehigh University · DSCI 498 / ECE 350/450

This retrospective summary was compiled from `decision_timeline.csv`, `protocol.json`, and `selection_protocol.json`. All recorded dates below are UTC. The timeline identifies the original pilot logs by path and hash. Their contents were unavailable when this summary was compiled.

| When | Recorded decision or activity | Rationale or consequence | Evidence |
|---|---|---|---|
| Nov. 9, 2026 | The timeline lists two pilot logs, an H1 single-sample log, and an H1 10% test log. | These entries document the progression of early testing. The full protocol records that an earlier IG H1 pilot had already been viewed, so it describes the comparative and noise study as exploratory. | `decision_timeline.csv`, `protocol.json` (prior evidence) |
| Nov. 22, 2026 | Fix the contrast between the original predicted class and its paired alternative. Compare IG, LIME, and Occlusion on the same 40 channel–time units. Select Normal references from training data. | Holding the target and grid constant makes the methods comparable. Restricting references to training records limits leakage. | `protocol.json` |
| Nov. 22, 2026 | Use four replaced windows as the primary H1 budget, with one, two, and eight also evaluated. Compare top positive windows with random and near-zero windows. Average 100 random replacements within each event and bootstrap paired event-level differences. | Matched budgets and shared random controls isolate the comparison of selection rules. Event-level resampling respects the unit of analysis. | `protocol.json` |
| Nov. 22, 2026 | For H2, keep the clean target and reference fixed, track prediction flips, and compare explanations on realizations with unchanged predicted classes. | This checks whether attribution locations shift while the predicted label remains stable. The stability result applies to the retained subset. | `protocol.json` |
| Nov. 22, 2026 | Convert a NumPy Boolean to a JSON Boolean in the LIME diagnostics before saving any event result. | The protocol records this as a serialization fix with no experiment settings changed. | `protocol.json` (implementation revisions) |
| Nov. 24, 2026 | Select post-hoc examples using explicit rules. Event 18044 illustrates a weak IG replacement result and method disagreement. Event 7332 illustrates reference sensitivity and misclassification. Event 13864 illustrates attribution changes under low noise with an unchanged prediction. | The examples diagnose specific behaviors. Their selection did not affect cohort statistics, and they are not representative samples. | `selection_protocol.json` |
| Date unavailable | The timeline marks the voltage-probe protocol as post-hoc and gives no source timestamp. | Treat it as a supplementary diagnostic when describing the order of analyses. | `decision_timeline.csv` |
