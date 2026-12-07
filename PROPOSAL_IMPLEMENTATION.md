# Proposal implementation review

Source: ../Final_Project_Proposal.pdf (all three pages), read 2026-11-08.
Upstream commit: b352a143e635d744b3c68e869c5a728a90ef8021.

## Research contract

- Freeze the released seed-42 CNN; do not retrain.
- Main pair: Transient (3) versus Under-Freq (5), both prediction directions.
- Control pair: SLG Fault (1) versus 3-Phase Fault (2).
- Explain the signed pre-softmax gap z_P - z_Q, where P is the prediction.
- Separate correct predictions and true-Q/predicted-P confusion cases.
- Shared grid: Va, Vb, Vc, frequency by ten 50-sample windows.
- Compare LIME, Integrated Gradients and reference-segment Occlusion.
- H1: top signed-positive units versus equal-budget random and near-zero units;
  report event-level paired differences and uncertainty.
- H2: channel-scaled noise; overall accuracy, flip rate and gap changes;
  explanation comparisons only among unchanged predictions, without discarding
  flipped cases from overall performance reporting.
- Report physical consistency separately; method agreement is not correctness.
- Freeze formal choices in a dated decision log before formal runs.

## Verified code implications

1. Use outputs_revision/checkpoints/1D-CNN_proposed_seed42.pt with
   outputs_revision/paper_artifacts/per_seed_predictions.npz, not an arbitrary
   checkpoint from the older models/ directory. Verify reconstructed test labels
   and predictions before attributing anything.
2. The generator creates 50,000 events with global seed 0, then shuffles. Its
   n_events argument does not safely describe smaller datasets because the label
   vector is hard-coded. Preserve 50,000 and the original stratified split.
3. Normalization is per event and channel across the entire waveform. Raw-space
   interventions must rerun normalization. The pilot differentiates through that
   normalization for IG so the explained function and intervention function agree.
   This can couple samples across time and must be stated in interpretation.
4. Transient does not use fs_idx: its swing is multiplied by a gradual ramp over
   the window. Under-frequency uses fs_idx and a finite frequency ramp. A future
   controlled-onset experiment needs a separate, parameterized simulator that
   preserves every other random factor, rather than shifting arbitrary arrays.
5. The original compute_cnn_shap averages absolute attributions over classes and
   events. Those global outputs are background, not signed contrastive evidence.
6. The generator uses linspace including the endpoint, so sample intervals are
   slightly larger than 1 ms. Preserve upstream data for checkpoint reproduction;
   the proposal's 50 ms grid is nominally 50 samples.

## Implemented first milestone

contrastive_xai.py is an explicitly labeled pilot. It reconstructs the data/split,
checks the revision checkpoint, picks training-only Normal reference events by
pre-event channel RMS distance, computes raw-input IG with trapezoid quadrature,
reports completeness residuals, aggregates signed contributions, and measures gap
drops under positive-top, random and near-zero segment replacement.

The reference matching rule is provisional: first-100-sample RMS does not ensure
all operating conditions match. The pilot saves reference IDs for inspection.
No physical-consistency claim is made from these references or replacements.

Run from this repository with the local Anaconda Python:

```powershell
python contrastive_xai.py --events-per-group 1 --steps 64 --random-repeats 10
```

Each output directory is write-once. The decision log is saved before data
generation/evaluation, including hashes, seeds and sampling/replacement settings.
The default output is outputs_contrastive/pilot. Use --output for a new run.
Dependencies: numpy, torch >= 2.0, scikit-learn. SHAP is not needed by this runner.

## Initial remaining scope (2026-11-08; completed status below)

- LIME: fixed perturbation and weighted surrogate fitting, repeated seeds, local
  fit diagnostics, same gap and grid.
- Occlusion: reference windows, same gap; boundary-jump and plausibility checks.
- IG: convergence assessment and reference-sensitivity comparison. A completeness
  residual alone is a diagnostic, not proof of trustworthy attribution.
- Faithfulness: larger prespecified sample, event-level bootstrap intervals,
  replacement artifact diagnostics and plots; no significance claim from pilot.
- Noise: channel-scaled levels, repeated seeds, flips and unchanged-subset
  overlap/rank/faithfulness metrics.
- Controlled simulator onset/strength interventions with factors held fixed.
- Domain-source verification of expected channels/time ranges before examining
  formal attribution results; no external physics expectations validated yet.
- Formal dated protocol specifying sample sizes, seeds, method settings,
  references, budgets and noise scales before the formal run.

The pilot implements the proposal's immediate IG milestone; it does not claim to
complete the three-method study or to produce formal results.

## Local pilot validation

Completed outputs_contrastive/pilot_v2 with one event per available group,
64 integration steps and 10 random replacement repeats. Test accuracy: 0.9732.
Agreement with the revision's released predictions: 7498/7500 (99.9733%).
The differentiable PyTorch normalization differs from NumPy by up to 0.00110
in logits on the eight-event preprocessing check. Exact prediction reproduction
is therefore not claimed; the two discrepancies require review before formal
sampling. The pilot selects P using the local model's actual prediction.
Six events were explained: four main-pair groups and two correct control groups;
there were no control-pair confusion events to sample. Absolute IG completeness
residuals ranged from 0.0103 to 0.0328. Convergence/reference checks remain needed.
The earlier outputs_contrastive/pilot records the initial preprocessing-tolerance
failure; pilot_v2 retains the completed run separately.

Independent checks passed for IG completeness on an analytic linear model and
for channel/time-window replacement indexing. No formal H1/H2 inference is made.

## Completed comparison (2026-11-22)

The requested three-method comparison, noise stability and generator/domain
consistency analyses are now implemented and executed. The authoritative report
is `outputs_contrastive/full_comparison/report.html`; `summary.json` stores all
grouped results and `verification.json` records the completion checks.

- Reused the original fixed stratified 750/7,500 test sample. Clean attribution
  and H1 comparison cover 238 main-pair and 238 control-pair eligible events.
- Implemented fixed-grid LIME with 1,024 training and 256 held-out masks,
  weighted ridge, three mask seeds and local-fit diagnostics; raw-input IG with
  512 steps; and reference-segment Occlusion with 50-point window and stride.
- Shared signed targets, grids, references and random replacement sets. Reported
  budgets 1/2/4/8, event-level uncertainty, paired method differences, prediction
  directions, and correct/confused groups. No negative contribution fills a
  positive-support replacement budget.
- Completed three channel-scaled noise levels with three seeds: 6,750 prediction
  evaluations across all 750 events and 2,142 main-pair noise realizations.
  All prediction flips remain in performance statistics. Explanation stability
  and noisy faithfulness use unchanged-prediction realizations, with within-event
  seed averaging before bootstrap. The all-event gap metric consistently uses
  the fixed Transient-minus-Under-Freq gap.
- Compared alternative training references and 512/1,024-step IG for a fixed
  63-event stratified subset. Important-window IG rankings were identical at
  these two integration resolutions on that subset, but changing references
  caused substantial attribution changes.
- Replayed all 750 selected events exactly with read-only generator metadata;
  evaluated true per-event effect support and channel/time contributions.
  Domain expectations were recorded before the new comparative attribution run.
- Tested 48 fixed generator families with onset and strength interventions while
  holding background/noise fixed; 47 were eligible for the fixed main-pair
  explanation target. No score-monotonicity assumption was imposed.
- Completed boundary-jump and training-only empirical signal-envelope checks.
  These do not certify that replacement inputs are in distribution.
- Added a clearly labeled post-hoc voltage-component probe after observing
  voltage attributions in Under-Freq cases. It is not presented as preregistered.

Five numerical/methodological tests passed. Seven actual-data cases (four clean,
three noisy) were independently recomputed for all methods, matching saved maps
exactly. The audit checked held-out sample membership, training-only Normal
references, equal shared random controls, positive rankings, all required stage
counts and report/data hashes. All four report figures were visually inspected.

At budget four on the main pair, mean Top-minus-Random drops were 4.408 (IG),
4.729 (LIME), and 4.464 (Occlusion). H1 is supported in this setting; LIME's small
advantage is budget-specific, not a universal ranking. Low-noise Top overlap was
about 0.81 for IG/LIME and 0.79 for Occlusion despite unchanged predictions,
supporting the H2 pattern. Physics consistency is partial, not a causal guarantee.
Alternative-reference Top overlap of about 0.33-0.36 is a material limitation.

The new differentiable wrapper uses the exact upstream NumPy normalization
forward and an analytically checked normalization Jacobian. Two published test
predictions still differ on this machine; matching the published prediction file
exactly is not claimed. All comparisons use the same frozen local checkpoint.
The study is exploratory because prior IG results were already inspected. It
does not establish real-grid validity or operator decision benefits, and no
stakeholder interviews have been fabricated.

## Draft evidence tooling (2026-11-24)

The computational material is available to begin a draft; this is not a claim
that student-authored analysis, stakeholder reasoning or AI-use reflection has
been completed or that the course submission is compliant.

- Added `prepare_xai_inputs.py` and `run_xai.py`: deterministic input preparation,
  current-date reconstruction provenance when a legacy sample file is missing,
  verification and evidence export without rerunning the early IG pilots.
- Added `xai_draft_materials.py`: waveforms/references plus signed maps, complete
  replacement curves for an actual H1 failure, method disagreement, alternative
  reference, unchanged-prediction low-noise and confused-prediction examples.
  Five diagnostic categories refer to three distinct events. Their post-hoc
  selection rules are explicit and do not change full-cohort statistics.
- Exported every non-positive budget-four main-pair H1 record: two IG and one
  Occlusion case; no LIME failure was fabricated to balance the examples.
- Exported 750 inclusion/exclusion rows, recorded-timestamp decision chronology,
  practitioner excerpt/page cards and blank student interpretation questions.
- Added an artifact manifest and `validate_draft_materials.py`. Hashes, linked
  assets, sample identities, reference identities and all failure exports were
  checked. Student response/interpretation columns survive re-export.
- Eight numerical/tooling tests passed; the single-entry draft workflow also
  passed the existing seven actual-data recomputation checks.

Entry point: `draft_materials/index.html`. The course requires students' own
report analysis/prose. Stakeholder evidence-to-decision mapping, failure-case
interpretation, usefulness claims and truthful AI-use disclosure remain human
work; the exporter does not manufacture these.
