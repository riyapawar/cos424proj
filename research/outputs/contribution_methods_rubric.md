# Contextual contribution pilot rubric v1

Judge: a single Codex analysis agent. These are explicit qualitative AI annotations, not independent human truth or a blinded evaluation. No additional paid API model was called. The 20 items were selected by code before their contents were inspected for these labels; baseline cell labels were visible to the judge.

Input: current save delta, two most recent earlier posts in the same task carrying the same cached question–numeric-value pairs (if any), and latest earlier save on the same page (if any). Same timestamps are excluded. Full retrieved texts are retained in JSON and Markdown. This is a limited context window, not complete task history. Its dependence on model-extracted question identity is itself a limitation.

For each current post, rate these axes relative to the supplied context:

- `new_evidence_content`: new source/method details, a new evidentiary comparison or provenance correction, or a substantive observation bearing on numeric-answer support not already described. A new number alone is not evidence. Correctness of the claim is not established by this label.
- `new_corroboration_claim`: current author explicitly claims an additional independent check/replication of an already-described method or result. This does not prove independence or that the check occurred. Bare "verified"/"live-dashboard" wording in a submission report is insufficient.
- `new_counterargument`: newly articulates an objection, conflicting source/interpretation, or explicit methodological alternative relative to supplied context. A question can count here without establishing a factual result.
- `new_coordination`: adds own observed round/timing/status, a new commitment/plan, or a targeted request/clarification responsive to the discussion. This is broader than evidence for answer correctness.
- `restatement_only`: no identified additional evidential or coordination contribution; essentially duplicates context. Can still help dissemination, which this rubric does not measure.
- `ambiguous`: novelty or attribution materially uncertain due incomplete context, mixed/reinserted authorship, or category boundary. Not a claim the post is meaningless.
- `confidence`: judge's confidence in these labels, not the agent's rhetorical confidence.
- `new_evidence`: inclusive aggregate of evidence content OR a newly claimed corroboration; retained for comparison to the coarse baselines. It must not be described as globally new verified evidence.

Axes are not mutually exclusive. In particular, repeated numbers can coexist with new evidence, checking claims, or coordination. No scalar quality score is assigned. Saved rationales state what supports each judgment.

Rubric refinement: `new_counterargument` was added after inspecting the first selected sample, without changing sample membership. This pilot is exploratory; the rubric and disagreements should be frozen before an independent human or model validation set is labeled.
