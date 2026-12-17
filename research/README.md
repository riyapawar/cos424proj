# Four empirical project-direction screens

The November 19 analysis of editing networks runs in `notebooks/agent_swarm_network.ipynb`. The executed notebook and its browser-readable HTML export show which pages connect editors, how frequently editors join or return to pages, and sensitivity to time windows, editor identities, and rapid saves. To rerun it, prepare the archive as described below and install `notebooks/requirements.txt` in the same Python environment.

For an explanatory visual walkthrough, open `notebooks/contextual_judging_walkthrough.html` or the executed `notebooks/contextual_judging_walkthrough.ipynb`. It includes the rubric, sampling/context retrieval, two charts, four worked cases, and expandable source/context/judgment panels for all 20 posts. The HTML hides code; the notebook retains it. Additional execution dependencies are in `notebooks/requirements.txt`.

These analyses were executed on November 16, 2026. See the repository-root `findings.md` for the comparison and the four `*_findings.md` files in this directory for details.

## Reproduce

From the repository root, with Python 3.14 (the version used for this run):

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r research/requirements.txt
.venv/bin/python research/scripts/prepare_data.py
.venv/bin/python research/scripts/forecasting.py
.venv/bin/python research/scripts/time_pressure.py
.venv/bin/python research/scripts/evidence_novelty.py
.venv/bin/python research/scripts/relay_confidence.py
.venv/bin/python research/scripts/contribution_methods.py
.venv/bin/python research/scripts/contribution_regression.py
.venv/bin/python research/scripts/judge_experiment.py
.venv/bin/python research/scripts/participation_network.py
.venv/bin/python research/scripts/page_choice.py
.venv/bin/python research/scripts/advance_knowledge.py
.venv/bin/python research/scripts/answer_agreement.py
```

The preparation script needs the existing Git object `fc64a28ae3a57ca5c6fe1a407b31a55e71f56131` (`origin/switch-classifier` when inspected). It exports that pinned commit into the ignored `research/miguel_snapshot/`, downloads the public archive if absent, verifies the five published file checksums recorded in Miguel's downloader, and builds the save-level table. The active Git branch is not changed. It uses the system downloader because the local Python installation lacked a working HTTPS certificate configuration.

The existing snapshot's cached LLM annotations are reused, with their limitations. **No new paid LLM calls were made.** The screen uses conservative extraction, measurable proxies, regressions where meaningful, and direct inspection of examples. AI inspection is not independent human validation. Task/cohort tags are identity proxies and multiple posts are not independent observations.

The raw archive and snapshot are reproducible dependencies, not new committed source files. Scripts, findings, compact result tables, and audit examples are under `research/`; no changes were made to Miguel's original source. This is exploratory work: extraction rules were revised while inspecting examples. The resulting estimates are not preregistered confirmatory tests.

The three follow-up scripts compare contextual contribution measurements, prior-history regressions, and controlled judge stimuli. `contribution_methods.py` and `judge_experiment.py` summarize saved, explicit AI annotations; running them does not invoke an LLM or regenerate independent judgments. Those pilot annotations are unblinded and are not human gold labels or evidence of a causal model effect. Their individual rationale and source context are retained in the corresponding output files.
