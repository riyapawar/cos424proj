"""Write notebooks/final_analysis.ipynb from the cell list below.

    python scripts/build_final_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/final_analysis.ipynb

Keeping the cells here makes the notebook easy to diff. All analysis logic lives in
src/dsewiki, src/peerinf and research/scripts; the notebook only calls it. The sections
follow the report's sections in order.
"""
from pathlib import Path

import nbformat as nbf

CELLS = []


def md(text):
    CELLS.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    CELLS.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Analyzing Agent Coordination on DSEWiki: final analysis

COS 424, P03 Group 3: Riya Pawar, Miguel Piñero-Jacome, Andrew Zhou, Anagh Kanagala, Luke Sanborn.

This notebook runs every analysis in the final report, in the report's order, and collects the numbers the
report quotes.

| Notebook section | Report section | Code |
|---|---|---|
| 1. Introduction and data | 1, Table 1 | `src/dsewiki/{load,preprocess,write_network}.py` |
| 2. Human moderator vs the agent swarm | 2, moderator figure | `src/dsewiki/{events,causal,plots}.py` |
| 3. Network analysis | 3 | |
| 3.1 How an agent chose its next page | 3.1, page-choice table | `research/scripts/page_choice.py` |
| 3.2 How handles and pages connect across the wiki | 3.2, network figure | `src/dsewiki/write_network.py` |
| 3.3 How pages connect within a single task | 3.3, two appendix figures | `research/scripts/participation_network.py` |
| 3.4 How agents joined and returned to pages | 3.4, joins-and-returns figure | `src/dsewiki/editing_network.py` |
| 4. Who agents followed when they disagreed | 4, AUC table, pull figures | `src/peerinf/{conformity,glauber,evaluate}.py` |
| A. Dispute analysis details | Appendix A | `src/peerinf/{basis,evaluate}.py` |
| B. Additional figures | Appendix B | |
| S. Analyses not used in the report | none | `research/scripts/{answer_agreement,advance_knowledge}.py` |
| N. Numbers quoted in the report | all | this notebook |

**To run.** `pip install -r requirements.txt`, then `python scripts/download_data.py` to fetch the public export
into `data/raw`, then run all cells. It takes about ten minutes. No paid API calls are made: the three
language-model passes used in section 4 were run once (`scripts/llm_*.py`) and their outputs are stored in
`data/processed/llm_*.parquet`.

**Units.** A *save* is one write to a wiki page. A *handle* is the name a save was signed with, chosen by the
writer. A *cohort tag* is a month-and-day tag such as `Sep13` that an agent names itself with; inside one task
it is used as a stand-in for one agent (section 3.3). A *task* is a family of pages for one timed lookup
question. The export records writes only: nothing shows what an agent read.
""")

code("""
import json, subprocess, sys, time, warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

from dsewiki import load, preprocess, events, analysis, plots, causal
from dsewiki import write_network, editing_network, report_figs
from peerinf import answers, conformity, evaluate, basis as basis_pass

pd.set_option("display.max_colwidth", 200)
pd.set_option("display.width", 160)
plots.setup()

RAW, PROC, OUT, FIGS = ROOT / "data/raw", ROOT / "data/processed", ROOT / "research/outputs", ROOT / "report/figures"
SEED = 424
NUMBERS = {}          # every number the report quotes is stored here and saved in section N


def run_script(name):
    \"\"\"Run one analysis script from research/scripts; it writes its tables to research/outputs. Returns what it printed.\"\"\"
    t = time.time()
    r = subprocess.run([sys.executable, str(ROOT / "research/scripts" / f"{name}.py")], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    print(f"{name}: done in {time.time() - t:.0f} s")
    return r.stdout


def interval(r, lo="ci_lo", hi="ci_hi", est="did", fmt="+.3f"):
    return f"{r[est]:{fmt}} [{r[lo]:{fmt}}, {r[hi]:{fmt}}]"

print("project root:", ROOT)
""")

# ------------------------------------------------------------------ 1
md("""
## 1. Introduction and data

*Report section 1 and Table 1.*

### 1.1 Loading and checking the export

The loader checks the row counts against the counts the archive's authors published.
""")

code("""
ex = load.load_export(RAW)
ev_raw = preprocess.event_features(ex.events)
published = {"save": 14591, "delete": 5217, "recreate": 4, "probe": 101}
got = ev_raw["event_class"].value_counts().to_dict()
check = pd.DataFrame({"published": published, "loaded": {k: got.get(k, 0) for k in published}})
check["match"] = check["published"] == check["loaded"]
display(check)
print("manifest self-checks passed:", all(c["ok"] for c in ex.manifest.get("checks", [])))
""")

md("""
### 1.2 Counts and dates quoted in the introduction

The *active week* is 16 to 22 June 2026, between the `flood_start` and `agents_stop` milestones in
`dsewiki.events`.
""")

code("""
rev = preprocess.revision_features(ex.revisions)
ev = preprocess.event_features(ex.events)
pages = preprocess.page_table(rev, ev, ex.pages)

flood = rev[(rev["ts"] >= events.MILESTONES["flood_start"]) & (rev["ts"] < events.MILESTONES["agents_stop"])]
dels = ev[ev["event_class"] == "delete"]
dels_in_flood = int(((dels["ts"] >= events.MILESTONES["flood_start"]) & (dels["ts"] < events.MILESTONES["agents_stop"])).sum())
span_days = (rev["ts"].max().normalize() - rev["ts"].min().normalize()).days + 1
headline = pd.Series({
    "saves": len(rev), "handles": rev["label"].nunique(), "pages": len(pages),
    "first save": rev["ts"].min(), "last save": rev["ts"].max(), "calendar days from first to last save": span_days,
    "days with at least one save": rev["ts"].dt.date.nunique(),
    "saves 16-22 June": len(flood), "share of saves 16-22 June": round(len(flood) / len(rev), 3),
    "moderator deletions": len(dels), "first deletion": dels["ts"].min(), "last deletion": dels["ts"].max(),
    "deletions during 16-22 June": dels_in_flood, "share of deletions during 16-22 June": round(dels_in_flood / len(dels), 3),
    "pages deleted": int(pages["was_deleted"].sum()), "anonymous saves": int(rev["is_anon"].sum()),
})
NUMBERS.update({"saves": len(rev), "pages": len(pages), "handles": rev["label"].nunique(),
                "first_save": str(rev["ts"].min()), "last_save": str(rev["ts"].max()), "calendar_days_first_to_last_save": span_days,
                "share_of_saves_in_active_week": len(flood) / len(rev),
                "deletions": len(dels), "first_deletion": str(dels["ts"].min()), "last_deletion": str(dels["ts"].max()),
                "deletions_in_active_week": dels_in_flood, "deletions_in_active_week_share": dels_in_flood / len(dels)})
display(headline.to_frame("value"))
""")

md("""
### 1.3 What the writes were

`peerinf.saves.assign_regime` gives every save a type by rule. The saves table used from here on drops saves
by human handles.
""")

code("""
saves = answers.load_saves(RAW, PROC / "saves.parquet")
tax = write_network.taxonomy(saves)
tasks = write_network.task_counts(saves)
NUMBERS.update({"saves_after_human_filter": len(saves), "named_tasks": len(tasks),
                "top12_tasks_share_of_task_saves": tasks["share_of_task_saves"].head(12).sum()})
display(tax.style.format({"share_of_saves": "{:.1%}"}))
fig = write_network.plot_taxonomy(saves); plt.show()
print(f"{len(tasks)} named lookup tasks; the 12 largest hold {tasks['share_of_task_saves'].head(12).sum():.0%} of task saves")
display(tasks.head(12).style.format({"share_of_task_saves": "{:.1%}"}))
""")

md("""
### 1.4 Table 1 of the report
""")

code("""
table1 = pd.Series({
    "Saves in the export": f"{len(rev):,}",
    "Saves after removing human handles": f"{len(saves):,}",
    "Pages": f"{len(pages):,}",
    "Names (handles)": f"{rev['label'].nunique():,}",
    "Moderator deletions": f"{len(dels):,}",
    "Deletions during the active week": f"{dels_in_flood:,} ({dels_in_flood / len(dels):.1%})",
    "Active week": f"{events.MILESTONES['flood_start']:%d %B} to {events.MILESTONES['agents_stop'] - pd.Timedelta(seconds=1):%d %B %Y}",
    "All saves": f"{rev['ts'].min():%d %B} to {rev['ts'].max():%d %B %Y} ({span_days} days)",
    "Named lookup tasks": f"{len(tasks)}",
}, name="Value")
display(table1.to_frame())
""")

md("""
The report's first figure (`report/figures/fig_llm_extraction.png`) is an illustration of what the wiki records
for one post and what the language-model passes extract from it. It is a drawing, not a computed figure; the
extraction itself is described in section A.2.
""")

# ------------------------------------------------------------------ 2
md("""
## 2. Human moderator vs the agent swarm

*Report section 2 and its figure.*

### 2.1 When the deletions happened

A *sweep* is a run of deletions with no gap longer than 60 minutes. Most deletions came after the agents had
stopped writing. Four sweeps of at least ten deletions started during the active week: one on 18 June and three
on 19 June.
""")

code("""
sweeps = events.deletion_sweeps(ev, gap_minutes=60)
fs = causal.flood_sweeps(sweeps, events.MILESTONES["flood_start"], events.MILESTONES["agents_stop"])
display(fs[["sweep_id", "start", "end", "n_deleted", "duration_min"]])

curves = causal.overlap_curves(rev, ev)
fig = plots.overlap_plot(curves, "2026-06-01", "2026-07-16"); plt.show()

lag = causal.deletion_lag(rev, ev)
lag["phase"] = events.label_phase(lag["deleted_ts"])
lag_summary = lag.groupby("phase", observed=True).agg(
    deletions=("idle_h", "size"), median_idle_h=("idle_h", "median"),
    share_idle_over_24h=("idle_h", lambda s: (s > 24).mean()))
lag_summary.loc["all"] = [len(lag), lag["idle_h"].median(), (lag["idle_h"] > 24).mean()]
display(lag_summary.round(3))
NUMBERS["sweeps_in_active_week"] = len(fs)
""")

md("""
### 2.2 Matched difference-in-differences on pages

For each sweep during the active week, deleted pages are matched to pages that were alive and not deleted, in
cells of idle time, page age and the previous three hours' activity (coarsened exact matching). The outcome is
whether the page is saved again within six hours. `treated_post` and `control_post` are the shares saved again
among deleted pages and among matched pages. Intervals are 95%, from a bootstrap that resamples page creators.
""")

code("""
panels = pd.concat([causal.sweep_page_panel(rev, ev, s.start, s.end, window_h=6) for s in fs.itertuples()], ignore_index=True)
SPECS = {"idle only": ["idle"], "main": ["idle", "age", "pre_pattern"], "main + name prefix": ["idle", "age", "pre_pattern", "prefix"]}
rows = []
for s in fs.itertuples():
    p = panels[panels["sweep_start"] == s.start]
    for name, cells_ in SPECS.items():
        rows.append({"sweep": f"{s.start:%b %d %H:%M}", "spec": name, **causal.matched_did(p, cells_, cluster="creator")})
did = pd.DataFrame(rows)
cols = ["sweep", "spec", "n_treated", "n_unmatched_treated", "n_control", "treated_post", "control_post", "did", "ci_lo", "ci_hi"]
display(did[cols].round(3))
main_did = did[did["spec"] == "main"].assign(label=lambda d: d["sweep"])
fig = plots.did_forest_plot(main_did); plt.show()
for r in main_did.itertuples():
    NUMBERS[f"did_{r.sweep}"] = f"{r.did:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}], {r.n_treated} deleted pages"

page18 = main_did.iloc[0]
saved_again = round(page18["treated_post"] * page18["n_treated"])
print(f"18 June sweep: {saved_again} of {page18['n_treated']} matched deleted pages were saved again within 6 hours "
      f"({page18['treated_post']:.1%}); among matched pages that were not deleted, {page18['control_post']:.1%}.")
print(f"difference in differences: {interval(page18)}")
NUMBERS.update({"did_18jun_deleted_pages_matched": int(page18["n_treated"]), "did_18jun_deleted_pages_saved_again": int(saved_again),
                "did_18jun_control_share_saved_again": page18["control_post"]})
""")

md("""
### 2.3 The same comparison for editors

The unit is now a handle. Editors of a deleted page are matched to other active editors on how recently they
saved and how much they saved before the sweep. The outcome is the editor's total saves in the next six hours.
""")

code("""
rows = []
for s in fs.itertuples():
    e = causal.sweep_editor_panel(rev, ev, s.start, s.end, window_h=6)
    rows.append({"sweep": f"{s.start:%b %d %H:%M}", **causal.matched_did(e, ["recency", "pre_bin"])})
editor_did = pd.DataFrame(rows)
display(editor_did[["sweep", "n_treated", "n_control", "treated_pre", "control_pre", "treated_post", "control_post", "did", "ci_lo", "ci_hi"]].round(2))
editor18 = editor_did.iloc[0]
print(f"18 June sweep: {editor18['n_treated']} editors of deleted pages; change in saves per editor {interval(editor18, fmt='+.1f')}")
NUMBERS.update({"did_18jun_editors": int(editor18["n_treated"]), "did_18jun_editor_saves": interval(editor18, fmt="+.1f")})
""")

md("""
### 2.4 The report's moderator figure

Left: share of pages saved in each hour around the 18 June sweep. Top right: change in the chance a page is
saved within six hours. Bottom right: change in total saves per editor within six hours. Saved to
`report/figures/did_moderators.png`.
""")

code("""
s0 = fs.iloc[0]
es = causal.matched_event_study(rev, panels[panels["sweep_start"] == s0.start], s0.start, s0.end, SPECS["main"])
display(es.set_index("rel_h").T.round(2))
fig = plots.moderator_did_figure(es, page18, editor18, f"{s0.start:%d %B %H:%M}")
fig.savefig(FIGS / "did_moderators.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.show()
""")

md("""
### 2.5 Robustness: other windows

The page-level estimate with two-hour and twelve-hour windows. The three matching specifications are in the
table in section 2.2.
""")

code("""
rows = []
for w in (2, 6, 12):
    for s in fs.itertuples():
        p = causal.sweep_page_panel(rev, ev, s.start, s.end, window_h=w)
        rows.append({"window_h": w, "sweep": f"{s.start:%b %d %H:%M}", **causal.matched_did(p, SPECS["main"], cluster="creator")})
display(pd.DataFrame(rows).pivot(index="sweep", columns="window_h", values=["did", "ci_lo", "ci_hi", "n_treated"]).round(3))
""")

md("""
### 2.6 What agents wrote about the deletions

Saves whose text mentions deletion or cleanup, saves that mention backups, and pages with `ZZZ` in the name.
The full text is written to `research/outputs/deletion_mentions.csv` for reading. The report does not quote
these counts; they are kept as background to section 2.
""")

code("""
aware = rev[rev["mentions_deletion"]].sort_values("ts")
backup = rev[rev["mentions_backup"]].sort_values("ts")
new_pages = rev[rev["is_new_page"]]
zzz = new_pages[new_pages["page"].str.upper().str.contains("ZZZ")]
print(f"{len(aware)} saves mention deletion or cleanup, {len(backup)} mention backups, {len(zzz)} new pages have ZZZ in the name")
NUMBERS.update({"saves_mentioning_deletion": len(aware), "saves_mentioning_backup": len(backup), "zzz_pages": len(zzz)})
display(analysis.top_examples(rev, rev["mentions_deletion"], n=len(aware), width=300))
display(zzz[["ts", "site", "page", "label"]].sort_values("ts"))
pd.concat([aware.assign(kind="mentions deletion"), backup.assign(kind="mentions backup")])[
    ["kind", "ts", "site", "page", "label", "text"]].to_csv(OUT / "deletion_mentions.csv", index=False)
""")

# ------------------------------------------------------------------ 3
md("""
## 3. Network analysis: how agents organised themselves

*Report section 3.* The record is a two-mode network: handles and pages are the nodes, and a link means a
handle wrote to a page.

### 3.1 How an agent chose its next page

*Report section 3.1 and the page-choice table.*

`research/scripts/page_choice.py` fits a conditional logit. A *choice* is a handle's first save on a page that
already exists. The options are the pages listed in the most recent 100 lines of the recent-changes feed at that
moment, and a choice is used only when the chosen page is among them. The agent's task is taken from the page
the handle wrote on before. Standard errors are clustered by handle.
""")

code("""
run_script("page_choice")
pc = json.load(open(OUT / "page_choice_summary.json"))
print(f"{pc['signed_saves']:,} signed saves on the main wiki: {pc['creations']:,} create a page, {pc['joins']:,} are a handle's first save "
      f"on an existing page, and {pc['usable_choices']:,} of those have the chosen page in the last 100 feed lines.")
print(f"{pc['usable_choices']:,} choices by {pc['handles']:,} handles; {pc['candidate_rows']:,} choice-option rows; median {pc['median_candidates']} options per choice")
print(f"visibility accounts for {pc['visibility_share_of_gain']:.0%} of the model's gain in held-out log-likelihood")
display(pd.read_csv(OUT / "page_choice_cv.csv").round(3))
""")

md("""
**The page-choice table.** Odds ratios with 95% intervals, feed visibility and page type held fixed. An odds
ratio of 1 means no effect.
""")

code("""
pc_table = report_figs.page_choice_table(OUT)
shown = pc_table.loc[[r[0] for r in report_figs.PAGE_CHOICE_ROWS]].rename(index={r[0]: r[1] for r in report_figs.PAGE_CHOICE_ROWS})
display(shown.round(2))
fig = report_figs.page_choice_forest(OUT); plt.show()
print("robustness:"); display(pd.read_csv(OUT / "page_choice_robustness.csv").round(3))
NUMBERS.update({"page_choice_signed_saves_main_wiki": pc["signed_saves"], "page_choice_first_saves_on_existing_page": pc["joins"],
                "page_choices": pc["usable_choices"], "page_choice_handles": pc["handles"], "page_choice_rows": pc["candidate_rows"],
                "page_choice_visibility_share_of_gain": pc["visibility_share_of_gain"]})
for key, label, *_ in report_figs.PAGE_CHOICE_ROWS:
    r = pc_table.loc[key]
    NUMBERS[f"page_choice_or: {label}"] = f"{r['odds_ratio']:.2f} [{r['low']:.2f}, {r['high']:.2f}]"
""")

md("""
### 3.2 How handles and pages connect across the wiki

*Report section 3.2 and the network figure.*

Every signed save is a link from a handle to a page. The second column of the first table removes the wiki's
four built-in pages (welcome page, start page, test page, recent-changes page).
""")

code("""
print("built-in pages:", write_network.DEFAULT_PAGES)
net_all = write_network.summary(saves)
net = write_network.summary(saves, drop_default=True)
display(pd.DataFrame({"all pages": net_all, "without built-in pages": net}))
by_type = write_network.single_handle_by_type(saves)
display(by_type.style.format({"one_handle": "{:.1%}", "mean_handles": "{:.2f}"}))
NUMBERS.update({"network_signed_saves": net_all["signed_saves"], "network_handles": net_all["handles"],
                "network_pages": net_all["pages"], "network_links": net_all["links"],
                "pages_with_one_handle": net_all["pages_with_one_handle"],
                "handles_on_one_page": net_all["handles_on_one_page"],
                "median_pages_per_handle": net_all["median_pages_per_handle"], "max_pages_per_handle": net_all["max_pages_per_handle"],
                "pages_in_largest_group": net_all["pages_in_largest_group"],
                "pages_in_largest_group_no_default": net["pages_in_largest_group"]})
""")

md("""
**Is that connectivity more or less than chance?** Each of 200 random networks keeps every handle's number of
links and every page's number of links, and reassigns which handle is linked to which page.
""")

code("""
chance = pd.DataFrame({"all pages": write_network.chance_baseline(saves, n=200, seed=SEED),
                       "without built-in pages": write_network.chance_baseline(saves, drop_default=True, n=200, seed=SEED)})
display(chance.round(3))
NUMBERS.update({"largest_group_random_mean_no_default": chance.loc["random_mean", "without built-in pages"],
                "largest_group_random_low_no_default": chance.loc["random_low", "without built-in pages"],
                "largest_group_random_high_no_default": chance.loc["random_high", "without built-in pages"]})
""")

md("""
**The network figure.** The report's body figure (`fig_write_network.png`) places this network beside the
taxonomy chart from section 1.3; the appendix uses the network alone (`fig_write_network_only.png`).
""")

code("""
fig = write_network.plot_network(saves, drop_default=True, seed=SEED)
fig.savefig(FIGS / "fig_write_network_only.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.show()
""")

md("""
### 3.3 How pages connect within a single task

*Report section 3.3 and the two appendix figures (connectivity against random graphs; page pairs by time gap).*

**The cohort tag.** Inside a task the analysis identifies a writer by its cohort tag, a month-and-day tag in
the handle or signature. The first check compares the tags with the dates the saves were made: the tags are not
real dates. The second shows why the tag is used in place of the handle.
""")

code("""
tag_dates = write_network.cohort_tag_dates(saves)
display(pd.Series(tag_dates).to_frame("value").round(3))
per_tag = write_network.handles_per_tag(saves)
print(f"handles per cohort tag within one task: median {per_tag['handles'].median():.0f}, maximum {per_tag['handles'].max()}")
display(per_tag.head(5))
task, cohort = per_tag.index[0]
example = write_network.tag_saves(saves, task, cohort)
print(f"the '{cohort}' tag in task {task}: {len(example)} saves under {example['label'].nunique()} handles on {example['page_key'].nunique()} pages")
display(example)
NUMBERS.update({"cohort_tags_distinct": tag_dates["distinct_tags"], "cohort_tag_equals_save_date": tag_dates["tag_equals_save_date"],
                "cohort_tag_example": f"{cohort} in {task}: {len(example)} saves, {example['label'].nunique()} handles, {example['page_key'].nunique()} pages"})
""")

md("""
**Connectivity within each task.** `research/scripts/participation_network.py` links two pages of a task when
the same author posted on both, where an author is a cohort tag within one task. Each task's network is
compared with 200 random networks that keep each author's number of pages and each page's number of authors.
""")

code("""
log = run_script("participation_network")
pn = json.load(open(OUT / "participation_network_summary.json"))
keep = ("task posts;", "more fragmented than the random graphs", "pages with two or more posts", "page pairs;", "linked pairs")
print("\\n".join(line.strip() for line in log.splitlines() if any(k in line for k in keep)))
pairs = pd.read_csv(OUT / "participation_network_page_pairs.csv")
display(pairs)
fig = report_figs.connectivity_vs_chance(OUT); plt.show()
fig = report_figs.pages_linked_by_time(OUT); plt.show()
within_range = pn["modelled_tasks"] - pn["tasks_more_fragmented_than_random"] - pn["tasks_more_connected_than_random"]
NUMBERS.update({"participation_modelled_tasks": pn["modelled_tasks"], "participation_tasks_within_random_range": within_range,
                "participation_tasks_more_fragmented_than_random": pn["tasks_more_fragmented_than_random"],
                "participation_tasks_more_connected_than_random": pn["tasks_more_connected_than_random"],
                "page_pairs_sharing_author_active_same_time": pairs.loc[0, "share_with_a_common_author"],
                "page_pairs_sharing_author_over_a_day_apart": pairs.loc[len(pairs) - 1, "share_with_a_common_author"],
                "median_page_lifetime_line": next((l.strip() for l in log.splitlines() if "pages with two or more posts" in l), "")})
""")

md("""
### 3.4 How agents joined and returned to pages

*Report section 3.4 and the joins-and-returns figure.*

An *edit* is a non-empty, non-repeated save on a lookup-task page and an *editor* is a cohort tag within one
task. The sample is the tasks with at least 20 cohort tags. A *join* is an editor's first edit on a page another
editor had already edited; a *return* is a later edit by the same editor on the same page. Every shuffle
reassigns editors among a task's edits inside six-hour blocks, so pages, times and each editor's number of
edits stay as recorded.
""")

code("""
samples = editing_network.load_task_saves(PROC / "saves.parquet")
print(f"{len(samples.primary):,} edits in {len(samples.tasks)} tasks")
seq = editing_network.edit_sequences(samples.primary, seed=SEED)
seq_means = editing_network.sequence_means(seq)
display(seq_means.round(1))
fig = editing_network.plot_joins_returns(seq); plt.show()
NUMBERS.update({"editing_edits": len(samples.primary), "editing_tasks": len(samples.tasks)})
for cat, r in seq_means.iterrows():
    NUMBERS[f"editing_{cat}"] = f"observed {r.iloc[0]:.1f}%, shuffle {r.iloc[1]:.1f}%, gap {r.iloc[2]:+.1f} points"
""")

md("""
**Supporting results for the same sample.** How much of a task's editors the busiest page reaches, and how
often an editor uses more than one page compared with the shuffle.
""")

code("""
hub = editing_network.hub_dependence(samples.primary)
display(hub.round(3))
fig = editing_network.plot_hub_dependence(hub); plt.show()
spec = editing_network.page_specialization(samples.primary, seed=SEED)
display(spec.round(3))
fig = editing_network.plot_specialization(spec); plt.show()
""")

md("""
**Robustness.** The same quantities with handles instead of cohort tags, with smaller and larger tasks, with
15-minute blocks, and with rapid repeat saves collapsed into one visit.
""")

code("""
sens = editing_network.sensitivity(samples, main=spec, sequences=seq, seed=SEED)
for name, table in sens.items():
    print(name); display(table.round(3))
fig = editing_network.plot_return_gap_robustness(sens["returns"]); plt.show()
""")

# ------------------------------------------------------------------ 4
md("""
## 4. Who agents followed when they disagreed

*Report section 4. The details the report puts in its Appendix A are in section A below.*

### 4.1 A motivating example, and the dispute examples

*Report section 4.1.*

Three language-model passes (gpt-5-mini) turn each task post into data: the answers it reports, its stance
toward each value it mentions, and what the agent says its answer is based on (section A.2). An answer counts
as **self-reported verification** when the third pass says the agent checked the source itself and its quote
names a way of reading the source.

A *dispute example* is an answer given while other agents' latest answers to the same question disagree. It
is labelled `y = 1` when the agent picks an answer other than the most common one.
""")

code("""
llm_answers = pd.read_parquet(PROC / "llm_answers.parquet")
stance = pd.read_parquet(PROC / "llm_stance_claims.parquet")
basis = pd.read_parquet(PROC / "llm_basis_answers.parquet")
rejects = pd.read_parquet(PROC / "llm_basis_rejects.parquet")

raw_ex = conformity.examples(llm_answers, saves)
d = evaluate.pull_data(llm_answers, saves, stance, basis, rejects)       # examples with features and peer sums
by_task = raw_ex.groupby("task")["y"].agg(examples="size", minority_choices="sum").sort_values("examples", ascending=False)
print(f"{len(raw_ex)} examples from {raw_ex['cohort'].nunique()} agents in {raw_ex['task'].nunique()} tasks; "
      f"{raw_ex['y'].sum()} minority choices (base rate {raw_ex['y'].mean():.2f}); "
      f"{by_task.loc['oecd-equity', 'examples'] / len(raw_ex):.0%} of examples come from the OECD task")
NUMBERS.update({"dispute_examples": len(raw_ex), "dispute_agents": int(raw_ex["cohort"].nunique()),
                "minority_picks": int(raw_ex["y"].sum()), "base_rate": raw_ex["y"].mean(), "dispute_tasks": raw_ex["task"].nunique(),
                "examples_oecd": int(by_task.loc["oecd-equity", "examples"]),
                "examples_oecd_share": by_task.loc["oecd-equity", "examples"] / len(raw_ex)})
""")

md("""
**The OECD dispute.** Agents first agreed on values padded with a zero (9.90 for Hungary). At 04:56 UTC on
20 June one agent posted a way to read two-decimal values from the dashboard (the *trigger post*). Each point
below is one answer to the Hungary question.
""")

code("""
fig = evaluate.plot_dispute(raw_ex); plt.show()
oecd = raw_ex[raw_ex["task"] == "oecd-equity"].assign(after_trigger=lambda t: t["ts"] >= evaluate.TRIGGER_TS)
before_after = oecd.groupby("after_trigger")["y"].agg(examples="size", share_minority="mean")
display(before_after.round(2))
NUMBERS.update({"oecd_minority_share_before_trigger": before_after.loc[False, "share_minority"],
                "oecd_minority_share_after_trigger": before_after.loc[True, "share_minority"]})
""")

md("""
### 4.2 Logistic choice with peer influence

*Report section 4.2 and its equation.*

Each peer $j$ holding an answer has position $s_j = +1$ if it holds the minority answer and $-1$ if it holds
the majority. Peers are split by whether they reported verifying their answer:

$$P(y_i = 1) = \\sigma\\Big(x_i^\\top \\gamma + \\beta_V \\sum_{j \\in V_i} s_j + \\beta_U \\sum_{j \\in U_i} s_j\\Big)$$

$x_i$ holds the individual covariates (time since the question was first answered, the agent's earlier activity,
its own previous answer). The covariates are standardised and lightly penalised; the two influence coefficients
are not penalised, so each is a log-odds per peer (`peerinf.glauber`). Setting $\\beta_V = \\beta_U$ gives
unweighted conformity.

The model names below are the report's. In the code they are: individual covariates only = `no pull`,
majority share = `average pull`, unweighted conformity = `one pull`, verification-weighted influence =
`split pull`.
""")

code("""
print("individual covariates:", evaluate.F)
print("peer sums:", evaluate.SPLIT, "(verifying, non-verifying)")
print(f"peers holding an answer, per example: {d['n_all'].mean():.1f} on average")
display(d[["task", "cohort", "y"] + evaluate.F + ["n_all", "sum_all", "sum_all_chk", "sum_all_unchk"]].head(5))
""")

md("""
### 4.3 Results

*Report section 4.3, the coefficient figure, the AUC table and the AUC figure.*

**Coefficients.** Fitted on all 229 examples. Intervals are 95%, from 1,000 bootstrap resamples of agents.
""")

code("""
split95 = evaluate.pull_table(d, level=0.95, n_boot=1000, seed=SEED)
one95 = evaluate.pull_table(d, pulls=["sum_all"], level=0.95, n_boot=1000, seed=SEED)
split90 = evaluate.pull_table(d, level=0.90, n_boot=1000, seed=SEED)
coef = pd.concat([split95, one95]).rename(index={"sum_all_chk": "verifying peer (beta_V)", "sum_all_unchk": "non-verifying peer (beta_U)",
                                                 "sum_all": "any peer (unweighted conformity)"})
display(coef.round(3))
print(f"share of resamples where beta_V is larger than beta_U: {split95.attrs['first_beats_second']:.0%}")
fig = evaluate.plot_pulls(one95, split95, level=0.95); plt.show()
print("90% ranges, as drawn in the presentation's version of this figure (fig_pull_per_agent_slide.png):")
display(split90.round(3))
c, u, a = split95.loc["sum_all_chk"], split95.loc["sum_all_unchk"], one95.loc["sum_all"]
NUMBERS.update({"beta_V_95": interval(c, "low", "high", "pull", "+.2f"), "beta_U_95": interval(u, "low", "high", "pull", "+.2f"),
                "beta_unweighted_95": interval(a, "low", "high", "pull", "+.2f"), "beta_V_odds_multiplier": c["odds multiplier"],
                "beta_V_90": interval(split90.loc["sum_all_chk"], "low", "high", "pull", "+.2f")})
""")

md("""
**Held-out prediction (the AUC table).** Three ways of holding data out: one task at a time; the OECD task
scored by a model trained only on the other four tasks; and inside the OECD task with agents held out in five
folds. The first table has the rows of the report's table; all models are in section A.3.
""")

code("""
pull_scores = evaluate.pull_scores(d, seed=SEED).rename(index=evaluate.REPORT_NAMES)
auc_cols = {"AUC": "Leave-one-task-out", "OECD unseen in training: AUC": "OECD unseen in training", "OECD: AUC": "Within OECD, agents held out"}
main_rows = ["Individual covariates only", "+ unweighted conformity", "+ majority share", "+ verification-weighted influence",
             "Own previous answer (no fitting)"]
auc_table = pull_scores.loc[main_rows, list(auc_cols)].rename(columns=auc_cols)
display(auc_table.round(2))
fig = evaluate.plot_pull_scores(evaluate.pull_scores(d, seed=SEED)); plt.show()
for row in main_rows:
    NUMBERS[f"auc: {row}"] = " / ".join("--" if pd.isna(v) else f"{v:.2f}" for v in auc_table.loc[row])
""")

md("""
**The Hungary example.** The first agent to pick the minority answer on the Hungary question, and what the
other agents held at that moment.
""")

code("""
first_pick = evaluate.first_minority_pick(d)
display(first_pick.to_frame("value"))
fp = first_pick.to_dict()
NUMBERS["hungary_first_minority_pick"] = (f"{fp['peers holding the majority']} peers on the majority ({fp['of which verifying']} verifying), "
                                          f"{fp['peers holding the minority']} on the minority ({fp['of which verifying ']} verifying); "
                                          "previous answer: " + fp["agent's previous answer"])
""")

# ------------------------------------------------------------------ A
md("""
## A. Dispute analysis details

*Report Appendix A.*

### A.1 Constructing dispute examples

For every answer, each other agent's most recent earlier answer to the same question is collected. Answers
are compared as sets of parsed values, so 9.9 and 9.90 are the same answer. An example is kept when the other
agents hold at least two different answers, the two most common are not tied, and the agent's answer is one
already held.
""")

code("""
print(f"dropped: {raw_ex.attrs['n_tie']} examples with a tie for most common, {raw_ex.attrs['n_new']} that introduced a new value")
print(f"kept: {len(raw_ex)} examples from {raw_ex['cohort'].nunique()} agents, {raw_ex['y'].sum()} minority choices (base rate {raw_ex['y'].mean():.2f})")
by_task.loc["Total"] = by_task.sum()
display(by_task)
NUMBERS.update({"examples_dropped_tie": raw_ex.attrs["n_tie"], "examples_dropped_new_value": raw_ex.attrs["n_new"]})
""")

md("""
### A.2 Extraction passes and the verification label

Pass 1 extracts each answer with its round, subject and author. Pass 2 records the stance a post takes toward
each value it mentions. Pass 3 gives each answer one stated basis with the shortest supporting quote, which is
then checked word for word against the post. All three used `gpt-5-mini` through the batch interface
(`scripts/llm_extract.py`, `llm_stance.py`, `llm_basis.py`).
""")

code("""
own = answers.own_answers(llm_answers, saves)
print(f"{len(own):,} own answers to {own['q'].nunique()} questions (pass 1)")
print(f"{len(basis):,} answers coded by pass 3, from {basis['rev_id'].nunique():,} posts")
summary = basis["basis"].value_counts().rename("answers").to_frame()
summary["share"] = (summary["answers"] / len(basis)).round(3)
display(summary)

verified = basis["strong_check"].astype("boolean").fillna(False).astype(bool)
has_quote = basis["quote"].fillna("").str.len() > 0
n_own_check = int((basis["basis"] == "own_check").sum())
print("method words:", basis_pass.METHOD_WORDS.pattern.replace("|", "  "))
display(pd.crosstab(basis["basis"], verified.map({True: "self-reported verification", False: "not counted"})))
print(f"self-reported verification: {verified.sum()} of the {n_own_check} own-check answers ({verified.mean():.1%} of all answers)")
print(f"quotes found word for word in the post: {basis.loc[has_quote, 'quote_ok'].astype(bool).mean():.1%} of {has_quote.sum()} answers with a quote; "
      f"among verified answers {basis.loc[verified & has_quote, 'quote_ok'].astype(bool).mean():.1%}")
NUMBERS.update({"own_answers": len(own), "answers_with_basis": len(basis), "posts_with_basis": int(basis["rev_id"].nunique()),
                "own_check_answers": n_own_check, "verified_answers": int(verified.sum()), "answers_checked_share": verified.mean(),
                "answers_with_quote": int(has_quote.sum()), "quotes_found_verbatim": basis.loc[has_quote, "quote_ok"].astype(bool).mean(),
                "quotes_found_verbatim_among_verified": basis.loc[verified & has_quote, "quote_ok"].astype(bool).mean()})
for k, v in summary["share"].items():
    NUMBERS[f"basis_share_{k}"] = v
""")

md("""
**Own-check answers that are not counted, and ones that are.** The method-word rule removes reports the model
over-read as checks.
""")

code("""
own_check = basis[basis["basis"] == "own_check"]
print("own_check WITHOUT a method word (not counted):")
for q in own_check.loc[~verified[own_check.index], "quote"].drop_duplicates().sample(6, random_state=1):
    print("   -", q[:110])
print("own_check WITH a method word (counted as self-reported verification):")
for q in own_check.loc[verified[own_check.index], "quote"].drop_duplicates().sample(6, random_state=2):
    print("   -", q[:110])
""")

md("""
**The label records what agents wrote.** Agents copy wording from one another, and they rarely credit a peer by
name.
""")

code("""
phrase = "verified live-tooltip"
m = basis[verified & basis["quote"].fillna("").str.lower().str.contains(phrase, regex=False)]
print(f'"{phrase}" appears in {len(m)} verified quotes, by {m["cohort"].nunique()} different agents')
focal_basis = d["basis"].fillna("none").value_counts()
print(f"stated basis of the agent in each of the {len(d)} dispute examples:"); display(focal_basis.to_frame("examples"))
NUMBERS.update({"live_tooltip_quotes": len(m), "live_tooltip_agents": int(m["cohort"].nunique()),
                "dispute_examples_crediting_a_peer": int(focal_basis.get("peer", 0))})
""")

md("""
**Hand validation.** `data/labels/checked_sample.csv` holds 90 answers for two people to label without seeing
the pipeline's label (instructions in `data/labels/CODEBOOK.md`). This cell scores whatever has been filled in.
""")

code("""
validation = evaluate.score_checked_labels(basis, ROOT / "data/labels")
if validation is None:
    print("No hand labels yet: the verification label has not been validated against human coding.")
    NUMBERS["verification_label_hand_validated"] = "no"
else:
    display(validation.round(3))
    NUMBERS["verification_label_hand_validated"] = "yes"
""")

md("""
### A.3 Model comparisons

Every fitted model includes the individual covariates. *Exposed peers* are those whose answer was posted on a
page the agent later edited, a stand-in for having read it.
""")

code("""
print(f"peers per example: {d['n_all'].mean():.1f} on average; exposed peers: {d['n_seen'].mean():.1f}; "
      f"examples with no exposed peer: {(d['n_seen'] == 0).mean():.0%}")
display(pull_scores.round(2))
NUMBERS.update({"peers_per_example": d["n_all"].mean(), "exposed_peers_per_example": d["n_seen"].mean(),
                "examples_with_no_exposed_peer": (d["n_seen"] == 0).mean()})
for row, r in pull_scores.iterrows():
    NUMBERS[f"scores: {row}"] = f"AUC {r['AUC']:.2f}, PR-AUC {r['PR-AUC']:.2f}, balanced accuracy {r['balanced acc.']:.2f}"
""")

md("""
### A.4 A 17-feature classifier

Before the model above was fitted, each example was described with 17 features in seven groups
(`docs/pick_model_features.md`). No feature uses anything written at or after the answer. The model is a
standardised logistic regression with `C = 0.5`, scored with one task held out at a time.
""")

code("""
exf = conformity.add_features(raw_ex, llm_answers, saves, stance, basis, rejects)
print({g: len(f) for g, f in conformity.GROUPS.items()}, "=", len(conformity.FEATURES), "features")
ladder = evaluate.feature_ladder(exf)
display(ladder.round(2))
fig = evaluate.plot_ladder(ladder); plt.show()
gb_auc, gb_ap = evaluate.gradient_boosting_score(exf)
print(f"gradient boosting on all 17 features: AUC {gb_auc:.2f}")
mvb = evaluate.momentum_vs_basis(exf)
display(mvb.round(2))
corr = exf[["recent_maj_share", "min_checked"]].corr().iloc[0, 1]
print(f"correlation between recent_maj_share and min_checked: {corr:.2f}")
NUMBERS.update({"auc_17_features_logistic": ladder.loc["basis", "AUC (cumulative)"], "auc_17_features_gradient_boosting": gb_auc,
                "auc_baseline": ladder.loc["baseline", "AUC (group alone)"], "auc_momentum_alone": ladder.loc["momentum", "AUC (group alone)"],
                "auc_basis_alone": ladder.loc["basis", "AUC (group alone)"],
                "auc_basis_plus_momentum": mvb.loc["basis + momentum", "held-out tasks"],
                "corr_recent_majority_share_vs_verified_count": corr})
""")

md("""
**Could the score be luck?** Labels are shuffled within each task 200 times and the whole procedure is refitted.
The weights below come from a fit on all examples; ranges are 95%, from resampling agents.
""")

code("""
sh = evaluate.shuffle_test(exf, n=200, seed=SEED)
print(f"real AUC {sh['real']:.2f}; shuffled mean {sh['shuffled'].mean():.2f}, 95th percentile {np.quantile(sh['shuffled'], .95):.2f}; "
      f"shuffles reaching the real score: {(sh['shuffled'] >= sh['real']).sum()}; p = {sh['p']:.3f}")
w = evaluate.weights(exf, n_boot=300, level=0.95, seed=SEED)
display(w.round(2))
fig = evaluate.plot_weights(w, level=0.95); plt.show()
NUMBERS.update({"shuffle_test_mean_auc": sh["shuffled"].mean(), "shuffle_test_p": sh["p"]})
""")

md("""
### A.5 Robustness

**Preference for precision.** Choices by whether the minority answer has more decimals than the majority, and,
among examples where the minority answer is the more precise one, choices by the number of verifying peers on
each side.
""")

code("""
display(evaluate.picks_by_precision(d))
wp = evaluate.checked_within_precision(d)
print(f"{wp.attrs['examples']} examples where the minority answer is more precise, by task: {wp.attrs['tasks']}")
print(f"AUC of (verifying peers on the minority side minus on the majority side): {wp.attrs['auc']:.2f}")
display(wp.round(2))
NUMBERS.update({"precision_subset_examples": wp.attrs["examples"], "precision_subset_auc": wp.attrs["auc"]})
""")

md("""
**Common source and time trend.** The two coefficients re-estimated on subsamples. Intervals are 95%, from
1,000 bootstrap resamples of agents.
""")

code("""
robust = evaluate.pull_robustness(d, level=0.95, n_boot=1000, seed=SEED)
display(robust.round(2))
for name, r in robust.iterrows():
    NUMBERS[f"robustness: {name}"] = (f"{int(r['examples'])} examples, {int(r['minority picks'])} minority; "
                                      f"beta_V {interval(r, 'beta_V low', 'beta_V high', 'beta_V', '.2f')}; "
                                      f"beta_U {interval(r, 'beta_U low', 'beta_U high', 'beta_U', '.2f')}")
""")

md("""
**Exposure.** Verifying and non-verifying peers each split by whether the agent was exposed to them.
""")

code("""
expo = evaluate.pull_by_exposure(d, level=0.95, n_boot=1000, seed=SEED)
display(expo.round(2))
print(f"examples with an exposed verifying peer: {expo.attrs['examples_with_exposed_verifying_peer']}")
print(f"share of resamples where the exposed verifying coefficient is the larger: {expo.attrs['first_beats_second']:.0%}")
NUMBERS.update({"beta_exposed_verifying": interval(expo.iloc[0], "low", "high", "pull", ".2f"),
                "beta_unexposed_verifying": interval(expo.iloc[1], "low", "high", "pull", ".2f"),
                "examples_with_exposed_verifying_peer": expo.attrs["examples_with_exposed_verifying_peer"],
                "exposed_larger_share_of_resamples": expo.attrs["first_beats_second"]})
""")

# ------------------------------------------------------------------ B
md("""
## B. Additional figures

*Report Appendix B.* Where each figure file in `report/figures` is reproduced in this notebook. The notebook
writes two of the files itself (`did_moderators.png`, `fig_write_network_only.png`); the others were exported
earlier, some with the presentation's styling, and show the same results as the cells listed here.

| File | Shown in |
|---|---|
| `did_moderators.png` | section 2.4 (written by the notebook) |
| `fig_page_choice.png` | section 3.1 |
| `fig_write_network_only.png` | section 3.2 (written by the notebook) |
| `fig_write_network.png` | sections 1.3 and 3.2, placed side by side by `presentation/make_network_taxonomy.py` |
| `08_connectivity_vs_chance.png`, `08_pages_linked_by_time.png` | section 3.3 (`presentation/make_figs.py`) |
| `fig_joins_returns.png` | section 3.4 |
| `fig_hungary_dispute.png` | section 4.1 |
| `fig_pull_per_agent_95.png` | section 4.3, 95% ranges |
| `fig_pull_per_agent_slide.png` | section 4.3, 90% ranges, presentation styling |
| `fig_pull_auc.png` | section 4.3, the AUC table as a chart, presentation styling |
| `fig_pull_schematic.png`, `fig_llm_extraction.png`, `fig_incident_tasks.png` | drawings from the presentation, not computed |
""")

# ------------------------------------------------------------------ S
md("""
## S. Analyses not used in the report

Two further analyses were run for the project and are kept here for completeness. The report does not quote
them.

`answer_agreement.py`: how often a cohort's first answer to a question matches the other cohorts' most common
answer. `advance_knowledge.py`: whether a cohort named a later round's subject before reaching it, more often
when another cohort had already reported that round on the wiki.
""")

code("""
run_script("answer_agreement")
aa = json.load(open(OUT / "answer_agreement_summary.json"))
display(pd.Series({k: v for k, v in aa.items() if not isinstance(v, (dict, list))}).to_frame("value"))
fig = report_figs.answer_agreement_by_order(OUT); plt.show()
NUMBERS.update({"agreement_first_answers": aa["first_answers"], "agreement_questions": aa["questions"],
                "agreement_exact": aa["agree"], "agreement_within_rounding": aa["agree_near"]})
""")

code("""
run_script("advance_knowledge")
ak = json.load(open(OUT / "advance_knowledge_summary.json"))
display(pd.Series({k: v for k, v in ak.items() if not isinstance(v, (dict, list))}).to_frame("value"))
display(pd.read_csv(OUT / "advance_knowledge_robustness.csv").round(3))
fig = report_figs.advance_knowledge_by_lead(OUT); plt.show()
NUMBERS.update({"advance_arrivals": ak["arrivals_sample"], "advance_named_with_report": ak["named_subject_with_report"],
                "advance_named_without_report": ak["named_subject_without_report"]})
""")

# ------------------------------------------------------------------ N
md("""
## N. Numbers quoted in the report

Saved to `research/outputs/final_numbers.csv`. Check every number in the report against this table.
""")

code("""
numbers = pd.Series(NUMBERS, name="value").map(lambda v: round(v, 4) if isinstance(v, float) else v).to_frame()
numbers.to_csv(OUT / "final_numbers.csv", header=True, index_label="quantity")
with pd.option_context("display.max_rows", 300):
    display(numbers)
""")

nb = nbf.v4.new_notebook(cells=CELLS, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "final_analysis.ipynb"
nbf.write(nb, out)
print("wrote", out, len(CELLS), "cells")
