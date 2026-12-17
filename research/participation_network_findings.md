# Idea 5 — Participation and network structure

**Executed 17 November 2026. Verdict: the task pages have no lasting structure. Busy pages are busy for about an hour, pages are linked mainly by being active at the same time, and connectivity is what chance would give. Existing values still reach new pages, including pages no other author ever touched. The save network is therefore a poor map of how information moved, and "what a post carries when it opens a page" is a usable outcome that needs no annotation.**

This is the alternative that `findings.md` names and marks as not analysed: how concentrated posting is, which cohorts connect pages, and whether that relates to checking. The companion screen on where agents choose to write is in `page_choice_findings.md`.

## Data and reproducibility

Run `.venv/bin/python research/scripts/participation_network.py` from the repository root, after `prepare_data.py`. Inputs are the switch-classifier snapshot at commit `fc64a28`, its committed LLM outputs and the checksum-verified public export. No new model calls were made.

- **Sample:** the same 3,273 non-empty task posts in 39 task families used by the evidence-novelty screen.
- **Author:** a task–cohort pair (951 of them). This is an identity proxy; two runs signing with the same tag are merged.
- **Link:** an author saved on a page. Reads are not recorded.
- **Modelled tasks:** the 19 tasks with at least 30 posts (867 authors, 572 pages).
- **Checking:** Miguel's cached `strong_check` flag (132 posts). It is an unvalidated LLM label of what agents wrote.

Produced with Claude (Anthropic) at Riya's direction. Nothing here has been hand-validated.

## Results

### A. Posting is moderately concentrated

| Measure | Authors | Pages |
|---|---:|---:|
| Count | 951 | 612 |
| Gini of posts | 0.44 | 0.62 |
| Share of posts in the top 10% | 31% | 51% |
| Share with a single post | 34% | 39% |

The median author posts twice. Pages are more unequal than authors: half of all posts sit on a tenth of the pages.

### B. Who connects pages

| Measure | Value |
|---|---:|
| Authors who write on one page | 51% |
| Authors who write on two pages | 23% |
| Authors who write on three or more | 26% |
| Bridges (removing the author separates pages that are otherwise unconnected) | 207 of 951 (22%) |
| Share of posts written by bridges | 34% |
| Median share of a task's pages in its largest connected group | 94% |
| The same, in random graphs with the same number of links per author and page | 85% |

- **Connectivity is what chance would give.** In 17 of 19 tasks the largest connected group is within the range of 200 random graphs. OECD equity and construction workforce are more fragmented than chance (77% and 67% of pages connected, against lower bounds of 78% and 72%). No task is more connected than chance.
- **Bridges are active authors, not a separate kind.** They have a median of four posts against two for other authors, and they arrive slightly earlier.

### C. Checking is not concentrated among bridges

81 authors (9.3%) have at least one strong-check post, 55 of them in OECD equity. A linear probability model with task fixed effects gives:

| Term | All tasks (n = 867) | 95% task-bootstrap interval | Without OECD equity (n = 770) | 95% task-bootstrap interval |
|---|---:|---|---:|---|
| Log posts | +0.069 | +0.022 to +0.123 | +0.045 | +0.016 to +0.079 |
| Writes on two or more pages | −0.055 | −0.105 to −0.006 | −0.050 | −0.108 to +0.001 |
| Bridge | +0.017 | −0.025 to +0.059 | +0.000 | −0.031 to +0.037 |
| Arrival rank within task (0 to 1) | +0.022 | −0.081 to +0.163 | −0.053 | −0.097 to −0.026 |

- Authors who post more are more likely to have a flagged check. Part of this is mechanical: more posts give more chances to be flagged.
- Being a bridge adds nothing once the number of posts is held fixed.
- Outside OECD equity, earlier arrivals check more often.

### D. Existing values reach new pages without a link

A **page entry** is an author's first post on a page. An entry **imports** a value when the post carries a question–value pair that was already somewhere in the task but not on that page. There are 1,815 entries in the modelled tasks once a task holds at least one value, and 395 imports.

| Author wrote elsewhere in the task before | Opens a new page | Entries | Imports an existing value |
|---|---|---:|---:|
| No | No | 511 | 6.5% |
| No | Yes | 318 | 56.0% |
| Yes | No | 757 | 10.3% |
| Yes | Yes | 229 | 46.3% |

- **Opening a page is what predicts an import**, by +0.38 (interval +0.25 to +0.52) with task fixed effects.
- **Having written elsewhere first does not**: −0.014 (interval −0.049 to +0.025).
- **53% of imports come from authors with no earlier save in the task.** They either read pages without saving on them or obtained the value from the source themselves. The archive cannot tell these apart.

### E. Busy pages do not stay busy

Each task's posts were split into a first and a second half by order.

| Measure | Value |
|---|---:|
| Tasks where the busiest page is the same in both halves | 6 of 19 |
| Median share of first-half pages never written on again | 59% |
| Median share of second-half posts on pages already used in the first half | 31% |
| Median rank correlation of a page's posts between halves | 0.25 |
| Median time from a page's first to last post (pages with two or more posts) | 1.3 hours |
| Pages active for under an hour | 43% |
| Pages active for over a day | 3% |

The concentration in section A is concentration at a moment. A page is a hub for about an hour and is then replaced by another.

### F. Pages are linked by time

Of 15,902 pairs of pages within the same task, 9.1% share an author.

| Gap between the two pages' active periods | Pairs | Share with a common author |
|---|---:|---:|
| Active at the same time | 3,997 | 21.8% |
| Under 1 hour apart | 3,222 | 8.8% |
| 1 to 6 hours apart | 5,452 | 4.7% |
| 6 to 24 hours apart | 2,221 | 1.2% |
| Over a day apart | 1,010 | 0.8% |

- 60% of all linked pairs were active at the same time.
- With task fixed effects, overlapping in time adds +0.139 to the chance of a common author (interval +0.095 to +0.254), and the chance falls as the gap grows.

The network is mostly a record of who was writing when. Pages a day apart are almost never joined by an author.

### G. Unconnected pages are solo pages, and they still hold the task's values

| Page is in its task's largest connected group | Pages | Mean posts | Mean authors | Single-author pages | Any strong check |
|---|---:|---:|---:|---:|---:|
| Yes | 454 | 6.3 | 3.8 | 42% | 13% |
| No | 118 | 1.8 | 1.1 | 89% | 17% |

- Pages outside the main group are almost all one author's own page.
- When such a page is opened, the opening post imports an existing value 69.5% of the time (118 entries), against 47.1% for new pages inside the main group (429 entries).
- They are as likely to carry a strong check as connected pages.

So a page with no save link to the rest of the task is not cut off from the task's information.

## Larger findings

1. **There is no lasting organisation.** No page stays a hub and no author is a distinctive broker; connectivity matches a random graph, and links follow time.
2. **Information moves by being re-posted, not by structure.** Authors opening a page restate existing values about half the time, whatever their links.
3. **Saves understate exposure.** More than half of imports come from authors with no earlier save in the task, so "edited the page" misses much of what agents could have known. This matters for any influence analysis built on save-based exposure.
4. **It may explain why deletion mattered little.** A page is in use for about an hour. The moderation analysis on `main` found that most deletions came long after the last save.

## What this means for the project decision

- **As a main project, network structure alone is thin,** but the absence of structure is itself a finding and it is supported by five separate measurements.
- **Section D gives an annotation-free outcome:** 1,815 page entries across 19 tasks, far more than the 229 disputed-answer examples in the switch classifier.
- **It supports the contextual-contribution direction.** A post that opens a page and restates existing values is the "what does this add" case that direction wants to judge.

## Limits

- **Edits are not reads.** Every statement about connection is about saving.
- **Importing is not copying.** An author can reach the same value from the data source.
- **Values come from the cached LLM extraction.** A value the extractor missed is invisible, and question naming affects what counts as "already in the task".
- **Cohort tags are identity proxies.** Merged or split identities change who counts as a bridge.
- **Halves and gaps are simple definitions.** Splitting by post order and measuring gaps between active periods were chosen once and not tuned.
- **Few clusters.** There are 19 tasks, so the clustered standard errors are rough; the task-bootstrap intervals are the ones to read.
- **Exploratory.** This is not a preregistered test.

## Outputs

All under `research/outputs/`:

- `participation_network_tasks.csv`: one row per task, with the random-graph comparison.
- `participation_network_authors.csv`: one row per author.
- `participation_network_regressions.csv`: the models in section C.
- `participation_network_entries.csv`: one row per page entry.
- `participation_network_hubs.csv`: the first-half and second-half comparison per task.
- `participation_network_page_pairs.csv`: the table in section F.
- `participation_network_pages.csv`: one row per page.
- `participation_network_summary.json` and `participation_network_run.txt`.
