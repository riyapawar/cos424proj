"""Run the language-model extraction pass with the OpenAI Batch API.

Put your key in peer-influence/.env (git-ignored) as  OPENAI_API_KEY=sk-...
or export it in your shell.  This script never prints it.

    python scripts/llm_extract.py prepare            # build data/llm/requests.jsonl, estimate cost (no API call)
    python scripts/llm_extract.py test --n 20        # 20 synchronous calls: check output, measure tokens, project cost
    python scripts/llm_extract.py submit             # upload and start the batch (results within 24 h)
    python scripts/llm_extract.py status             # check progress
    python scripts/llm_extract.py fetch              # download, parse, write data/processed/llm_*.parquet
    python scripts/llm_extract.py label-sample       # write data/labels/answers_sample.csv to hand-label
    python scripts/llm_extract.py score              # precision / recall against the hand labels

Options: --model gpt-5-mini|gpt-5-nano|gpt-4o-mini|gpt-4.1-mini, --reasoning minimal|low|medium,
         --scope task|all_task|all (which posts to send; default task).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from peerinf import extract, load, saves  # noqa: E402

LLM = ROOT / "data" / "llm"
PROC = ROOT / "data" / "processed"
LABELS = ROOT / "data" / "labels" / "answers_sample.csv"
REQ, TEST_OUT, BATCH_FILE = LLM / "requests.jsonl", LLM / "test_results.jsonl", LLM / "batch.json"
RES, ERR = LLM / "results.jsonl", LLM / "errors.jsonl"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: add it to peer-influence/.env or export it in your shell.")


def build_saves():
    return saves.build_saves(load.load_export(ROOT / "data" / "raw"))


def cmd_prepare(a):
    posts = extract.select_posts(build_saves(), a.scope)
    reqs = extract.build_requests(posts, a.model, a.reasoning)
    extract.write_jsonl(reqs, REQ)
    print(f"wrote {REQ.relative_to(ROOT)}: {len(reqs)} requests, model {a.model}, reasoning {a.reasoning}, scope {a.scope}")
    print("estimated batch cost (assumes ~650 output tokens per post; run `test` to measure):")
    print(extract.estimate_cost(reqs, a.model).to_string())


def cmd_test(a):
    load_env()
    if not REQ.exists():
        sys.exit("run `prepare` first")
    reqs = extract.read_jsonl(REQ)
    model = reqs[0]["body"]["model"]
    include = [r["custom_id"] for r in extract.read_jsonl(a.include)] if a.include else []
    out_path = Path(a.out) if a.out else TEST_OUT
    out, usage = extract.run_test(extract.client(), reqs, a.n, a.seed, include)
    extract.write_jsonl(out, out_path)
    print(f"{len(include)} posts re-used from {a.include}, {len(out) - len(include)} new (seed {a.seed})" if include else
          f"{len(out)} random posts (seed {a.seed})")
    posts, answers, refs = extract.parse_results(out)
    print(usage.describe().round(0).to_string())
    mean_out = usage["output"].mean()
    print(f"\nfailed: {int((~posts['ok']).sum())} of {len(posts)}")
    print(f"mean output tokens per post: {mean_out:.0f} (reasoning {usage['reasoning'].fillna(0).mean():.0f})")
    print("test cost (standard price):", extract.usage_cost(posts, model, batch=False)["cost_usd"], "USD")
    print("projected full batch cost:", extract.estimate_cost(reqs, model, int(mean_out))["cost_usd"], "USD")
    print(f"\nextracted answers ({len(answers)}), first 15:")
    print(answers.head(15).to_string())
    print(f"\nresults saved to {out_path}; read a few against the posts before submitting")


def cmd_submit(a):
    load_env()
    if not REQ.exists():
        sys.exit("run `prepare` first")
    if BATCH_FILE.exists() and not a.force:
        sys.exit(f"{BATCH_FILE.relative_to(ROOT)} exists (a batch was already submitted); use --force to submit another")
    b = extract.submit_batch(extract.client(), REQ)
    BATCH_FILE.write_text(json.dumps({"id": b.id, "input_file_id": b.input_file_id, "created_at": b.created_at,
                                      "prompt_version": extract.PROMPT_VERSION}, indent=2))
    print(f"submitted batch {b.id} (status {b.status}); id saved to {BATCH_FILE.relative_to(ROOT)}")


def _batch_id():
    if not BATCH_FILE.exists():
        sys.exit("no batch submitted yet")
    return json.loads(BATCH_FILE.read_text())["id"]


def cmd_status(a):
    load_env()
    b = extract.client().batches.retrieve(_batch_id())
    print(f"batch {b.id}: {b.status} | requests {b.request_counts}")


def cmd_fetch(a):
    load_env()
    b = extract.fetch_results(extract.client(), _batch_id(), RES, ERR)
    if b.status != "completed":
        sys.exit(f"batch is {b.status}, not completed yet | requests {b.request_counts}")
    rows = extract.read_jsonl(RES) if RES.exists() else []
    if ERR.exists():
        rows += extract.read_jsonl(ERR)
    posts, answers, refs = extract.parse_results(rows)
    PROC.mkdir(parents=True, exist_ok=True)
    posts.to_parquet(PROC / "llm_posts.parquet", index=False)
    answers.to_parquet(PROC / "llm_answers.parquet", index=False)
    refs.to_parquet(PROC / "llm_references.parquet", index=False)
    model = extract.read_jsonl(REQ)[0]["body"]["model"] if REQ.exists() else extract.DEFAULT_MODEL
    print(extract.usage_cost(posts, model).to_string())
    print(f"answers {len(answers)}, references {len(refs)}; written to data/processed/llm_*.parquet")
    if (~posts["ok"]).any():
        print("first failures:\n", posts.loc[~posts["ok"], ["rev_id", "error"]].head().to_string())


def cmd_label_sample(a):
    if LABELS.exists() and not a.force:
        sys.exit(f"{LABELS.relative_to(ROOT)} exists; use --force to overwrite (this erases labels)")
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    extract.make_label_sample(build_saves(), a.n).to_csv(LABELS, index=False)
    print(f"wrote {LABELS.relative_to(ROOT)} ({a.n} posts); see data/labels/CODEBOOK.md")


def cmd_score(a):
    labels = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    src = a.source
    if src == "test":
        posts, answers, _ = extract.parse_results(TEST_OUT)
    else:
        posts, answers = pd.read_parquet(PROC / "llm_posts.parquet"), pd.read_parquet(PROC / "llm_answers.parquet")
    print("LLM extraction vs hand labels:")
    print(extract.score(labels, posts, answers).round(3).to_string())
    s = build_saves().set_index("rev_id")
    regex_posts = pd.DataFrame({"rev_id": labels["rev_id"], "author_cohort": labels["rev_id"].map(s["cohort"])})
    empty = pd.DataFrame(columns=["rev_id", "value_clean", "status"])
    print("\nregex baseline, author cohort only:")
    print(extract.score(labels, regex_posts, empty).loc[["labelled posts scored", "author cohort accuracy"]].round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("test", cmd_test), ("submit", cmd_submit), ("status", cmd_status),
                     ("fetch", cmd_fetch), ("label-sample", cmd_label_sample), ("score", cmd_score)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        if name == "prepare":
            q.add_argument("--model", default=extract.DEFAULT_MODEL, choices=sorted(extract.BATCH_PRICES))
            q.add_argument("--reasoning", default=extract.DEFAULT_REASONING, choices=["minimal", "low", "medium", "high"])
            q.add_argument("--scope", default="task", choices=["task", "all_task", "all"])
        if name == "test":
            q.add_argument("--n", type=int, default=20, help="number of new random posts")
            q.add_argument("--seed", type=int, default=0)
            q.add_argument("--include", help="results file whose posts to re-use (e.g. an earlier test)")
            q.add_argument("--out", help=f"where to write results (default {TEST_OUT.relative_to(ROOT)})")
        if name in ("submit", "label-sample"):
            q.add_argument("--force", action="store_true")
        if name == "label-sample":
            q.add_argument("--n", type=int, default=200)
        if name == "score":
            q.add_argument("--source", default="batch", choices=["batch", "test"])
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
