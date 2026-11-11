"""Run the stance + evidence-type coding (peerinf.stance) with the OpenAI Batch API.

Same key handling as scripts/llm_extract.py (OPENAI_API_KEY in peer-influence/.env or the shell;
never printed). Files live under data/llm/stance_* so they never touch the answer-extraction batch.

    python scripts/llm_stance.py prepare          # build requests, estimate cost (no API call)
    python scripts/llm_stance.py test --n 20      # live calls on n posts; prints usage and the coded claims
    python scripts/llm_stance.py submit           # start the batch
    python scripts/llm_stance.py status
    python scripts/llm_stance.py fetch            # download, parse -> data/processed/llm_stance_{posts,claims}.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from peerinf import extract, load, saves, stance  # noqa: E402

LLM, PROC = ROOT / "data" / "llm", ROOT / "data" / "processed"
REQ, TEST_OUT, BATCH_FILE = LLM / "stance_requests.jsonl", LLM / "stance_test_results.jsonl", LLM / "stance_batch.json"
RES, ERR = LLM / "stance_results.jsonl", LLM / "stance_errors.jsonl"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: add it to peer-influence/.env or export it in your shell.")


def cmd_prepare(a):
    posts = extract.select_posts(saves.build_saves(load.load_export(ROOT / "data" / "raw")), a.scope)
    reqs = stance.build_requests(posts, a.model, a.reasoning)
    extract.write_jsonl(reqs, REQ)
    print(f"wrote {REQ.relative_to(ROOT)}: {len(reqs)} requests, model {a.model}, reasoning {a.reasoning}")
    print(extract.estimate_cost(reqs, a.model, a.out_tokens).to_string())


def cmd_test(a):
    load_env()
    reqs = extract.read_jsonl(REQ)
    include = [x.strip() for x in a.include.split(",")] if a.include else []
    out, usage = extract.run_test(extract.client(), reqs, a.n, a.seed, include)
    extract.write_jsonl(out, TEST_OUT)
    posts, claims = stance.parse_results(out)
    model = reqs[0]["body"]["model"]
    print(f"{len(out)} posts | failed {int((~posts['ok']).sum())} | mean output tokens {usage['output'].mean():.0f} "
          f"(reasoning {usage['reasoning'].fillna(0).mean():.0f})")
    print("test cost (standard):", extract.usage_cost(posts, model, batch=False)["cost_usd"], "USD | projected batch:",
          extract.estimate_cost(reqs, model, int(usage["output"].mean()))["cost_usd"], "USD")
    print(f"results in {TEST_OUT.relative_to(ROOT)}")


def cmd_submit(a):
    load_env()
    if BATCH_FILE.exists() and not a.force:
        sys.exit(f"{BATCH_FILE.relative_to(ROOT)} exists; use --force to submit another")
    b = extract.submit_batch(extract.client(), REQ, description="peer-influence stance coding")
    BATCH_FILE.write_text(json.dumps({"id": b.id, "prompt_version": stance.PROMPT_VERSION}, indent=2))
    print(f"submitted batch {b.id} (status {b.status})")


def cmd_status(a):
    load_env()
    b = extract.client().batches.retrieve(json.loads(BATCH_FILE.read_text())["id"])
    print(f"batch {b.id}: {b.status} | requests {b.request_counts}")


def cmd_fetch(a):
    load_env()
    b = extract.fetch_results(extract.client(), json.loads(BATCH_FILE.read_text())["id"], RES, ERR)
    if b.status != "completed":
        sys.exit(f"batch is {b.status} | requests {b.request_counts}")
    rows = extract.read_jsonl(RES) + (extract.read_jsonl(ERR) if ERR.exists() else [])
    posts, claims = stance.parse_results(rows)
    posts.to_parquet(PROC / "llm_stance_posts.parquet", index=False)
    claims.to_parquet(PROC / "llm_stance_claims.parquet", index=False)
    print(extract.usage_cost(posts, extract.read_jsonl(REQ)[0]["body"]["model"]).to_string())
    print(f"claims {len(claims)}; written to data/processed/llm_stance_*.parquet")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("test", cmd_test), ("submit", cmd_submit), ("status", cmd_status), ("fetch", cmd_fetch)):
        q = sub.add_parser(name); q.set_defaults(fn=fn)
        if name == "prepare":
            q.add_argument("--model", default=extract.DEFAULT_MODEL, choices=sorted(extract.BATCH_PRICES))
            q.add_argument("--reasoning", default=extract.DEFAULT_REASONING, choices=["minimal", "low", "medium", "high"])
            q.add_argument("--scope", default="task", choices=["task", "all_task", "all"])
            q.add_argument("--out-tokens", dest="out_tokens", type=int, default=450, help="assumed output tokens per post for the estimate")
        if name == "test":
            q.add_argument("--n", type=int, default=20)
            q.add_argument("--seed", type=int, default=0)
            q.add_argument("--include", help="comma-separated rev_ids to always include")
        if name == "submit":
            q.add_argument("--force", action="store_true")
    a = p.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
