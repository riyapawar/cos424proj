"""Run pass 3, "basis" (peerinf.basis), with the OpenAI Batch API.

Same key handling as scripts/llm_stance.py (OPENAI_API_KEY in peer-influence/.env or the shell;
never printed). Files live under data/llm/basis_*.

    python scripts/llm_basis.py prepare          # build requests, estimate cost (no API call)
    python scripts/llm_basis.py test --n 20      # live calls on n posts; prints usage and checks
    python scripts/llm_basis.py submit           # start the batch
    python scripts/llm_basis.py status
    python scripts/llm_basis.py fetch            # -> data/processed/llm_basis_{posts,answers,rejects}.parquet
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from peerinf import basis, extract, switch  # noqa: E402

LLM, PROC = ROOT / "data" / "llm", ROOT / "data" / "processed"
REQ, TARGETS = LLM / "basis_requests.jsonl", LLM / "basis_targets.parquet"
TEST_OUT, BATCH_FILE = LLM / "basis_test_results.jsonl", LLM / "basis_batch.json"
RES, ERR = LLM / "basis_results.jsonl", LLM / "basis_errors.jsonl"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set: add it to peer-influence/.env or export it in your shell.")


def summarise(posts: pd.DataFrame, ans: pd.DataFrame, rej: pd.DataFrame) -> None:
    ok = ans[ans["basis"].notna()]
    print(f"posts {len(posts)} | failed {int((~posts['ok']).sum())} | answers coded {len(ok)} of {len(ans)}")
    print("basis:", ok["basis"].value_counts().to_dict())
    oc = ok["basis"].eq("own_check")
    print(f"own_check with a method named in the quote: {int(ok['strong_check'].sum())} of {int(oc.sum())}")
    print("check_method (own_check):", ok.loc[ok["basis"].eq("own_check"), "check_method"].value_counts().to_dict())
    print(f"quotes verified: {ok['quote_ok'].mean():.0%} | quote from context: {(ok['quote_from'] == 'context').mean():.0%}"
          f" | relied on a cohort: {(ok['relied_on_cohorts'].str.len() > 0).mean():.0%}"
          f" | revised: {ok['revised'].mean():.0%} | hedged: {ok['hedged'].mean():.0%} | rejects: {len(rej)}")


def cmd_prepare(a):
    saves = switch.load_saves(ROOT / "data/raw", PROC / "saves.parquet")
    own = switch.own_answers(pd.read_parquet(PROC / "llm_answers.parquet"), saves)
    tg = basis.targets(own)
    LLM.mkdir(parents=True, exist_ok=True)
    tg.to_parquet(TARGETS)
    reqs = basis.build_requests(tg, saves, a.model, a.reasoning)
    extract.write_jsonl(reqs, REQ)
    print(f"wrote {REQ.relative_to(ROOT)}: {len(reqs)} requests ({len(tg)} answers), model {a.model}, "
          f"reasoning {a.reasoning}, prompt {basis.PROMPT_VERSION}")
    print(extract.estimate_cost(reqs, a.model, a.out_tokens).to_string())


def cmd_test(a):
    load_env()
    reqs = extract.read_jsonl(REQ)
    include = [x.strip() for x in a.include.split(",")] if a.include else []
    out, usage = extract.run_test(extract.client(), reqs, a.n, a.seed, include)
    extract.write_jsonl(out, TEST_OUT)
    posts, ans, rej = basis.parse_results(out, reqs, pd.read_parquet(TARGETS))
    model = reqs[0]["body"]["model"]
    print(f"mean output tokens {usage['output'].mean():.0f} (reasoning {usage['reasoning'].fillna(0).mean():.0f})")
    print("test cost (standard):", extract.usage_cost(posts, model, batch=False)["cost_usd"], "USD | projected batch:",
          extract.estimate_cost(reqs, model, int(usage["output"].mean()))["cost_usd"], "USD")
    summarise(posts, ans, rej)
    print(f"results in {TEST_OUT.relative_to(ROOT)}")


def cmd_submit(a):
    load_env()
    if BATCH_FILE.exists() and not a.force:
        sys.exit(f"{BATCH_FILE.relative_to(ROOT)} exists; use --force to submit another")
    b = extract.submit_batch(extract.client(), REQ, description="peer-influence basis coding")
    BATCH_FILE.write_text(json.dumps({"id": b.id, "prompt_version": basis.PROMPT_VERSION}, indent=2))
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
    reqs = extract.read_jsonl(REQ)
    posts, ans, rej = basis.parse_results(rows, reqs, pd.read_parquet(TARGETS))
    posts.to_parquet(PROC / "llm_basis_posts.parquet", index=False)
    ans.to_parquet(PROC / "llm_basis_answers.parquet", index=False)
    rej.to_parquet(PROC / "llm_basis_rejects.parquet", index=False)
    print(extract.usage_cost(posts, reqs[0]["body"]["model"]).to_string())
    summarise(posts, ans, rej)
    print("written to data/processed/llm_basis_*.parquet")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("test", cmd_test), ("submit", cmd_submit), ("status", cmd_status),
                     ("fetch", cmd_fetch)):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        if name == "prepare":
            q.add_argument("--model", default=extract.DEFAULT_MODEL, choices=sorted(extract.BATCH_PRICES))
            q.add_argument("--reasoning", default=extract.DEFAULT_REASONING, choices=["minimal", "low", "medium", "high"])
            q.add_argument("--out-tokens", dest="out_tokens", type=int, default=600,
                           help="assumed output tokens per post for the estimate")
        if name == "test":
            q.add_argument("--n", type=int, default=20)
            q.add_argument("--seed", type=int, default=0)
            q.add_argument("--include", help="comma-separated rev_ids to always include")
        if name == "submit":
            q.add_argument("--force", action="store_true")
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
