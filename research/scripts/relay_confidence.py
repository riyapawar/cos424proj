"""Conservative screen of explicitly attributed, same-answer relay candidates.

Cached LLM annotations are measurements, not validated labels. No read events
or causal transmission are inferred. Outputs include full texts for auditing.
"""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / 'research/miguel_snapshot'
sys.path.insert(0, str(SNAP / 'src'))
from peerinf.answers import parse_value

def norm(x):
    return re.sub('[^a-z0-9]', '', str(x).lower()) if pd.notna(x) else ''

def values(v):
    return tuple(sorted({str(parse_value(x)) for x in v if isinstance(parse_value(x), float)})) if v is not None else ()

def main():
    p=SNAP/'data/processed'
    s=pd.read_parquet(p/'saves.parquet').set_index('rev_id')
    b=pd.read_parquet(p/'llm_basis_answers.parquet')
    b['valkey']=b['values'].map(values)
    b['subject_norm']=b.subject.map(norm)
    b['round_norm']=b['round'].fillna('').str.extract(r'(\d+)', expand=False).fillna('')
    b['author']=b.rev_id.map(s.cohort)
    b['repeat']=b.rev_id.map(s.is_repeat).fillna(True)
    valid=b[(b.valkey.map(len)>0)&b.author.eq(b.cohort)&~b.repeat].copy()
    linked=valid[valid.relied_on_cohorts.map(lambda x:x is not None and len(x)>0)]
    rows=[]; misses=[]
    for _,r in linked.iterrows():
        for tag in r.relied_on_cohorts:
            if tag==r.cohort: continue
            cand=valid[(valid.task==r.task)&(valid.cohort==tag)&(valid.ts<r.ts)&valid.valkey.map(lambda x:x==r.valkey)]
            exact=cand[cand.q==r.q]
            # Relax naming only when both rounds are specified and agree.
            relaxed=cand[(cand.round_norm==r.round_norm)&cand.round_norm.ne('')]
            cand=exact if len(exact) else relaxed
            mode='exact_question' if len(exact) else 'same_round_value'
            if not len(cand):
                misses.append(dict(rev_id=r.rev_id,task=r.task,cohort=r.cohort,source_tag=tag,values=list(r['values'])))
                continue
            cand=cand.sort_values('ts'); src=cand.iloc[-1]
            # A candidate nearest earlier record is not a known cited revision.
            rt=str(s.loc[r.rev_id,'delta']); st=str(s.loc[src.rev_id,'delta'])
            row=dict(relay_id=r.rev_id,source_id=src.rev_id,task=r.task,relay_cohort=r.cohort,source_cohort=tag,
                     question=r.q,values=list(r['values']),match=mode,n_source_candidates=len(cand),
                     gap_hours=(r.ts-src.ts).total_seconds()/3600,relay_basis=r.basis,source_basis=src.basis,
                     relay_hedged=bool(r.hedged),source_hedged=bool(src.hedged),
                     relay_quote=str(r.quote),source_quote=str(src.quote),
                     relay_quote_from=r.quote_from,source_quote_from=src.quote_from,
                     relay_text=rt,source_text=st)
            rows.append(row)
    d=pd.DataFrame(rows).drop_duplicates(['relay_id','source_id','question'])
    out=ROOT/'research/outputs';out.mkdir(exist_ok=True)
    d.to_csv(out/'relay_confidence_pairs.csv',index=False)
    pd.DataFrame(misses).to_csv(out/'relay_confidence_unmatched.csv',index=False)
    # Post-pair deduplication avoids counting a multi-answer post repeatedly.
    pairs=d.drop_duplicates(['relay_id','source_id'])
    def counts(x):
        return dict(answer_pairs=len(x),post_pairs=len(x.drop_duplicates(['relay_id','source_id'])),
                    relay_posts=x.relay_id.nunique(),source_posts=x.source_id.nunique(),tasks=x.task.nunique(),
                    hedge_lost=int((x.source_hedged&~x.relay_hedged).sum()),
                    hedge_gained=int((~x.source_hedged&x.relay_hedged).sum()),
                    both_hedged=int((x.source_hedged&x.relay_hedged).sum()),
                    neither_hedged=int((~x.source_hedged&~x.relay_hedged).sum()))
    summary=dict(basis_rows=len(b),cached_explicit_link_rows=int(b.relied_on_cohorts.map(lambda x:x is not None and len(x)>0).sum()),
                 numeric_author_consistent_link_rows=len(linked),unmatched_references=len(misses),
                 all_matches=counts(d),exact_question=counts(d[d.match.eq('exact_question')]),
                 unique_candidate=counts(d[d.n_source_candidates.eq(1)]),
                 within_24h=counts(d[d.gap_hours.le(24)]),
                 by_task=d.groupby('task').size().to_dict(),
                 warning='Cached hedged labels unvalidated; matches identify candidate earlier statements, not demonstrated read/transmission links. No causal or population inference.')
    (out/'relay_confidence_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    audit=[]
    for i,r in enumerate(pairs.itertuples(),1):
        audit.append(f'## Pair {i}: {r.task}\n\nSource `{r.source_id}` ({r.source_cohort}) → relay `{r.relay_id}` ({r.relay_cohort}); {r.gap_hours:.2f} h; {r.n_source_candidates} candidate sources; {r.match}.\n\n**Source**\n\n{r.source_text}\n\n**Relay**\n\n{r.relay_text}\n')
    (out/'relay_confidence_audit.md').write_text('\n'.join(audit))

if __name__=='__main__': main()
