"""Three contribution measurements on a fixed, stratified pilot sample.
Run after evidence_novelty.py. AI labels are saved ratings, not a gold standard.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'research/outputs'
p=pd.read_csv(OUT/'evidence_novelty_posts.csv');p.ts=pd.to_datetime(p.ts)
a=pd.read_csv(OUT/'evidence_novelty_value_audit.csv')
# The selection rule is fixed before content inspection: four groups of five,
# old vs newly introduced question-value pairs x cached strong-check yes/no.
# Prefer task diversity, maximum three posts per task within a cell; then fill.
elig=p[p.has_values&p.delta.str.len().between(100,2200)].copy()
elig['cell']=np.where(elig.only_old_question_values,'old','new')+'_'+np.where(elig.has_strong_check,'check','no_check')
rng=np.random.default_rng(20261116);selected=[]
for cell,g in elig.groupby('cell',sort=True):
 order=g.iloc[rng.permutation(len(g))];chosen=[];counts={}
 for ix,r in order.iterrows():
  if counts.get(r.task,0)<3:
   chosen.append(ix);counts[r.task]=counts.get(r.task,0)+1
  if len(chosen)==5:break
 if len(chosen)<5:chosen+= [i for i in order.index if i not in chosen][:5-len(chosen)]
 selected.extend(chosen)
chosen=elig.loc[selected].copy().reset_index(drop=True)
items=[]
for i,r in chosen.iterrows():
 cur=a[a.rev_id.eq(r.rev_id)]
 keys=set(zip(cur.q,cur.value))
 relevant_ids=set(a[[ (q,v) in keys for q,v in zip(a.q,a.value)]].rev_id)
 prior=p[p.task.eq(r.task)&p.ts.lt(r.ts)]
 match=prior[prior.rev_id.isin(relevant_ids)].sort_values('ts').tail(2)
 samepage=prior[prior.page.eq(r.page)].sort_values('ts').tail(1)
 ctx=pd.concat([match,samepage]).drop_duplicates('rev_id').sort_values('ts')
 # Full context text retained. Not all earlier task text is supplied.
 context=[{'rev_id':z.rev_id,'ts':str(z.ts),'cohort':z.cohort,'text':z.delta} for z in ctx.itertuples()]
 items.append(dict(id=f'C{i+1:02}',rev_id=r.rev_id,task=r.task,cell=r.cell,cohort=r.cohort,ts=str(r.ts),text=r.delta,
 baseline_any_new_value=not bool(r.only_old_question_values),cached_strong_check=bool(r.has_strong_check),
 context=context,context_posts=len(context)))
(OUT/'contribution_methods_items.json').write_text(json.dumps(items,indent=2))
md=[]
for x in items:
 md.append(f"## {x['id']} | {x['task']} | {x['cell']}\nCurrent `{x['rev_id']}`\n\n{x['text']}\n\nEarlier context:\n")
 for z in x['context']:md.append(f"`{z['rev_id']}` ({z['cohort']})\n\n{z['text']}\n")
(OUT/'contribution_methods_items.md').write_text('\n'.join(md))
ratings=OUT/'contribution_methods_ai_ratings.csv'
if ratings.exists():
 d=pd.DataFrame(items).drop(columns=['context','text']).merge(pd.read_csv(ratings),on='id',validate='one_to_one')
 assert len(d)==20
 summary=dict(n=len(d),tasks=d.task.nunique(),sample_cells=d.cell.value_counts().to_dict(),
 baseline_new_value=int(d.baseline_any_new_value.sum()),cached_check=int(d.cached_strong_check.sum()),
 ai_new_evidence=int(d.new_evidence.sum()),ai_new_evidence_content=int(d.new_evidence_content.sum()),ai_new_corroboration_claim=int(d.new_corroboration_claim.sum()),ai_new_counterargument=int(d.new_counterargument.sum()),ai_new_coordination=int(d.new_coordination.sum()),
 ai_restatement_only=int(d.restatement_only.sum()),ai_ambiguous=int(d.ambiguous.sum()),
 baseline_disagrees_ai_evidence=int(d.baseline_any_new_value.ne(d.new_evidence.astype(bool)).sum()),
 cached_disagrees_ai_evidence=int(d.cached_strong_check.ne(d.new_evidence.astype(bool)).sum()),
 old_values_but_ai_new_evidence=int((~d.baseline_any_new_value & d.new_evidence.astype(bool)).sum()),
 old_values_but_ai_new_coordination=int((~d.baseline_any_new_value & d.new_coordination.astype(bool)).sum()))
 d.to_csv(OUT/'contribution_methods_comparison.csv',index=False)
 (OUT/'contribution_methods_summary.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary,indent=2))
else:print('Fixed pilot sample written; awaiting explicit AI rating file.')
