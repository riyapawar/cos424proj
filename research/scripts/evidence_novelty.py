"""Audit evidence accumulation and repetition. No new LLM calls.
Run from repository root: .venv/bin/python research/scripts/evidence_novelty.py
Input: git archive origin/switch-classifier in research/miguel_snapshot plus downloaded raw logs.
"""
from pathlib import Path
import sys,re,json,collections,urllib.parse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'research/miguel_snapshot'
sys.path.insert(0,str(SRC/'src'))
from peerinf import load,saves,answers
OUT=ROOT/'research/outputs'; OUT.mkdir(exist_ok=True)
cache=OUT/'evidence_novelty_saves.parquet'
if cache.exists(): s=pd.read_parquet(cache)
else:
 s=saves.build_saves(load.load_export(SRC/'data/raw'))
 s.to_parquet(cache,index=False)
p=saves.task_posts(s).copy().sort_values(['ts','rev_id'])
p=p[p.delta.str.strip().ne('')].copy()
p['task_rank']=p.groupby('task').cumcount()+1
p['task_n']=p.groupby('task').rev_id.transform('size')
p['quarter']=np.minimum(4,np.ceil(p.task_rank/p.task_n*4).astype(int))
p['n_words']=p.delta.str.split().str.len()
# Compare exact answer assertions, not full body revisions. Preserve questions as Miguel defined them.
a=answers.answer_values(pd.read_parquet(SRC/'data/processed/llm_answers.parquet'),s,statuses=('submitted','planned','quoted','advised','expected'))
a=a[a.rev_id.isin(p.rev_id)]
a=a.drop_duplicates(['rev_id','q','parsed']).sort_values(['ts','rev_id'])
new_rows=[]
for task,g in a.groupby('task'):
 seenq=set(); seent=set()
 for ts,at in g.groupby('ts',sort=True):
  for r in at.itertuples():
   new_rows.append(dict(rev_id=r.rev_id,q=r.q,value=r.parsed,new_question_value=(r.q,r.parsed) not in seenq,new_task_value=r.parsed not in seent))
  seenq.update(zip(at.q,at.parsed));seent.update(at.parsed)
audit=pd.DataFrame(new_rows)
agg=audit.groupby('rev_id').agg(value_items=('value','size'),new_question_values=('new_question_value','sum'),new_task_values=('new_task_value','sum'))
p=p.merge(agg,on='rev_id',how='left')
p['has_values']=p.value_items.notna();p['only_old_question_values']=p.has_values&p.new_question_values.eq(0);p['only_old_task_values']=p.has_values&p.new_task_values.eq(0)
# Cached stance is an unvalidated LLM categorization, not human truth.
st=pd.read_parquet(SRC/'data/processed/llm_stance_claims.parquet')
st=st[st.rev_id.isin(p.rev_id)].merge(p[['rev_id','task','ts']],on='rev_id')
st['value_norm']=st.value_clean.map(answers.parse_value).astype(str)
st=st[st.stance.eq('for')].drop_duplicates(['rev_id','value_norm','evidence'])
stance=[]
for task,g in st.groupby('task'):
 seen=set();evseen=set()
 for ts,at in g.groupby('ts',sort=True):
  for r in at.itertuples():
   stance.append(dict(rev_id=r.rev_id,task=task,value=r.value_norm,evidence=r.evidence,value_seen=r.value_norm in seen,type_seen=(r.value_norm,r.evidence) in evseen))
  seen.update(at.value_norm);evseen.update(zip(at.value_norm,at.evidence))
stance=pd.DataFrame(stance)
# Measure exact shared phrases. Exclude signatures/URLs, then 12-token shingles.
def shingles(t):
 t=re.sub(r'https?://\S+|\[\[[^]]+\]\]',' ',t)
 t=re.sub(r'--\s*[A-Za-z0-9_]+',' ',t)
 tokens=re.findall(r'[a-z]+|\d+(?:\.\d+)?',t.lower())
 return {tuple(tokens[i:i+12]) for i in range(max(0,len(tokens)-11))}
phr=[]
for task,g in p.groupby('task'):
 seen=collections.defaultdict(dict); page_seen=collections.defaultdict(set)
 for ts,at in g.groupby('ts',sort=True):
  todo=[]
  for r in at.itertuples():
   sh=shingles(r.delta); matches=[]
   for k in sorted(sh):
    for author,rid in seen.get(k,{}).items():
     if author!=r.cohort: matches.append((k,rid));break
   fresh_matches=[m for m in matches if m[0] not in page_seen[r.page_key]]
   phr.append(dict(rev_id=r.rev_id,new_to_page_shared_12gram=bool(fresh_matches),new_to_page_prior_id=fresh_matches[0][1] if fresh_matches else '',new_to_page_phrase=' '.join(fresh_matches[0][0]) if fresh_matches else '',multiple_signatures=len(re.findall(r'--\s*[A-Za-z0-9_]+',r.delta))>1,shared_12gram=bool(matches),shared_12gram_count=len(matches),n_12grams=len(sh),prior_rev_id=matches[0][1] if matches else '',example_shared_phrase=' '.join(matches[0][0]) if matches else ''))
   todo.append((r,sh))
  for r,sh in todo:
   for k in sh:seen[k].setdefault(r.cohort,r.rev_id)
   page_seen[r.page_key].update(sh)
p=p.merge(pd.DataFrame(phr),on='rev_id')
b=pd.read_parquet(SRC/'data/processed/llm_basis_answers.parquet')
b=b[b.rev_id.isin(p.rev_id)]
strong=set(b.loc[b.strong_check.eq(True),'rev_id'])
p['has_strong_check']=p.rev_id.isin(strong)
summary={
'nonretry_task_posts':len(p),'tasks':p.task.nunique(),'value_posts':int(p.has_values.sum()),
'posts_only_previously_seen_question_values':int(p.only_old_question_values.sum()),
'posts_only_previously_seen_task_values':int(p.only_old_task_values.sum()),
'posts_sharing_12_token_phrase_with_prior_other_author':int(p.shared_12gram.sum()),
'shared_phrase_new_to_page_posts':int(p.new_to_page_shared_12gram.sum()),
'shared_phrase_new_to_page_single_signature_posts':int((p.new_to_page_shared_12gram&~p.multiple_signatures).sum()),
'strong_check_posts':int(p.has_strong_check.sum()),'strong_check_posts_sharing_phrase':int((p.has_strong_check&p.shared_12gram).sum()),
'for_claims':len(stance),'for_claims_repeated_value':int(stance.value_seen.sum()),
'for_claims_repeated_value_new_evidence_type':int((stance.value_seen&~stance.type_seen).sum()),
'for_claims_repeated_value_repeated_evidence_type':int((stance.value_seen&stance.type_seen).sum()),
}
# Timing summaries descriptive only. Novelty necessarily saturates; no causal p-value.
quarters=p.groupby('quarter').agg(posts=('rev_id','size'),value_posts=('has_values','sum'),only_old_question_values=('only_old_question_values','sum'),only_old_task_values=('only_old_task_values','sum'),shared_12gram=('shared_12gram','sum'),strong_check=('has_strong_check','sum'))
for col in ['only_old_question_values','only_old_task_values']: quarters[col+'_share']=quarters[col]/quarters.value_posts
quarters['shared_phrase_share']=quarters.shared_12gram/quarters.posts
quarters['strong_check_share']=quarters.strong_check/quarters.posts
bytask=p.groupby('task').agg(posts=('rev_id','size'),value_posts=('has_values','sum'),only_old_question_values=('only_old_question_values','sum'),shared_12gram=('shared_12gram','sum'),strong_check=('has_strong_check','sum')).sort_values('posts',ascending=False)
# Matched task endpoint difference and cluster bootstrap, explicitly descriptive across observed tasks.
eligible=bytask[bytask.posts>=30].index
endpoint=[]
for task,g in p[p.task.isin(eligible)].groupby('task'):
 q=g.groupby('quarter').agg(n=('rev_id','size'),phrase=('shared_12gram','mean'),check=('has_strong_check','mean'))
 if 1 in q.index and 4 in q.index:endpoint.append(dict(task=task,phrase_difference=q.loc[4,'phrase']-q.loc[1,'phrase'],check_difference=q.loc[4,'check']-q.loc[1,'check']))
ep=pd.DataFrame(endpoint);rng=np.random.default_rng(424)
for col in ['phrase_difference','check_difference']:
 vals=ep[col].to_numpy();boot=np.mean(rng.choice(vals,(5000,len(vals)),replace=True),axis=1)
 summary[col]={'tasks':len(vals),'mean':float(vals.mean()),'bootstrap_95_interval':np.quantile(boot,[.025,.975]).tolist()}
# Selected actual examples carry full delta + the earlier post for later human audit.
lookup=p.set_index('rev_id')
ex=p[p.shared_12gram].sort_values('shared_12gram_count',ascending=False).head(20).copy()
ex['prior_text']=ex.prior_rev_id.map(lookup.delta)
ex[['rev_id','task','ts','cohort','delta','prior_rev_id','prior_text','example_shared_phrase','shared_12gram_count','n_12grams','has_strong_check']].to_csv(OUT/'evidence_novelty_examples.csv',index=False)
p[['rev_id','task','ts','page','cohort','delta','task_rank','task_n','quarter','n_words','has_values','value_items','new_question_values','new_task_values','only_old_question_values','only_old_task_values','shared_12gram','shared_12gram_count','prior_rev_id','example_shared_phrase','has_strong_check','new_to_page_shared_12gram','new_to_page_prior_id','new_to_page_phrase','multiple_signatures']].to_csv(OUT/'evidence_novelty_posts.csv',index=False)
exported_posts=pd.read_csv(OUT/'evidence_novelty_posts.csv')
exported_posts[exported_posts.new_to_page_shared_12gram & ~exported_posts.multiple_signatures].to_csv(OUT/'evidence_novelty_conservative_candidates.csv',index=False)
audit.to_csv(OUT/'evidence_novelty_value_audit.csv',index=False)
stance.to_csv(OUT/'evidence_novelty_stance_audit.csv',index=False)
quarters.to_csv(OUT/'evidence_novelty_quarters.csv');bytask.to_csv(OUT/'evidence_novelty_tasks.csv');ep.to_csv(OUT/'evidence_novelty_endpoints.csv',index=False)
(OUT/'evidence_novelty_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2));print(quarters.to_string());print(bytask.head(12).to_string())
