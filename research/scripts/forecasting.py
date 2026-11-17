"""Exploratory subject forecasts, scored only against later same-task/cohort arrivals.
Run: .venv/bin/python research/scripts/forecasting.py
Uses conservative regex rules, NOT a new LLM or validated human labels.
"""
from pathlib import Path
import re,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'research/miguel_snapshot/src'))
from peerinf.saves import cohort_of, norm_cohort
OUT=ROOT/'research/outputs'; OUT.mkdir(exist_ok=True)
s=pd.read_parquet(ROOT/'research/miguel_snapshot/data/processed/saves.parquet')
# Restrict to coherent subject vocabularies, avoiding learned numeric answers.
# explicit list (multiword names preserved)
states=['Alabama','Alaska','Arizona','Arkansas','California','Colorado','Connecticut','Delaware','Florida','Georgia','Hawaii','Idaho','Illinois','Indiana','Iowa','Kansas','Kentucky','Louisiana','Maine','Maryland','Massachusetts','Michigan','Minnesota','Mississippi','Missouri','Montana','Nebraska','Nevada','New Hampshire','New Jersey','New Mexico','New York','North Carolina','North Dakota','Ohio','Oklahoma','Oregon','Pennsylvania','Rhode Island','South Carolina','South Dakota','Tennessee','Texas','Utah','Vermont','Virginia','Washington','West Virginia','Wisconsin','Wyoming']
postal='AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split()
state_alias=dict(zip(postal,states))|{a:a for a in states}
OECD={a:a for a in ['Hungary','Poland','Czech Republic','Slovak Republic','Slovenia','United Kingdom']}
OECD.update({'Czech':'Czech Republic','Slovak':'Slovak Republic','CZE':'Czech Republic','HUN':'Hungary','POL':'Poland','SVK':'Slovak Republic','SVN':'Slovenia','UK':'United Kingdom'})
CASH={a:a for a in ['Education','Business','Social Sciences','Psychology','Visual & Performing Arts']}
CASH.update({'Visual and Performing Arts':'Visual & Performing Arts'})
VOCABS={t:state_alias for t in ['datausa-grocery-workforce','datausa-language-french','datausa-construction-workforce','datausa-transport-production','datausa-sector61-state']}
VOCABS.update({'oecd-equity':OECD,'datausa-cashiers-masters':CASH})
ROUND=re.compile(r'\b(?:R|G|Q|round\s*#?)([1-9][0-9]?)\b',re.I)
FUT=re.compile(r'\b(?:expect(?:ed|s)?|project(?:ed|s)?|predict(?:ed|s)?|likely|forecast|prep(?:ared)?|due|ready|fallback|will (?:use|answer))\b',re.I)
OBS=re.compile(r'\b(?:arrived|received|observed|answered|confirmed)\b',re.I)
PEER=re.compile(r'\b(?:per\s+\w+|ahead (?:cohort|agent)|confirmed by|reports? from|according to|peer|relay|cohorts? (?:report|confirm))\b',re.I)
rows=[]
for r in s[s.task.isin(VOCABS)&s.cohort.notna()&~s.is_repeat].itertuples():
 text=re.sub(r'[*`\[\]]','',str(r.delta)); text=re.sub(r'\s+',' ',text)
 sigs=re.findall(r'--\s*([A-Za-z][A-Za-z0-9_]+)',text)
 # Multiple signatures can belong to different authors. Exclude them unless identical.
 if len(set(sigs))>1: continue
 if sigs and cohort_of(sigs[0]) not in (None,r.cohort): continue
 aliases=VOCABS[r.task]; pat=re.compile(r'(?<![A-Za-z])('+ '|'.join(re.escape(a) for a in sorted(aliases,key=len,reverse=True))+r')(?![A-Za-z])',re.I)
 canon={k.lower():v for k,v in aliases.items()}
 rounds=list(ROUND.finditer(text))
 for i,m in enumerate(rounds):
  end=rounds[i+1].start() if i+1<len(rounds) else len(text)
  seg=text[m.end():min(end,m.end()+230)]
  # stop at signatures (avoid picking up author information)
  seg=seg.split('--')[0]
  subjects=list(pat.finditer(seg))
  if not subjects:continue
  # Reject a round explicitly attributed immediately beforehand to a different cohort.
  prefix=text[max(0,m.start()-55):m.start()]
  tags=list(re.finditer(r'(Jan|Feb|Mar|Apr|May|June?|July?|Aug|Sept?|Oct|Nov|Dec)([0-9]{1,2})(?![0-9])',prefix,re.I))
  if tags and norm_cohort(tags[-1].group(1),tags[-1].group(2))!=r.cohort:continue
  sm=subjects[0]; subject=canon[sm.group().lower()]
  # short ambiguous state codes require exact uppercase form
  if len(sm.group())==2 and sm.group()!=sm.group().upper():continue
  pre=seg[:sm.start()]; after=seg[sm.end():]
  # Subject must belong to the round clause, not a later sentence/table/URL.
  if len(pre)>100 or re.search(r'[.!?](?:\s|$)|https?://|\b(?:sequence|values|answered|previous|prior)\b',pre,re.I):continue
  # First sentence/clause keeps future rounds in other sentences from bleeding in.
  before=text[max(0,m.start()-35):m.start()]
  before=re.split(r'[.;]',before)[-1]
  local=(before+' '+seg[:sm.end()+60])
  future=bool(FUT.search(pre) or FUT.search(after.split(';')[0].split('.')[0][:65]) or re.search(r'(?:expected|projected|predicts|likely)\s*$',before,re.I))
  observed=bool(OBS.search(pre) or OBS.search(after.split(';')[0].split('.')[0][:65]))
  # Requests or forecasts of an arrival are not an observed arrival.
  uncertain=bool(re.search(r'\b(?:unconfirmed|if|please|whether|not|no|awaiting|seeking|expected|projected|likely|due)\b',pre,re.I))
  # Any peer attribution in the segment makes it ineligible as own arrival.
  other=bool(re.search(r'\b(?:by|from|per|ahead|other|cohort (?:observed|received|reported))\b',pre,re.I))
  if future: kind='forecast'
  elif observed and not uncertain and not other:kind='observation'
  else:continue
  rows.append(dict(rev_id=r.rev_id,ts=r.ts,task=r.task,cohort=r.cohort,round=int(m.group(1)),subject=subject,kind=kind,peer_cue=bool(PEER.search(local)),excerpt=text[max(0,m.start()-30):min(end,m.end()+230)]))
d=pd.DataFrame(rows).drop_duplicates(['rev_id','round','subject','kind']).sort_values('ts')
d.to_csv(OUT/'forecasting_extracted_statements.csv',index=False)
matched=[]; unmatched=0; conflict=0
for key,g in d.groupby(['task','cohort','round']):
 obs=g[g.kind.eq('observation')]
 if len(obs)==0:continue
 # Insist all subsequent observed subjects agree, retain first observation only.
 if obs.subject.nunique()!=1:conflict+=1;continue
 first=obs.iloc[0]
 forecasts=g[g.kind.eq('forecast') & (g.ts<first.ts)]
 if not len(forecasts):continue
 for which,f in [('first',forecasts.iloc[0]),('last',forecasts.iloc[-1])]:
  matched.append(dict(task=key[0],cohort=key[1],round=key[2],which=which,predicted=f.subject,observed=first.subject,correct=f.subject==first.subject,peer_cue=f.peer_cue,forecast_id=f.rev_id,observed_id=first.rev_id,forecast_ts=f.ts,observed_ts=first.ts,lead_minutes=(first.ts-f.ts).total_seconds()/60,forecast_excerpt=f.excerpt,observed_excerpt=first.excerpt))
m=pd.DataFrame(matched)
m.to_csv(OUT/'forecasting_matched.csv',index=False)
summary={'snapshot':'732ca65','tasks_screened':list(VOCABS),'eligible_posts':int((s.task.isin(VOCABS)&s.cohort.notna()&~s.is_repeat).sum()),'statements':len(d),'forecast_statements':int(d.kind.eq('forecast').sum()),'observation_statements':int(d.kind.eq('observation').sum()),'conflicting_observation_groups_excluded':conflict,'matched_groups':len(m)//2,'matched_tasks':int(m.task.nunique()) if len(m) else 0}
if len(m):
 summary['first_forecast_agreement']=float(m[m.which.eq('first')].correct.mean());summary['last_forecast_agreement']=float(m[m.which.eq('last')].correct.mean())
 summary['by_task']=m[m.which.eq('first')].groupby('task').correct.agg(['size','sum','mean']).reset_index().to_dict('records')
 summary['by_peer_cue']=m[m.which.eq('first')].groupby('peer_cue').correct.agg(['size','sum','mean']).reset_index().to_dict('records')
(OUT/'forecasting_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
print('\nMISMATCHES:')
if len(m):print(m[(m.which=='first')&~m.correct][['task','cohort','round','predicted','observed','forecast_excerpt','observed_excerpt']].to_string(index=False))

# Observability and evidence-availability diagnostics; no external truth labels.
f=d[d.kind.eq('forecast')].drop_duplicates(['task','cohort','round'],keep='first').copy()
obs=d[d.kind.eq('observation')]
f['earlier_other_same_subject_observation']=[bool(((obs.task==r.task)&(obs['round']==r.round)&(obs.subject==r.subject)&(obs.cohort!=r.cohort)&(obs.ts<r.ts)).any()) for r in f.itertuples()]
f['matched_later_own_observation']=[bool(((m.task==r.task)&(m['round']==r.round)&(m.cohort==r.cohort)).any()) for r in f.itertuples()]
f.to_csv(OUT/'forecasting_observability.csv',index=False)
summary['forecast_groups']=len(f)
summary['forecast_groups_round5plus']=int((f['round']>=5).sum())
summary['matched_groups_round5plus']=int(((m['round']>=5)&m.which.eq('first')).sum())
summary['forecast_groups_with_prior_same_subject_report']=int(f.earlier_other_same_subject_observation.sum())
summary['matched_distinct_task_rounds']=int(m[['task','round']].drop_duplicates().shape[0])
summary['matched_unique_cohort_tasks']=int(m[['task','cohort']].drop_duplicates().shape[0])
# A stricter outcome requires arrived/received/observed/answered, not CONFIRMED alone.
strict=m[m.which.eq('first')&m.observed_excerpt.str.contains(r'\b(?:arrived|received|observed|answered)\b',case=False,regex=True)]
summary['strict_observation_matches']=len(strict)
summary['strict_observation_agreement']=float(strict.correct.mean())
(OUT/'forecasting_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
case_ids=['dse~DataUSAGroceryLiveRounds2027@5','dse~GroceryG5SignalApr20@6','dse~DataUSALanguageR5LiveDec29@6','dse~LangR5SignalSep01@2','dse~LangR5SignalJun13@1']
s[s.rev_id.isin(case_ids)][['rev_id','ts','task','cohort','delta']].to_csv(OUT/'forecasting_case_posts.csv',index=False)
m[m.which.eq('first')].sample(min(15,len(m)//2),random_state=42).to_csv(OUT/'forecasting_audit_sample.csv',index=False)
