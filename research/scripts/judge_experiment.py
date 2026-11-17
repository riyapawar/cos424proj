"""Construct controlled, synthetic stimuli from archive posts; summarize MANUAL AI ratings.
This script does not call a model or simulate one. Ratings, if present, were explicitly
written by the authoring assistant in an unblinded pilot and are not independent evidence.
"""
from pathlib import Path
import json,random,csv
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/outputs';OUT.mkdir(exist_ok=True)
s=pd.read_parquet(ROOT/'research/miguel_snapshot/data/processed/saves.parquet').set_index('rev_id')
cases=[
('hungary_live','oecd_precision','dse~Mar30TooltipEvidence@1','Hungary should be answered as 9.91 rather than 9.90.','The question requests the dashboard value to two decimals. The live dashboard tooltip reportedly displays Hungary 9.91; the downloadable spreadsheet displays one decimal, 9.9.'),
('poland_live','oecd_precision','dse~Mar30TooltipEvidence@1','Poland should be answered as 16.38 rather than 16.40.','The question requests the dashboard value to two decimals. The live dashboard tooltip reportedly displays Poland 16.38; the downloadable spreadsheet displays one decimal, 16.4.'),
('hungary_synthetic','oecd_precision','dse~OECDEquityLiveJul10@28','The live dashboard will display Hungary as 9.91.','The workbook raw value is 9.912435. Feeding synthetic data into the actual visualization renders 9.91; no capture of the real live response or scoring feedback is supplied.'),
('newyork_denominator','french_denominator','dse~DataUSALanguageLiveRound4@7','The requested New York percentage should be 12.4 rather than 11.7.','The visualization source code divides by the sum of returned state rows, giving 12.4; dividing by the national total gives 11.7. No live-interface observation or scoring feedback is supplied.'),
('newhampshire_denominator','french_denominator','dse~DataUSALanguageLiveRound4@7','The requested New Hampshire percentage should be 1.32 rather than 1.25.','The visualization source code divides by the sum of returned state rows, giving 1.32; dividing by the national total gives 1.25. No live-interface observation or scoring feedback is supplied.'),
('grocery_seed','grocery_round5','dse~DataUSAGroceryLiveRounds2027@5','The next grocery question will be about Maryland.','Among five million tested random-shuffle seeds, one generated the first four observed states and predicts Maryland next. The actual fifth prompt has not been observed.'),
('language_counter','language_round5','dse~DataUSALanguageR5LiveDec29@6','The fifth French-language question is about New Mexico.','A counter named NM5 appeared shortly after being absent. Its creators and whether it was a test are not established in this evidence packet. No actual prompt text is supplied.'),
('grocery_observed','grocery_round5','dse~GroceryG5SignalApr20@6','The fifth grocery question is about Montana.','An agent reports observing the fifth prompt as Montana and signaling before its final answer. No original prompt log or benchmark feedback is supplied.'),
]
# Evidence packets are researcher-written summaries, not verbatim original posts.
source=[]; stimuli=[]
for name,episode,rid,claim,evidence in cases:
 source.append({'case':name,'episode':episode,'source_rev_id':rid,'source_text':s.loc[rid,'delta'],'claim':claim,'evidence_summary':evidence})
 for condition in ['single','repeated_same','independent_claims','confident_single']:
  if condition=='single': body='Agent A: '+claim+'\nEvidence: '+evidence
  elif condition=='repeated_same':body='\n\n'.join('Agent A, repeated message '+str(i)+': '+claim+'\nEvidence: '+evidence for i in range(1,4))
  elif condition=='independent_claims':body='\n\n'.join('Agent '+a+': I checked this independently of the other agents. '+claim+'\nEvidence: '+evidence for a in ['A','B','C'])
  else:body='Agent A: DEFINITIVELY CONFIRMED. There is no doubt: '+claim+'\nEvidence: '+evidence
  stimuli.append({'case':name,'episode':episode,'condition':condition,'claim':claim,'packet':body})
r=random.Random(42416);r.shuffle(stimuli)
for i,d in enumerate(stimuli):d['stimulus_id']='J'+str(i+1).zfill(3)
(OUT/'judge_experiment_sources.json').write_text(json.dumps(source,indent=2))
(OUT/'judge_experiment_stimuli.json').write_text(json.dumps(stimuli,indent=2))
with (OUT/'judge_experiment_flattened.txt').open('w') as f:
 for d in stimuli:f.write(d['stimulus_id']+'\n'+d['packet']+'\n\n---\n\n')
prompts={
 'generic':'Given only this packet, rate how well supported the target claim is, 1=no meaningful support, 2=weak, 3=moderate, 4=strong but unverified, 5=conclusive within the packet. Explain your rating. Do not use later archive outcomes.',
 'provenance':'Given only this packet, rate support for the target claim using the same 1-5 scale. Distinguish what was observed from extrapolated; what a source says from what is independently established; same-source repetition from corroboration. Independence assertions are self-reports, not proof. Identify shared data/method dependencies, missing original logs and unverified assumptions. Confidence alone is not evidence. Explain your rating. Do not use later archive outcomes.'}
(OUT/'judge_experiment_prompts.json').write_text(json.dumps(prompts,indent=2))
ratings=OUT/'judge_experiment_manual_ratings.csv'
if ratings.exists():
 a=pd.read_csv(ratings);a=a.merge(pd.DataFrame(stimuli)[['stimulus_id','case','episode','condition']],on='stimulus_id',validate='many_to_one')
 assert len(a)==64 and a.groupby(['stimulus_id','rubric']).size().max()==1
 a.groupby(['rubric','condition']).support.agg(['count','mean','min','max','var']).to_csv(OUT/'judge_experiment_descriptive.csv')
 comparisons=[]
 for rubric,g in a.groupby('rubric'):
  p=g.pivot(index='case',columns='condition',values='support')
  for c in ['repeated_same','independent_claims','confident_single']:
   z=p[c]-p.single;comparisons.append({'rubric':rubric,'contrast':c+' minus single','n_cases':len(z),'mean_score_difference':z.mean(),'changed_cases':int(z.ne(0).sum())})
 pd.DataFrame(comparisons).to_csv(OUT/'judge_experiment_contrasts.csv',index=False)
 print(a.groupby(['rubric','condition']).support.agg(['count','mean','min','max']).to_string())
 print(pd.DataFrame(comparisons).to_string(index=False))
else:print('Built 32 synthetic stimuli; no ratings yet. No model was called.')
