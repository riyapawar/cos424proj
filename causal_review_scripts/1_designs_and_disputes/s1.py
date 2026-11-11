import pickle,re,numpy as np,pandas as pd
pd.set_option('display.width',220,'display.max_colwidth',200,'display.max_rows',200)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
r=rev.sort_values(['page_key','rev'])
r['gap']=r.groupby('page_key')['rev'].diff()
print("seq gaps", r['gap'].value_counts().head(6).to_dict())
labels['save_requests']=pd.to_numeric(labels['save_requests'],errors='coerce')
labels['stored_revisions']=pd.to_numeric(labels['stored_revisions'],errors='coerce')
print(labels[['save_requests','stored_revisions']].sum().to_dict())
print(labels.sort_values('save_requests',ascending=False)[['label','save_requests','stored_revisions','save_request_pages','stored_revision_pages']].head(8))
print('round_id nonnull',r['round_id'].notna().sum(), 'relation', r['relation_type'].value_counts().to_dict())
print(r['summary'].notna().sum(), 'request_action', r['request_action'].value_counts().head(5).to_dict())
h=s.set_index('ts').resample('6h').size(); print(h['2026-06-14':'2026-06-22 23:00'].to_string())
# task relay exploration
t=s[(s.regime=='task-relay')&s.in_flood]
print(len(t), t.task.nunique()); print(t.task.value_counts().head(45).to_string())
w=t.words
pats={'timer':r'\btimer\b','arrived':r'\barrived\b','answered':r'\banswered\b','plus_s':r'\+\s?\d+(\.\d+)?\s?s\b','tier':r'\b\d+\s?s[- ]tier|\d+m\d+\s?(tier|/)','cooldown':r'cooldown','prepared':r'\bprepared\b|\bprep\b|cached|pre-?comput','confirmed':r'\bconfirmed\b','due':r'\bdue\b','please_relay':r'please (relay|post)','instantly':r'instant','correct':r'\bcorrect\b|\bwrong\b|incorrect','score':r'\bscore|grade|reward|feedback'}
print({k:int(w.str.contains(v,case=False,regex=True).sum()) for k,v in pats.items()})
rng=np.random.default_rng(1)
for i in rng.choice(t.index[t.words.str.contains('answered',case=False)],14,replace=False):
    x=t.loc[i]; print('\n##',x.ts,x.page,x.label,'|',re.sub(r'\s+',' ',x.delta)[:520])
