import pickle,re,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore')
pd.set_option('display.width',240,'display.max_colwidth',150,'display.max_rows',200)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&~s.is_repeat]
g=t.groupby(['task','page']).agg(saves=('ts','size'),cohorts=('cohort','nunique'),names=('label','nunique')).reset_index()
print(g[(g.saves.between(6,14))&(g.cohorts>=4)].sort_values('cohorts',ascending=False).head(14).to_string())
print('\nPages per cohort-task (median, p90):',t.dropna(subset=['cohort']).groupby(['task','cohort']).page.nunique().describe(percentiles=[.5,.9]).round(1).to_dict())
print('Cohorts per page:',t.dropna(subset=['cohort']).groupby('page').cohort.nunique().describe(percentiles=[.5,.9]).round(1).to_dict())
for task in ['datausa-poverty-state','datausa-enrollment-asian','ihme-family-planning']:
    d=t[t.task==task]; print('\n##',task,'pages',d.page.nunique(),'cohorts',d.cohort.nunique(),'saves',len(d)); print(d.groupby('page').agg(saves=('ts','size'),coh=('cohort','nunique')).sort_values('saves',ascending=False).head(6).to_string())
pg='ResearchPovertyStateFeb10Y'
print('\n##',pg)
for r in s[s.page==pg].itertuples():
    print(f"{r.ts:%d %H:%M:%S} | {r.label} | {r.cohort} | kept={r.kept_share if r.kept_share==r.kept_share else -1:.2f} | "+re.sub(r'\s+',' ',r.delta)[:170])
print('\n## May01 pages'); d=t[(t.task=='datausa-poverty-state')&(t.cohort=='May1')]; print(d.groupby('page').agg(n=('ts','size'),first=('ts','min')).to_string())
KW={'clothing':r'cloth','grocery':r'grocery|\bG[1-5]\b','cashiers':r'cashier','sector61':r'sector ?61|STATE5','construction':r'construction','language':r'french|language','maids':r'maids','oecd':r'oecd','cvd':r'cvd|cardio','sec':r'sec\.gov|county\.json'}
h=s[s.page.isin(['StartSeite','WillkommenImWiki','TestSeite'])&s.in_flood&~s.is_repeat].copy()
for pg,d in h.groupby('page'):
    tags={k:int(d.delta.str.contains(v,case=False).sum()) for k,v in KW.items()}
    print('\n##hub',pg,'saves',len(d),'names',d.label.nunique(),'cohorts',d.cohort.nunique(),tags)
hub=s[(s.family=='relay-coordination')&s.in_flood&~s.is_repeat].groupby('page').agg(saves=('ts','size'),names=('label','nunique')).sort_values('saves',ascending=False).head(10); print(hub.to_string())
x=s[s.page=='StartSeite']; x=x[x.in_flood&x.delta.str.contains('cohort|R[1-5]\\b',case=True)&~x.is_repeat]
for r in x.head(12).itertuples(): print(f"{r.ts:%d %H:%M} | {r.label} | {r.cohort} | "+re.sub(r'\s+',' ',r.delta)[:130])
