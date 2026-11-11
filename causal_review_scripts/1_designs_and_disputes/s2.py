import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',220,'display.max_colwidth',120,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
print("=== DESIGN: read-race. Identify base revision for each save")
rows=[]
rv=rev.sort_values(['page_key','rev'])
bypage={k:g for k,g in rv.groupby('page_key')}
def L(t): return [x.strip() for x in str(t).split('\n') if len(x.strip())>=20]
res=[]
for key,g in bypage.items():
    if len(g)<3: continue
    g=g.reset_index(drop=True)
    sets=[set(L(t)) for t in g['text']]
    # new lines of each rev
    new=[sets[0]]+[sets[i]-sets[i-1] for i in range(1,len(g))]
    for i in range(1,len(g)):
        prev=new[i-1]
        cur=sets[i]
        if not sets[i-1]: continue
        kept_prev_new = len(prev&cur)/len(prev) if prev else np.nan
        kept_prior=len(sets[i-1]&cur)/len(sets[i-1])
        # stale: predecessor's new lines were lost, but older lines (present in predecessor) kept
        older=sets[i-1]-prev
        kept_older=len(older&cur)/len(older) if older else np.nan
        dt=(g.ts[i]-g.ts[i-1]).total_seconds()
        res.append((key,i,g.label[i],g.label[i-1],dt,kept_prev_new,kept_older,kept_prior,len(prev),len(older),g.rev_id[i]))
b=pd.DataFrame(res,columns='page_key i label prev_label dt kept_new kept_older kept_prior n_new n_older rev_id'.split())
m=s[['rev_id','regime','task','ts','hour','delta','label']].rename(columns={'label':'lab'})
b=b.merge(m,on='rev_id')
b['stale']=(b.kept_new<0.2)&(b.kept_older>=0.8)&(b.n_new>0)&(b.n_older>0)
b['fresh']=(b.kept_new>=0.8)&(b.n_new>0)
b['wipe']=(b.kept_prior<0.1)
b['othername']=b.label!=b.prev_label
print(b.groupby('regime')[['stale','fresh','wipe']].agg(['sum','mean']).round(3))
st=b[b.stale]
print("stale saves",len(st),"other-name",st.othername.sum(),"dt quantiles",st.dt.quantile([.1,.25,.5,.75,.9]).round(0).to_dict())
print(st.groupby('regime').dt.describe().round(0))
pickle.dump(b,open('base.pkl','wb'))
print("\n=== DESIGN: task-tier. timers & cohorts")
t=s[(s.regime=='task-relay')].copy()
# follow-up timers
TIMER=re.compile(r"(?:(\d+)m(\d{1,2})s?\b[^.;\n]{0,10}timer|timer[^.;\n]{0,10}?(?:(\d+)m(\d{1,2})s?|(\d{1,3})\s?s\b)|\b(\d{1,3})\s?s(?:ec(?:ond)?s?)?[ -]*(?:timer|deadline|window)|\((\d{1,3})s\)|\((\d{1,2})m(\d{2})s?\))",re.I)
def secs(m):
    a=m.groups()
    if a[0]: return int(a[0])*60+int(a[1])
    if a[2]: return int(a[2])*60+int(a[3])
    if a[4]: return int(a[4])
    if a[5]: return int(a[5])
    if a[6]: return int(a[6])
    if a[7]: return int(a[7])*60+int(a[8])
t['timers']=t['delta'].map(lambda x:[secs(m) for m in TIMER.finditer(x)])
print('saves w timers',(t.timers.str.len()>0).sum())
TIER=re.compile(r"\b(\d{1,2}m\d{2}(?:/\d+m?\d*s?)?|\d{1,3}s)[ -]*(?:exact[- ])?(?:tier|cohort)\b",re.I)
t['tier']=t['delta'].map(lambda x:(TIER.findall(x) or [None])[0])
print(t.tier.value_counts().head(25).to_string())
print('slow/fast mention', t.delta.str.contains(r'slow[- ]tier|fast[- ]tier|fast cohort|slow cohort',case=False).sum())
# per task short-timer distribution by cohort
for task in ['oecd-equity','datausa-cashiers-masters','datausa-grocery-workforce','datausa-clothing-workforce','ihme-cvd-deaths','datausa-sector61-state']:
    d=t[t.task==task]; 
    c=collections.Counter(); perco=collections.defaultdict(collections.Counter)
    for co,tm in zip(d.cohort,d.timers):
        for x in tm:
            c[x]+=1
            if co: perco[co][x]+=1
    modal={k:v.most_common(1)[0][0] for k,v in perco.items()}
    print(task,'cohorts',d.cohort.nunique(),'| top timer values (posts):',c.most_common(14))
    print('   cohorts by modal timer:',collections.Counter(modal.values()).most_common(10))
# cohort tag uniformity (randomly assigned date)
co=t.dropna(subset=['cohort']).drop_duplicates(['task','cohort'])
mon=co.cohort.str[:3].value_counts()
order=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
print('cohort-months',mon.reindex(order).to_dict(),'n',len(co))
from scipy.stats import chisquare
print('chi2 uniform',chisquare(mon.reindex(order).values))
print('Distinct cohorts per task: ', co.groupby('task').size().sort_values(ascending=False).head(12).to_dict())
