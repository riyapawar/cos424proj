import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',220,'display.max_colwidth',140,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
print("relay saves with cohort",len(t),"cohort-tasks",t.groupby(['task','cohort']).ngroups)
# round parse: R3 / G3 / C3 / #3 / STATE5 / Q3
RD=re.compile(r"(?:\bR|\bG|\bC|\bQ|#|\bSTATE|\bround\s?)([1-9])\b[^.;\n]{0,90}?\b(arrived|answered|confirmed|received|landed|prompt)\b",re.I)
VAL=re.compile(r"answered\s+(?:exact(?:ly)?\s+)?['\"*]*\$?(-?\d[\d,]*\.?\d*)\s?(%?)|(?:answer|ans)\s*(?:=|:|was|is)\s*['\"*]*\$?(-?\d[\d,]*\.?\d*)|=\s*['\"*]*\$?(\d[\d,]*\.?\d*)\s?(%?)",re.I)
INST=re.compile(r"same[- ]second|instant|immediately|at \+\s?[0-4]\s?s\b|\+[0-4]s\b|within [0-5]s\b",re.I)
MISS=re.compile(r"\b(missed|timed? ?out|too late|no answer|failed to answer|unanswered|expired before|ran out)\b",re.I)
rows=[]
for r in t.itertuples():
    w=r.words
    found=RD.findall(w)
    if not found: continue
    rd=max(int(a) for a,b in found)
    # segment around last mention of that round
    ms=[m for m in RD.finditer(w) if int(m.group(1))==rd]
    m=ms[0]; seg=w[m.start():m.start()+260]
    v=VAL.search(seg)
    val=None
    if v:
        raw=v.group(1) or v.group(3) or v.group(4)
        try: val=float(raw.replace(',',''))
        except: val=None
    rows.append(dict(task=r.task,cohort=r.cohort,round=rd,ts=r.ts,val=val,inst=bool(INST.search(seg)),miss=bool(MISS.search(seg)),label=r.label,page=r.page_key,seg=seg[:200],a_req=r.a_request,a_stat=r.a_status,a_meth=r.a_method))
rp=pd.DataFrame(rows).sort_values('ts')
print("posts w round",len(rp),'cohort-task-round',rp.groupby(['task','cohort','round']).ngroups)
# first report per cohort-round, keep first val
f=rp.groupby(['task','cohort','round']).agg(ts=('ts','min'),val=('val','first'),inst=('inst','max'),miss=('miss','max'),n=('ts','size')).reset_index()
f['order']=f.groupby(['task','round'])['ts'].rank(method='first')
f['n_coh']=f.groupby(['task','round'])['cohort'].transform('size')
f['pct']=(f.order-1)/(f.n_coh-1).clip(lower=1)
f['frontier']=f.order.eq(1)
print(f.groupby('round').agg(n=('ts','size'),val=('val',lambda x:x.notna().mean()),inst=('inst','mean'),miss=('miss','mean')).round(3))
# Prior availability of round's *value*: any other cohort reported val before me?
vals=f[f.val.notna()]
def prior(row):
    d=vals[(vals.task==row.task)&(vals['round']==row['round'])&(vals.cohort!=row.cohort)&(vals.ts<row.ts)]
    return len(d)
f['n_prior_val']=f.apply(prior,axis=1)
f['prior_val']=f.n_prior_val>0
mode=vals.groupby(['task','round']).val.agg(lambda x:x.round(2).mode().iloc[0]).rename('modal')
f=f.join(mode,on=['task','round'])
f['match_mode']=(f.val.round(2)==f.modal).where(f.val.notna())
print("\nby prior_val (excl R1):")
g=f[f['round']>=2]
print(g.groupby('prior_val')[['inst','miss','match_mode']].mean().round(3), g.groupby('prior_val').size().to_dict())
# TWFE: task-round & task-cohort FE
def fe(d,y,x):
    d=d.dropna(subset=[y]).copy()
    d['y']=d[y].astype(float); d['x']=d[x].astype(float)
    d['tr']=d.task+'_'+d['round'].astype(str); d['tc']=d.task+'_'+d.cohort
    # alternate demean
    for _ in range(50):
        for c in ['tr','tc']:
            d['y']-=d.groupby(c)['y'].transform('mean'); d['x']-=d.groupby(c)['x'].transform('mean')
    b=(d.x*d.y).sum()/(d.x**2).sum()
    d['e']=d.y-b*d.x
    # cluster by task
    num=(d.assign(s=d.x*d.e).groupby('task')['s'].sum()**2).sum()
    se=np.sqrt(num)/(d.x**2).sum()
    return dict(b=round(b,3),se=round(se,3),n=len(d),clusters=d.task.nunique(),varx=round((d.x**2).mean(),3))
for y in ['inst','match_mode','miss']:
    print(y,'prior_val TWFE',fe(g[g.groupby(['task','cohort'])['round'].transform('size')>=2],y,'prior_val'))
    print(y,'pct-queue TWFE',fe(g[g.groupby(['task','cohort'])['round'].transform('size')>=2],y,'pct'))
wc=g[g.groupby(['task','cohort'])['round'].transform('size')>=2]
print('cohort-tasks w 2+ rounds',wc.groupby(['task','cohort']).ngroups,'rows',len(wc),'switchers(prior_val varies)',(wc.groupby(['task','cohort']).prior_val.nunique()>1).sum())
pickle.dump((rp,f),open('rounds.pkl','wb'))
print("\n=== TOP example: does a value appear as projected BEFORE own arrival: 'expected|projected|prepared' posts")
pre=t[t.words.str.contains(r"\b(?:expected|projected|prepared|will answer|plan(?:ned)? answer)\b",case=False)]
print(len(pre),'saves; cohorts',pre.groupby(['task','cohort']).ngroups)
print("\n=== OECD case study: Poland 16.38 vs 16.4 by time")
o=s[(s.task=='oecd-equity')&s.delta.str.contains('Poland|POL',regex=True)].copy()
o['has1638']=o.delta.str.contains(r'16\.3[78]'); o['has164']=o.delta.str.contains(r'16\.40?\b'); 
o['h']=o.ts.dt.floor('3h')
print(o.groupby('h')[['has1638','has164']].sum().assign(n=o.groupby('h').size()).to_string())
print(s[s.delta.str.contains(r'16\.3[78]')&(s.task=='oecd-equity')].sort_values('ts').head(3)[['ts','label','page']])
