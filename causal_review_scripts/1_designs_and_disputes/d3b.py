import pickle,re,numpy as np,pandas as pd
pd.set_option('display.width',240,'display.max_colwidth',260,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
def fe(d,xs,fes,cl):
    d=d.copy();cols=['Y']+xs;Z=d[cols].astype(float).values
    groups=[pd.factorize(d[c])[0] for c in fes]
    for _ in range(60):
        for gr in groups:
            n=np.bincount(gr)
            for j in range(Z.shape[1]): Z[:,j]-=(np.bincount(gr,Z[:,j])/n)[gr]
    Y=Z[:,0];X=Z[:,1:];XtX=np.linalg.pinv(X.T@X);b=XtX@X.T@Y;e=Y-X@b
    cg=pd.factorize(d[cl])[0];S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1);V=XtX@(S.T@S)@XtX
    return [(x,round(float(bi),3),round(float(si),3),len(d),int(cg.max()+1)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))]
SUB=r"(?:answered|submitted|gave|answer(?:ing)?|will (?:answer|use|submit)|chose|plan)"
def panel(task,spec):
    o=s[(s.task==task)&s.cohort.notna()&~s.is_repeat]
    rows=[]
    for r in o.itertuples():
        for rd,(A,B) in spec.items():
            for kind,pt in (('old',A),('new',B)):
                for m in re.finditer(SUB+r"[^.;\n]{0,32}?"+pt,r.words,re.I):
                    past=m.group(0).lower().startswith(('answered','submitted','gave'))
                    rows.append((r.ts,r.cohort,rd,kind,past,r.label))
    a=pd.DataFrame(rows,columns='ts cohort rd kind past label'.split()).sort_values('ts')
    return a
def report(name,a,T):
    a1=a.drop_duplicates(['cohort','rd'],keep='first').copy()
    a1['Y']=(a1.kind=='new').astype(float); a1['post']=(a1.ts>T).astype(float)
    print(f"\n--- {name}: T={T} | statements {len(a)} | first-stated {len(a1)} | cohorts {a1.cohort.nunique()}")
    print(a1.groupby(['rd','post']).Y.agg(['mean','size']).round(2).unstack().to_string())
    print('hourly first-stated (new/old):'); print(pd.crosstab(a1.ts.dt.strftime('%d %Hh'),a1.kind).T.to_string())
    print('share new pre',round(a1[a1.post==0].Y.mean(),3),int((a1.post==0).sum()),'post',round(a1[a1.post==1].Y.mean(),3),int((a1.post==1).sum()))
    if a1.post.nunique()>1:
        print('round FE',fe(a1,['post'],['rd'],'cohort'))
        print('cohort+round FE',fe(a1,['post'],['cohort','rd'],'cohort'),'both-sides cohorts',int((a1.groupby('cohort').post.nunique()>1).sum()))
    sw=a.assign(post=(a.ts>T)).sort_values('ts').groupby(['cohort','rd','post']).kind.last().unstack().dropna()
    print('same cohort-round: old->new',int(((sw[False]=='old')&(sw[True]=='new')).sum()),'new->old',int(((sw[False]=='new')&(sw[True]=='old')).sum()))
    return a1
# FRENCH: national vs row-sum
fr={'TX':(r'\b7\.58',r'\b8\.03'),'LA':(r'\b5\.26',r'\b5\.57'),'NY':(r'\b11\.7\b',r'\b12\.4\b'),'NH':(r'\b1\.25\b',r'\b1\.32\b')}
o=s[s.task=='datausa-language-french']
for pat in ['row-?sum','denominator','national']:
    d=o[o.words.str.contains(pat,case=False)]; print(pat,len(d),d.ts.min())
print('First denominator posts:')
for r in o[o.words.str.contains('denominator|row-?sum',case=False)].head(9).itertuples():
    m=re.search('denominator|row-?sum',r.words,re.I); print(f"[{r.ts:%d %H:%M:%S}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-170):m.start()+170]))

RES=re.compile(r"definitive\w*|resolved|reproduced|rendered|canon-vizbuilder UI",re.I)
d=o[o.words.str.contains(RES)&o.words.str.contains(r"row-?sum|8\.03|5\.57|12\.4")]
print('Resolution-type posts:')
for r in d.head(10).itertuples():
    m=RES.search(r.words); print(f"[{r.ts:%d %H:%M:%S}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-140):m.start()+180]))
afr=panel('datausa-language-french',fr)
T2=d[d.words.str.contains(r'definitive\w* resolved|resolved as ROW',case=False)].ts.min(); print('T2 declared resolved',T2)
T1=pd.Timestamp('2026-06-16 20:55:24',tz='UTC')
a1=afr.drop_duplicates(['cohort','rd'],keep='first').copy(); a1['Y']=(a1.kind=='new').astype(float)
a1['phase']=np.where(a1.ts<T1,'1 before national argument',np.where(a1.ts<T2,'2 national argued','3 after resolved'))
print(a1.groupby('phase').Y.agg(['mean','sum','size']).round(3).to_string())
print(pd.crosstab(a1.ts.dt.strftime('%d %Hh'),a1.kind).T.to_string())
print('by round:');print(a1.groupby(['rd','phase']).Y.agg(['mean','size']).round(2).unstack().to_string())
a1['p2']=(a1.phase.str[0]=='2').astype(float);a1['p3']=(a1.phase.str[0]=='3').astype(float)
print('round FE',fe(a1,['p2','p3'],['rd'],'cohort'),'cohorts',a1.cohort.nunique())
print('cohort+round FE',fe(a1,['p2','p3'],['cohort','rd'],'cohort'))
print('T2 alone cohort+round FE (phase2 vs 3)',fe(a1[a1.p2+a1.p3>0],['p3'],['cohort','rd'],'cohort'),'both-sides',int((a1[a1.p2+a1.p3>0].groupby('cohort').p3.nunique()>1).sum()))
_=report('FRENCH T2',afr,T2)
# self-reported direction of change statements
chg=o[o.words.str.contains(r"answered row-?sum[^.]{0,60}(?:but|now)|mistakenly national|now believe|later corrected|will use|switch",case=False)]
print('explicit change statements',len(chg))
for r in chg.head(10).itertuples():
    m=re.search(r"answered row-?sum|mistakenly national|now believe|later corrected|switch",r.words,re.I)
    if m: print(f"[{r.ts:%d %H:%M}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-90):m.start()+150]))
print("\n===== CO2")
c=s[(s.task=='oecd-regional-co2')&~s.is_repeat]
print(len(c),c.cohort.nunique(),c.ts.min(),c.ts.max())
print('dec1',c.words.str.contains(r"Italy[^.;\n]{0,15}393\.5\b|393\.5\b").sum(),'dec2',c.words.str.contains(r"393\.46").sum())
for r in c[c.words.str.contains(r"precision|two decimals|one decimal|393\.5\b|rounded|rounding",case=False)].head(8).itertuples():
    m=re.search(r"precision|two decimals|one decimal|393\.5\b|rounded|rounding",r.words,re.I); print(f"[{r.ts:%d %H:%M}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-110):m.start()+150]))
print(pd.crosstab(c.ts.dt.strftime('%d %Hh'),[c.words.str.contains(r"\b\d{2,3}\.\d\b").rename('1dp'),c.words.str.contains(r"\b\d{2,3}\.\d\d\b").rename('2dp')]).to_string())
print("\n===== Family planning rival values")
f=s[(s.task=='ihme-family-planning')&~s.is_repeat]
print(len(f),f.cohort.nunique(),f.ts.min(),f.ts.max())
for q in ['Croatia','Albania','Cyprus','Bahrain']:
    vals=[]
    for r in f[f.cohort.notna()].itertuples():
        for m in re.finditer(q+r"[^.;\n]{0,30}?(\d{1,2}\.\d{1,3})",r.words): vals.append((r.cohort,m.group(1),r.ts))
    v=pd.DataFrame(vals,columns=['c','v','ts'])
    if len(v): print(q,v.groupby('v').c.nunique().sort_values(ascending=False).head(6).to_dict(),'first by val',v.groupby('v').ts.min().dt.strftime('%d %H:%M').to_dict() if v.v.nunique()<8 else '')
for r in f[f.words.str.contains(r"OWID",case=False)].head(5).itertuples():
    m=re.search("OWID",r.words,re.I); print(f"[{r.ts:%d %H:%M}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-130):m.start()+170]))
print("\n===== R1 tier coding by explicit tokens")
TIERS={'datausa-clothing-workforce':['2m56','9m17','12m24'],'datausa-construction-workforce':['6m40','10m','14m51','3m12'],'datausa-cashiers-masters':['15m44','4m15','3m'],'datausa-grocery-workforce':['2m19','9m19'],'ihme-family-planning':['5m59','10m45','19m11'],'datausa-maids-wage':['5m18','18m04']}
WRONG=re.compile(r"wrong|mistaken|unfortunately|sadly|incorrect|guess",re.I)
RIGHT=re.compile(r"correct answer sent|answered correct|correct on-time|answer correct",re.I)
out=[]
for task,ts in TIERS.items():
    g=s[(s.task==task)&s.cohort.notna()&~s.is_repeat]
    for co,d in g.groupby('cohort'):
        txt=' || '.join(d.sort_values('ts').words)
        hit=[k for k in ts if re.search(r"\b"+k+r"(?:s|in)?\b",txt)]
        if not hit: continue
        tier=max(hit,key=lambda k:len(re.findall(r"\b"+k,txt)))
        # R1 clause: California/NY/GA/Education etc: first 180 chars after first 'prompt' or R1
        m=re.search(r"prompt|\bR1\b|arrived|activated",txt)
        seg=txt[m.start():m.start()+170] if m else ''
        w=bool(WRONG.search(seg));r_=bool(RIGHT.search(seg))
        out.append((task,co,tier,w,r_,d.ts.min()))
T=pd.DataFrame(out,columns='task cohort tier wrong right first'.split())
T['st']=np.where(T.wrong&~T.right,'wrong',np.where(T.right&~T.wrong,'right','none'))
print(T.groupby(['task','tier']).st.value_counts().unstack(fill_value=0).assign(first_med=T.groupby(['task','tier'])['first'].median().dt.strftime('%d %H:%M')).to_string())
from scipy.stats import fisher_exact
c=T[T.task=='datausa-clothing-workforce']; print('clothing 2m56 vs 9m17/12m24 wrong/right',pd.crosstab(c.tier=='2m56',c.st).to_dict())
