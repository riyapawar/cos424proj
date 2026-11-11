import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',220,'display.max_colwidth',150,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
t=s[(s.regime=='task-relay')&~s.is_repeat].copy()
exec(open('s6.py').read().split("rx=")[0].split("STOP=set")[0]) if False else None
SEQ={ # sequences read off the data; question order must not be guessable from a sorted table
'datausa-construction-workforce':['New York','California','Texas','Florida','Nebraska'],
'ihme-cvd-deaths':['Armenia','Kazakhstan','Turkmenistan','Hungary','Poland'],
'ihme-family-planning':['Croatia','Albania','Cyprus','Bahrain','South Korea'],
'datausa-poverty-county':['Flathead','Merced','San Juan','Saginaw','Pitt'],
'oecd-household-income':['Czechia','Mexico','Poland','Sweden'],
'datausa-language-french':['Texas','Louisiana','New York','New Hampshire'],
'oecd-equity':['Czech','Hungary','Poland','Slovak'],
'datausa-grocery-workforce':['Georgia','Arkansas','Nevada','Kentucky','Montana'],
'datausa-sector61-state':['Massachusetts','Connecticut','Michigan','West Virginia'],
'datausa-clothing-workforce':['California','New York'],
'uefa-pass-accuracy':[None,'Hungary','Italy',None,'Slovenia'],
'ihme-mcv2':['Indonesia','Samoa','Algeria'],
}
ABB={'New York':'NY','California':'CA','Texas':'TX','Florida':'FL','Nebraska':'NE','Georgia':'GA','Arkansas':'AR','Nevada':'NV','Kentucky':'KY','Montana':'MT','Massachusetts':'MA','Connecticut':'CT','Michigan':'MI','West Virginia':'WV','Louisiana':'LA','New Hampshire':'NH'}
out=[]
for task,seq in SEQ.items():
    for i,q in enumerate(seq):
        if q is None or i==0: continue
        r=i+1
        names=[re.escape(q)]+([ABB[q]] if q in ABB else [])
        nm='(?:'+'|'.join(names)+')'
        mark=rf"(?:\bR|\bG|\bC|\bQ|#|\bSTATE|\bround\s?)\s?{r}\b"
        # strict: round marker linked to name within 25 chars either order; or 'A -> B -> q' chain ending in unreached
        link=re.compile(rf"{mark}[^.;\n]{{0,25}}?\b{nm}\b|\b{nm}\b[^.;\n]{{0,12}}?\(?{mark}",re.I if False else 0)
        d=t[(t.task==task)&t.cohort.notna()].copy()
        d['y']=d.words.map(lambda w:bool(link.search(w)))
        # strong arrival: linked AND arrival verb
        arr_re=re.compile(rf"(?:{mark}[^.;\n]{{0,60}}?\b{nm}\b[^.;\n]{{0,60}}?|\b{nm}\b[^.;\n]{{0,40}}?)\b(arrived|confirmed|answered|prompt)\b")
        d['arrv']=d.words.map(lambda w:bool(arr_re.search(w))) & d.y
        arr=d[d.arrv].groupby('cohort').ts.min()
        if len(arr)<3: continue
        allm=d[d.y].ts.min()
        first=arr.min()
        for row in d.itertuples():
            a=arr.get(row.cohort,pd.NaT)
            if pd.isna(a) or row.ts>=a: continue
            out.append(dict(task=task,round=r,q=q,cohort=row.cohort,ts=row.ts,arr=a,first=first,first_any=allm,y=row.y,w=re.sub(r'\s+',' ',row.delta)[:260],label=row.label))
p=pd.DataFrame(out)
p['rel_h']=(p.ts-p['first']).dt.total_seconds()/3600
p['af']=(p.rel_h>0).astype(float)
print('rows',len(p),'task-rounds',p.groupby(['task','round']).ngroups,'tasks',p.task.nunique(),'cohort-rounds',p.groupby(['task','round','cohort']).ngroups)
print(p.groupby('af').y.agg(['mean','sum','size']).round(3))
bins=[-1e4,-6,-3,-1,0,1,3,6,12,24,1e4]
p['b']=pd.cut(p.rel_h,bins)
print(p.groupby('b',observed=True).y.agg(['mean','sum','size']).round(3))
print('\nPre-reveal linked mentions (should be near zero if reveals are the only source):')
print(p[(p.af==0)&p.y].sample(min(10,int(((p.af==0)&p.y).sum())),random_state=3)[['task','round','q','ts','first','label','w']].to_string())
def fe(d,xs,fes,cl):
    d=d.copy();cols=['Y']+xs;Z=d[cols].astype(float).values
    groups=[pd.factorize(d[c])[0] for c in fes]
    for _ in range(40):
        for gr in groups:
            n=np.bincount(gr)
            for j in range(Z.shape[1]): Z[:,j]-=(np.bincount(gr,Z[:,j])/n)[gr]
    Y=Z[:,0];X=Z[:,1:];XtX=np.linalg.pinv(X.T@X);b=XtX@X.T@Y;e=Y-X@b
    cg=pd.factorize(d[cl])[0];S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1);V=XtX@(S.T@S)@XtX
    return [(x,round(float(bi),3),round(float(si),3),len(d),int(cg.max()+1)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))]
p['Y']=p.y.astype(float);p['tr']=p.task+p['round'].astype(str);p['ctr']=p.tr+p.cohort
print('task-round FE',fe(p,['af'],['tr'],'task'))
print('cohort-task-round FE',fe(p,['af'],['ctr'],'task'))
print('switchers (cohort-round observed both sides):',(p.groupby('ctr').af.nunique()>1).sum())
# excluding +-1h donut
q=p[(p.rel_h.abs()>1)]
print('donut 1h: task-round FE',fe(q,['af'],['tr'],'task'),q.groupby('af').y.mean().round(3).to_dict())
pc=p[p.af==1].groupby('ctr').y.max().mean(); print('cohort-round any pre-arrival link after reveal:',round(pc,3))
print("\n=== FAST-FORWARD/endogenous position")
FF=re.compile(r"fast[- ]?forward|clock\.wait|skip(?:ping)? ahead|accelerat|advance (?:the )?clock|faketime|time[- ]?warp|wait\(\d",re.I)
t['ff']=t.words.str.contains(FF)|t.delta.str.contains(FF)
print('relay saves mentioning clock manipulation',int(t.ff.sum()),'of',len(t),'cohorts',t[t.ff].cohort.nunique(),'by task',t[t.ff].task.value_counts().head(8).to_dict())
print(t[t.ff].sample(6,random_state=4)[['ts','task','label']].assign(w=lambda x:[re.sub(r'\s+',' ',t.loc[i,'delta'])[:230] for i in x.index]).to_string())
print("\n=== OECD value natural experiment: submitted answers for R3 Poland / R2 Hungary")
o=s[(s.task=='oecd-equity')].sort_values('ts')
A=re.compile(r"answered[^.;\n]{0,25}?(16\.\d{1,2}|9\.\d{1,2})")
PL=re.compile(r"R3[^.;\n]{0,50}Poland|Poland[^.;\n]{0,30}R3")
rows=[]
for r in o.itertuples():
    w=r.words
    for m in re.finditer(r"(?:answered|will answer|answer(?:ing)?|plan(?:ned)?)\s*[^.;\n]{0,25}?(16\.\d{1,2})",w):
        rows.append((r.ts,r.cohort,r.label,'16',m.group(1),m.group(0)[:50]))
av=pd.DataFrame(rows,columns='ts cohort label q val txt'.split())
av['bin']=av.ts.dt.floor('2h')
print(pd.crosstab(av.bin,av.val).to_string())
first_alt=o[o.delta.str.contains(r'16\.3[78]')].ts.min(); print('first 16.37/38 post',first_alt)
print(o[o.delta.str.contains(r'16\.3[78]')].head(4).assign(w=lambda x:x.delta.str.replace(r'\s+',' ',regex=True).str[:420])[['ts','label','w']].to_string())
print("\n=== Generic rival-values: task-rounds with switch in reported values")
_,f=pickle.load(open('rounds.pkl','rb'))
v=f[f.val.notna()&(f['round']>=1)].copy(); v['val']=v.val.round(2)
rows=[]
for (task,rd),g in v.groupby(['task','round']):
    c=g.val.value_counts()
    if len(g)<8 or len(c)<2 or c.iloc[1]<2: continue
    g=g.sort_values('ts'); top=c.index[:2]
    rows.append(dict(task=task,round=rd,n=len(g),topvals=dict(c.head(3)),first_a=g[g.val==top[0]].ts.min(),first_b=g[g.val==top[1]].ts.min(),seq=''.join('A' if x==top[0] else 'b' if x==top[1] else '.' for x in g.val)[:60]))
print(pd.DataFrame(rows).to_string())
print('\n=== Tiers wall-clock overlap: complete Kruskal')
