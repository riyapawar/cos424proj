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
d=o[o.words.str.contains(r'definitive|resolved|canon|rendered|UI',case=False)&o.words.str.contains('row|8\.03|5\.57|12\.4')]
print('Resolution posts:')
for r in d.head(8).itertuples():
    m=re.search(r'definitive|resolved|canon|rendered',r.words,re.I) or re.search('UI',r.words)
    print(f"[{r.ts:%d %H:%M:%S}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-150):m.start()+190]))
afr=panel('datausa-language-french',fr)
pickle.dump(afr,open('fr.pkl','wb'))
print(pd.crosstab(afr.ts.dt.strftime('%d %Hh'),[afr.kind]).T.to_string())
