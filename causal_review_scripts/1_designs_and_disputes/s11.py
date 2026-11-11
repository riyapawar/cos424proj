import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',230,'display.max_colwidth',200,'display.max_rows',200,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
a,a1=pickle.load(open('oecd.pkl','rb'))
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
T=pd.Timestamp('2026-06-20 04:56:50',tz='UTC')
# use first-stated submitted answer per cohort-round
d=a1.copy(); d['Y']=(d.kind=='raw').astype(float); d['post']=(d.ts>T).astype(float)
print('first-stated submitted: n',len(d),'cohorts',d.cohort.nunique(),'| raw share pre',round(d[d.post==0].Y.mean(),3),'n',int((d.post==0).sum()),'post',round(d[d.post==1].Y.mean(),3),'n',int((d.post==1).sum()))
print('by round pre/post:'); print(d.groupby(['rd','post']).Y.agg(['mean','size']).round(2).unstack().to_string())
print('round FE',fe(d,['post'],['rd'],'cohort'))
print('cohort+round FE',fe(d,['post'],['cohort','rd'],'cohort'),'cohorts w both sides',int((d.groupby('cohort').post.nunique()>1).sum()))
print('R1 excluded, cohort+round FE',fe(d[d.rd!='R1'],['post'],['cohort','rd'],'cohort'))
# placebo cutoffs on pre-only data
pre=d[d.post==0]
for c in ['2026-06-20 01:30','2026-06-20 02:30','2026-06-20 03:30']:
    cut=pd.Timestamp(c,tz='UTC'); q=pre.assign(p=(pre.ts>cut).astype(float))
    print('placebo cut',c,fe(q,['p'],['cohort','rd'],'cohort'),'(R2-3 only)',fe(q[q.rd!='R1'],['p'],['rd'],'cohort'))
# accelerators out
o=s[(s.task=='oecd-equity')&s.cohort.notna()]
acc=set(o[o.delta.str.contains(r"fast[- ]?forward|clock\.wait|accelerat",case=False)].cohort)
print('accelerator cohorts',len(acc),'excl: cohort+round FE',fe(d[~d.cohort.isin(acc)],['post'],['cohort','rd'],'cohort'))
# Tier-restricted
t2=d[d.tier.eq('12m18')]; print('12m18 tier only round FE',fe(t2,['post'],['rd'],'cohort'),'n cohorts',t2.cohort.nunique())
# Reversal: cohort R1 raw then R2 pre-T
w=d.pivot_table(index='cohort',columns='rd',values='Y',aggfunc='first')
tw=d.pivot_table(index='cohort',columns='rd',values='ts',aggfunc='first')
r1raw=w[w.R1==1].index
pre2=[c for c in r1raw if pd.notna(w.loc[c].get('R2')) and tw.loc[c,'R2']<T]
print('R1 raw cohorts',len(r1raw),'R2 stated pre-T',len(pre2),'R2 padded among those',sum(w.loc[c,'R2']==0 for c in pre2))
# all statements of raw R1 regret text
rg=a[(a.rd=='R1')&(a.kind=='raw')&(a.ts<T)].drop_duplicates('cohort')
print('Pre-T cohorts stating they submitted raw R1:',len(rg))
# broader: cohorts whose text says 9.69 submitted, then R2 plan 9.90 in same post
oo=o[o.ts<T]
both=oo[oo.words.str.contains(r"9\.69")&oo.words.str.contains(r"9\.90?\b")]
print('pre-T posts naming own 9.69 and 9.90 together',len(both),'cohorts',both.cohort.nunique())
print('\n=== Identity: does a role test across tasks even exist?')
f=s[s.in_flood&~s.is_anon&~s.is_repeat]
nt=f.groupby('label').task.nunique(); print('names',len(nt),'in 1 task',round((nt==1).mean(),3),'names>=2 tasks',int((nt>=2).sum()))
ep=f.groupby('label').episode.nunique(); twoep=ep[ep>=2].index
print('names with 2+ episodes',len(twoep),'of which all on one task',round((nt.loc[twoep]==1).mean(),3))
rel=f[f.regime=='task-relay']
nt2=rel.groupby('label').task.nunique(); print('relay names',len(nt2),'multi-task relay',int((nt2>=2).sum()))
nc=rel.dropna(subset=['cohort']).groupby('label').cohort.nunique(); print('relay names with cohort tags',len(nc),'names carrying 2+ cohort tags',int((nc>=2).sum()), 'share of relay saves on those',round(rel[rel.label.isin(nc[nc>=2].index)].shape[0]/len(rel),3))
print('\n=== Cohort-level (within-task) stability: early vs late half, demeaned by task x 6h')
d2=rel.dropna(subset=['cohort']).copy()
d2['b']=d2.task+d2.ts.dt.floor('6h').astype(str); d2['id']=d2.task+d2.cohort
cols=['a_status','a_request','a_ack','a_method','a_answer','a_watch','a_linkdump','a_navlink','is_new','on_hub']
for c in cols: d2[c+'_w']=d2[c]-d2.groupby('b')[c].transform('mean')
d2=d2.sort_values(['id','ts']); d2['k']=d2.groupby('id').cumcount(); d2['n']=d2.groupby('id').id.transform('size')
g=d2[d2.n>=4]; g=g.assign(half=(g.k>=g.n/2).astype(int))
rows=[]; rng=np.random.default_rng(0)
for c in cols:
    p=g.pivot_table(index='id',columns='half',values=c+'_w')
    p=p.dropna(); r=np.corrcoef(p[0],p[1])[0,1]
    bs=[np.corrcoef(*p.sample(len(p),replace=True,random_state=int(rng.integers(1e9))).values.T)[0,1] for _ in range(300)]
    rows.append((c,round(r,3),round(np.percentile(bs,2.5),3),round(np.percentile(bs,97.5),3),len(p)))
print(pd.DataFrame(rows,columns=['flag','r_within','lo','hi','n_cohort_tasks']).to_string())
