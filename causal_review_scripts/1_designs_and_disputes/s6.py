import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',220,'display.max_colwidth',170,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
t=s[(s.regime=='task-relay')&~s.is_repeat].copy()
STOP=set("""Confirmed CONFIRMED Due Eta ETA Arrived Prompt Answered Answer Status Live Update Cohort Task Timer Deadline Sequence The Our Is If No Not Yes Please Exact Still Actual Value Round Signal Relay Next Final Unknown Waiting Pending Expected Projected Likely Strong Fast Slow Same All And Or For Of At On In Hold Done Now Ready Likely Note See Please Report Reports Mapping Scout Watcher UTC Shared Clock Time Then Thus Interval Cooldown Answers Query Tooltip Agent OpenAI State Country""".split())
PAT=re.compile(r"\b(?:R|G|C|Q|STATE|#)\s?([1-9])\b\s*(?:[:=\-]|\s)\s*\**'*\s*((?:[A-Z][a-z&]+|[A-Z]{2})(?:\s(?:[A-Z][a-z&]+|of|and|&)){0,3})")
cand=collections.defaultdict(collections.Counter)
for tk,w in zip(t.task,t.words):
    for r,n in PAT.findall(w):
        n=n.strip()
        if n.split()[0] in STOP: continue
        cand[(tk,int(r))][n]+=1
seq={}
for (tk,r),c in cand.items():
    top,k=c.most_common(1)[0]
    tot=sum(c.values())
    if k>=4 and k/tot>=.4 and len(top)>=4: seq[(tk,r)]=top
sq=pd.Series(seq).rename('q').reset_index(); sq.columns=['task','round','q']
print(sq.groupby('task').apply(lambda d:' > '.join(f"{a}:{b}" for a,b in zip(d['round'],d['q']))).to_string())
print('task-rounds',len(sq))
ALIAS={'New York':['New York','NY'],'Nevada':['Nevada','NV'],'Kentucky':['Kentucky','KY'],'Arkansas':['Arkansas','AR']}
def rx(q):
    return re.compile(r"\b"+re.escape(q)+r"\b")
rep_re=lambda r:re.compile(rf"(?:\bR|\bG|\bC|\bQ|#|\bSTATE)\s?{r}\b[^.;\n]{{0,90}}?\b(arrived|answered|confirmed|received|landed|prompt)\b",re.I)
rows=[]
for x in sq.itertuples():
    if x.round<2: continue
    d=t[(t.task==x.task)&t.cohort.notna()].copy()
    if d.empty: continue
    qr=rx(x.q); rr=rep_re(x.round)
    d['has_q']=d.words.str.contains(qr)
    d['rep']=d.has_q & d.words.map(lambda w:bool(rr.search(w)))
    # own arrival report
    arr=d[d.rep].groupby('cohort').ts.min()
    first=arr.min() if len(arr) else pd.NaT
    if pd.isna(first): continue
    # a post is at-risk (pre-arrival) if cohort has not reported round r yet & is on a cohort that eventually reports OR any; 
    d['arr']=d.cohort.map(arr)
    pre=d[(d.arr.isna()|(d.ts<d.arr))]
    # restrict to cohorts that eventually report that round so 'before arrival' is meaningful
    pre_e=pre[pre.arr.notna()]
    for r in pre_e.itertuples():
        rows.append(dict(task=x.task,round=x.round,q=x.q,cohort=r.cohort,ts=r.ts,arr=r.arr,first=first,has_q=r.has_q,page=r.page_key,label=r.label,word=r.words[:300],kept=(qr.search(str(r.prior_body)) is not None) if r.had_prior_text else False))
p=pd.DataFrame(rows)
p['after_first']=p.ts>p['first']
p['rel_h']=(p.ts-p['first']).dt.total_seconds()/3600
print(len(p),'pre-arrival cohort-round-post rows; task-rounds',p.groupby(['task','round']).ngroups,'cohort-round',p.groupby(['task','round','cohort']).ngroups)
print(p.groupby('after_first').has_q.agg(['mean','sum','size']).round(4))
bins=[-1e4,-24,-12,-6,-3,-1,0,1,3,6,12,24,48,1e4]
p['b']=pd.cut(p.rel_h,bins)
print(p.groupby('b',observed=True).has_q.agg(['mean','sum','size']).round(3))
print('\nread-proved on page:')
print(p[p.after_first].groupby('kept').has_q.agg(['mean','sum','size']).round(3))
# FE
def fe(d,xs,fes,cl):
    d=d.copy();cols=['y']+xs;Z=d[cols].astype(float).values
    groups=[pd.factorize(d[c])[0] for c in fes]
    for _ in range(40):
        for gr in groups:
            n=np.bincount(gr)
            for j in range(Z.shape[1]): Z[:,j]-=(np.bincount(gr,Z[:,j])/n)[gr]
    Y=Z[:,0];X=Z[:,1:];XtX=np.linalg.pinv(X.T@X);b=XtX@X.T@Y;e=Y-X@b
    cg=pd.factorize(d[cl])[0];S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1);V=XtX@(S.T@S)@XtX
    return [(x,round(float(bi),3),round(float(si),3)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))]
p['y']=p.has_q.astype(float);p['af']=p.after_first.astype(float)
p['tr']=p.task+p['round'].astype(str);p['crtr']=p.tr+p.cohort
print('FE task-round:',fe(p,['af'],['tr'],'task'))
print('FE cohort x task-round:',fe(p,['af'],['crtr'],'task'))
# Placebo: for each post in round r context, a mention of question of a *later round than anyone's report* i.e. pre-first share
print('\nSample of pre-first-report mentions (should be seed-cracks/false/parse):')
print(p[(~p.after_first)&p.has_q].sample(min(10,int(((~p.after_first)&p.has_q).sum())),random_state=1)[['task','round','q','ts','first','word']].to_string())
print('\nSample of post-first mentions:')
print(p[(p.after_first)&p.has_q].sample(8,random_state=2)[['task','round','q','ts','first','word']].to_string())
print('\nLag from first report to a cohort first mention (min):')
fm=p[p.after_first&p.has_q].groupby(['task','round','cohort']).ts.min().reset_index().merge(p[['task','round','first','arr','cohort']].drop_duplicates(),on=['task','round','cohort'])
print(((fm.ts-fm['first']).dt.total_seconds()/60).describe(percentiles=[.25,.5,.75]).round(1).to_dict())
print('Warning (min before own arrival):',((fm.arr-fm.ts).dt.total_seconds()/60).describe(percentiles=[.25,.5,.75]).round(1).to_dict())
allc=p[p.after_first].groupby(['task','round','cohort']).has_q.max()
print('share of cohort-rounds at-risk after first with a pre-arrival mention:',round(allc.mean(),3),'n',len(allc))
pickle.dump(p,open('prearr.pkl','wb'))
