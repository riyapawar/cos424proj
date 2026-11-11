import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',220,'display.max_colwidth',120,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
rp,f=pickle.load(open('rounds.pkl','rb'))
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
TIMER=re.compile(r"(\d{1,3})\s?s(?:ec(?:ond)?s?)?[ -]*(?:timer|deadline|window|tier)|timer[^.;\n]{0,10}?(\d{1,3})\s?s\b|\((\d{1,3})s\)|/(\d{1,3})s\b",re.I)
def short(x):
    o=[]
    for m in TIMER.finditer(x):
        v=[g for g in m.groups() if g]
        if v:
            k=int(v[0])
            if 3<=k<=240:o.append(k)
    return o
t['st']=t.delta.map(short)
rows=[]
for (task,co),g in t.groupby(['task','cohort']):
    c=collections.Counter(x for l in g.st for x in l)
    if c: rows.append((task,co,c.most_common(1)[0][0],sum(c.values())))
tier=pd.DataFrame(rows,columns=['task','cohort','tier','n_t'])
# collapse near-same (+-1s) & keep tiers with >=4 cohorts per task
vc=tier.groupby(['task','tier']).size().rename('k').reset_index()
print(vc[vc.k>=4].groupby('task').apply(lambda d:dict(zip(d.tier,d.k))).to_string())
good=vc[vc.k>=4]
tt=tier.merge(good,on=['task','tier'])
ok=tt.groupby('task').tier.nunique(); ok=ok[ok>=2].index
tt=tt[tt.task.isin(ok)]
print('tasks',len(ok),'cohorts assigned',len(tt))
# Cohort-level outcomes
co=t.groupby(['task','cohort']).agg(first=('ts','min'),last=('ts','max'),posts=('ts','size'),req=('a_request','mean'),stat=('a_status','mean'),meth=('a_method','mean'),n_lab=('label','nunique')).reset_index()
tt=tt.merge(co,on=['task','cohort'])
tt['first_h']=tt['first'].astype('int64')/3.6e12
print("\nWall-clock overlap of tiers within task (first post hours rel to task min): IQRs")
for task,d in tt.groupby('task'):
    base=d.first_h.min()
    print(task,{int(k):(round(g.first_h.quantile(.25)-base,1),round(g.first_h.quantile(.75)-base,1),len(g)) for k,g in d.groupby('tier')})
from scipy.stats import kruskal,chi2_contingency
ps=[];
for task,d in tt.groupby('task'):
    gs=[g.first_h.values for _,g in d.groupby('tier') if len(g)>=3]
    if len(gs)>=2: ps.append((task,round(kruskal(*gs).pvalue,4)))
print('Kruskal first-post-time by tier:',ps)
# date-tag month vs tier indep
tt['mon']=tt.cohort.str[:3]
tt['logt']=np.log(tt.tier)
def within(d,y,x,g='task'):
    Y=d[y]-d.groupby(g)[y].transform('mean');X=d[x]-d.groupby(g)[x].transform('mean')
    b=(X*Y).sum()/(X**2).sum();e=Y-b*X
    se=np.sqrt(((X*e).groupby(d[g]).sum()**2).sum())/(X**2).sum()
    return round(b,3),round(se,3),len(d)
tt['logposts']=np.log(tt.posts)
print("\nWithin-task effect of log follow-up timer on (conditional-on-posting):")
for y in ['logposts','req','stat','meth','n_lab']:
    print(y,within(tt,y,'logt'))
# reach: cohort's lead (pct) on tier
ff=f.merge(tt[['task','cohort','tier','logt']],on=['task','cohort'])
g=ff[ff['round']>=2]
print('\nlead pct ~ logt within task-round:',within(g.assign(tr=g.task+g['round'].astype(str),pc=g.pct.astype(float)),'pc','logt','tr'))
# round gap by tier
rr=f.sort_values(['task','cohort','round']).copy()
rr['gap']=rr.groupby(['task','cohort']).ts.diff().dt.total_seconds()/60
rr['dr']=rr.groupby(['task','cohort'])['round'].diff()
rg=rr[rr.dr==1].merge(tt[['task','cohort','tier']],on=['task','cohort'])
print(rg.groupby(['task','tier']).gap.agg(['median','size']).round(1).query('size>=4').to_string())
print("\n=== POSITION -> BEHAVIOUR (post-level)")
# running frontier
rp2=rp.sort_values('ts')
post=t.copy().sort_values('ts')
post=post[post.task.isin(rp.task.unique())]
# for each post: own latest round & frontier max at time
gaps=[];own=[];front=[]
hist=collections.defaultdict(dict)
evs=rp2[['task','cohort','round','ts']].values.tolist(); i=0
tsv=post.ts.values
for task,co,ts in zip(post.task,post.cohort,post.ts):
    while i<len(evs) and evs[i][3]<=ts:
        tk,c,r,_=evs[i]; hist[tk][c]=max(hist[tk].get(c,0),r); i+=1
    h=hist[task]
    o=h.get(co,np.nan); fr=max(h.values()) if h else np.nan
    own.append(o);front.append(fr)
post['own']=own;post['fr']=front;post['gap']=post.fr-post.own
p=post.dropna(subset=['gap']).copy()
p['frontier']=(p.gap==0).astype(float)
p['b6']=p.task+p.ts.dt.floor('6h').astype(str); p['tc']=p.task+p.cohort
p['relay_ask']=p.words.str.contains(r"please (?:relay|post|share|append|report)|any (?:ahead )?cohort|anyone|ahead cohort",case=False).astype(float)
p['relay_give']=p.words.str.contains(r"\bwill (?:relay|report|post)|we appear ahead|likely (?:current )?lead|relay(?:ing)? immediately|FYI|for (?:later|behind|trailing) cohort",case=False).astype(float)
p['deliver']=p.words.str.contains(r"\b(arrived|confirmed)\b",case=False).astype(float)
print(len(p),'posts',p.tc.nunique(),'cohort-tasks','switching frontier',(p.groupby('tc').frontier.nunique()>1).sum())
print(p.groupby('frontier')[['relay_ask','relay_give','deliver','a_request','a_method','a_status']].mean().round(3))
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
for y in ['relay_ask','relay_give','deliver','a_request','a_method','a_status']:
    print(y,'taskX6h FE',fe(p.assign(y=p[y]),['frontier'],['b6'],'task'),'| + cohort FE',fe(p.assign(y=p[y]),['frontier'],['b6','tc'],'task'))
