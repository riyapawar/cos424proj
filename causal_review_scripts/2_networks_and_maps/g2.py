import pickle,re,warnings,collections,itertools,numpy as np,pandas as pd,networkx as nx
warnings.filterwarnings('ignore')
pd.set_option('display.width',240,'display.max_colwidth',160,'display.max_rows',200,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
E=pickle.load(open('edges.pkl','rb'))
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
rng=np.random.default_rng(11)
print("=== 1. Assigned tier -> tie formation (dyads, stratified shuffles)")
TIMER=re.compile(r"(\d{1,3})\s?s(?:ec(?:ond)?s?)?[ -]*(?:timer|deadline|window|tier)|timer[^.;\n]{0,10}?(\d{1,3})\s?s\b|\((\d{1,3})s\)|/(\d{1,3})s\b",re.I)
def short(x):
    o=[]
    for m in TIMER.finditer(x):
        v=[g for g in m.groups() if g]
        if v and 3<=int(v[0])<=240:o.append(int(v[0]))
    return o
t['st']=t.delta.map(short)
rows=[]
for (task,co),g in t.groupby(['task','cohort']):
    c=collections.Counter(x for l in g.st for x in l)
    if c: rows.append((task,co,c.most_common(1)[0][0]))
tier=pd.DataFrame(rows,columns=['task','cohort','tier'])
k=tier.groupby(['task','tier']).cohort.transform('size');tier=tier[k>=4]
PASS=['datausa-grocery-workforce','datausa-poverty-county','datausa-poverty-state','datausa-sector61-state','ihme-family-planning','nyc-veterans','oecd-equity']
FAIL=sorted(set(tier.task)-set(PASS))
first=t.groupby(['task','cohort']).ts.min().rename('first').reset_index()
tier=tier.merge(first)
tier['mon']=tier.cohort.str[:3]
tier['strat']=tier['first'].dt.floor('3h').astype(str)
def graphs(task):
    d={}
    e=E[(E.task==task)]
    for kind in ['mention','carry']:
        q=e[e.kind==kind]; d[kind]=set(frozenset(x) for x in zip(q.src,q.dst) if x[0]!=x[1])
    co=set()
    for _,g in t[t.task==task].groupby('page_key'):
        for a,b in itertools.combinations(sorted(g.cohort.unique()),2): co.add(frozenset((a,b)))
    d['coedit']=co
    return d
def enrich(tasks,attr,nperm=1000,strat=True):
    out={}
    D={tk:graphs(tk) for tk in tasks}
    T={tk:tier[(tier.task==tk)].reset_index(drop=True) for tk in tasks}
    for kind in ['mention','coedit','carry']:
        def calc(lab):
            same_e=same_n=diff_e=diff_n=0
            for tk in tasks:
                co=T[tk].cohort.values;la=lab[tk];G=D[tk][kind]
                for i in range(len(co)):
                    for j in range(i+1,len(co)):
                        e=frozenset((co[i],co[j])) in G
                        if la[i]==la[j]: same_n+=1;same_e+=e
                        else: diff_n+=1;diff_e+=e
            return same_e/max(same_n,1),diff_e/max(diff_n,1),same_n,diff_n
        lab={tk:T[tk][attr].values for tk in tasks}
        a,b,sn,dn=calc(lab);diff0=a-b
        null=[]
        for _ in range(nperm):
            l2={}
            for tk in tasks:
                d=T[tk]; v=d[attr].values.copy()
                if strat:
                    for _,ix in d.groupby('strat').groups.items():
                        ix=list(ix); v[ix]=rng.permutation(v[ix])
                else: v=rng.permutation(v)
                l2[tk]=v
            x,y,_,_=calc(l2);null.append(x-y)
        null=np.array(null)
        out[kind]=dict(same=round(a,3),diff=round(b,3),gap=round(diff0,3),null_lo=round(np.percentile(null,2.5),3),null_hi=round(np.percentile(null,97.5),3),p=round(float((np.abs(null-null.mean())>=abs(diff0-null.mean())).mean()),4),same_dyads=sn,diff_dyads=dn)
    return pd.DataFrame(out).T
N=300
print('\nBalanced tasks: same tier, shuffling tier within task x 3h entry window');print(enrich(PASS,'tier',N).to_string())
print('\nPlacebo: same date-tag month, same shuffle');print(enrich(PASS,'mon',N).to_string())
print('\nUnbalanced tasks, for comparison');print(enrich(FAIL,'tier',N).to_string())
print('\nBy task (coedit & mention gap, balanced tasks):')
for tk in PASS:
    o=enrich([tk],'tier',200); print(tk,'cohorts',(tier.task==tk).sum(),'tiers',tier[tier.task==tk].tier.nunique(),'| coedit',o.loc['coedit','same'],o.loc['coedit','diff'],'p',o.loc['coedit','p'],'| mention',o.loc['mention','same'],o.loc['mention','diff'],'p',o.loc['mention','p'])
print("\n=== 2. Pre-shock page graph: cohorts who had worked on alerted pages")
EV={'OECD precision':('oecd-equity','2026-06-20 04:56:50',r'16\.3[78]|\b9\.91\b|14\.5[89]',30),
    'French denominator':('datausa-language-french','2026-06-16 23:19:54',r'\b8\.03|\b5\.57|\b12\.4\b',30),
    'Grocery G5':('datausa-grocery-workforce','2026-06-16 22:56:50',r'Montana',30),
    'French R5':('datausa-language-french','2026-06-17 00:00:00',r'California[^.;\n]{0,25}(?:11\.2|R5|confirmed)|R5[^.;\n]{0,25}California',60)}
from scipy.stats import mannwhitneyu
for name,(task,T,pat,win) in EV.items():
    T0=pd.Timestamp(T,tz='UTC'); d=t[t.task==task].sort_values('ts')
    h=d[d.words.str.contains(pat)&~d.words.str.contains('alternativ',case=False)]
    early=h[(h.ts>=T0)&(h.ts<T0+pd.Timedelta(minutes=win))]
    seed_pages=set(early.page_key);seed_coh=set(early.cohort)
    adopt=h.groupby('cohort').ts.min()
    pre=d[d.ts<T0]
    risk=[c for c in pre.cohort.unique() if not adopt.get(c,T0+pd.Timedelta(days=9))<T0 and c not in seed_coh]
    exp=set(pre[pre.page_key.isin(seed_pages)].cohort)
    H=12
    rows=[]
    for c in risk:
        a=adopt.get(c,pd.NaT); post=d[(d.cohort==c)&(d.ts>=T0+pd.Timedelta(minutes=win))&(d.ts<T0+pd.Timedelta(hours=H))]
        lag=(a-T0).total_seconds()/60 if pd.notna(a) and a<T0+pd.Timedelta(hours=H) else np.nan
        rows.append(dict(c=c,exp=c in exp,lag=lag,adopted=pd.notna(lag),posted=len(post)>0))
    R=pd.DataFrame(rows)
    if len(R)==0 or R.exp.nunique()<2: print(name,'no contrast',len(R)); continue
    a=R[R.posted|R.adopted]
    g=a.groupby('exp').agg(n=('c','size'),adopted=('adopted','mean'),median_lag=('lag','median')).round(2)
    print(f"\n{name}: seed pages {len(seed_pages)}, excl seed cohorts {len(seed_coh)}, at-risk active {len(a)}");print(g.to_string())
    l=a.dropna(subset=['lag'])
    if l.exp.nunique()==2 and l.groupby('exp').size().min()>=3:print('lag Mann-Whitney p',round(mannwhitneyu(l[l.exp].lag,l[~l.exp].lag).pvalue,3))
print("\n=== 3. Role and queue with tenure control")
_,f=pickle.load(open('rounds.pkl','rb'))
lead=f.groupby(['task','cohort']).pct.mean().rename('lead').reset_index()
all_=E[E.kind=='carry'].drop_duplicates(['task','src','dst'])
outd=all_.groupby(['task','src']).size().rename('out').reset_index().rename(columns={'src':'cohort'})
ind=all_.groupby(['task','dst']).size().rename('inn').reset_index().rename(columns={'dst':'cohort'})
m=lead.merge(outd,how='left').merge(ind,how='left').fillna(0).merge(first)
m=m[m.groupby('task').task.transform('size')>=6]
m['entry']=m.groupby('task')['first'].rank(pct=True)
m['share']=m.out/(m.out+m.inn).replace(0,np.nan)
m['act']=np.log1p(m.merge(t.groupby(['task','cohort']).size().rename('p').reset_index()).p)
print('corr(lead,entry)',round(m[['lead','entry']].corr().iloc[0,1],3))
def ols(d,y,xs):
    d=d.dropna(subset=[y]+xs);Y=d[y]-d.groupby('task')[y].transform('mean');X=np.c_[[d[x]-d.groupby('task')[x].transform('mean') for x in xs]].T
    I=np.linalg.inv(X.T@X);b=I@X.T@Y.values;e=Y.values-X@b;cg=pd.factorize(d.task)[0];S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1);V=I@(S.T@S)@I
    return [(x,round(bi,3),round(si,3)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))],len(d)
m['lout']=np.log1p(m.out);m['lin']=np.log1p(m.inn)
for y in ['lout','lin','share']:
    print(y,'lead only',ols(m,y,['lead']));print(y,'+entry',ols(m,y,['lead','entry']));print(y,'+entry+activity',ols(m,y,['lead','entry','act']))
c=E[E.kind=='carry'].copy();c['mid']=c.groupby('task').ts.transform('median');c['half']=(c.ts>c.mid).astype(int)
o=c.drop_duplicates(['task','src','dst','half']).groupby(['task','src','half']).size().rename('out');o.index.names=['task','cohort','half']
i=c.drop_duplicates(['task','src','dst','half']).groupby(['task','dst','half']).size().rename('in');i.index.names=['task','cohort','half']
r=pd.concat([o,i],axis=1).fillna(0).reset_index();r['sh']=r.out/(r.out+r['in'])
p=r.pivot_table(index=['task','cohort'],columns='half',values='sh').dropna().reset_index().merge(first);p=p[p.groupby('task').task.transform('size')>=6]
p['entry']=p.groupby('task')['first'].rank(pct=True)
for h in (0,1):
    Y=p[h]-p.groupby('task')[h].transform('mean');X=p.entry-p.groupby('task').entry.transform('mean');p[f'w{h}']=Y-(X*Y).sum()/(X**2).sum()*X
obs=np.corrcoef(p.w0,p.w1)[0,1];null=[np.corrcoef(p.w0,p.w1.groupby(p.task).transform(lambda v:rng.permutation(v.values)))[0,1] for _ in range(1000)]
print('source-share split-half r, entry removed:',round(obs,3),'null 95%',np.round(np.percentile(null,[2.5,97.5]),3),'n',len(p))
print("\n=== 4. Is the network well mixed? density and modularity per task (carry and coedit)")
rows=[]
import networkx.algorithms.community as nc
for tk in t.task.value_counts().head(8).index:
    co=set()
    for _,g in t[t.task==tk].groupby('page_key'):
        for a,b in itertools.combinations(sorted(g.cohort.unique()),2): co.add((a,b))
    G=nx.Graph();G.add_edges_from(co)
    q=E[(E.task==tk)&(E.kind=='carry')].drop_duplicates(['src','dst']);H=nx.Graph();H.add_edges_from(zip(q.src,q.dst))
    cm=nc.louvain_communities(G,seed=1);qc=nc.modularity(G,cm)
    nullq=[]
    for sd in range(5):
        R=nx.configuration_model([d for _,d in G.degree()],seed=sd);R=nx.Graph(R);R.remove_edges_from(nx.selfloop_edges(R));nullq.append(nc.modularity(R,nc.louvain_communities(R,seed=sd)))
    rows.append(dict(task=tk,nodes=G.number_of_nodes(),coedit_density=round(nx.density(G),3),carry_density=round(nx.density(H),3),mean_path=round(nx.average_shortest_path_length(G.subgraph(max(nx.connected_components(G),key=len))),2),communities=len(cm),modularity=round(qc,3),null_mod=round(np.mean(nullq),3)))
print(pd.DataFrame(rows).to_string())
