OLD="/private/tmp/claude-501/-Users-mpineroj-Work-Courses-COS-424-code-agent-swarm--claude-worktrees-causal-analysis-review-6da27f/5f5446ef-6884-4a89-a829-7b308869860b/scratchpad"
import pickle,re,warnings,collections,itertools,numpy as np,pandas as pd,networkx as nx
warnings.filterwarnings('ignore')
import networkx.algorithms.community as nc
from sklearn.metrics import adjusted_rand_score as ari
pd.set_option('display.width',230,'display.max_colwidth',120,'display.max_rows',120,'display.max_columns',30)
s,rev,ev,pages,labels=pickle.load(open(OLD+"/saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
TIMER=re.compile(r"(\d{1,3})\s?s(?:ec(?:ond)?s?)?[ -]*(?:timer|deadline|window|tier)|timer[^.;\n]{0,10}?(\d{1,3})\s?s\b|\((\d{1,3})s\)|/(\d{1,3})s\b",re.I)
def short(x):
    o=[]
    for m in TIMER.finditer(x):
        v=[g for g in m.groups() if g]
        if v and 3<=int(v[0])<=240:o.append(int(v[0]))
    return o
t['st']=t.delta.map(short);tr=[]
for (task,co),g in t.groupby(['task','cohort']):
    c=collections.Counter(x for l in g.st for x in l)
    if c: tr.append((task,co,c.most_common(1)[0][0]))
tier=pd.DataFrame(tr,columns=['task','cohort','tier']);tier=tier[tier.groupby(['task','tier']).cohort.transform('size')>=4]
TM=dict(zip(zip(tier.task,tier.cohort),tier.tier))
rng=np.random.default_rng(3)
def pairs(task,seqf=None):
    d=t[t.task==task];first=d.groupby('cohort').ts.min();pg=d.groupby('cohort').page_key.apply(set)
    co=[c for c in first.index if (task,c) in TM]
    R=[]
    for a,b in itertools.combinations(co,2):
        R.append((a,b,abs((first[a]-first[b]).total_seconds())/3600,TM[(task,a)]==TM[(task,b)],bool(pg[a]&pg[b])))
    return pd.DataFrame(R,columns='a b gap same page'.split()),first,co
def strat_gap(task,win,n=2000):
    d=t[t.task==task];first=d.groupby('cohort').ts.min();pg=d.groupby('cohort').page_key.apply(set)
    co=[c for c in first.index if (task,c) in TM]
    hrs=np.array([(first[c]-first.min()).total_seconds()/3600 for c in co]);st=(hrs//win).astype(int)
    lab=np.array([TM[(task,c)] for c in co])
    S=np.zeros((len(co),len(co)),bool)
    for i,j in itertools.combinations(range(len(co)),2):
        S[i,j]=bool(pg[co[i]]&pg[co[j]])
    iu=np.triu_indices(len(co),1);sv=S[iu]
    def g(l):
        same=l[iu[0]]==l[iu[1]]
        if same.sum()==0 or (~same).sum()==0: return np.nan
        return sv[same].mean()-sv[~same].mean()
    ob=g(lab);nu=[]
    for _ in range(n):
        l=lab.copy()
        for k in np.unique(st):
            ix=np.where(st==k)[0];l[ix]=rng.permutation(l[ix])
        nu.append(g(l))
    nu=np.array(nu,float);nu=nu[~np.isnan(nu)]
    # how many cohorts actually can move: strata with 2+ tiers
    mix=sum(len(set(lab[st==k]))>=2 for k in np.unique(st))
    p=float((np.abs(nu-nu.mean())>=abs(ob-nu.mean())).mean()) if len(nu) and nu.std()>0 else np.nan
    return ob,nu.mean() if len(nu) else np.nan,np.percentile(nu,2.5) if len(nu) else np.nan,np.percentile(nu,97.5) if len(nu) else np.nan,p,mix,len(np.unique(st))
TASK='datausa-construction-workforce'
d=t[t.task==TASK]
P,first,co=pairs(TASK)
print('=== Construction: launch window by tier (hours from first cohort)')
L=pd.DataFrame({'cohort':co,'tier':[TM[(TASK,c)] for c in co],'h':[(first[c]-first.min()).total_seconds()/3600 for c in co]})
print(L.groupby('tier').h.describe(percentiles=[.25,.75]).round(1).to_string())
print('\n2x2: share of pairs on a shared page')
P['near']=np.where(P.gap<3,'launched <3h apart','launched 3h+ apart')
print(P.pivot_table(index='same',columns='near',values='page',aggfunc=['mean','size']).round(3).to_string())
for lo,hi in [(0,1),(1,3),(3,6),(6,12),(12,99)]:
    q=P[(P.gap>=lo)&(P.gap<hi)];print(f'  gap {lo}-{hi}h: same-tier {q[q.same].page.mean():.2f} (n={int(q.same.sum())}) | diff-tier {q[~q.same].page.mean():.2f} (n={int((~q.same).sum())})')
print('\nTier gap with tiers shuffled only among cohorts launched in the same window:')
for w in (1,3,6,12):
    print(f'  window {w}h: gap {strat_gap(TASK,w)[0]:+.3f} null mean {strat_gap(TASK,w)[1]:+.3f}', ' range [%.3f, %.3f] p=%.3f windows with 2+ tiers %d of %d'%strat_gap(TASK,w)[2:])
print('\n=== Do communities match tier or launch? (adjusted Rand, 0 = chance)')
B=nx.Graph()
for c,p in zip(d.cohort,d.page_key): B.add_edge('c:'+c,'p:'+p)
main=max(nx.connected_components(B),key=len)
scores=collections.defaultdict(list)
for sd in range(30):
    cm=nc.louvain_communities(B.subgraph(main),seed=sd)
    lab={n[2:]:i for i,c_ in enumerate(cm) for n in c_ if n.startswith('c:')}
    cs=[c for c in co if c in lab];y=[lab[c] for c in cs]
    scores['tier'].append(ari(y,[TM[(TASK,c)] for c in cs]))
    h=np.array([(first[c]-first.min()).total_seconds()/3600 for c in cs])
    for w in (1,3,6): scores[f'launch {w}h bins'].append(ari(y,(h//w).astype(int)))
    k=len(set(y));qs=pd.qcut(h,min(k,len(set(h))),labels=False,duplicates='drop');scores['launch, same # of groups'].append(ari(y,qs))
print({k:round(float(np.mean(v)),3) for k,v in scores.items()},'cohorts in main comp with tiers',len(cs))
print("\n=== Third explanation: question sequence")
SEQ=re.compile(r"R1 (New York|NY|Arizona|AZ)\b|\b(Arizona|Utah)\b")
def seq(g):
    txt=' '.join(g.words)
    ny=len(re.findall(r"\bNew York\b|\bNebraska\b|\bFlorida\b",txt));az=len(re.findall(r"\bArizona\b|\bUtah\b",txt))
    return 'AZ-UT' if az>ny else ('NY-CA' if ny>az else 'unknown')
sq=d.groupby('cohort').apply(seq);print(sq.value_counts().to_dict())
print(pd.crosstab(pd.Series({c:TM.get((TASK,c),-1) for c in d.cohort.unique()}),sq).to_string())
for r in d[d.words.str.contains(r'\bArizona\b')].head(6).itertuples(): print(f"[{r.ts:%d %H:%M}] {r.cohort} {r.page[:34]}: "+re.sub(r'\s+',' ',r.words)[:150])
print('First question by R1 timer tokens:',{k:int(d.words.str.contains(k).sum()) for k in ['6m40','10m','14m51','3m12','8m','12m']})
P['seqsame']=[sq[a]==sq[b] for a,b in zip(P.a,P.b)]
print('same-sequence pairs share page',round(P[P.seqsame].page.mean(),3),'different',round(P[~P.seqsame].page.mean(),3),'n',int((~P.seqsame).sum()))
q=P[P.seqsame];print('within same sequence, same-tier',round(q[q.same].page.mean(),3),'diff-tier',round(q[~q.same].page.mean(),3))
print("\n=== Page names in each tier's top pages")
for v,g in d[d.cohort.map(lambda c:TM.get((TASK,c))).notna()].assign(tr=lambda x:x.cohort.map(lambda c:TM[(TASK,c)])).groupby('tr'):
    print(v,'s:',[f"{a}({b})" for a,b in g.page.value_counts().head(4).items()])
print("\n=== Same test on every task with 2+ tiers")
rows=[]
for task in tier.task.unique():
    if tier[tier.task==task].tier.nunique()<2 or tier[tier.task==task].cohort.nunique()<12: continue
    ob,m,lo,hi,p,mix,tot=strat_gap(task,3,1000)
    P2,_,_=pairs(task);un=P2[P2.same].page.mean()-P2[~P2.same].page.mean()
    near=P2[P2.gap<3];nf=near[near.same].page.mean()-near[~near.same].page.mean() if near.same.nunique()==2 else np.nan
    rows.append(dict(task=task,cohorts=tier[tier.task==task].cohort.nunique(),raw_gap=round(un,3),gap_near_lt3h=round(nf,3),null_lo=round(lo,3),null_hi=round(hi,3),p=round(p,3),n_near=len(near),windows_mix=f"{mix}/{tot}"))
print(pd.DataFrame(rows).sort_values('cohorts',ascending=False).to_string())
pickle.dump(P,open('constr_pairs.pkl','wb'))
