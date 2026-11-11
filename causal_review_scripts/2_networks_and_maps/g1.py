import sys; sys.path.insert(0,"/Users/mpineroj/Work/Courses/COS-424/code/agent-swarm/cos424proj-roles/src")
import pickle,re,warnings,collections,numpy as np,pandas as pd,networkx as nx
warnings.filterwarnings('ignore')
from swarmroles import features
pd.set_option('display.width',240,'display.max_colwidth',160,'display.max_rows',200,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
known=t.groupby('task').cohort.apply(set).to_dict()
edges=[]  # task,kind,src,dst,ts
# mention edges (agent text names another cohort)
for r in t.itertuples():
    for m in features.COHORT.finditer(r.words):
        c=features.norm_cohort(m.group(1),m.group(2))
        if c and c!=r.cohort and c in known[r.task]: edges.append((r.task,'mention',r.cohort,c,r.ts))
# carry edges: B saved a page keeping lines first written by cohort A (read-proven A->B)
BOIL='Beschreibe hier'
def lines(x,n): return [l.strip() for l in str(x).split('\n') if len(l.strip())>=n and BOIL not in l]
owner={}
for key,g in s.sort_values(['page_key','rev']).groupby('page_key'):
    first={}
    for r in g.itertuples():
        ls=lines(r.text,25)
        if r.cohort and r.regime=='task-relay' and isinstance(r.cohort,str):
            kept=set(a for l,a in first.items() if l in set(ls) and a and a!=r.cohort)
            for a in kept:
                if a in known.get(r.task,()): edges.append((r.task,'carry',a,r.cohort,r.ts))
        for l in ls:
            first.setdefault(l,r.cohort if isinstance(r.cohort,str) else None)
# copy edges: a line first written by A on page P reappears in B's new text on page Q != P
for task,g in t.sort_values('ts').groupby('task'):
    first={}
    for r in g.itertuples():
        for l in lines(r.delta,40):
            if l in first:
                a,p=first[l]
                if a!=r.cohort and p!=r.page_key: edges.append((task,'copy',a,r.cohort,r.ts))
            else: first[l]=(r.cohort,r.page_key)
E=pd.DataFrame(edges,columns='task kind src dst ts'.split())
# co-edit edges: same page before; undirected, computed later on demand
print(E.groupby('kind').agg(rows=('ts','size'),tasks=('task','nunique')).to_string())
E2=E.drop_duplicates(['task','kind','src','dst'])
print('distinct directed cohort edges',E2.groupby('kind').size().to_dict())
rows=[]
for task,g in E2.groupby('task'):
    for kind,d in g.groupby('kind'):
        G=nx.DiGraph(); G.add_edges_from(zip(d.src,d.dst))
        if G.number_of_nodes()<8: continue
        wcc=max(nx.weakly_connected_components(G),key=len)
        ind=np.array([x for _,x in G.in_degree()]);out=np.array([x for _,x in G.out_degree()])
        rec=nx.reciprocity(G)
        rows.append(dict(task=task,kind=kind,nodes=G.number_of_nodes(),edges=G.number_of_edges(),wcc=round(len(wcc)/G.number_of_nodes(),2),reciprocity=round(rec,2),top_out=round(out.max()/max(out.sum(),1),2),top_in=round(ind.max()/max(ind.sum(),1),2)))
tb=pd.DataFrame(rows).sort_values(['kind','edges'],ascending=[True,False])
print(tb.groupby('kind').head(7).to_string())
pickle.dump(E,open('edges.pkl','wb'))
print("\n=== Pre-shock graph test")
EV={'OECD precision':('oecd-equity','2026-06-20 04:56:50',r'16\.3[78]|\b9\.91\b|14\.5[89]'),
    'French denominator':('datausa-language-french','2026-06-16 23:19:54',r'\b8\.03|\b5\.57|\b12\.4\b'),
    'Grocery G5':('datausa-grocery-workforce','2026-06-16 22:56:50',r'Montana'),
    'French R5':('datausa-language-french','2026-06-17 00:00:00',r'California[^.;\n]{0,25}(?:11\.2|R5|confirmed)|R5[^.;\n]{0,25}California')}
rng=np.random.default_rng(7)
def rows_for(task,T,pat,kind,H=12):
    T=pd.Timestamp(T,tz='UTC')
    d=t[t.task==task].sort_values('ts')
    hit=d[d.words.str.contains(pat)&~d.words.str.contains('alternativ',case=False)]
    adopt=hit.groupby('cohort').ts.min()
    pre=E[(E.task==task)&(E.ts<T)]
    if kind=='coedit':
        pp=d[d.ts<T]; pairs=set()
        for _,g in pp.groupby('page_key'):
            c=sorted(g.cohort.unique())
            for i,a in enumerate(c):
                for b in c[i+1:]: pairs.add((a,b))
        nb=collections.defaultdict(set)
        for a,b in pairs: nb[a].add(b);nb[b].add(a)
    elif kind=='any':
        nb=collections.defaultdict(set)
        for a,b in zip(pre.src,pre.dst): nb[b].add(a); nb[a].add(b)
    else:
        q=pre[pre.kind==kind]; nb=collections.defaultdict(set)
        for a,b in zip(q.src,q.dst): nb[b].add(a); nb[a].add(b)
    nodes=sorted(nb)
    post=d[(d.ts>T)&(d.ts<T+pd.Timedelta(hours=H))]
    post=post[post.cohort.isin(nodes)]
    post=post[~(post.cohort.map(adopt)<post.ts)]   # at risk until first use
    post=post.assign(y=post.words.str.contains(pat).astype(float),bin=post.ts.dt.floor('h').astype(str))
    return post,nb,nodes,adopt,T
def stat(post,nb,adopt):
    x=[];dg=[]
    for c,ts in zip(post.cohort,post.ts):
        n=nb[c]; x.append(np.mean([adopt.get(k,pd.NaT)<ts for k in n]) if n else 0.); dg.append(np.log1p(len(n)))
    x=np.array(x,float);dg=np.array(dg,float);y=post.y.values;b=pd.factorize(post.bin)[0]
    def dm(v): return v-(np.bincount(b,v)/np.bincount(b))[b]
    X=np.c_[dm(x),dm(dg)];Y=dm(y)
    if X[:,0].std()==0: return np.nan
    return np.linalg.lstsq(X,Y,rcond=None)[0][0]
res=[]
for name,(task,T,pat) in EV.items():
    for kind in ['carry','copy','mention','coedit']:
        post,nb,nodes,adopt,T0=rows_for(task,T,pat,kind)
        if len(post)<15 or len(nodes)<8: 
            res.append(dict(event=name,graph=kind,nodes=len(nodes),posts=len(post),adopters=int(post.y.sum()),b=np.nan,p=np.nan,null_mean=np.nan)); continue
        b0=stat(post,nb,adopt); null=[]
        for _ in range(400):
            perm=dict(zip(nodes,rng.permutation(nodes)))
            nb2=collections.defaultdict(set)
            for k,v in nb.items(): nb2[perm[k]]={perm[z] for z in v if z in perm}
            null.append(stat(post,nb2,adopt))
        null=np.array(null,float);null=null[~np.isnan(null)]
        res.append(dict(event=name,graph=kind,nodes=len(nodes),posts=len(post),adopters=int(post.y.sum()),b=round(b0,3),null_mean=round(null.mean(),3),p=round(float((np.abs(null-null.mean())>=abs(b0-null.mean())).mean()),3)))
print(pd.DataFrame(res).to_string())
print("\n=== Did the first verifier's neighbours adopt sooner? time-to-first-use")
for name,(task,T,pat) in EV.items():
    post,nb,nodes,adopt,T0=rows_for(task,T,pat,'coedit')
    a=adopt[adopt>T0]; 
    print(name,'adopters after T',len(a),'lag min quartiles',((a-T0).dt.total_seconds()/60).quantile([.25,.5,.75]).round(0).to_dict())
print("\n=== Text cascades: copy trees for the four events")
for name,(task,T,pat) in EV.items():
    T0=pd.Timestamp(T,tz='UTC'); d=t[(t.task==task)&(t.ts>=T0-pd.Timedelta(minutes=10))].sort_values('ts')
    first={};G=nx.DiGraph();copies=0
    for r in d.itertuples():
        for l in lines(r.delta,40):
            if not re.search(pat,l): continue
            if l in first:
                a,p=first[l]
                if a!=r.cohort: G.add_edge(a,r.cohort);copies+=1
            else: first[l]=(r.cohort,r.page_key)
    print(name,'lines',len(first),'verbatim copies',copies,'cohorts in cascade',G.number_of_nodes())
print("\n=== Graph roles: stability of source vs reader position within task")
c=E[E.kind=='carry'].copy()
c['mid']=c.groupby('task').ts.transform('median');c['half']=(c.ts>c.mid).astype(int)
def role(df):
    o=df.drop_duplicates(['task','src','dst','half']).groupby(['task','src','half']).size().rename('out')
    i=df.drop_duplicates(['task','src','dst','half']).groupby(['task','dst','half']).size().rename('in')
    o.index.names=['task','c','half'];i.index.names=['task','c','half']
    return pd.concat([o,i],axis=1).fillna(0).reset_index()
r=role(c);r['src_share']=r.out/(r.out+r['in']);r['tot']=r.out+r['in']
p=r.pivot_table(index=['task','c'],columns='half',values='src_share').dropna().reset_index()
big=p.groupby('task').task.transform('size')>=6;p=p[big]
for h in (0,1): p[f'w{h}']=p[h]-p.groupby('task')[h].transform('mean')
obs=np.corrcoef(p.w0,p.w1)[0,1]
null=[];
for _ in range(1000):
    z=p.w1.groupby(p.task).transform(lambda v:rng.permutation(v.values));null.append(np.corrcoef(p.w0,z)[0,1])
print('cohort-tasks',len(p),'tasks',p.task.nunique(),'split-half r of source share',round(obs,3),'null 95%',np.round(np.percentile(null,[2.5,97.5]),3))
_,f=pickle.load(open('rounds.pkl','rb'))
lead=f.groupby(['task','cohort']).pct.mean().rename('lead').reset_index()
all_=E[E.kind=='carry'].drop_duplicates(['task','src','dst'])
outd=all_.groupby(['task','src']).size().rename('out').reset_index().rename(columns={'src':'cohort'})
ind=all_.groupby(['task','dst']).size().rename('inn').reset_index().rename(columns={'dst':'cohort'})
m=lead.merge(outd,how='left').merge(ind,how='left').fillna(0)
m=m[m.groupby('task').task.transform('size')>=6]
m['share']=m.out/(m.out+m.inn).replace(0,np.nan)
for y in ['out','inn','share']:
    dd=m.dropna(subset=[y]);Y=np.log1p(dd[y]) if y!='share' else dd[y]
    Yd=Y-Y.groupby(dd.task).transform('mean');Xd=dd.lead-dd.groupby('task').lead.transform('mean')
    b=(Xd*Yd).sum()/(Xd**2).sum();e=Yd-b*Xd;se=np.sqrt(((Xd*e).groupby(dd.task).sum()**2).sum())/(Xd**2).sum()
    print(f'{y} ~ queue position (0 front, 1 back), task FE: b={b:.3f} se={se:.3f} n={len(dd)} tasks={dd.task.nunique()}')
