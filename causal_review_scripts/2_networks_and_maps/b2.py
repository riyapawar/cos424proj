OLD="/private/tmp/claude-501/-Users-mpineroj-Work-Courses-COS-424-code-agent-swarm--claude-worktrees-causal-analysis-review-6da27f/5f5446ef-6884-4a89-a829-7b308869860b/scratchpad"; R="/Users/mpineroj/Work/Courses/COS-424/code/agent-swarm/cos424proj-roles"
import sys,pickle,re,json,warnings,collections,itertools,math,numpy as np,pandas as pd,networkx as nx
warnings.filterwarnings('ignore')
import networkx.algorithms.community as nc
from networkx.algorithms.bipartite import configuration_model
s,rev,ev,pages,labels=pickle.load(open(OLD+"/saves.pkl","rb")); s=s.sort_values('ts')
N=pickle.load(open('naming.pkl','rb'))
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
print("=== Does launch time explain shared pages? (tasks with 20+ cohorts)")
big=[k for k,v in t.groupby('task').cohort.nunique().items() if v>=20]
rows=[]
named=set(frozenset((a,b))|{k} for k,a,b in zip(N.task,N.src,N.dst))
for task in big:
    d=t[t.task==task];first=d.groupby('cohort').ts.min();pg=d.groupby('cohort').page_key.apply(set)
    for a,b in itertools.combinations(first.index,2):
        gap=abs((first[a]-first[b]).total_seconds())/3600
        rows.append((task,gap,bool(pg[a]&pg[b]),frozenset((a,b))|{task} in named))
P=pd.DataFrame(rows,columns='task gap page name'.split())
P['bin']=pd.cut(P.gap,[-1,1,3,6,24,1e5],labels=['<1h','1-3h','3-6h','6-24h','>24h'])
print(P.groupby('bin',observed=True).agg(pairs=('page','size'),same_page=('page','mean'),naming=('name','mean')).round(3).to_string())
wt=P.groupby(['task','bin'],observed=True).page.mean().unstack().round(2);print(wt.to_string())
perm=[];obs=(P[P.gap<3].page.mean()-P[P.gap>=3].page.mean())
print('same-page gap <3h vs >=3h',round(obs,3))
print("\n=== Bipartite clustering vs shuffled, 30 draws")
TM={}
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
multi=pickle.load(open(OLD+'/multirun.pkl','rb'))
def nice(x): return x.replace('datausa-','').replace('ihme-','').replace('oecd-','OECD ').replace('-',' ').capitalize()
NAMES={'oecd-equity':'OECD education equity','datausa-clothing-workforce':'Clothing store workforce','datausa-sector61-state':'Education and health sector','datausa-grocery-workforce':'Grocery workforce','datausa-cashiers-masters':'Cashiers with master’s degrees','datausa-construction-workforce':'Construction workforce','ihme-cvd-deaths':'Cardiovascular deaths','datausa-language-french':'French speakers by state','datausa-poverty-county':'Poverty by county','datausa-maids-wage':'Maids’ wages','datausa-transport-production':'Transport production','ihme-family-planning':'Family planning','datausa-police-wage-age':'Police wages by age','datausa-occupation-salary-61-62':'Occupation salaries','datausa-poverty-state':'Poverty by state'}
out=[]
order=t.groupby('task').cohort.nunique().sort_values(ascending=False).index
for task in order:
    d=t[t.task==task];cos=sorted(d.cohort.unique(),key=lambda c:d[d.cohort==c].ts.min());pgs=d.page_key.value_counts()
    ix={c:i for i,c in enumerate(cos)};pi={p:i for i,p in enumerate(pgs.index)}
    wt_=d.groupby(['cohort','page_key']).size()
    B=nx.Graph()
    B.add_nodes_from('c:'+c for c in cos);B.add_nodes_from('p:'+p for p in pgs.index)
    for (c,p),w in wt_.items(): B.add_edge('c:'+c,'p:'+p,weight=float(w))
    comps=sorted(nx.connected_components(B),key=len,reverse=True)
    XY={}
    main=comps[0];rest=comps[1:]
    if len(main)>2:
        pos=nx.spring_layout(B.subgraph(main),weight=None,k=1.9/np.sqrt(len(main)),iterations=400,seed=5)
        a=np.array(list(pos.values()));c0=a.mean(0);rr=np.percentile(np.hypot(*(a-c0).T),98) or 1
        inner=0.68 if rest else .97
        for n,v in pos.items():
            u=(v-c0)/rr;m=np.hypot(*u)
            XY[n]=(u if m<=1 else u/m)*inner
        ks=list(pos);A=np.array([XY[n] for n in ks],float)
        size=np.array([0.028+(0.012*min(np.sqrt(B.degree(n)),3) if n.startswith('p:') else 0) for n in ks])
        for _ in range(160):
            D_=A[:,None,:]-A[None,:,:];dist=np.hypot(D_[...,0],D_[...,1])+1e-9;need=size[:,None]+size[None,:];np.fill_diagonal(dist,9)
            push=np.clip(need-dist,0,None)/dist
            A+=0.5*(D_*push[...,None]).sum(1)
            m=np.hypot(*A.T);o=m>inner;A[o]=A[o]/m[o,None]*inner
        for n,v in zip(ks,A): XY[n]=v
    else:
        for i,n in enumerate(main): XY[n]=np.array([0.05*i,0])
    for i,cp in enumerate(rest):
        ang=2*math.pi*i/max(len(rest),1)-math.pi/2;ctr=np.array([math.cos(ang),math.sin(ang)])*.9
        mem=list(cp)
        for j,n in enumerate(mem):
            off=np.array([math.cos(2*math.pi*j/len(mem)),math.sin(2*math.pi*j/len(mem))])*(0.035 if len(mem)<=3 else .06) if len(mem)>1 else np.zeros(2)
            XY[n]=ctr+off
    tv=sorted({TM[(task,c)] for c in cos if (task,c) in TM})
    if len(tv)>4:
        tv=sorted(sorted(tv,key=lambda v:-sum(TM.get((task,c))==v for c in cos))[:4])
    nd=N[N.task==task];nm=collections.Counter(tuple(sorted((a,b))) for a,b in zip(nd.src,nd.dst))
    fr=d.groupby('cohort').ts.min();fmin=fr.min();fmax=fr.max();span=max((fmax-fmin).total_seconds(),1)
    nodes=[dict(c=c,t=tv.index(TM[(task,c)]) if TM.get((task,c)) in tv else -1,s=int((d.cohort==c).sum()),f=fr[c].strftime('%b %-d, %H:%M'),l=round((fr[c]-fmin).total_seconds()/span,3),m=int((task,c) in multi),x=round(float(XY['c:'+c][0]),3),y=round(float(XY['c:'+c][1]),3)) for c in cos]
    cnt=d.groupby('page_key').cohort.nunique();pn=d.groupby('page_key').page.first()
    pl=[dict(p=pn[p],s=int(pgs[p]),n=int(cnt[p]),x=round(float(XY['p:'+p][0]),3),y=round(float(XY['p:'+p][1]),3)) for p in pgs.index]
    links=[[ix[c],pi[p]] for (c,p) in wt_.index]
    naming=[[ix[a],ix[b]] for (a,b) in nm if a in ix and b in ix]
    n=len(cos);st=None
    if n>=20:
        cm=nc.louvain_communities(B,seed=1,weight=None);Q=nc.modularity(B,cm,weight=None)
        tp=[n_ for n_ in B if n_.startswith('c:')];bt=[n_ for n_ in B if n_.startswith('p:')]
        nl=[]
        for sd in range(30):
            M=nx.Graph(configuration_model([B.degree(x) for x in tp],[B.degree(x) for x in bt],seed=sd));nl.append(nc.modularity(M,nc.louvain_communities(M,seed=sd)))
        st=dict(q=round(Q,2),nq=round(np.mean(nl),2),lo=round(np.percentile(nl,2.5),2),hi=round(np.percentile(nl,97.5),2))
        print(f"{task:36s} cohorts {n:3d} pages {len(pgs):3d} mod {Q:.2f} shuffled {np.mean(nl):.2f} [{np.percentile(nl,2.5):.2f},{np.percentile(nl,97.5):.2f}]")
    pp=d.groupby('cohort').page_key.nunique()
    out.append(dict(id=task,name=NAMES.get(task,nice(task)),tiers=[f"{v}s" for v in tv],nodes=nodes,pages=pl,links=links,naming=naming,stats=dict(priv=round(float((cnt==1).mean())*100),top=round(float(cnt.max()/n)*100),one=round(float((pp==1).mean())*100),q=st)))
# islands
items=sorted(range(len(out)),key=lambda i:-(len(out[i]['nodes'])+len(out[i]['pages'])))
W,H=1100,780
def rad(i,f): return 10+f*math.sqrt(len(out[i]['nodes'])+len(out[i]['pages']))
for f in (9.5,9,8.5,8,7.5,7,6.5,6,5.5,5,4.5,4):
    placed=[];ok=True
    for i in items:
        r=rad(i,f);found=False
        for rr in np.arange(0,600,4):
            for th in np.linspace(0,2*math.pi,72,endpoint=False):
                x=W/2+rr*1.35*math.cos(th+rr*.04);y=H/2+rr*math.sin(th+rr*.04)
                if x-r<6 or x+r>W-6 or y-r<20 or y+r>H-6: continue
                if math.hypot((x-W/2)/1.3,y-H/2)<88+r: continue
                if all(math.hypot(x-a,y-b)>r+c+7 for a,b,c,_ in placed): found=True;break
            if found: break
        if not found: ok=False;break
        placed.append((x,y,r,i))
    if ok: print('island factor',f);break
for x,y,r,i in placed: out[i].update(cx=round(x,1),cy=round(y,1),r=round(r,1))
# hub pages: generic pages touched by names whose main task differs
home=t.groupby(['label','task']).size().reset_index(name='n').sort_values('n',ascending=False).drop_duplicates('label').set_index('label').task
g=s[s.regime.isin(['coordination','link-cache','other'])&~s.is_repeat&s.in_flood].copy();g['home']=g.label.map(home);g=g[g.home.notna()]
sp=g.groupby('page').agg(saves=('ts','size'),tasks=('home','nunique')).sort_values(['tasks','saves'],ascending=False).head(6)
idx={o['id']:i for i,o in enumerate(out)};hubs=[]
for k,(p,row) in enumerate(sp.iterrows()):
    th=2*math.pi*k/len(sp)-math.pi/2;c=g[g.page==p].groupby('home').label.nunique()
    hubs.append(dict(p=p,s=int(row.saves),x=round(W/2+62*math.cos(th),1),y=round(H/2+48*math.sin(th),1),to=[[idx[a],int(b)] for a,b in c.items() if a in idx]))
print('hubs',[(h['p'],len(h['to'])) for h in hubs]);print('tasks',len(out),'cohorts',sum(len(o['nodes']) for o in out),'pages',sum(len(o['pages']) for o in out),'links',sum(len(o['links']) for o in out),'naming',sum(len(o['naming']) for o in out))
json.dump(dict(tasks=out,hubs=hubs,W=W,H=H),open('map.json','w'),separators=(',',':'))
