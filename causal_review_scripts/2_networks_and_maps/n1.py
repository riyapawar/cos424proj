import pickle,re,json,collections,itertools,warnings,numpy as np,pandas as pd,networkx as nx
warnings.filterwarnings('ignore')
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
E=pickle.load(open('edges.pkl','rb')); multi=pickle.load(open('multirun.pkl','rb'))
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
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
TM=dict(zip(zip(tier.task,tier.cohort),tier.tier))
PASS={'datausa-grocery-workforce','datausa-poverty-county','datausa-poverty-state','datausa-sector61-state','ihme-family-planning','nyc-veterans','oecd-equity'}
NAMES={'oecd-equity':'OECD education equity','datausa-clothing-workforce':'Clothing store workforce','datausa-sector61-state':'Education sector by state','datausa-grocery-workforce':'Grocery workforce','datausa-cashiers-masters':'Cashiers with master’s degrees','datausa-construction-workforce':'Construction workforce','ihme-cvd-deaths':'Cardiovascular deaths','datausa-language-french':'French speakers by state','datausa-poverty-county':'Poverty by county','datausa-maids-wage':'Maids’ wages','datausa-transport-production':'Transport production','ihme-family-planning':'Family planning','datausa-police-wage-age':'Police wages by age','datausa-occupation-salary-61-62':'Occupation salaries','datausa-poverty-state':'Poverty by state'}
counts=t.groupby('task').cohort.nunique()
tasks=[x for x in counts.sort_values(ascending=False).index if x in NAMES]
out=[]
for task in tasks:
    d=t[t.task==task]
    cos=sorted(d.cohort.unique(),key=lambda c:d[d.cohort==c].ts.min())
    ix={c:i for i,c in enumerate(cos)}
    co=collections.Counter()
    for _,g in d.groupby('page_key'):
        for a,b in itertools.combinations(sorted(g.cohort.unique()),2): co[(a,b)]+=1
    def und(kind):
        q=E[(E.task==task)&(E.kind==kind)]
        cc=collections.Counter()
        for a,b in zip(q.src,q.dst):
            if a!=b and a in ix and b in ix: cc[tuple(sorted((a,b)))]+=1
        return cc
    M,K=und('mention'),und('carry')
    G=nx.Graph();G.add_nodes_from(cos)
    for src,w in ((co,1.0),(K,1.0),(M,3.0)):
        for (a,b),n in src.items():
            G.add_edge(a,b,weight=G[a][b]['weight']+w if G.has_edge(a,b) else w)
    n=len(cos)
    comps=sorted(nx.connected_components(G),key=len,reverse=True)
    main=list(comps[0]) if comps else []
    rest=[c for c in cos if c not in set(main)]
    H_=G.subgraph(main)
    pos=nx.spring_layout(H_,weight='weight',k=2.4/np.sqrt(max(len(main),1)),iterations=500,seed=7) if len(main)>1 else {c:np.array([.5,.5]) for c in main}
    arr=np.array([pos[c] for c in main])
    lo,hi=np.percentile(arr,1,axis=0),np.percentile(arr,99,axis=0)
    arr=np.clip((arr-lo)/np.maximum(hi-lo,1e-9),0,1)
    top=0.86 if rest else 1.0
    arr[:,1]*=top
    mind=0.04
    for _ in range(120):
        for i in range(len(arr)):
            for j in range(i+1,len(arr)):
                dv=arr[i]-arr[j];dist=np.hypot(*dv)
                if dist<mind:
                    u=dv/dist if dist>0 else np.array([1.,0.]);arr[i]+=u*(mind-dist)/2;arr[j]-=u*(mind-dist)/2
        arr[:,0]=np.clip(arr[:,0],0,1);arr[:,1]=np.clip(arr[:,1],0,top)
    final={c:arr[i] for i,c in enumerate(main)}
    # small groups and unconnected cohorts sit in a band along the bottom
    for i,c in enumerate(rest):
        final[c]=np.array([(i+.5)/max(len(rest),1),1.0])
    P=np.array([final[c] for c in cos])
    tv=sorted({TM[(task,c)] for c in cos if (task,c) in TM})
    tcount=[sum(TM.get((task,c))==v for c in cos) for v in tv]
    if len(tv)>4:
        keep=sorted(sorted(zip(tcount,tv),reverse=True)[:4],key=lambda x:x[1]);tv=[b for a,b in keep]
    nodes=[]
    for c in cos:
        g=d[d.cohort==c];v=TM.get((task,c))
        nodes.append(dict(c=c,t=tv.index(v) if v in tv else -1,s=len(g),n=int(g.label.nunique()),f=g.ts.min().strftime('%b %-d, %H:%M'),m=int((task,c) in multi)))
    rate={}
    edges={}
    known=[c for c in cos if TM.get((task,c)) in tv]
    for kn,src in (('name',M),('page',co),('kept',K)):
        edges[kn]=[[ix[a],ix[b]] for (a,b) in src]
        sn=se=dn=de=0
        S=set(frozenset(x) for x in src)
        for a,b in itertools.combinations(known,2):
            e=frozenset((a,b)) in S
            if TM[(task,a)]==TM[(task,b)]: sn+=1;se+=e
            else: dn+=1;de+=e
        rate[kn]=dict(same=round(100*se/sn,1) if sn else None,diff=round(100*de/dn,1) if dn else None,sn=sn,dn=dn)
        rate[kn]['density']=round(100*len(src)/max(n*(n-1)/2,1),1)
    out.append(dict(id=task,name=NAMES[task],bal=task in PASS,tiers=[f"{v}s" for v in tv],xy=[[round(float(x),3),round(float(y),3)] for x,y in P],nodes=nodes,edges=edges,rate=rate,band=len(rest)))
    print(task,n,'tiers',tv,{k:len(v) for k,v in edges.items()},'name same/diff',rate['name']['same'],rate['name']['diff'],'band',len(rest),'spreadXY',P[:len(cos)].std(0).round(2))
json.dump(out,open('net.json','w'),separators=(',',':'))
import os;print('json KB',os.path.getsize('net.json')//1024)
