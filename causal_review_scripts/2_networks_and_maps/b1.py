OLD="/private/tmp/claude-501/-Users-mpineroj-Work-Courses-COS-424-code-agent-swarm--claude-worktrees-causal-analysis-review-6da27f/5f5446ef-6884-4a89-a829-7b308869860b/scratchpad"; R="/Users/mpineroj/Work/Courses/COS-424/code/agent-swarm/cos424proj-roles"
import sys,pickle,re,warnings,collections,itertools,numpy as np,pandas as pd,networkx as nx
warnings.filterwarnings('ignore'); sys.path.insert(0,R+'/src')
from swarmroles import features
import networkx.algorithms.community as nc
pd.set_option('display.width',240,'display.max_colwidth',230,'display.max_rows',200,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open(OLD+"/saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
known=t.groupby('task').cohort.apply(set).to_dict()
print("=== A. Naming: coverage and sample")
rows=[]
for r in t.itertuples():
    for m in features.COHORT.finditer(r.words):
        c=features.norm_cohort(m.group(1),m.group(2))
        if c and c!=r.cohort and c in known[r.task]:
            rows.append((r.task,r.cohort,c,r.ts,r.rev_id,r.label,re.sub(r'\s+',' ',r.words[max(0,m.start()-85):m.end()+65])))
N=pd.DataFrame(rows,columns='task src dst ts rev label txt'.split())
print('mention rows',len(N),'saves',N.rev.nunique(),'of',len(t),'share',round(N.rev.nunique()/len(t),3),'pairs',N.drop_duplicates(['task','src','dst']).shape[0])
tc=t.groupby(['task','cohort']).size().index
out=set(zip(N.task,N.src));inn=set(zip(N.task,N.dst))
print('cohort-tasks',len(tc),'name someone',sum(x in out for x in tc),'are named',sum(x in inn for x in tc),'neither',sum((x not in out) and (x not in inn) for x in tc))
BROAD=re.compile(r"any (?:ahead |other |matching )?(?:cohort|agent|peer)|anyone|ahead cohorts?|all cohorts|other cohorts|matching cohorts?|please (?:relay|post|append|share|report)",re.I)
b=t.words.str.contains(BROAD); named=t.rev_id.isin(set(N.rev))
print('saves with broadcast wording',int(b.sum()),'share',round(b.mean(),3),'| broadcast and no name',int((b&~named).sum()),'| named and no broadcast',int((named&~b).sum()))
print('\nRandom sample for reading (seed 11):')
for i,r in enumerate(N.sample(30,random_state=11).itertuples()): print(f"{i+1:02d} [{r.task[:22]}] {r.src}->{r.dst} | {r.txt}")
print("\n=== B. Do pages span tasks? (is the task split built in?)")
all_rel=s[(s.regime=='task-relay')&~s.is_repeat]
print('relay pages',all_rel.page_key.nunique(),'pages with 2+ tasks',int((all_rel.groupby('page_key').task.nunique()>=2).sum()))
print("\n=== C. Generic pages: do cohort tags from different tasks meet?")
home=t.groupby(['label','task']).size().reset_index(name='n').sort_values('n',ascending=False).drop_duplicates('label').set_index('label').task
g=s[s.regime.isin(['coordination','link-cache','other'])&~s.is_repeat&s.in_flood].copy()
g['home']=g.label.map(home)
print('generic saves',len(g),'by names with a task home',int(g.home.notna().sum()),'pages',g.page_key.nunique())
hb=g[g.home.notna()].groupby('page').agg(saves=('ts','size'),names=('label','nunique'),tasks=('home','nunique'),top=('home',lambda x:x.value_counts().index[0])).sort_values('tasks',ascending=False)
print(hb.head(10).to_string()); print('generic pages touched by names from 2+ tasks',int((hb.tasks>=2).sum()),'of',len(hb))
print("\n=== D. Within a task: concentration on pages")
tier=None
rows=[]
for task,d in t.groupby('task'):
    co=d.cohort.nunique()
    if co<20: continue
    B=nx.Graph()
    for c,p in zip(d.cohort,d.page_key): B.add_edge('c:'+c,'p:'+p)
    vc=d.page_key.value_counts()
    bypage=d.groupby('page_key').cohort.nunique().sort_values(ascending=False)
    pagesper=d.groupby('cohort').page_key.nunique()
    cm=nc.louvain_communities(B,seed=1);Q=nc.modularity(B,cm)
    nullq=[]
    for sd in range(20):
        R_=B.copy();top=[n for n in B if n.startswith('c:')]
        # bipartite degree-preserving rewiring
        E_=list(B.edges());
        from networkx.algorithms.bipartite import configuration_model
        a=[B.degree(n) for n in top];bb=[B.degree(n) for n in B if n.startswith('p:')]
        M=nx.Graph(configuration_model(a,bb,seed=sd));nullq.append(nc.modularity(M,nc.louvain_communities(M,seed=sd)))
    selfp=np.mean([bool(re.search(re.sub(r'(\D+)(\d+)',lambda m:m.group(1)+'0?'+m.group(2)+r'(?!\d)',c),p,re.I)) for c,p in zip(d.cohort,d.page)])
    rows.append(dict(task=task,cohorts=co,pages=d.page_key.nunique(),single_cohort_pages=round((bypage==1).mean(),2),top_page_cohorts=round(bypage.iloc[0]/co,2),top5_save_share=round(vc.head(5).sum()/len(d),2),pages_per_cohort=round(pagesper.median(),1),one_page_cohorts=round((pagesper==1).mean(),2),own_tag_page=round(selfp,2),mod=round(Q,2),null_mod=round(np.mean(nullq),2),comms=len(cm)))
D=pd.DataFrame(rows).sort_values('cohorts',ascending=False);print(D.to_string())
pickle.dump(N,open('naming.pkl','wb'))
