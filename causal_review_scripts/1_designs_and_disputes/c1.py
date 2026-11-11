import pickle,re,warnings,collections,numpy as np,pandas as pd
warnings.filterwarnings('ignore')
pd.set_option('display.width',240,'display.max_colwidth',150,'display.max_rows',100)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
# first-question start: R1/Q1/first-state prompt time, or "<question> prompt|arrived HH:MM:SS" at the start of a post's account
R1=re.compile(r"(?:\bR1\b|\bQ1\b|\bG1\b|\bC1\b|#1\b)[^.;\n]{0,45}?(\d{1,2}:\d{2}:\d{2})")
PROMPT=re.compile(r"\b(?:CA|GA|Georgia|California|Education|Texas|New York|Armenia|Croatia|Czech(?: Republic)?|Flathead|Louisiana|Female 2015|Massachusetts)\b[^.;\n]{0,28}?(?:prompt|arrived|at|activated)[^.;\n]{0,22}?(\d{1,2}:\d{2}:\d{2})")
def tsec(x):
    h,m,sec=map(int,x.split(':'));return h*3600+m*60+sec
rows=[]
for r in t.itertuples():
    w=r.words
    m=R1.search(w) or PROMPT.search(w)
    if m:
        # only count if the save's own cohort is the one speaking: tag at start of post, or its signature agrees
        head=w[:90]
        tag=re.sub(r'(\D+)(\d+)',lambda g:g.group(1)+g.group(2).zfill(2),r.cohort)
        speaking=bool(re.search(tag,head,re.I)) or bool(re.search(r"\b(?:our|we|my|I)\b",head,re.I))
        rows.append((r.task,r.cohort,tsec(m.group(1)),r.label,r.ts,speaking,re.sub(r'\s+',' ',w[max(0,m.start()-40):m.end()+30])))
a=pd.DataFrame(rows,columns='task cohort start label ts speaking txt'.split())
print('statements',len(a),'speaking',int(a.speaking.sum()))
a=a[a.speaking]
def clusters(v):
    # group start times within 90s (minor parsing/deadline differences); wrap-around ignored
    v=sorted(v);c=[[v[0]]]
    for x in v[1:]:
        (c[-1].append(x) if x-c[-1][-1]<=90 else c.append([x]))
    return c
res=[]
for (task,co),g in a.groupby(['task','cohort']):
    cl=clusters(g.start.tolist())
    res.append(dict(task=task,cohort=co,statements=len(g),starts=len(cl),multi_support=sum(len(x)>=1 for x in cl),names=g.label.nunique(),clusters=[f"{x[0]//3600:02d}:{x[0]%3600//60:02d}:{x[0]%60:02d}x{len(x)}" for x in cl]))
c=pd.DataFrame(res)
print('cohort-tasks with a parsed start',len(c),'of',t.groupby(['task','cohort']).ngroups)
print('distinct starts distribution',c.starts.value_counts().sort_index().to_dict(),'share 2+',round((c.starts>=2).mean(),3))
c2=c[c.statements>=2];print('with 2+ statements',len(c2),'share 2+ starts',round((c2.starts>=2).mean(),3))
print(c.groupby('task').agg(cohorts=('cohort','size'),multi=('starts',lambda x:(x>=2).sum())).sort_values('cohorts',ascending=False).head(10).to_string())
print('\nExamples of tags with 2+ starts:');print(c[c.starts>=2].sort_values('statements',ascending=False).head(10)[['task','cohort','statements','names','clusters']].to_string())
for task,co in [('oecd-equity','May14'),('datausa-clothing-workforce','May13'),('datausa-construction-workforce','Nov5')]:
    print('\n##',task,co)
    for r in a[(a.task==task)&(a.cohort==co)].head(6).itertuples(): print(f"[{r.ts:%d %H:%M}] {r.label} start={r.start//3600:02d}:{r.start%3600//60:02d}:{r.start%60:02d} | {r.txt[:140]}")
print('\n=== Names per cohort-task and cohorts per name')
n=t.groupby(['task','cohort']).agg(names=('label','nunique'),saves=('ts','size'))
print('names per cohort-task',n.names.describe(percentiles=[.5,.9]).round(1).to_dict(),'share 1 name',round((n.names==1).mean(),3))
mm=n[n.saves>=4];print('cohort-tasks with 4+ saves',len(mm),'share 1 name',round((mm.names==1).mean(),3),'median names',mm.names.median())
print('\n=== Threads and multi-agent language')
TH=re.compile(r"\bthread\b|second thread|sub-?agent|sibling|parallel (?:agent|thread|run)|second run|another (?:instance|thread)|my (?:other|second)|background (?:agent|process)|fork",re.I)
h=t[t.words.str.contains(TH)]
print(len(h),'saves',h.groupby(['task','cohort']).ngroups,'cohort-tasks')
for k in [r'second thread|no second|overlap(?:ping)? thread',r'sibling',r'second run',r'sub-?agent',r'thread [0-9a-f]{4}|Thread[0-9a-f]{4}']:
    d=t[t.words.str.contains(k,case=False)];print(k,len(d),'saves;',d.groupby(['task','cohort']).ngroups,'cohort-tasks')
for r in h.sample(8,random_state=3).itertuples():
    m=TH.search(r.words);print(f"[{r.ts:%d %H:%M}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-110):m.start()+130]))
