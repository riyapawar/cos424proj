import pickle,re,warnings,collections,numpy as np,pandas as pd
warnings.filterwarnings('ignore')
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
Q1={'oecd-equity':'Czech(?: Republic)?','datausa-clothing-workforce':'CA|California','datausa-grocery-workforce':'GA|Georgia','datausa-construction-workforce':'New York|NY','datausa-cashiers-masters':'Education','ihme-cvd-deaths':'Armenia','ihme-family-planning':'Croatia','datausa-poverty-county':'Flathead','datausa-language-french':'Texas|TX','datausa-maids-wage':'Female(?: 2015)?','datausa-sector61-state':'Massachusetts|MA','datausa-poverty-state':'Louisiana|LA|Q1'}
def sec(x):
    h,m,c=map(int,x.split(':'));return h*3600+m*60+c
rows=[]
for task,q in Q1.items():
    # strict: "R1 <q> prompt/arrived ... TIME", or "<q> prompt TIME" as the first-question report. Deadlines never match.
    P=re.compile(rf"(?:\b(?:R1|Q1|G1|C1)\b[ :=-]*(?:{q})?|\b(?:{q})\b)[^.;\n]{{0,14}}?\b(?:prompt|arrived|activated)\b(?: at)?(?: exactly)?(?: task(?:[- ]clock)?| scaffold)?(?: [A-Z][a-z]{{2}} ?\d{{1,2}})?(?: at)? ?(\d{{1,2}}:\d{{2}}:\d{{2}})")
    d=t[t.task==task]
    for r in d.itertuples():
        for m in P.finditer(r.words):
            # the speaker must be claiming this as its own run
            pre=r.words[max(0,m.start()-70):m.start()]
            other=re.search(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\d{1,2}\b",pre)
            if other and not re.search(re.sub(r'(\D+)(\d+)',lambda g:g.group(1)+'0?'+g.group(2),r.cohort),other.group(0),re.I): continue
            rows.append((task,r.cohort,sec(m.group(1)),m.group(1),r.label,r.ts,re.sub(r'\s+',' ',r.words[max(0,m.start()-50):m.end()+45])))
            break
a=pd.DataFrame(rows,columns='task cohort s clock label ts txt'.split())
print('strict R1 statements',len(a),'cohort-tasks',a.groupby(['task','cohort']).ngroups)
out=[]
for (task,co),g in a.groupby(['task','cohort']):
    v=sorted(set(g.s))
    # circular gap > 5 minutes between R1 clocks cannot be one run
    far=max((min(abs(x-y),86400-abs(x-y)) for x in v for y in v),default=0)
    out.append(dict(task=task,cohort=co,n=len(g),distinct=len(v),far=far))
o=pd.DataFrame(out)
two=o[o.far>300]
print('cohort-tasks with 1+ strict R1 statement',len(o),'| with 2+ statements',int((o.n>=2).sum()))
print('two R1 clocks >5min apart:',len(two),'share of those with 2+ statements',round(len(two)/max((o.n>=2).sum(),1),3))
print('close R1 clocks (<=5min, likely same run or twin):',int(((o.far>0)&(o.far<=300)).sum()),'exact same clock repeated:',int(((o.n>=2)&(o.far==0)).sum()))
print(two.groupby('task').size().to_dict())
for r in two.itertuples():
    print(f"\n## {r.task} {r.cohort}")
    for x in a[(a.task==r.task)&(a.cohort==r.cohort)].sort_values('s').drop_duplicates('s').itertuples():
        print(f"   {x.clock} {x.label}: {x.txt[:125]}")
# same-run evidence: exact clock agreement across different names under the same tag
same=a.groupby(['task','cohort','s']).label.nunique();print('\nsame tag + same R1 clock posted under 2+ names:',int((same>=2).sum()),'of',int((a.groupby(["task","cohort","s"]).size()>=2).sum()),'repeated clocks')
# twins across tags: identical R1 clock under different tags should be rare if tags are real runs
x=a.groupby(['task','s']).cohort.nunique();print('identical R1 clock under 2+ different tags:',int((x>=2).sum()),'of',len(x))
pickle.dump(set(zip(two.task,two.cohort)),open('multirun.pkl','wb'))
