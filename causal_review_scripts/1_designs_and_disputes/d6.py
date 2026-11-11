import pickle,re,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore')
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
def show(task,pat,n=14,w=(120,150)):
    d=s[(s.task==task)&~s.is_repeat&s.words.str.contains(pat)]
    print(f"\n#### {task} /{pat}/ posts {len(d)} cohorts {d.cohort.nunique()}")
    seen=set()
    for r in d.itertuples():
        m=re.search(pat,r.words); sn=re.sub(r'\s+',' ',r.words[max(0,m.start()-w[0]):m.start()+w[1]])
        if sn[:50] in seen: continue
        seen.add(sn[:50]); print(f"[{r.ts:%d %H:%M}] {r.cohort or '-'}: {sn}")
        if len(seen)>=n: break
show('datausa-cashiers-bachelors',r'16,?905|16,?947')
show('datausa-poverty-state',r'\b18\.1\b|\b19\.1\b|\b18\.2\b',n=16)
show('datausa-poverty-county',r'\b23\.5\b',n=8)
print('\nACS vintage language poverty-state:',s[(s.task=='datausa-poverty-state')&s.words.str.contains(r'ACS ?[15]|1-?year|5-?year|vintage',case=False)].shape[0], s[s.task=='datausa-poverty-state'].cohort.nunique(), len(s[s.task=='datausa-poverty-state']))
