import pickle,re,sys,numpy as np,pandas as pd
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
V=re.compile(r"vintage|rounding|precision|one decimal|two decimal|padded|definitive|answer key|evaluator|correct(?:ness)? (?:is|value|answer)|answered wrong|guessed wrong|mistakenly|unfortunately|was wrong|wrong answer|wrong on|conflict|discrepan|disagree|differs|competing|which (?:value|is correct|number)",re.I)
tasks=sys.argv[1].split(',')
for task in tasks:
    d=s[(s.task==task)&~s.is_repeat&s.words.str.contains(V)]
    print(f"\n######## {task}: {len(d)} posts")
    seen=set()
    for r in d.itertuples():
        m=V.search(r.words); snip=re.sub(r'\s+',' ',r.words[max(0,m.start()-130):m.start()+170])
        key=snip[:60]
        if key in seen: continue
        seen.add(key)
        print(f"[{r.ts:%d %H:%M}] {r.cohort or '-'}: {snip}")
