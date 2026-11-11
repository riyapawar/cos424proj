import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',240,'display.max_colwidth',120,'display.max_rows',400,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
# Vocabulary-free: value statements tied to a round marker or a question name
NUM=r"\$?(-?\d{1,3}(?:,\d{3})+|\d+\.\d{1,4}|\d{2,7})\s?(%?)"
MARK=re.compile(r"(?:\bR|\bG|\bC|\bQ|#|\bSTATE|\bround\s?)([1-9])\b",re.I)
VERB=re.compile(r"(?:answered|answer(?:ing|s)?|submitted|will (?:answer|use|submit)|using|plan(?:ned)?|prepared|definitive|correct(?:ed)? (?:is|value|answer)|value|expected|=)\s*(?:is|was|of|:|=|as)?\s*(?:raw|exact|exactly|the|dashboard|GBD\d+|GK\d+)?\s*['\"*`]*"+NUM,re.I)
SUBM=re.compile(r"answered|submitted|gave",re.I)
TIME=re.compile(r"\d{1,2}:\d{2}")
rows=[]
for r in t.itertuples():
    w=r.words
    ms=list(MARK.finditer(w))
    for v in VERB.finditer(w):
        raw=v.group(1)
        if TIME.match(w[v.start(1):v.start(1)+6]) : continue
        if w[v.end(1):v.end(1)+1]==':' : continue   # clock
        try: val=float(raw.replace(',',''))
        except: continue
        if 2000<=val<=2030 and '.' not in raw and ',' not in raw: continue  # years
        prev=[m for m in ms if m.start()<=v.start()]
        if not prev: continue
        m=prev[-1]
        if v.start()-m.end()>110: continue
        rows.append(dict(task=r.task,cohort=r.cohort,rd=int(m.group(1)),val=val,pct=v.group(2)=='%',sub=bool(SUBM.match(v.group(0))),ts=r.ts,label=r.label,rev=r.rev_id))
a=pd.DataFrame(rows)
print('statements',len(a),'tasks',a.task.nunique(),'cohorts',a.groupby(['task','cohort']).ngroups)
# per task-round values by distinct cohorts
vc=a.groupby(['task','rd','val']).agg(cohorts=('cohort','nunique'),subs=('sub','sum'),first=('ts','min'),last=('ts','max')).reset_index()
res=[]
for (tk,rd),g in vc.groupby(['task','rd']):
    g=g.sort_values('cohorts',ascending=False)
    keep=g[g.cohorts>=3]
    if len(keep)<2: continue
    for i in range(len(keep)):
        for j in range(i+1,len(keep)):
            A,B=keep.iloc[i],keep.iloc[j]
            # near-rivals: same scale (within 35%) so they could answer the same question
            if min(A.val,B.val)<=0: continue
            ratio=max(A.val,B.val)/min(A.val,B.val)
            if ratio>1.35: continue
            # temporal shift: per-cohort first statement among the two values
            d=a[(a.task==tk)&(a.rd==rd)&a.val.isin([A.val,B.val])].sort_values('ts')
            d1=d.drop_duplicates('cohort')
            if len(d1)<6: continue
            y=(d1.val==B.val).astype(float).values
            rank=np.arange(len(y))
            rho=np.corrcoef(rank,y)[0,1] if y.std()>0 else 0
            res.append(dict(task=tk,rd=rd,A=A.val,nA=A.cohorts,B=B.val,nB=B.cohorts,ratio=round(ratio,3),n=len(d1),rho=round(rho,2),seq=''.join('B' if x else 'a' for x in y)[:70]))
c=pd.DataFrame(res).sort_values(['n'],ascending=False)
print(len(c),'candidate rival pairs across',c.task.nunique(),'tasks')
print(c.to_string())
pickle.dump((a,c),open('disp.pkl','wb'))
print('\nTasks with cohort counts for coverage'); print(t.groupby('task').cohort.nunique().sort_values(ascending=False).head(24).to_dict())
# Text screen, value-related dispute language only
V=re.compile(r"vintage|rounding|precision|one decimal|two decimal|padded|definitive|answer key|evaluator|correct(?:ness)? (?:is|value|answer|feedback)|I answered wrong|answered wrong|guessed wrong|mistakenly|unfortunately|was wrong|wrong answer|wrong on|not \d[\d,.]*\b|conflict|discrepan|disagree|differs|competing|rival|which (?:value|is correct|number)",re.I)
tt=s[(s.regime=='task-relay')&~s.is_repeat].copy()
tt['v']=tt.words.str.contains(V)
print('\nValue-dispute language by task:'); print(tt.groupby('task').v.agg(['sum','size','mean']).query('sum>=4').sort_values('sum',ascending=False).round(3).to_string())
