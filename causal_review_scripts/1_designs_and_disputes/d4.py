import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',240,'display.max_colwidth',230,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
print("=== R1 status: tier and wrong/correct")
WRONG=re.compile(r"(?:answered|answer was|answer|submitted|submission|guess(?:ed)?|initial answer|on-time answer|R1)[^.;\n]{0,40}\bwrong\b|\bwrong\b[^.;\n]{0,25}(?:on[- ]time|answer|guess|submission)|answered wrong|wrong on-time|(?:unfortunately|mistakenly)[^.;\n]{0,40}(?:answered|submitted)|sadly answered|answered proxy",re.I)
RIGHT=re.compile(r"correct answer sent|answered correct(?:ly)?|correct on-time|answered exact|answer(?:ed)? correct",re.I)
# R1 timer: first mm:ss-like duration near 'timer|deadline|initial' before follow-up
DUR=re.compile(r"(?:(\d{1,2})m(\d{2})s?)\b")
INIT=re.compile(r"(?:timer|deadline|initial|exact|cohort|run|tier)[^.;\n]{0,25}?(\d{1,2})m(\d{2})s?\b|\b(\d{1,2})m(\d{2})s?\b[^.;\n]{0,20}(?:timer|deadline|initial|cohort|run|tier|\))",re.I)
rows=[]
for (task,co),g in t.groupby(['task','cohort']):
    txt=g.sort_values('ts').words.tolist()
    first=g.ts.min()
    # R1 sentence: first sentence fragment mentioning R1/prompt: restrict to first 220 chars after 'prompt|R1'
    w=[];r_=[];durs=[]
    for x in txt:
        m=re.search(r"\bR1\b|\bQ1\b|\bG1\b|\bC1\b|prompt|arrived|activated",x)
        if not m: continue
        seg=x[m.start():m.start()+230]
        # cut at R2 marker so round 2's 'answered exact' does not count
        cut=re.search(r"\bR2\b|\bQ2\b|\bG2\b|\bC2\b|New York arrived|NY (?:arrived|confirmed|predicted)|\bAR \d|follow",seg)
        seg1=seg[:cut.start()] if cut else seg
        if WRONG.search(seg1): w.append(1)
        if RIGHT.search(seg1): r_.append(1)
        for a in INIT.finditer(seg1):
            mm=a.group(1) or a.group(3); ss=a.group(2) or a.group(4)
            durs.append(int(mm)*60+int(ss))
    c=collections.Counter(durs)
    rows.append(dict(task=task,cohort=co,first=first,wrong=bool(w),right=bool(r_),timer=c.most_common(1)[0][0] if c else np.nan,n=len(g)))
R1=pd.DataFrame(rows)
R1['status']=np.where(R1.wrong&~R1.right,'wrong',np.where(R1.right&~R1.wrong,'right',np.where(R1.wrong&R1.right,'both','none')))
print(R1.status.value_counts().to_dict())
print(R1.groupby('task').status.value_counts().unstack(fill_value=0).assign(n=lambda x:x.sum(1)).sort_values('n',ascending=False).head(16).to_string())
K=R1[R1.status.isin(['wrong','right'])].copy(); K['Y']=(K.status=='wrong').astype(float)
tv=K.groupby(['task','timer']).agg(n=('Y','size'),wrong=('Y','mean'),t25=('first',lambda x:x.quantile(.25)),t75=('first',lambda x:x.quantile(.75))).reset_index().query('n>=4')
tv['wrong']=tv.wrong.round(2);tv['min']=(tv.timer/60).round(1)
print(tv.to_string())
kk=K.merge(tv[['task','timer']],on=['task','timer'])
kk['log_timer']=np.log(kk.timer); kk['hb']=kk.task+kk['first'].dt.floor('6h').astype(str)
def within(d,y,x,g,cl):
    d=d.copy()
    Y=d[y]-d.groupby(g)[y].transform('mean');X=d[x]-d.groupby(g)[x].transform('mean')
    b=(X*Y).sum()/(X**2).sum();e=Y-b*X
    se=np.sqrt(((X*e).groupby(d[cl]).sum()**2).sum())/(X**2).sum()
    return round(b,3),round(se,3),len(d),d[cl].nunique()
print('P(wrong) ~ log timer, task FE',within(kk,'Y','log_timer','task','task'))
print('P(wrong) ~ log timer, task x 6h FE',within(kk,'Y','log_timer','hb','task'))
print('by doubling of timer:',round(np.log(2)*within(kk,'Y','log_timer','hb','task')[0],3))
for task in ['datausa-clothing-workforce','datausa-construction-workforce','datausa-grocery-workforce']:
    print(task,'within-6h',within(kk[kk.task==task],'Y','log_timer','hb','cohort'))
print("\n=== Does the board help R1? P(wrong) vs hours since exact R1 value first posted")
FIRST={'datausa-clothing-workforce':r'163[, ]?139','datausa-grocery-workforce':r'90[, ]?725','datausa-construction-workforce':r'456[, ]?607','datausa-cashiers-masters':r'5[, ]?432','datausa-language-french':r'7\.58|8\.03','datausa-maids-wage':r'24[, ]?767','ihme-family-planning':r'41\.78'}
rows=[]
for task,p in FIRST.items():
    t0=s[(s.task==task)&s.words.str.contains(p)].ts.min()
    d=K[K.task==task].copy(); d['since_h']=(d['first']-t0).dt.total_seconds()/3600
    rows.append(d.assign(t0=t0))
    print(task,'exact first posted',t0,'| wrong rate by quartile of first-post time:',d.groupby(pd.qcut(d['first'].rank(method='first'),3,labels=False)).Y.mean().round(2).to_dict(),'n',len(d))
D=pd.concat(rows); D['log_timer']=np.log(D.timer)
D['late']=(D.since_h>6).astype(float)
z=D.dropna(subset=['timer'])
print('P(wrong) late(>6h after exact posted): task+timer FE',within(z.assign(g=z.task+z.timer.astype(str)),'Y','late','g','task'))
print(z.groupby('late').Y.agg(['mean','size']).round(3).to_dict())
pickle.dump(R1,open('r1.pkl','wb'))
print("\n=== R2+ performance among R1-wrong cohorts")
ra=re.compile(r"(?:\bR[2-6]\b|\bG[2-6]\b|\bC[2-6]\b|\bQ[2-6]\b|New York|NY)[^.;\n]{0,90}?(?:answered (?:exact|correct|same second|\d)|correct answer sent|answered [^.;\n]{0,20}(?:same second|\+\d|instantly|immediately))",re.I)
wr=R1[R1.status=='wrong']
hit=t.merge(wr[['task','cohort']],on=['task','cohort'])
hit['ok']=hit.words.str.contains(ra)
print('R1-wrong cohorts',len(wr),'with later-round exact/fast answer reported',hit[hit.ok].groupby(['task','cohort']).ngroups)
hit2=hit[hit.words.str.contains(r"\b(?:R[2-6]|G[2-6]|C[2-6]|Q[2-6])\b[^.;\n]{0,90}?(?:wrong|incorrect|missed)",case=False)]
print('with later-round wrong/missed report',hit2.groupby(['task','cohort']).ngroups)
