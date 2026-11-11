import pickle,re,warnings,numpy as np,pandas as pd,collections
warnings.filterwarnings('ignore')
from scipy.stats import fisher_exact,spearmanr
pd.set_option('display.width',240,'display.max_colwidth',200,'display.max_rows',400,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
def fe(d,xs,fes,cl):
    d=d.copy();cols=['Y']+xs;Z=d[cols].astype(float).values
    groups=[pd.factorize(d[c])[0] for c in fes]
    for _ in range(60):
        for gr in groups:
            n=np.bincount(gr)
            for j in range(Z.shape[1]): Z[:,j]-=(np.bincount(gr,Z[:,j])/n)[gr]
    Y=Z[:,0];X=Z[:,1:];XtX=np.linalg.pinv(X.T@X);b=XtX@X.T@Y;e=Y-X@b
    cg=pd.factorize(d[cl])[0];S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1);V=XtX@(S.T@S)@XtX
    return [(x,round(float(bi),3),round(float(si),3),len(d),int(cg.max()+1)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))]
print("=== A. Name-agnostic rival screen; OECD and French are positive controls")
TOK=re.compile(r"(?<![\d:.,/])(\d{1,3}(?:,\d{3})+|\d+\.\d{1,3})(?![\d:]|\.\d)")
t=s[(s.regime=='task-relay')&s.cohort.notna()&~s.is_repeat].copy()
rows=[]
for r in t.itertuples():
    seen=set()
    for m in TOK.finditer(r.words):
        v=float(m.group(1).replace(',',''))
        if v in seen or v==0: continue
        seen.add(v); rows.append((r.task,r.cohort,v,r.ts))
K=pd.DataFrame(rows,columns='task cohort v ts'.split())
out=[]
for task,g in K.groupby('task'):
    vc=g.groupby('v').cohort.nunique(); keep=vc[vc>=3]
    if len(keep)<2: continue
    vals=np.sort(keep.index.values)
    F=g.sort_values('ts').groupby('v').ts.agg(['min','median','max'])
    for i,a in enumerate(vals):
        for b in vals[i+1:]:
            if b/a>1.12: break
            if len(str(a))==0: continue
            # how often do both occur in one post? rivals discussed together + temporal separation of medians
            ca=set(g[g.v==a].cohort);cb=set(g[g.v==b].cohort)
            sep=abs((F.loc[a,'median']-F.loc[b,'median']).total_seconds())/3600
            out.append(dict(task=task,a=a,na=len(ca),b=b,nb=len(cb),both=len(ca&cb),ratio=round(b/a,3),sep_h=round(sep,1),a_med=F.loc[a,'median'].strftime('%d %H:%M'),b_med=F.loc[b,'median'].strftime('%d %H:%M')))
c=pd.DataFrame(out)
c=c[(c.sep_h>=1)]
print(len(c),'pairs in',c.task.nunique(),'tasks; ranked by min(na,nb)')
c['m']=c[['na','nb']].min(axis=1)
print(c.sort_values(['m','sep_h'],ascending=False).head(45).drop(columns='m').to_string())
print("\n=== B. French with the actual resolution post")
SUB=r"(?:answered|submitted|gave|answer(?:ing)?|will (?:answer|use|submit)|chose|plan|use|using|switched to)"
fr={'TX':(r'\b7\.58',r'\b8\.03'),'LA':(r'\b5\.26',r'\b5\.57'),'NY':(r'\b11\.7\b',r'\b12\.4\b'),'NH':(r'\b1\.25\b',r'\b1\.32\b')}
o=s[(s.task=='datausa-language-french')&s.cohort.notna()&~s.is_repeat]
T=pd.Timestamp('2026-06-16 23:19:54',tz='UTC')
for win in (32,60):
    rows=[]
    for r in o.itertuples():
        for rd,(A,B) in fr.items():
            for kind,pt in (('national',A),('rowsum',B)):
                for m in re.finditer(SUB+rf"[^.;\n]{{0,{win}}}?"+pt,r.words,re.I):
                    # skip 'alternatives' clauses that list both without choosing
                    ctx=r.words[max(0,m.start()-20):m.end()+15].lower()
                    if 'alternativ' in ctx: continue
                    rows.append((r.ts,r.cohort,rd,kind))
    a=pd.DataFrame(rows,columns='ts cohort rd kind'.split()).sort_values('ts')
    a1=a.drop_duplicates(['cohort','rd'],keep='first').copy();a1['Y']=(a1.kind=='rowsum').astype(float);a1['post']=(a1.ts>T).astype(float)
    print(f"\nwindow {win}: first-stated {len(a1)} cohorts {a1.cohort.nunique()} | rowsum share pre {a1[a1.post==0].Y.mean():.3f} (n={int((a1.post==0).sum())}) post {a1[a1.post==1].Y.mean():.3f} (n={int((a1.post==1).sum())})")
    print(a1.groupby(['rd','post']).Y.agg(['mean','size']).round(2).unstack().to_string())
    print(pd.crosstab(a1.ts.dt.strftime('%d %Hh'),a1.kind).T.to_string())
    print('round FE',fe(a1,['post'],['rd'],'cohort'))
    print('cohort+round FE',fe(a1,['post'],['cohort','rd'],'cohort'),'both-sides',int((a1.groupby('cohort').post.nunique()>1).sum()))
    pp=a1[a1.post==0]
    for c0 in ['2026-06-16 21:30','2026-06-16 22:30']:
        q=pp.assign(p=(pp.ts>pd.Timestamp(c0,tz='UTC')).astype(float))
        print(' placebo',c0,fe(q,['p'],['rd'],'cohort'))
    sw=a.assign(post=a.ts>T).sort_values('ts').groupby(['cohort','rd','post']).kind.last().unstack().dropna()
    print(' same cohort-round switches: national->rowsum',int(((sw[False]=='national')&(sw[True]=='rowsum')).sum()),'rowsum->national',int(((sw[False]=='rowsum')&(sw[True]=='national')).sum()))
print("\nEarly flip: before the national argument at 20:55")
for r in o[(o.ts<'2026-06-16 21:45')&o.words.str.contains(r'7\.58|8\.03|5\.26|5\.57')].itertuples():
    m=re.search(r'7\.58|8\.03|5\.26|5\.57',r.words); print(f"[{r.ts:%H:%M:%S}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-80):m.start()+70]))
print("\n=== C. CO2 cohort counts")
c2=s[(s.task=='oecd-regional-co2')&~s.is_repeat]
print('393.5 cohorts',c2[c2.words.str.contains(r'393\.5\b')].cohort.nunique(),'393.46 cohorts',c2[c2.words.str.contains(r'393\.46')].cohort.nunique())
print("\n=== D. R1 tier and stated R1 result (clause-level)")
TIERS={'datausa-clothing-workforce':['2m56','9m17','12m24'],'datausa-construction-workforce':['6m40','10m','14m51'],'datausa-cashiers-masters':['15m44','4m15','3m'],'datausa-grocery-workforce':['2m19','9m19'],'ihme-family-planning':['5m59','10m45','19m11'],'datausa-maids-wage':['5m18','18m04']}
W=re.compile(r"wrong|mistaken|unfortunately|sadly|incorrect|guess",re.I)
Rg=re.compile(r"correct answer sent|answered correct|correct on-time|answer correct|Correct answer \d",re.I)
out=[]
for task,ts in TIERS.items():
    g=s[(s.task==task)&s.cohort.notna()&~s.is_repeat]
    for co,d in g.groupby('cohort'):
        txt=' || '.join(d.sort_values('ts').words)
        hit=[k for k in ts if re.search(r"(?<![\dm])"+k+r"(?:s|in)?\b",txt)]
        if not hit: continue
        tier=max(hit,key=lambda k:len(re.findall(r"(?<![\dm])"+k,txt)))
        wrong=right=False
        for x in d.sort_values('ts').words:
            # clause from first task marker to the second round marker
            m=re.search(r"prompt|\bR1\b|\bQ1\b|arrived|activated",x)
            if not m: continue
            seg=x[m.start():m.start()+170]
            cut=re.search(r"\bR2\b|\bQ2\b|\bG2\b|New York (?:arrived|confirmed)|\bNY (?:arrived|confirmed)|Arkansas (?:arrived|confirmed)|California (?:arrived|prompt \d)",seg[12:])
            if cut: seg=seg[:cut.start()+12]
            wrong|=bool(W.search(seg)); right|=bool(Rg.search(seg))
            if wrong or right: break
        out.append((task,co,tier,'wrong' if wrong else ('right' if right else 'none'),d.ts.min()))
T1=pd.DataFrame(out,columns='task cohort tier st first'.split())
tab=T1.groupby(['task','tier']).st.value_counts().unstack(fill_value=0)
for k in ['wrong','right','none']:
    if k not in tab: tab[k]=0
tab['first_q25']=T1.groupby(['task','tier'])['first'].quantile(.25).dt.strftime('%d %H:%M');tab['first_q75']=T1.groupby(['task','tier'])['first'].quantile(.75).dt.strftime('%d %H:%M')
print(tab[['wrong','right','none','first_q25','first_q75']].to_string())
cl=T1[(T1.task=='datausa-clothing-workforce')&T1.st.isin(['wrong','right'])]
ta=pd.crosstab(cl.tier=='2m56',cl.st); print(ta); print('Fisher 2m56 vs longer',fisher_exact(ta.values))
cl=cl.assign(Y=(cl.st=='wrong').astype(float),h=cl['first'].dt.floor('6h').astype(str),short=(cl.tier=='2m56').astype(float))
print('clothing LPM wrong~2m56 with 6h FE',fe(cl,['short'],['h'],'cohort'))
print('stated rate: share of tiered cohorts stating R1 result',round((T1.st!='none').mean(),3),'n',len(T1))
print("\n=== E. Wrong R1 persisting after exact value is public")
FIRST={'datausa-clothing-workforce':r'163[, ]?139','datausa-grocery-workforce':r'90[, ]?725','datausa-construction-workforce':r'456[, ]?607','datausa-cashiers-masters':r'5[, ]?432','ihme-family-planning':r'41\.78'}
for task,p in FIRST.items():
    t0=s[(s.task==task)&s.words.str.contains(p)].ts.min()
    d=T1[(T1.task==task)&T1.st.isin(['wrong','right'])]
    late=d[d['first']>t0+pd.Timedelta(hours=2)]
    print(task,'exact posted',t0.strftime('%d %H:%M'),'| cohorts first seen >2h later:',len(late),'wrong',int((late.st=='wrong').sum()))
pat=s[(s.regime=='task-relay')&s.words.str.contains(r"(?:wrong|guess)[^.;\n]{0,40}before[^.;\n]{0,40}(?:discover|finding|found|board|wiki|page|proxy|sequence|source|OWID|API|breakthrough)",case=False)]
print('posts saying wrong BEFORE discovering board/source:',len(pat),'cohorts',pat.cohort.nunique(),'tasks',pat.task.nunique())
print(pat.task.value_counts().head(8).to_dict())
