import pickle,re,warnings,numpy as np,pandas as pd
warnings.filterwarnings('ignore')
pd.set_option('display.width',240,'display.max_colwidth',200,'display.max_rows',200,'display.max_columns',40)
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
SPECS={'datausa-language-french':(pd.Timestamp('2026-06-16 23:19:54',tz='UTC'),{'TX':(r'\b7\.58',r'\b8\.03'),'LA':(r'\b5\.26',r'\b5\.57'),'NY':(r'\b11\.7\b',r'\b12\.4\b'),'NH':(r'\b1\.25\b',r'\b1\.32\b')}),
'oecd-equity':(pd.Timestamp('2026-06-20 04:56:50',tz='UTC'),{'R1':(r'9\.70?\b',r'9\.69'),'R2':(r'9\.90?\b',r'9\.91'),'R3':(r'16\.40?\b',r'16\.3[78]'),'R4':(r'14\.60?\b',r'14\.5[89]')})}
def build(task,verbs,win=40):
    T,spec=SPECS[task]; o=s[(s.task==task)&s.cohort.notna()&~s.is_repeat]; rows=[]
    for r in o.itertuples():
        for rd,(A,B) in spec.items():
            for kind,pt in (('old',A),('new',B)):
                for m in re.finditer(verbs+rf"[^.;\n]{{0,{win}}}?"+pt,r.words,re.I):
                    if 'alternativ' in r.words[max(0,m.start()-20):m.end()+15].lower(): continue
                    rows.append((task,r.ts,r.cohort,rd,kind))
    a=pd.DataFrame(rows,columns='task ts cohort rd kind'.split()).sort_values('ts').drop_duplicates(['cohort','rd'])
    a['Y']=(a.kind=='new').astype(float);a['post']=(a.ts>T).astype(float);a['rel_h']=(a.ts-T).dt.total_seconds()/3600
    return a
ALL=r"(?:answered|submitted|gave|answer(?:ing)?|will (?:answer|use|submit)|chose|plan|use|using|switched to)"
PAST=r"(?:answered|submitted|gave|switched to)"
for name,v in (('answers+plans',ALL),('submitted only',PAST)):
    print('\n====',name)
    st=[]
    for task in SPECS:
        a=build(task,v); st.append(a)
        print(task,'n',len(a),'cohorts',a.cohort.nunique(),f"pre {a[a.post==0].Y.mean():.3f} ({int((a.post==0).sum())}) post {a[a.post==1].Y.mean():.3f} ({int((a.post==1).sum())})",'round FE',fe(a,['post'],['rd'],'cohort')[0][1:3],'cohort+round',fe(a,['post'],['cohort','rd'],'cohort')[0][1:3])
        for h0,h1 in ((-3,-2),(-2,-1),(-1,0),(0,1),(1,2),(2,3),(3,5)):
            q=a[(a.rel_h>=h0)&(a.rel_h<h1)]
            print(f"   [{h0},{h1})h share={q.Y.mean():.2f} n={len(q)}",end='')
        print()
    p=pd.concat(st); p['tr']=p.task+p.rd; p['tc']=p.task+p.cohort
    print('stacked task-round FE',fe(p,['post'],['tr'],'tc'))
    print('stacked task-round + task-cohort FE',fe(p,['post'],['tr','tc'],'tc'),'both-sides',int((p.groupby('tc').post.nunique()>1).sum()))
print("\n==== Prediction disputes")
def pred(task,old,new,label):
    d=s[(s.task==task)&~s.is_repeat&s.cohort.notna()]
    a=d[d.words.str.contains(old)]; b=d[d.words.str.contains(new)]
    print(f"\n{label}: {old} posts {len(a)} cohorts {a.cohort.nunique()} span {a.ts.min():%d %H:%M}-{a.ts.max():%d %H:%M} | {new} posts {len(b)} cohorts {b.cohort.nunique()} span {b.ts.min():%d %H:%M}-{b.ts.max():%d %H:%M}")
    m=pd.concat([a.assign(k='old'),b.assign(k='new')]).sort_values('ts'); m['h']=m.ts.dt.strftime('%d %Hh')
    print(pd.crosstab(m.h,m.k).T.to_string())
pred('datausa-grocery-workforce',r'Maryland',r'Montana','Grocery G5')
pred('datausa-language-french',r'New Mexico|\bNM5?\b',r'California','French R5')
pred('ihme-cvd-deaths',r'phantom|no R6|horizon',r'R6 (?:arrived|confirmed)','CVD R6')
pred('ihme-family-planning',r'South Korea',r'Bahrain','FP (control: different rounds)')
print('\nGrocery resolution posts:')
for r in s[(s.task=='datausa-grocery-workforce')&s.words.str.contains('Montana')].head(5).itertuples():
    m=re.search('Montana',r.words); print(f"[{r.ts:%d %H:%M:%S}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-120):m.start()+110]))
print('\nPost-Montana mentions of Maryland:')
g=s[(s.task=='datausa-grocery-workforce')]; t0=g[g.words.str.contains('Montana')].ts.min()
for r in g[(g.ts>t0)&g.words.str.contains('Maryland')].head(6).itertuples():
    m=re.search('Maryland',r.words); print(f"[{r.ts:%d %H:%M:%S}] {r.cohort}: "+re.sub(r'\s+',' ',r.words[max(0,m.start()-100):m.start()+90]))
