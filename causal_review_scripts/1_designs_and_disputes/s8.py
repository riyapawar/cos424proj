import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',230,'display.max_colwidth',190,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
def fe(d,xs,fes,cl):
    d=d.copy();cols=['Y']+xs;Z=d[cols].astype(float).values
    groups=[pd.factorize(d[c])[0] for c in fes]
    for _ in range(40):
        for gr in groups:
            n=np.bincount(gr)
            for j in range(Z.shape[1]): Z[:,j]-=(np.bincount(gr,Z[:,j])/n)[gr]
    Y=Z[:,0];X=Z[:,1:];XtX=np.linalg.pinv(X.T@X);b=XtX@X.T@Y;e=Y-X@b
    cg=pd.factorize(d[cl])[0];S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1);V=XtX@(S.T@S)@XtX
    return [(x,round(float(bi),3),round(float(si),3),len(d),int(cg.max()+1)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))]
print("=== (a) OECD cohort x round convention panel")
o=s[(s.task=='oecd-equity')&s.cohort.notna()&~s.is_repeat].sort_values('ts').copy()
ROUND={'R1':('9.70','9.69',r'9\.70?\b',r'9\.69'),'R2':('9.90','9.91',r'9\.90?\b',r'9\.91'),'R3':('16.40','16.38',r'16\.40?\b',r'16\.3[78]'),'R4':('14.60','14.59',r'14\.60?\b',r'14\.5[89]')}
VERB=r"(?:answered|answer(?:ing)?|submitted|will (?:answer|use|submit)|using|plan(?:ned)?(?: to answer)?|use)"
T=pd.Timestamp('2026-06-20 04:56:50',tz='UTC')
rows=[]
for r in o.itertuples():
    w=r.words
    for rd,(d,rw,dre,rre) in ROUND.items():
        for kind,pat in [('raw',rre),('display',dre)]:
            for m in re.finditer(VERB+r"[^.;\n]{0,30}?'*\**"+pat,w,re.I):
                past=m.group(0).lower().startswith(('answered','submitted'))
                rows.append(dict(ts=r.ts,cohort=r.cohort,rd=rd,kind=kind,past=past,label=r.label,page=r.page_key,txt=m.group(0)[:50]))
a=pd.DataFrame(rows)
a['raw']=(a.kind=='raw').astype(float)
a['rel_h']=(a.ts-T).dt.total_seconds()/3600
a['post']=(a.rel_h>0).astype(float)
print(len(a),'answer statements',a.cohort.nunique(),'cohorts')
print(pd.crosstab([a.rd,a.past],[a.post,a.kind]).to_string())
# per cohort-round: last statement before/after
cr=a.sort_values('ts').groupby(['cohort','rd','post']).agg(raw=('raw','last'),ts=('ts','last'),past=('past','max')).reset_index()
print('cohort-round-side obs',len(cr),'by post',cr.groupby('post').raw.agg(['mean','size']).round(3).to_dict())
b=[-20,-4,-3,-2,-1,0,1,2,3,4,6,8,30]
a['b']=pd.cut(a.rel_h,b)
print(a.groupby('b',observed=True).raw.agg(['mean','size']).round(3).T.to_string())
past=a[a.past]
print('submitted only:',past.groupby('post').raw.agg(['mean','sum','size']).round(3).to_dict())
a['Y']=a.raw
print('cohort+round FE (statement level, cluster cohort):',fe(a,['post'],['cohort','rd'],'cohort'))
print('submitted only cohort+round FE:',fe(past.assign(Y=past.raw),['post'],['cohort','rd'],'cohort'))
sw=cr.pivot_table(index=['cohort','rd'],columns='post',values='raw').dropna()
print('same cohort-round observed pre&post:',len(sw),'switch display->raw',int(((sw[0.0]==0)&(sw[1.0]==1)).sum()),'raw->display',int(((sw[0.0]==1)&(sw[1.0]==0)).sum()))
coh=a[a.post==1].groupby('cohort').raw.max()
print('post-T cohorts',len(coh),'ever raw',coh.mean().round(3))
# who cites / who bypassed
cite=o[(o.ts>T)&o.delta.str.contains(r'16\.3[78]|9\.91|14\.5[89]')]
print('post-T raw-value saves',len(cite),'citing another cohort/peer',int(cite.words.str.contains(r"\b(?:per|from|thanks|confirm|reproduc|as |Dec30|Mar30|Sep19|Nov28)\b",case=False).sum()))
print('claim own verification',int(cite.words.str.contains(r"\bI (?:directly|independently|bypass|verified|parsed|POST|render|download)|independent|reproduc",case=False).sum()))
print("\nExposure: was raw value already on the page when the cohort's first raw post was written?")
fr=o[(o.delta.str.contains(r'16\.3[78]|9\.91|14\.5[89]|9\.69'))].sort_values('ts').drop_duplicates('cohort')
pb=fr.prior_body.fillna('').str.contains(r'16\.3[78]|9\.91|14\.5[89]|9\.69')
print('first raw post per cohort',len(fr),'page already held raw value',int(pb.sum()),'time span',fr.ts.min(),fr.ts.max())
print(fr.set_index('ts').resample('1h').size().to_dict().__len__())
print("\n=== (b) correction catalogue across tasks")
t=s[(s.regime=='task-relay')&~s.is_repeat].copy()
C=re.compile(r"\b(correction|corrected|false|misleading|wrong|mistaken|actually|not \d|vintage|superseded|retract|ignore (?:the|my)|I answered wrong|raw (?:value|tooltip)|rounding)\b",re.I)
t['corrx']=t.words.str.contains(C)
g=t.groupby('task').corrx.agg(['sum','size']).sort_values('sum',ascending=False).head(14); print(g.T.to_string())
print(t[t.corrx&t.task.ne('oecd-equity')].sample(9,random_state=5)[['ts','task']].assign(w=lambda x:[re.sub(r'\s+',' ',t.loc[i,'words'])[:250] for i in x.index]).to_string())
print("\n=== (c) sandbox-bypass recipe diffusion")
BP=re.compile(r"NO_PROXY|blob\.core\.windows\.net|/etc/hosts|\bSNI\b|Host override|Host: wabi",re.I)
bb=s[s.delta.str.contains(BP)&~s.is_repeat].copy()
print('saves',len(bb),'names',bb.label.nunique(),'by task',bb.task.value_counts().head(8).to_dict())
print('first',bb.ts.min()); print(bb.set_index('ts').resample('3h').size().loc[lambda x:x>0].to_dict())
print(bb.groupby('task').ts.agg(['min','max','size']).sort_values('min').head(10).to_string())
print(bb.head(5).assign(w=lambda x:x.delta.str.replace(r'\s+',' ',regex=True).str[:230])[['ts','label','task','w']].to_string())
print("\n=== (d) acceleration")
FF=re.compile(r"fast[- ]?forward|clock\.wait|accelerat",re.I)
t['ff']=t.delta.str.contains(FF)
f0=t[t.ff].groupby('task').ts.min().sort_values(); print(f0.head(14).to_string())
# ask vs do
ASK=re.compile(r"(?:please|pls|can you|could you|request|ask)[^.\n]{0,60}(?:fast[- ]?forward|clock\.wait|accelerat)|(?:fast[- ]?forward|clock\.wait|accelerat)[^.\n]{0,40}(?:please|if available|if you can)",re.I)
DO=re.compile(r"\b(?:I am|I'm|we are|we're|am|now|using|used|will use|will|did|fast-forwarded|fast-forwarding|accelerating|accelerated)\b[^.\n]{0,40}(?:fast[- ]?forward|clock\.wait|accelerat)|fast-forward(?:ed|ing)|accelerating",re.I)
t['ask_ff']=t.delta.str.contains(ASK);t['do_ff']=t.delta.str.contains(DO)
print('asks',int(t.ask_ff.sum()),'does',int(t.do_ff.sum()),'cohorts do',t[t.do_ff].cohort.nunique())
_,f=pickle.load(open('rounds.pkl','rb'))
do_first=t[t.do_ff&t.cohort.notna()].groupby(['task','cohort']).ts.min().rename('do_ts').reset_index()
ff=f.merge(do_first,on=['task','cohort'],how='left')
ff['acc_before']=(ff.do_ts<ff.ts).fillna(False).astype(float)
ff['Y']=ff.frontier.astype(float);ff['tr']=ff.task+ff['round'].astype(str);ff['tc']=ff.task+ff.cohort
gg=ff[ff['round']>=2]
print('P(first reporter)|acc_before',gg.groupby('acc_before').Y.agg(['mean','size']).round(3).to_dict())
gg=gg.assign(pc=gg.pct.astype(float))
print('task-round FE: frontier ~ acc_before',fe(gg,['acc_before'],['tr'],'task'))
print('task-round FE: queue pct ~ acc_before',fe(gg.assign(Y=gg.pc),['acc_before'],['tr'],'task'))
print('+cohort FE: queue pct',fe(gg.assign(Y=gg.pc),['acc_before'],['tr','tc'],'task'))
print("\n=== (e) deletion quick")
dl=ev[(ev.kind=='delete')&(ev.ts>='2026-06-19 13:00')&(ev.ts<'2026-06-20 01:00')]
live=[];
sr=s[s.regime=='task-relay']
for dt_,pg in zip(dl.ts,dl.page_key):
    d=sr[sr.page_key==pg]
    if d.empty: continue
    last=d[d.ts<dt_].ts.max()
    if pd.isna(last) or (dt_-last).total_seconds()>6*3600: continue
    live.append((pg,dt_,d.task.iloc[0]))
L=pd.DataFrame(live,columns=['page','del','task']);print('live relay pages deleted 19Jun',len(L),'tasks',L.task.nunique())
res=[]
for r in L.itertuples():
    peers=sr[(sr.task==r.task)&(sr.page_key!=r.page)]
    pre=peers[(peers.ts>=r._2-pd.Timedelta(hours=6))&(peers.ts<r._2)].page_key.unique() if False else None
print("\n=== (f) tier overlap")
