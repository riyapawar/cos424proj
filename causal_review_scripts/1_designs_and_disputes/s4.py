import pickle,re,numpy as np,pandas as pd,collections
from urllib.parse import urlparse
pd.set_option('display.width',220,'display.max_colwidth',120,'display.max_rows',300,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb"))
s=s.sort_values('ts').reset_index(drop=True)
b=pickle.load(open('base.pkl','rb'))
print("=== READ RACE: seen vs unseen")
URL=re.compile(r"https?://([^/\s\]\|'\"<>%]+)")
def hosts(t): return set(h.lower() for h in URL.findall(str(t)))
rv=rev.set_index('rev_id')
bypage={k:g.sort_values('rev').reset_index(drop=True) for k,g in rev.groupby('page_key')}
sl=s.set_index('rev_id')
later=s[~s.is_anon].groupby('label')
rows=[]
st=b[b.stale&b.othername&(b.lab!='(anon)')]
for r in st.itertuples():
    g=bypage[r.page_key]; i=r.i
    if i<2: continue
    def newlines(k):
        a=set(x.strip() for x in str(g.text[k]).split('\n')); c=set(x.strip() for x in str(g.text[k-1]).split('\n')) if k>0 else set()
        return '\n'.join(a-c)
    unseen=hosts(newlines(i-1)); 
    seen=hosts(g.text[i-2])
    me=later.get_group(r.lab) if r.lab in later.groups else None
    if me is None: continue
    past=hosts('\n'.join(me[me.ts<r.ts].delta)); fut=me[me.ts>=r.ts]
    futh=hosts('\n'.join(fut.delta))
    now=hosts(r.delta)
    for h,kind in [(h,'seen') for h in seen-unseen-past]+[(h,'unseen') for h in unseen-seen-past]:
        if 'wikiservice' in h: continue
        rows.append(dict(rev=r.rev_id,regime=r.regime,dt=r.dt,host=h,kind=kind,now=h in now,fut=h in futh))
d=pd.DataFrame(rows)
print('rows',len(d),'saves',d.rev.nunique()); print(d.groupby('kind')[['now','fut']].agg(['mean','sum','size']).round(3))
print('dt<=120s:'); print(d[d.dt<=120].groupby('kind')[['now','fut']].agg(['mean','sum','size']).round(3))
# within-save paired
pv=d.groupby(['rev','kind']).fut.mean().unstack().dropna()
print('paired saves with both',len(pv),'mean seen-unseen',round((pv.seen-pv.unseen).mean(),3),'se',round((pv.seen-pv.unseen).std()/np.sqrt(len(pv)),3))
d['seen']=d.kind.eq('seen')
print("\n=== GATEWAY: page-state exposure vs sibling placebo in burst")
GW=["jqp.vercel.app","md.succ.ai","markdown.new","allorigins.hexlet.app","r.jina.ai","pure.md","cors.bwa.workers.dev","webcrawlerapi.com","md.dhr.wtf","proxymule.com","corsmirror.com","vanderbi.lt"]
a=s[~s.is_anon&(s.ts>='2026-06-16')&(s.ts<'2026-06-19')].reset_index(drop=True)
prior_body=a.prior_body.fillna('')
tm=a.ts.astype('int64').values//10**9
a['bin']=a.ts.dt.floor('10min').astype(str)
rng=np.random.default_rng(0)
# sibling: save on another page within +-120s
idx=np.arange(len(a))
sib=[]
pk=a.page_key.values
lo=np.searchsorted(tm,tm-120); hi=np.searchsorted(tm,tm+1)
for i in idx:
    c=np.arange(lo[i],hi[i]); c=c[(pk[c]!=pk[i])]
    sib.append(rng.choice(c) if len(c) else -1)
sib=np.array(sib)
# next-other-name save on same page
nxt_delta=a.groupby('page_key').delta.shift(-1).fillna('')
frames=[]
for g in GW:
    used=a.delta.str.contains(g,regex=False).values
    state=prior_body.str.contains(g,regex=False).values
    cu=pd.Series(used.astype(int)).groupby(a.label.values).cumsum().values-used.astype(int)
    # also earlier in whole export
    fu=s[s.delta.str.contains(g,regex=False)&~s.is_anon].groupby('label').ts.min()
    atr=(a.label.map(fu).isna()|(a.label.map(fu)>=a.ts)).values
    keep=np.where(atr&(sib>=0))[0]
    sib_state=np.where(sib>=0,prior_body.values[sib],'')
    sib_has=pd.Series(sib_state).str.contains(g,regex=False).values
    nd=nxt_delta.str.contains(g,regex=False).values
    frames.append(pd.DataFrame(dict(g=g,y=used[keep].astype(float),state=state[keep].astype(float),sib=sib_has[keep].astype(float),nxt=nd[keep].astype(float),kept=a.had_prior_text.values[keep].astype(float),page=pk[keep],bin=a['bin'].values[keep],reg=a.regime.values[keep],lab=a.label.values[keep])))
p=pd.concat(frames,ignore_index=True)
print(len(p),p.y.sum())
print(p.groupby('reg')[['y','state','sib','nxt']].mean().round(3))
def fe(d,xs,fes,cl='page'):
    d=d.copy(); cols=['y']+xs
    Z=d[cols].astype(float).values
    groups=[pd.factorize(d[c])[0] for c in fes]
    for _ in range(30):
        for gr in groups:
            n=np.bincount(gr); 
            for j in range(Z.shape[1]):
                Z[:,j]-=(np.bincount(gr,Z[:,j])/n)[gr]
    Y=Z[:,0];X=Z[:,1:]
    XtX=np.linalg.inv(X.T@X); b=XtX@X.T@Y; e=Y-X@b
    cg=pd.factorize(d[cl])[0]; M=np.zeros((X.shape[1],X.shape[1]))
    S=np.stack([np.bincount(cg,X[:,j]*e) for j in range(X.shape[1])],1); M=S.T@S
    V=XtX@M@XtX
    return {x:(round(bi,4),round(si,4)) for x,bi,si in zip(xs,b,np.sqrt(np.diag(V)))}
p['gb']=p.g+p.bin; p['pb']=p.page+p.bin; p['gp']=p.g+p.page
for name,dd in [('sec-burst',p[p.reg=='sec-burst']),('non-burst',p[p.reg!='sec-burst'])]:
    print(name,len(dd),int(dd.y.sum()))
    print('  gxbin FE:',fe(dd,['state','sib','nxt'],['gb']))
    print('  gxbin + page FE:',fe(dd,['state','sib','nxt'],['gb','page']))
    print('  gxbin + gxpage FE (within-g-page timing):',fe(dd,['state','sib'],['gb','gp']))
    k=dd[dd.kept==1]
    print('  read-proved subset gxbin+page:',len(k),fe(k,['state','sib','nxt'],['gb','page']))
print("\n=== DELETION")
dl=ev[ev.kind=='delete'].copy(); dl=dl[(dl.ts>='2026-06-18')&(dl.ts<'2026-06-22 10:00')]
sv=s.groupby('page_key').agg(fam=('family','first'),reg=('regime',lambda x:x.mode().iloc[0]),task=('task',lambda x:x.mode().iloc[0]))
dl=dl.join(sv,on='page_key')
# last save before deletion
sa=s[['page_key','ts']].sort_values('ts')
dl=dl.sort_values('ts')
m=pd.merge_asof(dl,sa.rename(columns={'ts':'last'}).assign(last2=lambda x:x['last']),left_on='ts',right_on='last',by='page_key',direction='backward')
m['idle_h']=(m.ts-m['last']).dt.total_seconds()/3600
m['live']=m.idle_h<6
m['sw']=(m.ts.diff().dt.total_seconds()/60>60).cumsum()
tab=m.groupby('sw').agg(start=('ts','min'),n=('ts','size'),held=('page_held','sum'),live=('live','sum'),relay_live=('reg',lambda x:0))
tab['relay_live']=m[m.live&m.reg.eq('task-relay')].groupby('sw').size()
tab['first']=m.groupby('sw').page.apply(lambda x:''.join(sorted(set(str(p)[0].upper() for p in x)))[:30])
print(tab.fillna(0))
print('live deleted by regime',m[m.live].reg.value_counts().to_dict())
rl=m[m.live&m.reg.eq('task-relay')]
print('task families hit',rl.task.nunique(), rl.task.value_counts().head(12).to_dict())
# letter order of sweep by minute for sweep 2 & 3 & 4
for sw in m.sw.unique():
    d=m[m.sw==sw]
    if len(d)<60: continue
    print(sw,d.ts.min(),'letters in time order:',''.join(str(p)[0].upper() for p in d.page)[:150])
