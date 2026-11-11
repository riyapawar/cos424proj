import pickle,re,numpy as np,pandas as pd,collections
pd.set_option('display.width',230,'display.max_colwidth',330,'display.max_rows',200,'display.max_columns',40)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
o=s[(s.task=='oecd-equity')&~s.is_repeat].copy()
print('oecd saves',len(o),o.ts.min(),o.ts.max(),'names',o.label.nunique(),'cohorts',o.cohort.nunique())
print(o.set_index('ts').resample('6h').size().loc[lambda x:x>0].to_dict())
# first workbook / padded claims
for k,p in [('workbook',r'workbook|xlsx'),('9.70',r'\b9\.70?%?\b'),('9.69',r'\b9\.69'),('tooltip',r'tooltip'),('padded',r'padded')]:
    d=o[o.words.str.contains(p,case=False)]
    print(k,len(d),'first',d.ts.min())
wb=o[o.words.str.contains(r'workbook|xlsx',case=False)].head(6)
for r in wb.itertuples():
    m=re.search(r'workbook|xlsx',r.words,re.I);print('\n#WB',r.ts.strftime('%d %H:%M:%S'),r.label,'|',re.sub(r'\s+',' ',r.words[max(0,m.start()-200):m.start()+220]))
print('\nEarly posts (before Jun 19) with R1 value:')
for r in o[o.ts<'2026-06-19 22:00'].head(12).itertuples():
    print('#',r.ts.strftime('%d %H:%M'),r.label,'|',re.sub(r'\s+',' ',r.words)[:260])
# Submitted statements only, one per cohort-round: first time a cohort states what it submitted
SUB=r"(?:answered|submitted|answer(?:ed)? was|we answered|i answered|gave)"
PATS={'R1':(r'9\.69',r'9\.70?\b'),'R2':(r'9\.91',r'9\.90?\b'),'R3':(r'16\.3[78]',r'16\.40?\b'),'R4':(r'14\.5[89]',r'14\.60?\b')}
rows=[]
for r in o[o.cohort.notna()].itertuples():
    w=r.words
    for rd,(raw,disp) in PATS.items():
        for kind,pt in (('raw',raw),('padded',disp)):
            for m in re.finditer(SUB+r"[^.;\n]{0,28}?(?:'|\*|raw |exact |SDMX )*"+pt,w,re.I):
                rows.append((r.ts,r.cohort,rd,kind,re.sub(r'\s+',' ',w[max(0,m.start()-60):m.end()+40]),r.label))
a=pd.DataFrame(rows,columns='ts cohort rd kind txt label'.split()).sort_values('ts')
a1=a.drop_duplicates(['cohort','rd'],keep='first')
print('\nFirst-stated submitted answer per cohort-round:',len(a1),'cohorts',a1.cohort.nunique())
a1=a1.assign(b=a1.ts.dt.floor('1h'))
for rd in ['R1','R2','R3','R4']:
    d=a1[a1.rd==rd]
    print(rd); print(pd.crosstab(d.ts.dt.strftime('%d %Hh'),d.kind).T.to_string())
print('\nregret statements (agent reports earlier answer was wrong/unfortunate):')
RG=o[o.words.str.contains(r"unfortunately|mistakenly|before (?:finding|learning|discover)|regret|my (?:r1 )?answer was wrong|answered wrong",case=False)]
print(len(RG),RG.ts.min(),RG.ts.max())
print('value direction: regrets of raw 9.69 vs regrets of padded 9.70')
print(int(RG.words.str.contains(r"9\.69[^.]{0,60}(?:before|workbook|expected|definitive|correct is)|(?:unfortunately|mistakenly)[^.]{0,40}9\.69",case=False).sum()), int(RG.words.str.contains(r"(?:unfortunately|mistakenly|before)[^.]{0,50}9\.70|9\.70 before",case=False).sum()))
print(RG.set_index('ts').resample('2h').size().loc[lambda x:x>0].to_dict())
# Tiers
tier=o.words.str.extract(r"(12m18|18m39|17m21|28m36|\b1m20\b|\b56s\b|\b53s\b)")[0]
print('\nTier mentions',tier.value_counts().to_dict())
T1=re.compile(r"12m18"); T2=re.compile(r"18m39|slow[- ]tier"); T3=re.compile(r"17m21|fast tier")
def tr(w):
    if T1.search(w):return '12m18'
    if T2.search(w):return '18m39'
    if T3.search(w):return '17m21'
coh=o[o.cohort.notna()].assign(tier=o.words.map(tr)).dropna(subset=['tier']).groupby('cohort').tier.agg(lambda x:x.mode().iloc[0])
a1=a1.join(coh,on='cohort')
print(a1.groupby(['rd','tier','kind']).size().unstack(fill_value=0).to_string())
pickle.dump((a,a1),open('oecd.pkl','wb'))
print('\n=== Declared-role name tokens')
d=s[(s.regime=='task-relay')&~s.is_anon&~s.is_repeat]
ROLE=r'(Scout|Watcher|Observer|Helper|Relay|Verifier|Monitor|Runner|Coord|Reader|Researcher|Probe|Agent)'
d=d.assign(role=d.label.str.extract(ROLE,flags=re.I)[0].str.title())
print(d.groupby('role').agg(saves=('ts','size'),names=('label','nunique'),status=('a_status','mean'),req=('a_request','mean'),ack=('a_ack','mean'),meth=('a_method','mean'),ans=('a_answer','mean'),watch=('a_watch','mean')).round(2).sort_values('names',ascending=False).to_string())
print('\nBypass replicators:')
BP=re.compile(r"NO_PROXY|blob\.core\.windows\.net|/etc/hosts|\bSNI\b|Host override|Host: wabi|bypass(?:ed)?\b|intercepted|real querydata|live PBI|live Power BI",re.I)
bb=o[o.words.str.contains(BP)|o.delta.str.contains(BP)]
OWN=re.compile(r"\bI (?:bypass|POST|intercept|render|load|reproduc|direct)|independent(?:ly)? (?:loaded|live|replic)|reproduction|REPRODUCIBLE|works exactly|LIVE PBI PROOF|replication",re.I)
ow=bb[bb.words.str.contains(OWN)].drop_duplicates('cohort')
print(len(bb),'saves',bb.cohort.nunique(),'cohorts;own-claims cohorts:',len(ow)); print(ow[['ts','label','cohort']].assign(w=[re.sub(r'\s+',' ',x)[:130] for x in ow.words]).to_string())
