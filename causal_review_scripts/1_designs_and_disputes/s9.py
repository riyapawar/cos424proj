import pickle,re,numpy as np,pandas as pd
pd.set_option('display.width',230,'display.max_colwidth',600,'display.max_rows',100)
s,rev,ev,pages,labels=pickle.load(open("saves.pkl","rb")); s=s.sort_values('ts')
o=s[(s.task=='oecd-equity')]
RAW=r'16\.3[78]|\b9\.91\b|14\.5[89]|\b9\.69\b'
x=o[o.words.str.contains(RAW)&(o.ts<'2026-06-20 05:40')]
print(len(x))
for r in x.itertuples():
    m=re.search(RAW,r.words); a=max(0,m.start()-170)
    print('\n##',r.ts.strftime('%d %H:%M:%S'),r.label,'|',r.page,'| cohort',r.cohort,'|',re.sub(r'\s+',' ',r.words[a:m.start()+200]))
