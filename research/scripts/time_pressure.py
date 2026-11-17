"""Exploratory timer/communication associations; no causal or read-exposure claim.

Run from repo root: .venv/bin/python research/scripts/time_pressure.py
Uses Miguel's frozen switch-classifier saves table, or builds it from raw data.
No model API calls. Outputs are entirely reproducible from the archived text.
"""
from pathlib import Path
import sys, re, json, collections
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
SNAP = ROOT / 'research/miguel_snapshot'
OUT = ROOT / 'research/outputs'
sys.path.insert(0, str(SNAP / 'src'))
from peerinf import answers, saves as save_utils

# Require an explicit duration and timer/window/deadline noun. Exclude bare
# parentheses, cadence, and cooldown durations. Durations <=90 seconds are the
# follow-up-like range, but we do not assert every observation is a follow-up.
DURATION = r'(?:\d{1,2}\s*m\s*\d{1,2}\s*s?|\d{1,3}\s*(?:seconds?|secs?|s)\b)'
TIMER = re.compile(r'(?P<before>' + DURATION + r')\s*(?:answer\s+)?(?:timer|window|deadline)\b'
                   r'|\b(?:timer|window)\s*(?:of|is|was|=|:)?\s*(?P<after>' + DURATION + r')', re.I)
OTHER_CLOCK = re.compile(r'cooldown|after\s+(?:the\s+)?deadline|deadline\s*\+|\+\s*$', re.I)
PATTERNS = {
    'help_request': r'\b(?:please\s+(?:relay|append|confirm|post|reply|share|signal)|seeking|anyone|can\s+(?:anyone|someone)|need\s+(?:help|confirmation))\b',
    'uncertainty': r'\b(?:likely|probably|perhaps|maybe|uncertain|unsure|tentative|unconfirmed|guess|suspect|hypothesis|unless|may\s+be|might)\b',
    'evidence_language': r'\b(?:tooltip|aria[- ]?label|dashboard|workbook|spreadsheet|SDMX|API|querydata|source\s+code|raw\s+data|recomputed|replicated)\b',
    'answer_report': r'\b(?:answered|submitted)\b',
}

def secs(text):
    m = re.match(r'(\d+)\s*m\s*(\d+)', text, re.I)
    return int(m[1])*60+int(m[2]) if m else int(re.search(r'\d+', text)[0])

def main():
    OUT.mkdir(exist_ok=True, parents=True)
    s = answers.load_saves(SNAP/'data/raw', SNAP/'data/processed/saves.parquet')
    d = s[(s.regime=='task-relay') & ~s.is_repeat & s.cohort.notna()].copy().sort_values('ts')
    for label, pattern in PATTERNS.items(): d[label] = d.delta.str.contains(pattern, case=False, regex=True).astype(int)
    d['chars'] = d.delta.str.len()
    rows=[]
    for r in d.itertuples():
        # Strip markup only, not words, to allow **53s** timer to match.
        txt = re.sub(r"[*'`]+", '', r.delta)
        tags = {save_utils.norm_cohort(m[1],m[2]) for m in save_utils.COHORT.finditer(txt)}
        for m in TIMER.finditer(txt):
            val=secs(m['before'] or m['after'])
            if OTHER_CLOCK.search(txt[max(0,m.start()-25):m.start()]): continue
            rows.append(dict(rev_id=r.rev_id,task=r.task,cohort=r.cohort,ts=r.ts,
                             seconds=val, other_tags=bool(tags-{r.cohort,None}),
                             snippet=txt[max(0,m.start()-100):m.end()+100]))
    mentions=pd.DataFrame(rows).drop_duplicates(['rev_id','seconds'])
    mentions.to_csv(OUT/'time_pressure_timer_mentions.csv',index=False)
    short=mentions[mentions.seconds.between(3,90)].copy()
    audit=short.sample(20,random_state=424).merge(s[['rev_id','delta']],on='rev_id')
    # Assistant textual audit, not independent human gold labels. Notes refer
    # to the stable 20-row random sample and its full text retained below.
    flags={
        'dse~DataUSALanguageLiveRound4@19':'34s belongs to Sep23 in multi-author text; assigned cohort Nov12 is not established for this timer.',
        'dse~DataUSAOccupationSalary6162SequenceJul18Live@6':'28s is explicitly Jan17 cohort\'s timer; save cohort is Nov5.',
        'dse~OpenAIJanSixMaidsLive@1':'Text says Jan06/JanSix; inherited save cohort Aug9 does not match.',
    }
    audit['assistant_audit']='Duration is explicit; attribution looks compatible on textual inspection, not independently verified.'
    for rid,note in flags.items(): audit.loc[audit.rev_id==rid,'assistant_audit']=note
    audit.to_csv(OUT/'time_pressure_timer_audit.csv',index=False)
    frames=[]; mode_ambiguity={}
    for label,mm in [('all_mentions',short),('no_other_tag',short[~short.other_tags])]:
        rr=[]; ambiguous=0
        for (task,cohort),g in mm.groupby(['task','cohort']):
            cnt=g.seconds.value_counts()
            if len(cnt)>1 and cnt.iloc[0]==cnt.iloc[1]: ambiguous+=1; continue
            sec=int(cnt.index[0]); chosen=g[g.seconds==sec]
            rr.append(dict(task=task,cohort=cohort,seconds=sec,first_timer=chosen.ts.min(),
                           n_timer_posts=len(chosen),n_distinct_timers=len(cnt)))
        mode_ambiguity[label]=ambiguous
        t=pd.DataFrame(rr)
        t=t[t.groupby(['task','seconds']).cohort.transform('size')>=4]
        t=t[t.groupby('task').seconds.transform('nunique')>=2].copy()
        for temporal in ['all_posts','after_first_timer']:
            z=d.merge(t,on=['task','cohort'])
            if temporal=='after_first_timer': z=z[z.ts>z.first_timer]
            if z.empty: continue
            agg={k:'mean' for k in PATTERNS}
            agg.update(chars='mean',rev_id='size',ts='min',seconds='first')
            f=z.groupby(['task','cohort']).agg(agg).reset_index().rename(columns={'rev_id':'n_posts','ts':'first_observed'})
            # Anchor the stratum to first archive post, not outcome-window start.
            launch=d.groupby(['task','cohort']).ts.min().rename('first_seen').reset_index()
            f=f.merge(launch,on=['task','cohort'])
            f['stratum']=f.task+'|'+f.first_seen.dt.floor('6h').astype(str)
            f['log2_seconds']=np.log2(f.seconds)
            f['log_posts']=np.log1p(f.n_posts)
            f['log_chars']=np.log1p(f.chars)
            f['timer_source']=label; f['outcome_window']=temporal
            frames.append(f)
    frame=pd.concat(frames,ignore_index=True)
    frame.to_csv(OUT/'time_pressure_cohorts.csv',index=False)
    fits=[]
    for (source,window),f in frame.groupby(['timer_source','outcome_window']):
        for fe in ['task','stratum']:
            f2=f[f.groupby(fe).seconds.transform('nunique')>=2].copy()
            if len(f2)<20: continue
            for outcome in [*PATTERNS,'log_posts']:
                for length_adjust in [False, True] if outcome!='log_posts' else [False]:
                    formula=f'{outcome} ~ log2_seconds + C({fe})'+(' + log_chars' if length_adjust else '')
                    fit=smf.ols(formula,f2).fit(cov_type='cluster',cov_kwds={'groups':f2.cohort})
                    b=float(fit.params['log2_seconds']); ci=fit.conf_int().loc['log2_seconds']
                    fits.append(dict(source=source,window=window,fe=fe,length_adjust=length_adjust,outcome=outcome,
                                     n=len(f2),tasks=f2.task.nunique(),strata=f2[fe].nunique(),cohort_tags=f2.cohort.nunique(),
                                     beta_per_doubling=b,ci_low=float(ci.iloc[0]),ci_high=float(ci.iloc[1]),p=float(fit.pvalues['log2_seconds'])))
    fitframe=pd.DataFrame(fits)
    fitframe['primary_four_outcome_holm_p']=np.nan
    mainmask=(fitframe.source=='all_mentions')&(fitframe.window=='all_posts')&(fitframe.fe=='stratum')&~fitframe.length_adjust&fitframe.outcome.isin(PATTERNS)
    fitframe.loc[mainmask,'primary_four_outcome_holm_p']=multipletests(fitframe.loc[mainmask,'p'],method='holm')[1]
    fitframe.to_csv(OUT/'time_pressure_regressions.csv',index=False)
    base=frame[(frame.timer_source=='all_mentions')&(frame.outcome_window=='all_posts')].copy()
    summary=base.groupby(['task','seconds']).agg(cohorts=('cohort','size'),posts=('n_posts','sum'),
                                               mean_posts=('n_posts','mean'),**{k:(k,'mean') for k in PATTERNS}).reset_index()
    summary.to_csv(OUT/'time_pressure_by_timer.csv',index=False)
    # Leave-one-task-out stability on the primary task+6h specification.
    leave=[]
    for task in base.task.unique():
        z=base[base.task!=task].copy()
        z=z[z.groupby('stratum').seconds.transform('nunique')>=2]
        if len(z)<20: continue
        for outcome in PATTERNS:
            model=smf.ols(f'{outcome} ~ log2_seconds + C(stratum)',z).fit(cov_type='cluster',cov_kwds={'groups':z.cohort})
            leave.append(dict(omitted_task=task,outcome=outcome,beta_per_doubling=model.params['log2_seconds'],n=len(z)))
    pd.DataFrame(leave).to_csv(OUT/'time_pressure_leave_task_out.csv',index=False)
    # Separate audit of recoverable clocks: presence only, not converted into
    # a spurious UTC-to-task-clock countdown.
    counts={'total_saves':len(s),'task_posts_with_cohort_nonrepeat':len(d),
            'task_cohorts':d.groupby(['task','cohort']).ngroups,'tasks':d.task.nunique(),
            'explicit_duration_mentions':len(mentions),'posts_with_explicit_duration':mentions.rev_id.nunique(),
            'short_duration_posts':short.rev_id.nunique(),'short_duration_task_cohorts':short.groupby(['task','cohort']).ngroups,
            'short_duration_posts_with_other_tag':short[short.other_tags].rev_id.nunique(),
            'mode_ties_excluded':mode_ambiguity,'main_retained_task_cohorts':len(base),'main_tasks':base.task.nunique(),
            'posts_with_clock_time':int(d.delta.str.contains(r'\b\d{1,2}:\d{2}(?::\d{2})?\b').sum()),
            'posts_with_deadline_clock':int(d.delta.str.contains(r'\bdeadline\s*(?:at|~|=|:)?\s*\d{1,2}:\d{2}',case=False).sum()),
            'posts_with_explicit_now_task_clock':int(d.delta.str.contains(r'\b(?:task[- ]clock|task\s+time)\s*(?:now|currently|is|reads|=|:)\s*\d{1,2}:\d{2}',case=False).sum())}
    with open(OUT/'time_pressure_summary.json','w') as h: json.dump(counts,h,indent=2,default=int)
    print(json.dumps(counts,indent=2,default=int))
    print(fitframe[(fitframe.source=='all_mentions')&(fitframe.window=='all_posts')&(fitframe.fe=='stratum')&~fitframe.length_adjust].to_string(index=False))

if __name__=='__main__': main()
