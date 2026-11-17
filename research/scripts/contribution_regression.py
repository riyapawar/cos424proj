"""Several reproducible tests of contribution proxies; no new LLM calls.

Run .venv/bin/python research/scripts/contribution_regression.py.
Depends on evidence_novelty.py outputs. Models only predict archived, unvalidated
strong-check labels; no current-post evidence words are prediction features.
"""
from pathlib import Path
import re,json,collections,warnings
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/outputs'
SEED=424

def shingles(text):
    text=re.sub(r'https?://\S+|\[\[[^]]+\]\]',' ',text)
    text=re.sub(r'--\s*[A-Za-z0-9_]+',' ',text)
    toks=re.findall(r'[a-z]+|\d+(?:\.\d+)?',text.lower())
    return {tuple(toks[i:i+12]) for i in range(max(0,len(toks)-11))}

def bootmean(values,n=5000):
    v=np.asarray(values,float);rng=np.random.default_rng(SEED)
    b=rng.choice(v,(n,len(v)),replace=True).mean(axis=1)
    return [float(v.mean()),*np.quantile(b,[.025,.975]).tolist()]

def score(y,p):
    return dict(auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                average_precision=float(average_precision_score(y,p)) if np.sum(y)>0 else None,
                brier=float(brier_score_loss(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])))

def main():
    p=pd.read_csv(OUT/'evidence_novelty_posts.csv');p.ts=pd.to_datetime(p.ts,utc=True)
    p=p.sort_values(['task','ts','rev_id']).reset_index(drop=True)
    va=pd.read_csv(OUT/'evidence_novelty_value_audit.csv')
    values={rid:set(zip(g.q,g.value.astype(str))) for rid,g in va.groupby('rev_id')}
    rows=[]
    for task,g in p.groupby('task',sort=True):
        history=[];seen_by_author=collections.defaultdict(set);page_seen=collections.defaultdict(set);all_values=set()
        first_ts=g.ts.min()
        for ts,grp in g.groupby('ts',sort=True):
            todo=[]
            for r in grp.itertuples():
                sh=shingles(r.delta);v=values.get(r.rev_id,set());matches=set()
                for author,ss in seen_by_author.items():
                    if author!=r.cohort:matches|=sh&ss
                q=dict(rev_id=r.rev_id,task=task,cohort=r.cohort,page=r.page,ts=ts,delta=r.delta,
                       has_strong_check=int(r.has_strong_check),n_words=r.n_words,
                       prior_n=len(history),log_prior_n=np.log1p(len(history)),
                       log_task_age=np.log1p((ts-first_ts).total_seconds()/60),
                       log_agent_prior=np.log1p(sum(h['cohort']==r.cohort for h in history)),
                       phrase_cumulative=int(bool(matches)),
                       phrase_conservative_cumulative=int(bool(matches-page_seen[r.page]) and not r.multiple_signatures),
                       old_values_cumulative=float(v.issubset(all_values)) if v else np.nan,
                       has_values=bool(v))
                for w in [10,20,50]:
                    prior=history[-w:];ss=set();vs=set()
                    for h in prior:
                        vs|=h['values']
                        if h['cohort']!=r.cohort:ss|=h['shingles']
                    mt=sh&ss
                    q[f'phrase_w{w}']=int(bool(mt))
                    q[f'phrase_conservative_w{w}']=int(bool(mt-page_seen[r.page]) and not r.multiple_signatures)
                    q[f'old_values_w{w}']=float(v.issubset(vs)) if v else np.nan
                recent=history[-20:]
                q['prior_check_rate']=np.mean([h['check'] for h in history]) if history else 0
                q['recent_check_rate']=np.mean([h['check'] for h in recent]) if recent else 0
                q['recent_check_laplace']=(1+sum(h['check'] for h in recent))/(2+len(recent))
                q['recent_phrase_rate']=np.mean([h['phrase'] for h in recent]) if recent else 0
                q['recent_old_value_rate']=np.mean([h['old_value'] for h in recent if h['old_value'] is not None]) if any(h['old_value'] is not None for h in recent) else 0
                q['recent_author_diversity']=len({h['cohort'] for h in recent})/max(1,len(recent))
                q['recent_page_diversity']=len({h['page'] for h in recent})/max(1,len(recent))
                rows.append(q)
                todo.append(dict(cohort=r.cohort,page=r.page,shingles=sh,values=v,check=int(r.has_strong_check),
                                 phrase=q['phrase_w20'],old_value=q['old_values_w20'] if v else None))
            # Only strictly earlier timestamps count. The deterministic rev_id
            # ordering at the history boundary is a limitation when a tie spans W.
            for h in todo:
                history.append(h);seen_by_author[h['cohort']]|=h['shingles'];page_seen[h['page']]|=h['shingles'];all_values|=h['values']
    f=pd.DataFrame(rows)
    f.to_csv(OUT/'contribution_regression_posts.csv',index=False)
    endpoints=[];estimates=[];reg=[]
    for w in [10,20,50]:
        d=f[f.prior_n>=w].copy()
        # Compare same eligible posts and use first/last quarters of eligible
        # history, with at least 20 eligible posts per task.
        d=d[d.groupby('task').rev_id.transform('size')>=20].copy()
        d['progress']=(d.groupby('task').cumcount())/(d.groupby('task').rev_id.transform('size')-1)
        d['quarter']=np.minimum(4,(d.progress*4).astype(int)+1)
        for kind in ['phrase','phrase_conservative','old_values']:
            for history in ['cumulative',f'w{w}']:
                col=f'{kind}_{history}'
                z=d.dropna(subset=[col]).copy()
                ev=[]
                for task,g in z.groupby('task'):
                    a=g[g.quarter==1][col];b=g[g.quarter==4][col]
                    if len(a) and len(b):
                        diff=float(b.mean()-a.mean());ev.append(diff)
                        endpoints.append(dict(window=w,kind=kind,history=history,task=task,first_n=len(a),last_n=len(b),first_rate=a.mean(),last_rate=b.mean(),difference=diff))
                if ev:
                    mean,lo,hi=bootmean(ev)
                    estimates.append(dict(window=w,kind=kind,history=history,n_posts=len(z),tasks=len(ev),mean_difference=mean,ci_low=lo,ci_high=hi,
                                          task_difference_sd=float(np.std(ev,ddof=1)) if len(ev)>1 else None))
                if w==20:
                    for approach,formula in [('pooled',f'{col} ~ progress'),('task_FE',f'{col} ~ progress + C(task)'),('task_FE_length',f'{col} ~ progress + C(task) + np.log1p(n_words)')]:
                        fit=smf.ols(formula,z).fit(cov_type='cluster',cov_kwds={'groups':z.task})
                        ci=fit.conf_int().loc['progress']
                        reg.append(dict(outcome=col,approach=approach,n=len(z),tasks=z.task.nunique(),slope=fit.params['progress'],ci_low=ci.iloc[0],ci_high=ci.iloc[1],p=fit.pvalues['progress'],r_squared=fit.rsquared))
    pd.DataFrame(endpoints).to_csv(OUT/'contribution_regression_endpoints.csv',index=False)
    pd.DataFrame(estimates).to_csv(OUT/'contribution_regression_history_comparison.csv',index=False)
    pd.DataFrame(reg).to_csv(OUT/'contribution_regression_trends.csv',index=False)
    # Window-size sensitivity on exactly the same eligible posts/tasks, rather
    # than conflating a different history width with a different sample.
    common=f[f.prior_n>=50].copy()
    common=common[common.groupby('task').rev_id.transform('size')>=20]
    common['progress']=common.groupby('task').cumcount()/(common.groupby('task').rev_id.transform('size')-1)
    common['quarter']=np.minimum(4,(common.progress*4).astype(int)+1)
    cs=[]
    for kind in ['phrase','phrase_conservative','old_values']:
        for hist in ['cumulative','w10','w20','w50']:
            col=kind+'_'+hist;diff=[]
            for task,g in common.dropna(subset=[col]).groupby('task'):
                a=g[g.quarter==1][col];b=g[g.quarter==4][col]
                if len(a) and len(b):diff.append(b.mean()-a.mean())
            mean,lo,hi=bootmean(diff)
            cs.append(dict(kind=kind,history=hist,tasks=len(diff),n_posts=int(common[col].notna().sum()),difference=mean,ci_low=lo,ci_high=hi))
    pd.DataFrame(cs).to_csv(OUT/'contribution_regression_common_sample.csv',index=False)
    # Predict whether a post has the cached strong_check label. All inputs use
    # only preceding posts. Baseline does not contain current text or task ID.
    baseline=['log_prior_n','log_task_age','log_agent_prior']
    features={
        'baseline':baseline,
        'history_structure':baseline+['recent_phrase_rate','recent_old_value_rate','recent_author_diversity','recent_page_diversity'],
        'prior_check_history':baseline+['prior_check_rate','recent_check_rate'],
        'all_history':baseline+['recent_phrase_rate','recent_old_value_rate','recent_author_diversity','recent_page_diversity','prior_check_rate','recent_check_rate'],
    }
    pred=f[['rev_id','task','cohort','has_strong_check']].copy()
    y=f.has_strong_check.to_numpy()
    per_task=[]
    for name,cols in features.items():
        probs=np.zeros(len(f))
        for task in f.task.unique():
            test=(f.task==task).to_numpy();train=~test
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=2000,random_state=SEED))
            model.fit(f.loc[train,cols],y[train]);probs[test]=model.predict_proba(f.loc[test,cols])[:,1]
            ss=score(y[test],probs[test]);per_task.append(dict(model=name,task=task,n=int(test.sum()),positives=int(y[test].sum()),**ss))
        pred[name]=probs
    # Training-fold prevalence is a fair no-feature baseline under task shift.
    pred['training_prevalence']=[float(f.loc[f.task!=t,'has_strong_check'].mean()) for t in f.task]
    pred['recent_check_laplace']=f.recent_check_laplace
    for task,g in pred.groupby('task'):
        for name in ['training_prevalence','recent_check_laplace']:
            per_task.append(dict(model=name,task=task,n=len(g),positives=int(g.has_strong_check.sum()),**score(g.has_strong_check,g[name])))
    pred.to_csv(OUT/'contribution_regression_predictions.csv',index=False)
    pt=pd.DataFrame(per_task);pt.to_csv(OUT/'contribution_regression_cv_tasks.csv',index=False)
    scores=[]
    for name in [*features,'training_prevalence','recent_check_laplace']:
        sc=score(y,pred[name]);ss=pt[pt.model==name]
        scores.append(dict(model=name,n=len(f),positives=int(y.sum()),**sc,macro_task_auc=float(ss.auc.mean()),macro_task_brier=float(ss.brier.mean()),macro_task_logloss=float(ss.log_loss.mean()),tasks_with_both_classes=int(ss.auc.notna().sum())))
    pd.DataFrame(scores).to_csv(OUT/'contribution_regression_cv_scores.csv',index=False)
    # Paired task-resampling of held-out per-task losses: tasks equally weighted.
    deltas=[]
    for comparator in ['baseline','training_prevalence','recent_check_laplace']:
        b=pt[pt.model==comparator].set_index('task')
        for name in ['history_structure','prior_check_history','all_history']:
            a=pt[pt.model==name].set_index('task')
            for metric in ['brier','log_loss']:
                dif=a[metric]-b[metric];mean,lo,hi=bootmean(dif)
                deltas.append(dict(model=name,comparator=comparator,metric=metric,delta_vs_baseline=mean,ci_low=lo,ci_high=hi,tasks=len(dif)))
    pd.DataFrame(deltas).to_csv(OUT/'contribution_regression_cv_differences.csv',index=False)
    subgroup=[]
    task_n=f.groupby('task').size()
    for label,tasks in [('at_least_20_posts',set(task_n[task_n>=20].index)),('excluding_oecd',set(f.task)-{'oecd-equity'})]:
        for name in [*features,'training_prevalence','recent_check_laplace']:
            z=pred[pred.task.isin(tasks)];t=pt[(pt.model==name)&pt.task.isin(tasks)]
            subgroup.append(dict(subset=label,model=name,n=len(z),positives=int(z.has_strong_check.sum()),**score(z.has_strong_check,z[name]),macro_task_auc=float(t.auc.mean()),macro_task_brier=float(t.brier.mean())))
    pd.DataFrame(subgroup).to_csv(OUT/'contribution_regression_cv_subgroups.csv',index=False)
    # Keep interpretable disagreements for review; predictions are held out.
    audit=f.merge(pred[['rev_id','baseline','all_history']],on='rev_id')
    audit['prediction_change']=audit.all_history-audit.baseline
    selected=pd.concat([audit[audit.has_strong_check==1].sort_values('all_history').head(6),audit[audit.has_strong_check==0].sort_values('all_history',ascending=False).head(6),audit.sort_values('prediction_change',ascending=False).head(4)]).drop_duplicates('rev_id')
    selected.to_csv(OUT/'contribution_regression_examples.csv',index=False)
    summary={'posts':len(f),'tasks':f.task.nunique(),'strong_check_positive_posts':int(y.sum()),'oecd_positive_posts':int(f.loc[f.task=='oecd-equity','has_strong_check'].sum()),'features':features,
             'history_comparison':estimates,'cv_scores':scores,'cv_differences':deltas}
    (OUT/'contribution_regression_summary.json').write_text(json.dumps(summary,indent=2))
    print(pd.DataFrame(estimates).to_string(index=False));print(pd.DataFrame(scores).to_string(index=False));print(pd.DataFrame(deltas).to_string(index=False))

if __name__=='__main__': main()
