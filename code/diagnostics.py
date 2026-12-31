"""Exploratory checks, using stored out-of-fold and test scores, with no reselection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from threadpoolctl import threadpool_limits

BASE = Path(__file__).resolve().parents[1] / 'results'
LEARNERS = ['Logistic', 'Forest', 'Unweighted']

def scaled_logit(raw):
    return logit(np.clip(np.asarray(raw), 1e-9, 1-1e-9)).reshape(-1,1)

def decision_stats(y, scores, t):
    chosen = np.asarray(scores) >= t
    hits = int(np.asarray(y)[chosen].sum())
    calls = int(chosen.sum())
    total = int(np.asarray(y).sum())
    return dict(threshold=t, flags=calls, tp=hits, fp=calls-hits, fn=total-hits,
                tn=len(y)-total-calls+hits, precision=hits/max(1,calls),
                recall=hits/total, f1=2*hits/(calls+total))

def compare_budget(test, name):
    """Resample customers for IBM and intact profiles for UCI. Both models see each draw."""
    test = test.sort_values('row_index')
    y = test.actual.to_numpy()
    units = test.profile if name=='UCI' else test.row_index
    index, unique = pd.factorize(units)
    n = len(unique)
    rng = np.random.default_rng(2026)
    orders = [np.argsort(-test[m].to_numpy(),kind='stable') for m in LEARNERS[:2]]
    samples = []
    for _ in range(2000):
        mult = np.bincount(rng.integers(0,n,n),minlength=n)[index]
        k = int(np.ceil(.20*mult.sum()))
        # Taking the first k repeated rows preserves the original tie break.
        p,q = [np.repeat(y[order],mult[order])[:k].mean() for order in orders]
        samples.append((k,p,q,q-p))
    return pd.DataFrame(samples,columns=['contacts','logistic_precision','forest_precision','forest_minus_logistic'])

def analyse(name):
    folder=BASE/name
    df=pd.read_csv(folder/'scores.csv',float_precision='round_trip')
    dev, test = df[df.fold>0], df[df.fold==0].copy()
    info=json.loads((folder/'audit.json').read_text())
    chosen=info['selected']
    y=test.actual.to_numpy()
    def save(table,stem):
        pd.DataFrame(table).to_csv(folder/(stem+'.csv'),index=False)
    # Apply identical threshold-search rules to every model on out-of-fold scores.
    operating, grid = [], []
    for m in LEARNERS:
        trial = [dict(model=m,**decision_stats(dev.actual,dev[m],i/100)) for i in range(5,96)]
        grid.extend(trial)
        best=max(trial,key=lambda d:(d['f1'],d['threshold']))
        operating.append(dict(model=m,validation_f1=best['f1'],
                              **decision_stats(y,test[m],best['threshold'])))
    save(grid,'threshold_grid_all')
    save(operating,'matched_thresholds')
    # Logistic recalibration on the log odds of out-of-fold scores only.
    params, quality, bins = [], [], []
    probs = test[['row_index','actual']].copy()
    for m in LEARNERS:
        model=LogisticRegression(C=1e6,tol=1e-10,max_iter=1000)
        model.fit(scaled_logit(dev[m]),dev.actual)
        a,b=float(model.intercept_[0]),float(model.coef_[0,0])
        assert b>0
        params.append(dict(model=m,intercept=a,slope=b,n_fit=len(dev)))
        probs[m+'_raw']=test[m]
        probs[m+'_adjusted']=expit(a+b*scaled_logit(test[m]).ravel())
    probs['Training_rate']=dev.actual.mean()
    for key in probs.columns[2:]:
        s=probs[key].to_numpy()
        quality.append(dict(score=key,mean_score=s.mean(),observed=y.mean(),
                            brier=brier_score_loss(y,s),log_loss=log_loss(y,s),auc=roc_auc_score(y,s)))
        if key.startswith(chosen+'_'):
            # Quantile groups based on the score. Equal scores stay together.
            q=pd.qcut(s,10,labels=False,duplicates='drop')
            for group in np.unique(q):
                mask=q==group
                bins.append(dict(score=key,bin=int(group+1),n=int(mask.sum()),
                                 mean_score=s[mask].mean(),observed=y[mask].mean(),
                                 events=int(y[mask].sum())))
    save(params,'calibration_parameters')
    save(probs,'probabilities')
    save(quality,'probability_metrics')
    save(bins,'reliability')
    draws=compare_budget(test,name)
    save(draws,'budget_bootstrap')
    save(draws.iloc[:,1:].quantile([.025,.975]).rename_axis('quantile').reset_index(),'budget_intervals')
    # Export explicit decisions. A top-fifth list has a different size from threshold flags.
    ranked=test[['row_index','actual',chosen]].sort_values([chosen,'row_index'],ascending=[False,True]).copy()
    ranked['rank']=np.arange(1,len(test)+1)
    ranked['top_fifth']=(ranked['rank']<=np.ceil(len(test)*.2)).astype(int)
    ranked['threshold_flag']=(ranked[chosen]>=info['threshold']).astype(int)
    ranked['outcome']=np.select([(ranked.actual==1)&(ranked.threshold_flag==1),
        (ranked.actual==0)&(ranked.threshold_flag==1),ranked.actual==1],['TP','FP','FN'],default='TN')
    save(ranked,'decisions')
    print(name,'individually tuned decisions')
    print(pd.DataFrame(operating).round(4).to_string(index=False))
    print(pd.DataFrame(quality).round(5).to_string(index=False))
    print(draws.iloc[:,1:].quantile([.025,.975]).round(5))

def diagnostics():
    with threadpool_limits(limits=1):
        for name in ['IBM','UCI']:
            analyse(name)

if __name__=='__main__':
    diagnostics()
