"""Rebuild the two churn experiments from local CSVs. Python 3.12."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 42
GRID = np.arange(5, 96) / 100
HASH = {'IBM':'16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91',
        'UCI':'90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1'}
BALANCED = ['Logistic','Forest']
MODELS = BALANCED + ['Unweighted']
METRICS = ['auc','ap','precision','recall','f1','accuracy']

def read_data(name):
    """Keep row order. Only fixed, per-row transformations happen before the split."""
    path = ROOT / 'data' / (name+'.csv')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HASH[name], 'Check raw data version'
    raw = pd.read_csv(path)
    audit = dict(rows=len(raw), columns=len(raw.columns), repeated_rows=int(raw.duplicated().sum()))
    x = raw.drop(columns='Churn').copy()
    if name == 'IBM':
        ids = x.pop('customerID')
        assert ids.is_unique
        y = raw.Churn.map({'No':0,'Yes':1})
        charges = pd.to_numeric(x.TotalCharges,errors='coerce')
        blank = charges.isna()
        assert blank.sum()==11 and x.loc[blank,'tenure'].eq(0).all()
        assert x.loc[blank,'TotalCharges'].str.strip().eq('').all()
        audit['blanks_imputed_zero'] = int(blank.sum())
        x['TotalCharges'] = charges.fillna(0)
        # Presence of the underlying service remains a separate predictor.
        x = x.replace({'No internet service':'No','No phone service':'No'})
        x['SeniorCitizen'] = x.SeniorCitizen.map({0:'No',1:'Yes'})
        numeric = ['tenure','MonthlyCharges','TotalCharges']
    else:
        y = raw.Churn
        x.columns = [' '.join(k.split()) for k in x]
        # Exclude ambiguous activity state, opaque derived value and redundant age.
        x = x.drop(columns=['Status','Customer Value','Age'])
        numeric = [k for k in x if k not in ['Tariff Plan','Complains','Age Group']]
    assert not x.isna().any().any() and set(y)=={0,1}
    groups = x.groupby(list(x.columns),sort=False).ngroup().to_numpy()
    audit.update(features=x.shape[1], distinct_profiles=int(np.unique(groups).size),
                 positives=int(y.sum()),prevalence=float(y.mean()))
    return x, y.to_numpy(int), numeric, groups, audit

def build(name, numeric, columns):
    """Fresh transformers for every fit. One-hot references are the first levels."""
    cat = [k for k in columns if k not in numeric]
    prep = ColumnTransformer([('num',StandardScaler(),numeric),
                              ('cat',OneHotEncoder(drop='first',handle_unknown='ignore'),cat)])
    if name == 'Forest':
        clf = RandomForestClassifier(n_estimators=300,max_depth=8,min_samples_leaf=5,
                                     max_features='sqrt',class_weight='balanced',
                                     random_state=SEED,n_jobs=1)
    else:
        clf = LogisticRegression(C=1,solver='lbfgs',max_iter=2000,tol=1e-7,
                                 class_weight='balanced' if name=='Logistic' else None)
    return make_pipeline(prep,clf)

def evaluate(y, score, t=.5):
    pred = score>=t
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(auc=roc_auc_score(y,score),ap=average_precision_score(y,score),
                precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),
                f1=f1_score(y,pred),accuracy=accuracy_score(y,pred),
                tn=tn,fp=fp,fn=fn,tp=tp,flagged=tp+fp,threshold=t)

def choose_threshold(y, s):
    # Ties favour the higher threshold (fewer calls).
    sweep = pd.DataFrame([evaluate(y,s,t) for t in GRID])
    row = sweep.sort_values(['f1','threshold'],ascending=False).iloc[0]
    return float(row.threshold),sweep

def intervals(y, scores):
    """Paired stratified test bootstrap, conditional on these IBM fits."""
    rng = np.random.default_rng(SEED)
    strata = [np.where(y==i)[0] for i in [0,1]]
    vals=[]
    for _ in range(2000):
        b=np.concatenate([rng.choice(h,len(h)) for h in strata])
        lr,rf=[roc_auc_score(y[b],scores[m][b]) for m in BALANCED]
        vals.append([lr,rf,lr-rf])
    return pd.DataFrame(vals,columns=['Logistic','Forest','LR_minus_RF'])

def experiment(name):
    x,y,num,g,audit = read_data(name)
    folder = OUT/name
    folder.mkdir(exist_ok=True)
    def save(df,stem):
        df.to_csv(folder/(stem+'.csv'),index=False)
    def splitter(grouped):
        cls = StratifiedGroupKFold if grouped else StratifiedKFold
        return cls(n_splits=5,shuffle=True,random_state=SEED)
    grouped = name=='UCI'
    if grouped:
        tr,te = next(splitter(True).split(x,y,g))
        assert not set(g[tr]).intersection(g[te])
    else:
        tr,te = train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=SEED)
    assert not set(tr).intersection(te) and len(tr)+len(te)==len(y)
    audit.update(train=len(tr),test=len(te),train_positive=int(y[tr].sum()),
                 test_positive=int(y[te].sum()),shared_profiles=len(set(g[tr])&set(g[te])))
    # Exploration is restricted to the development set.
    dev = x.iloc[tr].assign(Churn=y[tr])
    if not grouped:
        dev['TenureBand'] = pd.cut(dev.tenure,[-1,12,24,48,72],
                                   labels=['0–12','13–24','25–48','49–72'])
    for col in (['Complains','Tariff Plan'] if grouped else ['Contract','TenureBand','InternetService']):
        save(dev.groupby(col,observed=True).Churn.agg(['size','sum','mean']).reset_index(),col.replace(' ','_'))
    cv = splitter(grouped)
    folds = list(cv.split(x.iloc[tr],y[tr],g[tr]) if grouped else cv.split(x.iloc[tr],y[tr]))
    scores = {m:np.full(len(y),np.nan) for m in MODELS}
    fold = np.zeros(len(y),int)
    records=[]
    for k,(fit,valid) in enumerate(folds,1):
        a,b=tr[fit],tr[valid]
        if grouped:
            assert not set(g[a]).intersection(g[b])
        assert not fold[b].any()
        fold[b]=k
        for m in MODELS:
            model=build(m,num,x.columns).fit(x.iloc[a],y[a])
            s=model.predict_proba(x.iloc[b])[:,1]
            scores[m][b]=s
            records.append(dict(model=m,fold=k,n=len(b),**evaluate(y[b],s)))
    assert (fold[tr]>0).all() and (fold[te]==0).all()
    cvdf=pd.DataFrame(records)
    save(cvdf,'cv_folds')
    summary=cvdf.groupby('model')[METRICS].agg(['mean','std'])
    summary.columns=['_'.join(p) for p in summary.columns]
    save(summary.reset_index(),'cv_summary')
    diff=summary.loc['Forest','auc_mean']-summary.loc['Logistic','auc_mean']
    winner='Forest' if diff>.005 else 'Logistic'
    cutoff,sweep=choose_threshold(y[tr],scores[winner][tr])
    save(sweep,'validation_thresholds')
    audit.update(selected=winner,threshold=cutoff)
    # Test data enter scoring only after the selection rules above.
    tests=[]
    def add(m,s,t=.5):
        tests.append(dict(model=m,**evaluate(y[te],s,t)))
    add('Always stay',np.zeros(len(te)))
    if not grouped:
        add('Monthly contract rule',x.Contract.iloc[te].eq('Month-to-month').to_numpy(float))
    else:
        add('Complaint rule',x.Complains.iloc[te].to_numpy(float))
    for m in MODELS:
        pipe=build(m,num,x.columns).fit(x.iloc[tr],y[tr])
        scores[m][te]=pipe.predict_proba(x.iloc[te])[:,1]
        assert np.isfinite(scores[m]).all()
        add(m,scores[m][te])
        if m=='Logistic':
            trf,clf=pipe.steps[0][1],pipe.steps[1][1]
            coef=clf.coef_[0]
            save(pd.DataFrame(dict(term=trf.get_feature_names_out(),beta=coef,
                                   odds_ratio=np.exp(coef))).sort_values('beta'),'coefficients')
            enc=trf.named_transformers_['cat']
            cat=[c for c in x if c not in num]
            audit['references']={k:str(v[0]) for k,v in zip(cat,enc.categories_)}
            audit['sd']=dict(zip(num,trf.named_transformers_['num'].scale_))
            audit['intercept']=float(clf.intercept_[0])
    s=scores[winner][te]
    add(winner+' selected',s,cutoff)
    save(pd.DataFrame(tests),'test_metrics')
    save(pd.DataFrame(dict(row_index=np.arange(len(y)),profile=g,fold=fold,
                           partition=np.where(fold>0,'oof','test'),actual=y,**scores)),'scores')
    # Fixed outreach budgets. Original row index breaks tied scores.
    rank=np.lexsort((te,-s))
    budgets=[]
    for frac in [.05,.1,.2,.3,.5,1]:
        n=int(np.ceil(len(te)*frac))
        hits=y[te][rank[:n]].sum()
        budgets.append(dict(fraction=frac,contacts=n,hits=hits,precision=hits/n,
                            recall=hits/y[te].sum(),random_expected=n*y[te].mean(),
                            lift=(hits/n)/y[te].mean()))
    save(pd.DataFrame(budgets),'outreach')
    if not grouped:
        boot=intervals(y[te],{m:scores[m][te] for m in BALANCED})
        save(boot,'bootstrap')
        print(boot.quantile([.025,.975]))
    # Additional diagnostics are descriptive only. No refitting of selection rules.
    comparisons=[]
    n=int(np.ceil(.2*len(te)))
    for m in MODELS:
        ids=te[np.lexsort((te,-scores[m][te]))[:n]]
        comparisons.append(dict(model=m,contacts=n,hits=int(y[ids].sum()),
                                precision=y[ids].mean(),recall=y[ids].sum()/y[te].sum()))
    save(pd.DataFrame(comparisons),'budget_comparison')
    if grouped:
        # Exploratory robustness check requested by the large complaint-rate gap.
        # Regroup on the reduced features and compare both forests on the same new split.
        reduced=x.drop(columns='Complains')
        groups2=reduced.groupby(list(reduced.columns),sort=False).ngroup().to_numpy()
        a,b=next(splitter(True).split(reduced,y,groups2))
        assert not set(groups2[a]).intersection(groups2[b])
        checks=[]
        for tag,frame in [('All ten',x),('No complaint flag',reduced)]:
            mod=build('Forest',num,frame.columns).fit(frame.iloc[a],y[a])
            check_score=mod.predict_proba(frame.iloc[b])[:,1]
            checks.append(dict(model=tag,n=len(b),**evaluate(y[b],check_score)))
            save(pd.DataFrame(dict(row_index=b,actual=y[b],score=check_score)),tag.replace(' ','_'))
        save(pd.DataFrame(checks),'complaint_sensitivity')
    else:
        keep=te[~np.isin(g[te],g[tr])]
        save(pd.DataFrame([dict(model=m,n=len(keep),**evaluate(y[keep],scores[m][keep]))
                           for m in BALANCED]),'unseen_profiles')
    (folder/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    print(name,summary.round(4).to_string(),pd.DataFrame(tests).round(4).to_string(),sep='\n')
    print('20% budget:',budgets[2])

def main():
    with threadpool_limits(limits=1):
        for dataset in ['IBM','UCI']:
            experiment(dataset)
    from diagnostics import diagnostics
    diagnostics()
    from plots import draw
    draw()

if __name__=='__main__':
    main()
