"""Verify exported results independently of training the models."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix, f1_score
from run import read_data, OUT

def check():
    for d in ('IBM','UCI'):
        x,y,num,g,_=read_data(d)
        root=OUT/d
        audit=json.loads((root/'audit.json').read_text())
        def table(name):
            return pd.read_csv(root/(name+'.csv'),float_precision='round_trip')
        scores=table('scores')
        assert np.array_equal(scores.row_index,np.arange(len(y)))
        assert np.array_equal(scores.actual,y) and np.array_equal(scores.profile,g)
        assert np.array_equal(scores.partition=='test',scores.fold==0)
        assert set(scores.fold)==set(range(6))
        if d=='UCI':
            assert scores.groupby('profile').fold.nunique().max()==1
        train=scores[scores.fold!=0]
        test=scores[scores.fold==0]
        assert len(test)==audit['test'] and len(train)==audit['train']
        winner=audit['selected']
        grid=table('validation_thresholds')
        best=grid.sort_values(['f1','threshold'],ascending=False).iloc[0]
        assert best.threshold==audit['threshold']
        assert np.isclose(best.f1,f1_score(train.actual,train[winner]>=best.threshold))
        for row in table('test_metrics').itertuples():
            if row.model=='Always stay': s=np.zeros(len(test))
            elif row.model=='Monthly contract rule': s=x.loc[test.index,'Contract'].eq('Month-to-month').astype(float)
            elif row.model=='Complaint rule': s=x.loc[test.index,'Complains']
            else: s=test[row.model.split()[0]]
            assert np.isclose(roc_auc_score(test.actual,s),row.auc)
            assert np.isclose(average_precision_score(test.actual,s),row.ap)
            assert np.all(confusion_matrix(test.actual,s>=row.threshold).ravel()==[row.tn,row.fp,row.fn,row.tp])
            assert np.isclose(f1_score(test.actual,s>=row.threshold),row.f1)
        for row in table('cv_folds').itertuples():
            v=train[train.fold==row.fold]
            assert np.isclose(roc_auc_score(v.actual,v[row.model]),row.auc)
        for row in table('outreach').itertuples():
            selection=test.sort_values([winner,'row_index'],ascending=[False,True]).iloc[:row.contacts]
            assert selection.actual.sum()==row.hits
            assert np.isclose(selection.actual.mean()/test.actual.mean(),row.lift)
        # Independently reconstruct threshold choices and test metrics for each model.
        grid=table('threshold_grid_all')
        tuned=table('matched_thresholds')
        cv=table('cv_folds').groupby('model').auc.mean()
        assert winner==('Forest' if cv.Forest-cv.Logistic>.005 else 'Logistic')
        for row in tuned.itertuples():
            actual=train.actual.to_numpy()
            calls=train[row.model].to_numpy()[:,None]>=np.arange(5,96)[None,:]/100
            f1=2*(actual@calls)/(calls.sum(axis=0)+actual.sum())
            assert np.allclose(f1,grid[grid.model==row.model].f1)
            assert np.isclose(row.threshold,(np.flatnonzero(f1==f1.max())[-1]+5)/100)
            assert np.isclose(row.f1,f1_score(test.actual,test[row.model]>=row.threshold))
            assert np.array_equal(confusion_matrix(test.actual,test[row.model]>=row.threshold).ravel(),
                                  [row.tn,row.fp,row.fn,row.tp])
        # Derive Brier scores and log loss from exported probabilities.
        probs=table('probabilities')
        assert np.array_equal(probs.row_index,test.row_index) and np.array_equal(probs.actual,test.actual)
        for par in table('calibration_parameters').itertuples():
            p=np.clip(test[par.model].to_numpy(),1e-9,1-1e-9)
            z=par.intercept+par.slope*np.log(p/(1-p))
            assert par.n_fit==len(train) and par.slope>0
            assert np.allclose(probs[par.model+'_adjusted'],1/(1+np.exp(-z)))
        for row in table('probability_metrics').itertuples():
            p=probs[row.score].to_numpy()
            target=test.actual.to_numpy()
            assert np.isclose(row.brier, np.mean((p-target)**2))
            assert np.isclose(row.log_loss, -np.mean(np.log(np.where(target,p,1-p))))
            assert np.isclose(row.auc,roc_auc_score(target,p))
        decisions=table('decisions')
        assert np.array_equal(decisions.row_index,test.sort_values([winner,'row_index'],ascending=[False,True]).row_index)
        assert np.array_equal(decisions.threshold_flag,decisions[winner]>=audit['threshold'])
        assert np.array_equal(decisions.top_fifth,decisions['rank']<=np.ceil(.2*len(test)))
        assert len(table('budget_bootstrap'))==2000
        assert np.allclose(table('budget_bootstrap').iloc[:,1:].quantile([.025,.975]),table('budget_intervals').iloc[:,1:])
        for row in table('budget_comparison').itertuples():
            assert test.nlargest(row.contacts,row.model).actual.sum()==row.hits
        if d=='UCI':
            a,b=table('All_ten'),table('No_complaint_flag')
            assert np.array_equal(a.row_index,b.row_index)
            reduced=x.drop(columns='Complains')
            groups=reduced.groupby(list(reduced.columns),sort=False).ngroup()
            assert set(groups.iloc[a.row_index]).isdisjoint(groups.drop(index=a.row_index))
            for pred,row in zip([a,b],table('complaint_sensitivity').itertuples()):
                assert np.array_equal(pred.actual,y[pred.row_index])
                assert np.isclose(row.ap,average_precision_score(pred.actual,pred.score))
                assert np.isclose(row.auc,roc_auc_score(pred.actual,pred.score))
        else:
            unmatched=test[~test.profile.isin(train.profile)]
            for row in table('unseen_profiles').itertuples():
                assert np.isclose(row.auc,roc_auc_score(unmatched.actual,unmatched[row.model]))
        print(d, 'passed. Verified folds, rankings, decisions, calibration and sensitivity results.')
if __name__=='__main__':
    check()
