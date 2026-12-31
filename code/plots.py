"""Render the report figures using the saved, row-level model outputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve, precision_recall_curve

ROOT=Path(__file__).resolve().parents[1]
FIG=ROOT/'figures'
NAVY,TEAL,ORANGE,GREY='#142F49','#007D76','#B74722','#53677B'
def draw():
    FIG.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10.5,'font.family':'DejaVu Sans','text.color':NAVY,
                         'axes.labelcolor':NAVY,'xtick.color':GREY,'ytick.color':GREY,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#BBC7D0',
                         'axes.titleweight':'bold','axes.titlepad':11,'axes.titlelocation':'left',
                         'axes.titlesize':12,'axes.axisbelow':True,'pdf.fonttype':42})
    def save(fig,stem):
        fig.tight_layout(pad=.6,w_pad=2.2)
        for ext in ['png','pdf']:
            fig.savefig(FIG/(stem+'.'+ext),dpi=195,bbox_inches='tight',pad_inches=.055)
        plt.close(fig)
    def data(name,stem):
        return pd.read_csv(ROOT/'results'/name/(stem+'.csv'))
    fig,axs=plt.subplots(1,2,figsize=(9.4,2.65))
    for ax,col,title in zip(axs,['Contract','TenureBand'],['Contract duration','Tenure in months']):
        d=data('IBM',col)
        bars=ax.barh(d[col],d['mean'],height=.57,color=[TEAL]+['#6691A8']*(len(d)-1))
        ax.invert_yaxis()
        ax.bar_label(bars,labels=[f'{v:.1%}' for v in d['mean']],padding=5,fontsize=10.5)
        ax.set(xticks=[0,.2,.4],xlim=(0,.575),title=title)
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.tick_params(length=0,pad=5)
        ax.grid(axis='x',color='#DDE4E8')
    save(fig,'profile')
    for name in ['IBM','UCI']:
        test=data(name,'scores').query('fold==0')
        met=data(name,'test_metrics').set_index('model')
        fig,axs=plt.subplots(1,2,figsize=(9.4,3.65))
        for m,c,ls in [('Logistic',TEAL,'-'),('Forest',ORANGE,'--')]:
            fpr,tpr,_=roc_curve(test.actual,test[m])
            p,r,_=precision_recall_curve(test.actual,test[m])
            axs[0].plot(fpr,tpr,ls,color=c,lw=2,label=f'{m}   {met.loc[m,"auc"]:.3f}')
            axs[1].plot(r,p,ls,color=c,lw=1.6,label=f'{m}   {met.loc[m,"ap"]:.3f}')
        axs[0].plot([0,1],[0,1],':',color=GREY)
        axs[1].axhline(test.actual.mean(),ls=':',color=GREY)
        for j,ax in enumerate(axs):
            ax.set(title=['ROC curve and AUC','Precision–recall curve and AP'][j],
                   xlabel=['False positive rate','Recall'][j],ylabel=['True positive rate','Precision'][j],
                   xlim=(0,1),ylim=(0,1.015))
            ax.grid(color='#E8ECEF')
            ax.legend(loc=['lower right','lower left'][j],frameon=True,framealpha=1,edgecolor='none',fontsize=9.5)
        save(fig,name+'_curves')
        fig,axs=plt.subplots(1,2,figsize=(9.4,3.25))
        sweep=data(name,'validation_thresholds')
        info=json.loads((ROOT/'results'/name/'audit.json').read_text())
        cut=info['threshold']
        for key,c in zip(['precision','recall','f1'],[ORANGE,TEAL,NAVY]):
            axs[0].plot(sweep.threshold,sweep[key],label=key.capitalize(),color=c,lw=2)
        axs[0].axvline(cut,ls=':',color=GREY)
        axs[0].text(cut+.02,.06,f'{cut:.2f}')
        axs[0].set(title='Training folds held out in turn',xlabel='Score threshold',xlim=(0,1),ylim=(0,1.02))
        axs[0].legend(loc='lower left',frameon=False,fontsize=9.5)
        winner=info['selected']
        order=test.sort_values([winner,'row_index'],ascending=[False,True])
        axs[1].plot(np.arange(1,len(order)+1)/len(order),order.actual.cumsum()/order.actual.sum(),color=TEAL,lw=2.4)
        axs[1].plot([0,1],[0,1],ls=':',color=GREY)
        row=data(name,'outreach').iloc[2]
        axs[1].scatter([row.contacts/len(order)],[row.recall],color=ORANGE,s=35,zorder=5)
        axs[1].text(.24,row.recall-.095,f'{row.recall:.1%} found',color=ORANGE,weight='bold')
        axs[1].set(title='Churners found in the test set',xlabel='Share of accounts contacted',
                   xlim=(0,1),ylim=(0,1.02))
        axs[1].yaxis.set_major_formatter(PercentFormatter(1,0))
        axs[1].xaxis.set_major_formatter(PercentFormatter(1,0))
        for ax in axs: ax.grid(color='#E8ECEF')
        save(fig,name+'_actions')
    co=data('IBM','coefficients').set_index('term')
    keys=['cat__Contract_Two year','num__tenure','cat__InternetService_No','cat__Contract_One year',
          'cat__PaymentMethod_Electronic check','num__TotalCharges','cat__InternetService_Fiber optic']
    labels=['Two years vs monthly','Tenure (+24.6 months)','No internet vs DSL','One year vs monthly',
            'E-check vs bank transfer','Total charges (+2,279)','Fibre vs DSL']
    values=co.loc[keys,'beta']
    fig,ax=plt.subplots(figsize=(9.4,3.4))
    bars=ax.barh(labels,values,color=[TEAL if v<0 else ORANGE for v in values],height=.58)
    ax.bar_label(bars,fmt='%+.2f',padding=4)
    ax.axvline(0,color=NAVY,lw=.8)
    ax.invert_yaxis()
    ax.set(xlabel='Change in fitted log odds of churn',xlim=(-1.72,1.45),xticks=[-1.5,-1,-.5,0,.5,1])
    ax.grid(axis='x',color='#E8ECEF')
    save(fig,'coefficients')
    # Reliability diagrams show the mean prediction and event rate within score deciles.
    fig,axes=plt.subplots(1,2,figsize=(9.4,3.35))
    for ax,name,title in zip(axes,['IBM','UCI'],['IBM • balanced logistic regression','UCI • balanced random forest']):
        rel=data(name,'reliability')
        ax.plot([0,1],[0,1],':',lw=1.2,color=GREY)
        for (label,group),c,mark in zip(rel.groupby('score',sort=False),[ORANGE,TEAL],['s','o']):
            ax.plot(group.mean_score,group.observed,marker=mark,ms=4.5,color=c,lw=1.65,
                    label='Raw score' if label.endswith('raw') else 'Recalibrated')
        ax.set(title=title,xlabel='Mean estimate',ylabel='Observed churn',xlim=(-.025,1.025),ylim=(-.025,1.025))
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,0))
        ax.legend(loc='upper left',frameon=False,fontsize=9)
        ax.grid(color='#e6ebf0')
    save(fig,'reliability')
    # Explicit row and column definitions distinguish missed churn from false positives.
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.15))
    for ax,name in zip(axes,['IBM','UCI']):
        row=data(name,'test_metrics').iloc[-1]
        cells=[[row.tn,row.fp],[row.fn,row.tp]]
        ax.imshow([[1,0],[0,1]],cmap=matplotlib.colors.ListedColormap(['#FBE5DA','#DCF1ED']),aspect='auto')
        for i,labels in enumerate([['Correct stay','False alarm'],['Missed churn','Churn found']]):
            for j,label in enumerate(labels):
                ax.text(j,i-.09,str(int(cells[i][j])),fontsize=20,ha='center',va='center',weight='bold',color=TEAL if i==j else ORANGE)
                ax.text(j,i+.20,label,fontsize=10,ha='center',va='center')
        ax.set(xticks=[0,1],xticklabels=['No flag','Flag'],yticks=[0,1],yticklabels=['Stayed','Churned'],
               title=f'{name}  •  {row.model.split()[0]} at {row.threshold:.2f}')
        ax.tick_params(length=0,pad=5)
        for spine in ax.spines.values(): spine.set_visible(False)
    save(fig,'confusion_matrices')

if __name__=='__main__':
    draw()
