"""Reproduce the additional error audit and all plots used by the two LaTeX documents."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
PUB=ROOT/"figures"/"publication"
PUB.mkdir(parents=True,exist_ok=True)
INK,SEA,RUST,MUTED,BLUE="#132E47","#007771","#BB4822","#52687B","#45749B"

def table(name,stem):
    return pd.read_csv(OUT/name/(stem+".csv"),float_precision="round_trip")

def graph(width=5.6,height=3):
    fig,ax=plt.subplots(figsize=(width,height),layout="constrained")
    ax.tick_params(length=0,pad=5)
    return fig,ax

def save(fig,stem):
    fig.savefig(PUB/(stem+".pdf"),bbox_inches="tight",pad_inches=.04,metadata={"CreationDate":None})
    plt.close(fig)

def horizontal(labels,values,colors,stem,limit,fmt,units=None,height=2.55):
    fig,ax=graph(5.7,height)
    bars=ax.barh(labels,values,color=colors,height=.59)
    ax.invert_yaxis()
    ax.bar_label(bars,labels=[fmt(v) for v in values],padding=5,color=INK,weight="bold")
    ax.set_xlim(0,limit)
    ax.grid(axis="x",color="#DFE7EC")
    if units:
        ax.set_xlabel(units)
        ax.set_xticks([0,50,100,150,200])
    else:
        ax.set_xticks([0,.1,.2,.3,.4,.5])
        ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    save(fig,stem)

def render():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11.5,"text.color":INK,
        "axes.labelcolor":INK,"xtick.color":MUTED,"ytick.color":INK,"axes.axisbelow":True,
        "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#BBCBD4",
        "pdf.fonttype":42,"axes.labelpad":5})
    df=table("IBM","decisions").join(pd.read_csv(ROOT/"data"/"IBM.csv")[["Contract","Churn"]],on="row_index")
    assert df.actual.eq(df.Churn.eq("Yes").astype(int)).all()
    group=df.groupby(["Contract","top_fifth"],observed=True).actual.agg(["size","sum","mean"])
    group=group.reindex(pd.MultiIndex.from_product([["Month-to-month","One year","Two year"],[0,1]],
                         names=["Contract","top_fifth"]))
    group[["size","sum"]]=group[["size","sum"]].fillna(0).astype(int)
    group.columns=["accounts","churners","rate"]
    group.to_csv(OUT/"IBM"/"shortlist_by_contract.csv")
    monthly=df[df.Contract=="Month-to-month"]
    n=int(df.top_fifth.sum())
    assert n==282 and monthly.top_fifth.sum()==n
    assert df.loc[df.top_fifth==1,"actual"].sum()==187 and df.loc[df.Contract!="Month-to-month","actual"].sum()==45
    scores=table("IBM","scores").query("fold == 0").set_index("row_index")
    primary=set(scores.nlargest(n,"Logistic").index)
    assert primary==set(df.loc[df.top_fifth==1,"row_index"])
    changes=[]
    for model in ["Unweighted","Forest"]:
        other=set(scores.nlargest(n,model).index)
        changes.append(dict(comparison=model,shared=len(primary&other),
                  changed=len(primary-other),churners_removed=int(scores.loc[list(primary-other),"actual"].sum()),
                  churners_added=int(scores.loc[list(other-primary),"actual"].sum())))
    pd.DataFrame(changes).to_csv(OUT/"IBM"/"list_overlap.csv",index=False)
    hits=table("IBM","budget_comparison").set_index("model").hits
    comparison=pd.DataFrame({"strategy":["Random sample","Monthly contracts only","Logistic regression","Random forest"],
          "contacts":n,"churners":[n*df.actual.mean(),n*monthly.actual.mean(),hits.Logistic,hits.Forest],
          "quantity":["Expected","Expected","Observed","Observed"]})
    comparison.to_csv(OUT/"IBM"/"equal_budget.csv",index=False)
    horizontal(["Random","Monthly only","Logistic","Forest"],comparison.churners,
               ["#B6C5D0",BLUE,SEA,RUST],"budget",229,lambda v:f"{v:.0f}","Churners among 282 contacts",2.8)
    horizontal(["Monthly","One year","Two years"],table("IBM","Contract")["mean"],
               [SEA,BLUE,"#94B2C3"],"contracts",.54,lambda v:f"{v:.1%}",height=1.95)
    horizontal(["0 to 12","13 to 24","25 to 48","49 to 72"],table("IBM","TenureBand")["mean"],
               [SEA,BLUE,BLUE,"#94B2C3"],"tenure",.59,lambda v:f"{v:.1%}",height=2.4)
    fig,ax=graph(5.2,3.35)
    x=np.arange(1,len(df)+1)/len(df)
    y=df.actual.cumsum()/df.actual.sum()
    ax.plot([0,1],[0,1],color=MUTED,lw=1.6,ls=":")
    ax.plot(x,y,color=SEA,lw=2.7)
    ax.scatter(x[n-1],y.iloc[n-1],color=RUST,s=60,zorder=5)
    ax.annotate("50% found",(x[n-1],y.iloc[n-1]),xytext=(9,-10),textcoords="offset points",color=RUST,weight="bold")
    ax.text(.64,.48,"Random",color=MUTED)
    ax.text(.34,.93,"Logistic",color=SEA,weight="bold")
    ax.set(xlim=(0,1),ylim=(0,1.025),xlabel="Share of accounts called",ylabel="Share of churners found")
    ax.grid(color="#E3EBF0")
    for axis in (ax.xaxis,ax.yaxis):axis.set_major_formatter(PercentFormatter(1,0))
    save(fig,"gains")
    for name in ["IBM","UCI"]:
        t=table(name,"scores").query("fold == 0")
        fig,ax=graph(5.6,2.95)
        for m,c in [("Logistic",SEA),("Forest",RUST)]:
            p,r,_=precision_recall_curve(t.actual,t[m])
            ax.plot(r,p,color=c,label=m,lw=1.55)
        ax.axhline(t.actual.mean(),ls=":",lw=1.4,color=MUTED)
        ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="Recall",ylabel="Precision")
        ax.grid(color="#E7EDF0")
        ax.legend(loc="lower left",frameon=True,framealpha=1,edgecolor="none",ncol=2,fontsize=10)
        save(fig,name+"_precision")
        fig,ax=graph(5.35,3.15)
        ax.plot([0,1],[0,1],ls=":",color=MUTED,lw=1.8)
        for (_,part),c,label,marker in zip(table(name,"reliability").groupby("score",sort=False),[RUST,SEA],["Raw score","Recalibrated"],["s","o"]):
            ax.plot(part.mean_score,part.observed,color=c,lw=2,label=label,marker=marker,ms=5)
        ax.set(xlim=(-.02,1.02),ylim=(-.025,1.02),xlabel="Mean estimate",ylabel="Observed churn")
        ax.grid(color="#E7EDF0")
        for axis in (ax.xaxis,ax.yaxis):axis.set_major_formatter(PercentFormatter(1,0))
        ax.legend(loc="upper left",frameon=False,fontsize=10)
        save(fig,name+"_calibration")
    co=table("IBM","coefficients").set_index("term")
    labels=["Two years vs monthly","Tenure up 24.6 months","One year vs monthly","Online security vs none","E check vs bank transfer","Fibre vs DSL"]
    keys=["cat__Contract_Two year","num__tenure","cat__Contract_One year","cat__OnlineSecurity_Yes","cat__PaymentMethod_Electronic check","cat__InternetService_Fiber optic"]
    fig,ax=graph(6.6,3.2)
    ax.axvline(1,color=MUTED,lw=1.2)
    for i,v in enumerate(co.loc[keys].odds_ratio):
        c=SEA if v<1 else RUST
        ax.plot([1,v],[i,i],lw=3.5,color=c)
        ax.scatter(v,i,color=c,s=46,zorder=3)
        ax.annotate(f"{v:.2f}",(v,i),xytext=(8 if v>1 else -8,0),textcoords="offset points",ha="left" if v>1 else "right",va="center",color=c,weight="bold")
    ax.set(yticks=range(len(labels)),yticklabels=labels,xscale="log",xlim=(.125,5.5),xlabel="Fitted odds ratio")
    ax.set_xticks([.25,.5,1,2,4],labels=["0.25","0.5","1","2","4"])
    ax.minorticks_off()
    ax.set_ylim(len(labels)-.5,-.5)
    ax.grid(axis="x",color="#E7EDF0")
    save(fig,"odds")

if __name__=="__main__":
    render()
