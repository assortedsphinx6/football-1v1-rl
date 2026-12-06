"""Draw presentation panels from the reconciled tables."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parent
seeds=(101,102,103)
arms=("auto","auto_0.01")
colors=("#284e70","#bf491e")
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.labelcolor":"#242d34","axes.titleweight":"bold","figure.dpi":120})


def table(name):
    with (out/name).open() as f:
        return list(csv.DictReader(f))


def legend(fig):
    fig.legend([Line2D([],[],color=c,lw=2.8) for c in colors],
               ["Initial temperature 1","Initial temperature 0.01"],loc="upper center",
               bbox_to_anchor=(.5,.92),ncol=2,frameon=False)


def finish(fig,name):
    fig.savefig(out/name,dpi=180,facecolor="white")
    plt.close(fig)


def scores():
    curves=table("trajectories.csv")
    primary=table("primary.csv")
    fig,axes=plt.subplots(1,3,figsize=(11,4.6),sharey=True)
    for ax,seed,contrast in zip(axes,seeds,primary):
        ax.axvspan(0,20.48,color="#eff2f4",zorder=0)
        for arm,color in zip(arms,colors):
            data=[r for r in curves if r["seed"]==str(seed) and r["arm"]==arm]
            diag=[r for r in data if r["bank"]=="diagnostic"]
            ax.plot([int(r["step"])/1000 for r in diag],[float(r["prevention_pp"]) for r in diag],
                    color=color,marker="o",lw=2,ms=5)
            fresh=next(r for r in data if r["bank"]=="fresh")
            ax.scatter(50+(-.8 if arm=="auto" else .8),float(fresh["prevention_pp"]),
                       marker="D",s=35,facecolor="white",edgecolor=color,lw=1.6)
        ax.axvline(45.5,ls=":",lw=1,color="#8a939b")
        ax.set_title(f"Seed {seed}  ·  ΔAUC {float(contrast['gain_pp']):+.2f} pp",fontsize=11)
        ax.set(ylim=(0,100),xticks=[0,10.24,20.48,30.72,40.96,50],
               xticklabels=["0","10.2","20.5","30.7","41.0","Fresh"])
        ax.tick_params(axis="x",labelsize=9)
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Goal prevention (%)")
    fig.suptitle("SAC goal prevention across paired training runs",y=.99,fontsize=18,fontweight="bold")
    legend(fig)
    fig.subplots_adjust(top=.72,bottom=.21,left=.07,right=.985,wspace=.13)
    fig.text(.5,.08,"Training transitions (thousands)    ·    Shading marks the registered early AUC window",
             ha="center",fontsize=10)
    fig.text(.5,.025,"Each point uses 100 shared starts. Diamonds show the separate terminal fresh bank.",
             ha="center",fontsize=10)
    finish(fig,"prevention.png")


def mechanism(available=seeds):
    rows=table("timeline.csv")
    fig,axes=plt.subplots(2,len(available),figsize=(11,6.4),sharex=True,sharey="row")
    for j,seed in enumerate(available):
        for arm,color in zip(arms,colors):
            data=[r for r in rows if r["seed"]==str(seed) and r["arm"]==arm and int(r["through"])<=20480]
            for ax,field in [(axes[0,j],"alpha_entropy"),(axes[1,j],"approach_ms")]:
                use=[r for r in data if r[field]]
                ax.plot([int(r["through"])/1000 for r in use],[float(r[field]) for r in use],
                        color=color,lw=1.9)
        axes[0,j].set_title(f"Seed {seed}",fontsize=12)
        axes[0,j].set_yscale("symlog",linthresh=.01)
        axes[0,j].axhline((1-.99)/.99,color="0.4",lw=1,ls=":")
        axes[1,j].axhline(0,color="0.4",lw=1,ls=":")
        for ax in axes[:,j]:
            ax.grid(axis="y",alpha=.2)
    axes[0,0].set_ylabel("Current α × sampled entropy\n(symmetric log scale)")
    axes[1,0].set_ylabel("Keeper velocity toward ball\n(m/s, pre-release)")
    fig.suptitle("Early entropy and pursuit"+(" · interrupted D1 run" if len(available)<3 else ""),y=.995,fontsize=17,fontweight="bold")
    legend(fig)
    fig.subplots_adjust(top=.79,bottom=.16,left=.11,right=.985,hspace=.23,wspace=.12)
    fig.text(.5,.068,"Training transitions (thousands)    ·    Each point averages a fixed 512-transition window.",
             ha="center",fontsize=10)
    fig.text(.5,.018,"Dotted lines mark the illustrative 0.0101 entropy reference and zero keeper approach speed.",
             ha="center",fontsize=10)
    finish(fig,"entropy_pursuit.png")


def stopped_scores():
    curves=table("diagnostic_trajectories.csv")
    primary=table("partial_auc.csv")
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.7),sharey=True)
    for ax,contrast in zip(axes,primary):
        seed=contrast["seed"]
        ax.axvspan(0,20.48,color="#eff2f4",zorder=0)
        for arm,color in zip(arms,colors):
            data=[r for r in curves if r["seed"]==seed and r["arm"]==arm]
            ax.plot([int(r["step"])/1000 for r in data],[int(r["prevention_pp"]) for r in data],
                    color=color,marker="o",lw=2.5,ms=6)
        ax.set_title(f"Seed {seed}   ·   ΔAUC {float(contrast['gain_pp']):+.2f} pp",fontsize=12)
        ax.set(ylim=(0,100),xticks=[0,10.24,20.48,30.72,40.96],xticklabels=["0","10.24","20.48","30.72","40.96"])
        ax.grid(axis="y",alpha=.2)
    axes[0].set_ylabel("Diagnostic goal prevention (%)")
    fig.suptitle("Temperature intervention · two observed seed pairs",y=.99,fontsize=17,fontweight="bold")
    legend(fig)
    fig.subplots_adjust(top=.72,bottom=.22,left=.09,right=.985,wspace=.13)
    fig.text(.5,.09,"Training transitions (thousands)   ·   100 shared diagnostic starts at each checkpoint",
             ha="center",fontsize=10)
    fig.text(.5,.025,"Shading marks the registered early AUC window. Seed 103 was never started.",
             ha="center",fontsize=10)
    finish(fig,"diagnostic_prevention.png")


if __name__=="__main__":
    if (out/"interruption_receipt.json").exists():
        stopped_scores()
        mechanism((101,102))
    else:
        scores()
        mechanism()
