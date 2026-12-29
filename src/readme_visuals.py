"""Generate presentation-only README figures; original analysis remains unchanged.

Run from repository root: python -m src.readme_visuals
Reported summaries are copied from the frozen README tables (rounded to three decimals).
The distribution figure uses the original dataset and fixed partition mapping.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "readme_figures"
OUT.mkdir(parents=True, exist_ok=True)
BG = "#0b1021"
PANEL = "#141c32"
FG = "#f4f3fc"
MUTED = "#a8b6d2"
GRID = "#2c3850"
CYAN = "#60edeb"
PINK = "#ff8fc9"
VIOLET = "#bfa4ff"
SLATE = "#93a9c8"
COLORS = [SLATE, CYAN, PINK, VIOLET]
NAMES = ["Median", "OLS", "RBF SVR", "Random forest"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "figure.facecolor": BG, "axes.facecolor": PANEL,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "axes.titlecolor": FG, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": FG, "savefig.facecolor": BG, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.alpha": .8, "axes.axisbelow": True,
})

def canvas(title, subtitle, n=2):
    fig, axes = plt.subplots(1, n, figsize=(12.8, 5.2))
    fig.subplots_adjust(left=.135, right=.965, bottom=.185, top=.73, wspace=.48)
    fig.text(.055,.923,title,fontsize=23,fontweight="bold",color=FG)
    fig.text(.055,.849,subtitle,fontsize=11.5,color=MUTED)
    return fig, np.atleast_1d(axes)

def save(fig, name, footer):
    fig.text(.055,.047,footer,fontsize=9.4,color=MUTED)
    fig.text(.965,.047,"NATÁLIA BATISTA  /  DATA MINING",ha="right",fontsize=8.5,color=VIOLET)
    fig.savefig(OUT / (name+".png"),dpi=180)
    plt.close(fig)

def bars(ax, values, title, xlabel, xmax, fmt=".3f", counts=False):
    pos=np.arange(4)
    ax.barh(pos, values, color=COLORS, height=.46, alpha=.9)
    ax.scatter(values,pos,s=60,c=COLORS,marker="s",edgecolors=FG,linewidths=.6,zorder=4)
    ax.set_yticks(pos, NAMES); ax.invert_yaxis()
    ax.set_xlim(0,xmax); ax.set_title(title,loc="left",fontweight="bold",pad=12)
    ax.set_xlabel(xlabel); ax.grid(axis="y",visible=False)
    for i,v in enumerate(values):
        label=f"{int(v)}" if counts else format(v,fmt)
        ax.text(v+xmax*.025,i,label,va="center",color=FG,fontweight="bold")

def summaries():
    fig, axes = canvas("Predictive performance","01 / FINAL HOLDOUT  •  885 students  •  lower is better")
    bars(axes[0],[2.636,2.629,2.110,2.683],"MAE","Grade points",3.3)
    bars(axes[1],[4.772,3.967,4.082,4.004],"RMSE","Grade points",5.9)
    save(fig,"02-test-performance","SVR has the lowest MAE; OLS has the lowest RMSE.")
    fig, axes = canvas("Prediction errors tell different stories","02 / FINAL HOLDOUT  •  885 students  •  absolute prediction error")
    bars(axes[0],[426,307,508,316],"Within 1 grade point","Number of students",620,counts=True)
    bars(axes[1],[124,41,92,46],"More than 10 grade points off","Number of students",155,counts=True)
    save(fig,"03-error-profile","83 of SVR’s 92 large errors involved recorded zeros.")
    fig, axes = canvas("What changes when zeros are excluded?","03 / DEVELOPMENT SENSITIVITY  •  same 2,945 positive validation outcomes",1)
    ax=axes[0]; fig.subplots_adjust(left=.12,right=.91)
    values=np.array([[1.128,1.093,1.093],[1.786,.942,.942],[1.099,.926,.920],[1.784,.943,.939]])
    x=np.arange(3)
    for i,name in enumerate(NAMES):
        ax.plot(x,values[i],color=COLORS[i],lw=2.3,marker=["s","o","s","D"][i],linestyle=["-","-","-","--"][i],markersize=[7,10,7,5][i],label=name,alpha=.95)
    ax.set_ylim(.75,1.91); ax.set_xlim(-.16,2.16)
    ax.set_xticks(x,["Original training\n(all grades)","Positive only\n(fixed settings)","Positive only\n(selected settings)"])
    ax.set_ylabel("MAE on positives (grade points)")
    ax.legend(loc="upper right",facecolor=PANEL,edgecolor=GRID,labelcolor=FG,ncol=2,framealpha=1,fontsize=9)
    ax.spines["bottom"].set_color(GRID)
    save(fig,"04-positive-sensitivity","Sensitivity analysis only: the positive-grade group is not known at enrollment.")

def distributions(data_path=None, partition_path=None):
    data_path=Path(data_path) if data_path is not None else ROOT/"data/raw/uci_student_academic_success.csv"
    partition_path=Path(partition_path) if partition_path is not None else ROOT/"config/partitions.csv"
    expected_sha="3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"
    if hashlib.sha256(data_path.read_bytes()).hexdigest()!=expected_sha:
        raise ValueError("CSV checksum differs from the original audit.")
    data=pd.read_csv(data_path,sep=";")
    data.columns=data.columns.str.strip()
    parts=pd.read_csv(partition_path)
    fold_col=next((c for c in parts if c.lower().strip() in {"fold","cv_fold","fold_id","validation_fold"}),None)
    if fold_col is None:
        raise ValueError(f"No fold column found: {list(parts)}")
    row_col=next((c for c in parts if c.lower().strip() in {"row","row_id","row_index","row_position","row_idx","source_row","student_index","index","student_id"}),None)
    if row_col is None:
        raise ValueError(f"No row-position column found: {list(parts)}")
    rows=parts[row_col].astype(int).to_numpy()
    if sorted(rows.tolist())!=list(range(len(data))):
        raise ValueError("Partition does not map each zero-based dataset row exactly once.")
    develop=data.iloc[parts.loc[parts[fold_col].astype(int)>0,row_col].astype(int).to_numpy()]
    grade=develop["Curricular units 1st sem (grade)"].to_numpy()
    age=develop["Age at enrollment"].to_numpy()
    if (len(develop),int((grade==0).sum()),int((age>34).sum()))!=(3539,594,346):
        raise ValueError("Development counts do not match the audited report.")
    assert np.isclose(grade[grade>0].min(),9.8)
    fig,axes=canvas("Two distributions, one important caveat","00 / DEVELOPMENT DATA  •  3,539 students  •  observations retained")
    ax=axes[0]
    bins=np.arange(-.25,20.251,.5)
    counts,edges=np.histogram(grade,bins=bins)
    centers=(edges[:-1]+edges[1:])/2
    ax.bar(centers,counts,width=.44,color=[PINK if c==0 else CYAN for c in centers],alpha=.92)
    ax.set_title("A  /  Recorded semester grade",loc="left",fontweight="bold",pad=12)
    ax.set_xlim(-.5,20.5); ax.set_xlabel("Grade points (0–20)"); ax.set_ylabel("Students")
    ax.text(1.1,594,"594 zeros",color=PINK,fontweight="bold",va="center")
    ax.text(9.8,525,"Positive grades start at 9.8",color=CYAN,fontsize=9)
    ax=axes[1]
    a=np.arange(17,71)
    counts=np.array([(age==v).sum() for v in a])
    ax.bar(a,counts,width=.82,color=[PINK if v>34 else CYAN for v in a],alpha=.9)
    ax.axvline(34.5,color=PINK,ls="--",lw=1.5)
    ax.set_title("B  /  Age at enrollment",loc="left",fontweight="bold",pad=12)
    ax.set_xlim(16,71); ax.set_xlabel("Age (years)"); ax.set_ylabel("Students")
    ax.text(36,max(counts)*.81,"346 over age 34",color=PINK,fontweight="bold")
    save(fig,"01-distributions","IQR screening flagged older students; no observations were deleted.")

if __name__=="__main__":
    summaries()
    distributions()
