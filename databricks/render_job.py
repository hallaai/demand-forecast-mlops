"""Draw the job as a task graph (like the Databricks Jobs UI) and a run-history table, from the
local replay log. These are documentation images, not screenshots of a workspace."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

GREEN, INK, BLUE, GREY = "#2e7d32", "#1d2633", "#2b6cb0", "#8a97a6"


def job_graph(path="docs/job_graph.png"):
    fig, ax = plt.subplots(figsize=(11, 3.2), dpi=140); ax.axis("off")
    ax.set_xlim(0, 112); ax.set_ylim(-1, 26)
    nodes = {
        "ingest": (2, 14, "ingest", "DLT: sales_ingest", "#6a1b9a"),
        "medallion": (20, 14, "medallion", "silver→gold", GREEN),
        "train": (38, 14, "train", "fit + register", GREEN),
        "forecast": (56, 14, "forecast_compare", "score @champion", GREEN),
        "monitor": (74, 14, "monitor", "why did it change?", GREEN),
        "drift": (92, 14, "drift_check", "retrain = true ?", BLUE),
        "retrain": (92, 2, "retrain_on_drift", "only if true", GREY),
        "reconcile": (38, 2, "reconcile", "1 task per category", GREEN),
        "scenarios": (56, 2, "scenarios", "1 task per product", GREEN),
    }
    for key,(x,y,title,sub,color) in nodes.items():
        h = 7
        ax.add_patch(FancyBboxPatch((x,y),15,h,boxstyle="round,pad=0.3",fc="white",ec=color,lw=2))
        ax.add_patch(plt.Rectangle((x,y+h-1.1),15,1.1,color=color))
        ax.text(x+7.5,y+h-3.0,title,ha="center",va="center",fontsize=9,weight="bold",color=INK)
        ax.text(x+7.5,y+1.6,sub,ha="center",va="center",fontsize=7.5,color=GREY)
    def arrow(a,b,ya=None,yb=None):
        x0=nodes[a][0]+15; y0=ya or nodes[a][1]+3.5
        x1=nodes[b][0];    y1=yb or nodes[b][1]+3.5
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="->",mutation_scale=14,color=GREY,lw=1.4))
    arrow("ingest","medallion"); arrow("medallion","train"); arrow("train","forecast"); arrow("forecast","monitor"); arrow("monitor","drift"); arrow("reconcile","scenarios")
    ax.add_patch(FancyArrowPatch((35,15),(38,7),arrowstyle="->",mutation_scale=14,color=GREY,lw=1.4))
    ax.add_patch(FancyArrowPatch((99.5,13.6),(99.5,9.6),arrowstyle="->",mutation_scale=14,color=GREY,lw=1.4))
    ax.text(100.3,11.2,"true",fontsize=7,color=GREEN)
    ax.text(0,24,"Job: demand_forecast_weekly  ·  schedule: Mondays 06:00 Europe/Helsinki  ·  runs as service principal",
            fontsize=9.5,color=INK,weight="bold")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def run_history(path="docs/run_history.png", env="dev"):
    log = json.loads(Path(f"artifacts/run_{env}.json").read_text())
    rows = log["retrains"][:7]
    fig, ax = plt.subplots(figsize=(8, 2.8), dpi=140); ax.axis("off")
    headers = ["Run (week)", "Reason", "Model version", "champion alias"]
    data = []
    for i,r in enumerate(rows):
        v = i+1
        data.append([r["week"], r["reason"], f"v{v}", "→ moved here" ])
    tbl = ax.table(cellText=data, colLabels=headers, loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 1.5)
    for (row,col),cell in tbl.get_celld().items():
        cell.set_edgecolor("#dfe3e8")
        if row==0:
            cell.set_facecolor("#1d2633"); cell.set_text_props(color="white", weight="bold")
        elif data[row-1][1]=="drift":
            cell.set_facecolor("#fdecea")
    ax.set_title("Run history: every retrain is a model version; champion moves to the newest that passes",
                 fontsize=10, loc="left", color=INK, pad=12)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    Path("docs").mkdir(exist_ok=True)
    job_graph(); run_history()
    print("saved docs/job_graph.png and docs/run_history.png")
