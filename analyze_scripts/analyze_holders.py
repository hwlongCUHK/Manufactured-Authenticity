"""
analyze_holders.py
------------------
Holder concentration analysis using the K-means 4-cluster behavioral framework.

Reads top-holder data collected by collect_top_holders.py, replicates the
exact K-means cluster assignment from analyze_continuous.py, and computes
concentration statistics (HHI, top-N%) by cluster.

Inputs:
  data/processed/holder_hhi_by_class.csv   -- per-token HHI
  data/processed/collected_ai_scores.csv
  data/processed/creator_profiles.csv
  data/raw/pumpfun_data/creator_summary.csv

Outputs -> data/processed/
  holder_hhi_by_cluster.csv
  kruskal_hhi.txt

Outputs -> paper/figures/
  hhi_by_quadrant.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent            # botfarm_AIES_ver2/
PROC_DIR    = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "paper" / "figures"
HHI_CSV     = PROC_DIR / "holder_hhi_by_class.csv"
SCORES_CSV  = PROC_DIR / "collected_ai_scores.csv"
CREATOR_CSV = PROC_DIR / "creator_profiles.csv"
CREATOR_SUM = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Cluster constants (must match analyze_continuous.py) ───────────────────────
CLUSTER_ORDER = [
    "High-Velocity Bots",
    "Passive Launchers",
    "AI-Content Creators",
    "Organic Creators",
]
CLUSTER_COLORS = {
    "High-Velocity Bots":  "#C44E52",
    "Passive Launchers":   "#DD8452",
    "AI-Content Creators": "#CCB974",
    "Organic Creators":    "#55A868",
}
SHORT_LABELS = {
    "High-Velocity Bots":  "High-Vel\nBots",
    "Passive Launchers":   "Passive\nLaunchers",
    "AI-Content Creators": "AI-Content\nCreators",
    "Organic Creators":    "Organic\nCreators",
}

# K-means settings (must exactly match analyze_continuous.py)
KMEANS_K        = 4
KMEANS_SEED     = 42
KMEANS_N_INIT   = 20
KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]


# ══════════════════════════════════════════════════════════════════════════════
# CLUSTER ASSIGNMENT (replicates analyze_continuous.py exactly)
# ══════════════════════════════════════════════════════════════════════════════

def build_creator_clusters() -> pd.DataFrame:
    """Replicate the exact K-means procedure from analyze_continuous.py to get
    a creator_wallet → cluster mapping.

    Returns a DataFrame with columns: creator_wallet, cluster.
    """
    # ── Load token scores for frac_ai ────────────────────────────────────────
    scores = pd.read_csv(SCORES_CSV, usecols=["token_address", "creator_wallet",
                                              "desc_ai_score"], low_memory=False)
    scores["desc_ai_score"] = pd.to_numeric(
        scores["desc_ai_score"], errors="coerce"
    ).fillna(0.0)
    frac_ai = (
        scores.groupby("creator_wallet")["desc_ai_score"]
        .apply(lambda x: (x > 0).mean())
        .rename("frac_ai")
        .reset_index()
    )

    # ── Load creator profiles (empty_rate, desc_diversity) ───────────────────
    creator = pd.read_csv(CREATOR_CSV, usecols=["creator_wallet", "empty_rate",
                                                "desc_diversity"], low_memory=False)
    creator.columns = [c.strip() for c in creator.columns]
    creator["empty_rate"] = pd.to_numeric(
        creator["empty_rate"], errors="coerce"
    ).fillna(0.0).clip(0, 1)
    creator["desc_diversity"] = pd.to_numeric(
        creator.get("desc_diversity", pd.Series(np.nan, index=creator.index)),
        errors="coerce",
    ).fillna(0.0).clip(0, 1)

    creator = creator.merge(frac_ai, on="creator_wallet", how="left")
    creator["frac_ai"] = creator["frac_ai"].fillna(0.0)

    # ── Load vel_dune from creator_summary.csv ────────────────────────────────
    if CREATOR_SUM.exists():
        csum = pd.read_csv(
            CREATOR_SUM,
            usecols=["creator_wallet", "tokens_created", "active_days"],
            low_memory=False,
        )
        csum["tokens_created"] = pd.to_numeric(
            csum["tokens_created"], errors="coerce"
        ).fillna(0)
        csum["active_days"] = pd.to_numeric(
            csum["active_days"], errors="coerce"
        ).fillna(1).clip(lower=1)
        csum["vel_dune"] = csum["tokens_created"] / csum["active_days"]
        creator = creator.merge(
            csum[["creator_wallet", "vel_dune"]], on="creator_wallet", how="left"
        )
    else:
        creator["vel_dune"] = 1.0

    creator["vel_dune"] = creator["vel_dune"].fillna(1.0).clip(lower=0)
    creator["log_vel"]  = np.log1p(creator["vel_dune"])

    # ── K-means ───────────────────────────────────────────────────────────────
    for f in KMEANS_FEATURES:
        if f not in creator.columns:
            creator[f] = 0.0
        creator[f] = creator[f].fillna(0.0)

    X  = creator[KMEANS_FEATURES].values
    Xs = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=KMEANS_K, random_state=KMEANS_SEED, n_init=KMEANS_N_INIT)
    creator["_raw"] = km.fit_predict(Xs)

    # ── Stable cluster naming (same logic as analyze_continuous.py) ───────────
    cs = creator.groupby("_raw").agg(
        med_vel=("vel_dune", "median"),
        med_frac_ai=("frac_ai", "median"),
        med_empty=("empty_rate", "median"),
    )
    remaining = list(cs.index)
    name_map: dict[int, str] = {}

    hv = cs.loc[remaining, "med_vel"].idxmax()
    name_map[hv] = "High-Velocity Bots"; remaining.remove(hv)

    ai = cs.loc[remaining, "med_frac_ai"].idxmax()
    name_map[ai] = "AI-Content Creators"; remaining.remove(ai)

    org = cs.loc[remaining, "med_empty"].idxmin()
    name_map[org] = "Organic Creators"; remaining.remove(org)

    name_map[remaining[0]] = "Passive Launchers"

    creator["cluster"] = creator["_raw"].map(name_map)
    return creator[["creator_wallet", "cluster"]].drop_duplicates("creator_wallet")


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_and_join() -> pd.DataFrame:
    """Load HHI data and join cluster assignments."""
    print(f"  HHI data   : {HHI_CSV}")
    df = pd.read_csv(HHI_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]

    for col in ["hhi", "top1_pct", "top5_pct", "top10_pct"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print("  Building cluster assignments...")
    cluster_map = build_creator_clusters()

    # Drop any stale quadrant column and join fresh cluster
    df = df.drop(columns=["quadrant", "cluster"], errors="ignore")
    df = df.merge(cluster_map, on="creator_wallet", how="left")
    df = df.dropna(subset=["cluster"])
    df = df[df["cluster"].isin(CLUSTER_ORDER)]

    print(f"  {len(df):,} tokens with holder data")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY + TESTS
# ══════════════════════════════════════════════════════════════════════════════

def build_hhi_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cl in CLUSTER_ORDER:
        g = df[df["cluster"] == cl].dropna(subset=["hhi"])
        if len(g) == 0:
            continue
        rows.append({
            "cluster":       cl,
            "n_tokens":      len(g),
            "mean_hhi":      round(g["hhi"].mean(), 1),
            "median_hhi":    round(g["hhi"].median(), 1),
            "mean_top1_pct": round(g["top1_pct"].mean(), 2) if "top1_pct" in g else None,
            "mean_top5_pct": round(g["top5_pct"].mean(), 2) if "top5_pct" in g else None,
            "mean_top10_pct": round(g["top10_pct"].mean(), 2) if "top10_pct" in g else None,
        })
    out = pd.DataFrame(rows)
    out.to_csv(PROC_DIR / "holder_hhi_by_cluster.csv", index=False)
    print("  Saved: holder_hhi_by_cluster.csv")
    return out


def run_kruskal(df: pd.DataFrame) -> str:
    cols = [c for c in ["hhi", "top1_pct", "top5_pct", "top10_pct"] if c in df.columns]
    lines = [
        "Kruskal-Wallis H tests: holder concentration across behavioral clusters",
        "=" * 60,
    ]
    for col in cols:
        groups = [df[df["cluster"] == cl][col].dropna().values
                  for cl in CLUSTER_ORDER if cl in df["cluster"].unique()]
        groups = [g for g in groups if len(g) >= 3]
        if len(groups) < 2:
            continue
        h, p = stats.kruskal(*groups)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        lines.append(f"  {col:<18} H={h:.2f}  p={p:.3e}  {sig}")

    lines.append("\nMann-Whitney U: High-Velocity Bots vs Organic Creators")
    for col in cols:
        a = df[df["cluster"] == "High-Velocity Bots"][col].dropna()
        b = df[df["cluster"] == "Organic Creators"][col].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        lines.append(
            f"  {col:<18} U={u:.0f}  p={p:.3e}  {sig}  "
            f"(median: {a.median():.1f} vs {b.median():.1f})"
        )
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def plot_hhi_by_cluster(df: pd.DataFrame) -> None:
    """Two-panel holder concentration figure.

    Left : Box plots of (10,000 − HHI) on a log y-scale.
           Transforms the 'squeeze to top' problem: instead of showing how
           concentrated holders are (all near 10,000), we show how far each
           token departs from full single-holder concentration.
           Organic Creators have a visibly larger deconcentration gap.

    Right: ECDF of top-1 holder % zoomed to the 60–100% window.
           Shows cumulative distributional differences across clusters.
    """
    clusters = [cl for cl in CLUSTER_ORDER if cl in df["cluster"].unique()]
    colors   = [CLUSTER_COLORS[cl] for cl in clusters]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: box plots of (10000 − HHI) on log scale ────────────────────────
    ax = axes[0]
    deconc_data = []
    for cl in clusters:
        raw = df[df["cluster"] == cl]["hhi"].dropna().values
        gap = 10_000 - raw
        gap = np.where(gap <= 0, 0.5, gap)   # log-safe: HHI=10000 → 0.5
        deconc_data.append(gap)

    bp = ax.boxplot(
        deconc_data, patch_artist=True, showfliers=False,
        medianprops=dict(color="black", lw=2),
        whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2),
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(0.78)

    ax.set_yscale("log")
    ax.set_xticks(range(1, len(clusters) + 1))
    ax.set_xticklabels([SHORT_LABELS[cl] for cl in clusters], fontsize=8)
    ax.set_ylabel("10,000 - HHI  (deconcentration gap, log scale)", fontsize=9.5)
    ax.set_title(
        "Holder deconcentration by behavioral cluster\n"
        "(higher = farther from single-holder concentration; log scale)",
        fontsize=9.5,
    )
    ax.grid(axis="y", alpha=0.25)

    # Annotate with original median HHI
    for i, (cl, gap) in enumerate(zip(clusters, deconc_data), start=1):
        med_gap = float(np.median(gap))
        hhi_med = 10_000 - med_gap
        ax.text(i, med_gap * 1.8, f"HHI={hhi_med:,.0f}",
                ha="center", va="bottom", fontsize=7.5, color="#222222")

    # ── Right: ECDF of top-1 holder % (zoomed 60–100%) ───────────────────────
    if "top1_pct" in df.columns:
        ax2 = axes[1]
        for cl, col in zip(clusters, colors):
            vals = np.sort(df[df["cluster"] == cl]["top1_pct"].dropna().values)
            n    = len(vals)
            y    = np.arange(1, n + 1) / n
            med  = float(np.median(vals))
            short = SHORT_LABELS[cl].replace("\n", " ")
            ax2.plot(vals, y, color=col, lw=2.2,
                     label=f"{short}  (median={med:.1f}%)")
            ax2.axvline(med, color=col, lw=1.1, ls="--", alpha=0.55)

        ax2.set_xlim(60, 100.5)
        ax2.set_ylim(0, 1.02)
        ax2.set_xlabel("Top-1 holder % of supply", fontsize=9.5)
        ax2.set_ylabel("Cumulative proportion of tokens", fontsize=9.5)
        ax2.set_title(
            "Top-1 holder concentration by behavioral cluster\n"
            "(ECDF, zoomed 60-100%; dashed = cluster median)",
            fontsize=9.5,
        )
        ax2.legend(fontsize=8.5, loc="upper left", framealpha=0.95)
        ax2.grid(alpha=0.22)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "hhi_by_quadrant.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: hhi_by_quadrant.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("Holder Concentration Analysis (K-means 4-Cluster Framework)")
    print("=" * 60)

    if not HHI_CSV.exists():
        print(f"ERROR: {HHI_CSV} not found. Run collect_top_holders.py first.")
        return

    print("\nLoading data...")
    df = load_and_join()

    print("\nCluster distribution in holder sample:")
    for cl in CLUSTER_ORDER:
        n = (df["cluster"] == cl).sum()
        print(f"  {cl:<25} {n:>6,}")

    print("\n[1/3] HHI summary by cluster...")
    summary = build_hhi_summary(df)
    print(summary.to_string(index=False))

    print("\n[2/3] Statistical tests...")
    report = run_kruskal(df)
    print(report)
    (PROC_DIR / "kruskal_hhi.txt").write_text(report)

    print("\n[3/3] Figures...")
    plot_hhi_by_cluster(df)

    print(f"\nDone. Outputs in {PROC_DIR}")


if __name__ == "__main__":
    main()
