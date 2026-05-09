"""
analyze_continuous.py
---------------------
K-means 4-cluster behavioral classification of pump.fun token creators.

Replaces the defunct 2×2 threshold scheme with an empirically derived
clustering on four creator-level behavioral features:

  log_vel        -- log1p(tokens_created / active_days)  [from creator_summary.csv]
  empty_rate     -- fraction of creator's tokens with no description
  frac_ai        -- fraction of creator's tokens with desc_ai_score > 0
  desc_diversity -- unique-description rate among creator's non-empty tokens

K-means (k=4, StandardScaler, seed 42, n_init=20) yields four stable clusters
sorted by median launch velocity:

  High-Velocity Bots   -- very high velocity, high empty_rate, frac_ai ≈ 0
  Passive Launchers    -- moderate velocity, very high empty_rate, frac_ai ≈ 0
  AI-Content Creators  -- moderate velocity, low empty_rate, frac_ai ≈ 0.80
  Organic Creators     -- low velocity, low empty_rate, frac_ai ≈ 0.25

Requires:
  run_ai_analysis.py to have been run first (produces SCORES_CSV + CREATOR_CSV).

Outputs -> data/processed/
  cluster_summary.csv
  kruskal_cluster.txt
  regression_results.txt

Outputs -> paper/figures/
  density_2d.png
  quadrant_outcomes.png
  graduation_heatmap_2d.png
  regression_coefficients.png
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

try:
    import statsmodels.api as sm
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("  statsmodels not available -- regression tables will be skipped")

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).parent.parent            # botfarm_AIES_ver2/
PROC_DIR       = ROOT / "data" / "processed"
FIGURES_DIR    = ROOT / "paper" / "figures"
SCORES_CSV     = PROC_DIR / "collected_ai_scores.csv"
CREATOR_CSV    = PROC_DIR / "creator_profiles.csv"
CREATOR_SUM    = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)

# ── Cluster constants ──────────────────────────────────────────────────────────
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

# K-means settings
KMEANS_K        = 4
KMEANS_SEED     = 42
KMEANS_N_INIT   = 20
KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load token scores + creator features; return (token_df, creator_feat_df).

    creator_feat_df has one row per creator with columns:
      creator_wallet, vel_dune, empty_rate, frac_ai, desc_diversity, log_vel
    """
    print(f"  Scores  : {SCORES_CSV}")
    df = pd.read_csv(SCORES_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["desc_ai_score"] = (
        pd.to_numeric(df["desc_ai_score"], errors="coerce").fillna(0.0).clip(0, 1)
    )

    print(f"  Creator : {CREATOR_CSV}")
    creator = pd.read_csv(CREATOR_CSV, low_memory=False)
    creator.columns = [c.strip() for c in creator.columns]
    creator["empty_rate"] = pd.to_numeric(
        creator["empty_rate"], errors="coerce"
    ).fillna(0.0).clip(0, 1)
    creator["desc_diversity"] = pd.to_numeric(
        creator.get("desc_diversity", pd.Series(np.nan, index=creator.index)),
        errors="coerce",
    ).fillna(0.0).clip(0, 1)

    # ── frac_ai: fraction of each creator's tokens with desc_ai_score > 0 ──
    frac_ai = (
        df.groupby("creator_wallet")["desc_ai_score"]
        .apply(lambda x: (x > 0).mean())
        .rename("frac_ai")
        .reset_index()
    )
    creator = creator.merge(frac_ai, on="creator_wallet", how="left")
    creator["frac_ai"] = creator["frac_ai"].fillna(0.0)

    # ── vel_dune: true tokens-per-day from Dune creator_summary.csv ──────────
    if CREATOR_SUM.exists():
        print(f"  Summary : {CREATOR_SUM}")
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
        print(f"  WARNING: {CREATOR_SUM} not found — using token_count as velocity fallback")
        creator["vel_dune"] = pd.to_numeric(
            creator.get("token_count", creator.get("velocity", pd.Series(1, index=creator.index))),
            errors="coerce",
        ).fillna(1).clip(lower=1)

    creator["vel_dune"] = creator["vel_dune"].fillna(1.0).clip(lower=0)
    creator["log_vel"]  = np.log1p(creator["vel_dune"])

    # ── mean_nonzero_genai (kept for regression / density plot) ──────────────
    mean_nz = (
        df[df["desc_ai_score"] > 0]
        .groupby("creator_wallet")["desc_ai_score"]
        .mean()
        .rename("mean_nonzero_genai")
        .reset_index()
    )
    creator = creator.merge(mean_nz, on="creator_wallet", how="left")
    creator["mean_nonzero_genai"] = (
        pd.to_numeric(creator["mean_nonzero_genai"], errors="coerce")
        .fillna(0.0).clip(0, 1)
    )

    # ── Merge creator features back to token level ────────────────────────────
    creator_cols = [
        "creator_wallet", "empty_rate", "desc_diversity",
        "frac_ai", "vel_dune", "log_vel", "mean_nonzero_genai",
    ]
    df = df.merge(
        creator[[c for c in creator_cols if c in creator.columns]],
        on="creator_wallet", how="left",
    )
    df.rename(columns={"empty_rate": "automation_level"}, inplace=True)

    # numeric coercion
    for col in ["desc_ai_score", "automation_level", "mean_nonzero_genai",
                "reply_count", "usd_market_cap", "market_cap"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "is_complete" in df.columns:
        df["is_complete"] = df["is_complete"].astype(bool)

    df["automation_level"]   = df["automation_level"].fillna(0.0).clip(0, 1)
    df["mean_nonzero_genai"] = df["mean_nonzero_genai"].fillna(0.0).clip(0, 1)
    df["desc_ai_score"]      = df["desc_ai_score"].fillna(0.0).clip(0, 1)
    # log_velocity kept for regression (uses collected token_count proxy)
    df["log_velocity"] = np.log10(
        pd.to_numeric(
            df.get("tokens_created_by_creator",
                   pd.Series(1, index=df.index)),
            errors="coerce",
        ).fillna(1).clip(lower=1)
    )

    cap_col = "usd_market_cap" if "usd_market_cap" in df.columns else "market_cap"
    df["mcap"] = pd.to_numeric(
        df.get(cap_col, pd.Series(np.nan, index=df.index)), errors="coerce"
    ).clip(0)

    print(f"  {len(df):,} tokens  |  {df['creator_wallet'].nunique():,} creators")

    # Build creator-level feature dataframe (one row per creator)
    creator_feats = creator[
        [c for c in KMEANS_FEATURES + ["creator_wallet", "vel_dune"]
         if c in creator.columns]
    ].drop_duplicates("creator_wallet").reset_index(drop=True)
    for f in KMEANS_FEATURES:
        if f not in creator_feats.columns:
            creator_feats[f] = 0.0
        creator_feats[f] = creator_feats[f].fillna(0.0)

    return df, creator_feats


# ══════════════════════════════════════════════════════════════════════════════
# CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════

def assign_cluster(
    df: pd.DataFrame,
    creator_feats: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit K-means on creator-level features, assign stable cluster names,
    map cluster label back to token-level df.

    Cluster naming logic (deterministic):
      1. Sort 4 raw clusters by median vel_dune ascending.
      2. Raw cluster with rank 3 (highest velocity) → High-Velocity Bots.
      3. Among ranks 0-2, the one with highest median frac_ai → AI-Content Creators.
      4. Among the remaining 2, the one with lower median empty_rate → Organic Creators.
      5. Last remaining → Passive Launchers.

    Returns (token_df_with_cluster, creator_feats_with_cluster).
    """
    X = creator_feats[KMEANS_FEATURES].values
    Xs = StandardScaler().fit_transform(X)

    km = KMeans(n_clusters=KMEANS_K, random_state=KMEANS_SEED, n_init=KMEANS_N_INIT)
    raw_labels = km.fit_predict(Xs)
    creator_feats = creator_feats.copy()
    creator_feats["_raw_cluster"] = raw_labels

    # ── Assign stable names ───────────────────────────────────────────────────
    cluster_stats = (
        creator_feats.groupby("_raw_cluster")
        .agg(
            med_vel=("vel_dune", "median"),
            med_frac_ai=("frac_ai", "median"),
            med_empty=("empty_rate", "median"),
        )
    )

    remaining = list(cluster_stats.index)
    name_map: dict[int, str] = {}

    # Step 1: highest velocity → High-Velocity Bots
    hv = cluster_stats.loc[remaining, "med_vel"].idxmax()
    name_map[hv] = "High-Velocity Bots"
    remaining.remove(hv)

    # Step 2: highest frac_ai → AI-Content Creators
    ai = cluster_stats.loc[remaining, "med_frac_ai"].idxmax()
    name_map[ai] = "AI-Content Creators"
    remaining.remove(ai)

    # Step 3: lowest empty_rate → Organic Creators
    org = cluster_stats.loc[remaining, "med_empty"].idxmin()
    name_map[org] = "Organic Creators"
    remaining.remove(org)

    # Step 4: last → Passive Launchers
    name_map[remaining[0]] = "Passive Launchers"

    creator_feats["cluster"] = creator_feats["_raw_cluster"].map(name_map)
    creator_feats.drop(columns=["_raw_cluster"], inplace=True)

    # Print cluster diagnostics
    print("\n  K-means cluster diagnostics:")
    print(f"  {'Cluster':<25} {'N_wal':>6} {'med_vel':>8} {'med_empty':>10} "
          f"{'med_frac_ai':>12} {'med_desc_div':>13}")
    for cl in CLUSTER_ORDER:
        g = creator_feats[creator_feats["cluster"] == cl]
        if len(g) == 0:
            continue
        print(
            f"  {cl:<25} {len(g):>6,} {g['vel_dune'].median():>8.1f} "
            f"{g['empty_rate'].median():>10.3f} "
            f"{g['frac_ai'].median():>12.3f} "
            f"{g['desc_diversity'].median():>13.3f}"
        )

    # Map cluster label to token-level df
    wallet_to_cluster = creator_feats.set_index("creator_wallet")["cluster"]
    df = df.copy()
    df["cluster"] = df["creator_wallet"].map(wallet_to_cluster)

    return df, creator_feats


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def build_cluster_summary(
    df: pd.DataFrame,
    creator_feats: pd.DataFrame,
) -> pd.DataFrame:
    total_tokens   = len(df)
    total_wallets  = creator_feats["creator_wallet"].nunique()
    rows = []
    for cl in CLUSTER_ORDER:
        g  = df[df["cluster"] == cl]
        gc = creator_feats[creator_feats["cluster"] == cl]
        row: dict = {
            "cluster":          cl,
            "n_tokens":         len(g),
            "pct_of_tokens":    round(len(g) / total_tokens * 100, 2),
            "n_wallets":        len(gc),
            "pct_of_wallets":   round(len(gc) / total_wallets * 100, 2),
            "median_vel_dune":  round(gc["vel_dune"].median(), 1),
            "median_empty_rate": round(gc["empty_rate"].median(), 3),
            "median_frac_ai":   round(gc["frac_ai"].median(), 3),
            "median_desc_div":  round(gc["desc_diversity"].median(), 3),
        }
        if "desc_ai_score" in g.columns:
            row["mean_desc_ai_score"] = round(g["desc_ai_score"].mean(), 3)
        if "reply_count" in g.columns:
            row["median_reply_count"] = g["reply_count"].median()
            row["pct_any_reply"]      = round((g["reply_count"] > 0).mean() * 100, 2)
        if "is_complete" in g.columns:
            row["graduation_rate_pct"] = round(
                g["is_complete"].astype(float).mean() * 100, 3
            )
        if "mcap" in g.columns:
            row["median_usd_mcap"] = round(g["mcap"].median(), 2)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(PROC_DIR / "cluster_summary.csv", index=False)
    print("  Saved: cluster_summary.csv")
    return out


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def plot_density_2d(df: pd.DataFrame) -> None:
    """2D density of automation_level × desc_ai_score (continuous axes, no thresholds)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Full ecosystem
    hb = axes[0].hexbin(
        df["automation_level"], df["desc_ai_score"],
        gridsize=60, cmap="YlOrRd", bins="log", mincnt=1,
    )
    fig.colorbar(hb, ax=axes[0]).set_label("log10(token count)")
    axes[0].set_xlabel("Automation level (creator empty rate)")
    axes[0].set_ylabel("GenAI level (desc AI score)")
    axes[0].set_title(
        f"Full ecosystem: automation × GenAI joint distribution\n({len(df):,} tokens)"
    )

    # Zoom: GenAI-positive tokens only
    sub = df[df["desc_ai_score"] > 0.05]
    hb2 = axes[1].hexbin(
        sub["automation_level"], sub["desc_ai_score"],
        gridsize=50, cmap="PuBu", bins="log", mincnt=1,
    )
    fig.colorbar(hb2, ax=axes[1]).set_label("log10(token count)")
    axes[1].set_xlabel("Automation level (creator empty rate)")
    axes[1].set_ylabel("GenAI level (desc AI score)")
    axes[1].set_title(
        f"Zoom: tokens with AI score > 0.05\n"
        f"({len(sub):,} tokens, {len(sub)/len(df)*100:.1f}% of total)"
    )

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "density_2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: density_2d.png")


def plot_quadrant_outcomes(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    """3-panel bar chart: graduation rate, % with reply, by cluster."""
    clusters = [cl for cl in CLUSTER_ORDER if cl in summary["cluster"].values]
    colors   = [CLUSTER_COLORS[cl] for cl in clusters]
    xlabels  = [SHORT_LABELS[cl] for cl in clusters]
    x = np.arange(len(clusters)); w = 0.6

    panels = []
    if "graduation_rate_pct" in summary.columns:
        panels.append(("graduation_rate_pct", "Graduation rate (%)",
                       "Bonding-curve graduation\nby cluster", "{:.2f}%"))
    if "pct_any_reply" in summary.columns:
        panels.append(("pct_any_reply", "% tokens with >=1 reply",
                       "Community engagement\nby cluster", "{:.1f}%"))

    if not panels:
        print("  Skipping quadrant_outcomes: no outcome columns")
        return

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels) + 1, 5))
    if len(panels) == 1:
        axes = [axes]

    for ax, (col, ylabel, title, fmt) in zip(axes, panels):
        vals = [summary[summary["cluster"] == cl][col].values[0] for cl in clusters]
        bars = ax.bar(x, vals, w, color=colors, edgecolor="white")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                fmt.format(v), ha="center", va="bottom", fontsize=7, rotation=20,
            )
        ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "quadrant_outcomes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quadrant_outcomes.png")


def plot_graduation_heatmap_2d(df: pd.DataFrame) -> None:
    """Graduation rate as a 2D heatmap across quintile bins of
    automation_level × desc_ai_score. Visualizes the regression surface."""
    sub = df.dropna(subset=["automation_level", "desc_ai_score", "is_complete"]).copy()
    sub["auto_bin"]  = pd.qcut(sub["automation_level"], q=5, duplicates="drop")
    sub["genai_bin"] = pd.qcut(sub["desc_ai_score"],    q=5, duplicates="drop")
    pivot = (
        sub.groupby(["auto_bin", "genai_bin"], observed=True)["is_complete"]
        .mean().unstack() * 100
    )

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".2f",
                cbar_kws={"label": "Graduation rate (%)"})
    ax.set_xlabel("GenAI level (quintile bins of desc_ai_score)")
    ax.set_ylabel("Automation level (quintile bins of creator empty_rate)")
    ax.set_title("Token graduation rate by automation × GenAI level\n(quintile bins)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "graduation_heatmap_2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: graduation_heatmap_2d.png")


def plot_regression_coefficients(results: dict) -> None:
    """Coefficient plot: standardized beta for GenAI vs automation per outcome."""
    if not results:
        return
    outcomes = list(results.keys())
    genai_pts, auto_pts, genai_cis, auto_cis = [], [], [], []
    for res in results.values():
        p, ci = res.params, res.conf_int()
        genai_pts.append(p.get("genai_score_std", np.nan))
        auto_pts.append(p.get("automation_std",   np.nan))
        g_ci = (ci.loc["genai_score_std"].values
                if "genai_score_std" in ci.index else [np.nan, np.nan])
        a_ci = (ci.loc["automation_std"].values
                if "automation_std" in ci.index else [np.nan, np.nan])
        genai_cis.append(g_ci); auto_cis.append(a_ci)

    x = np.arange(len(outcomes))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    for i, (ge, ae, gci, aci) in enumerate(
        zip(genai_pts, auto_pts, genai_cis, auto_cis)
    ):
        if not np.isnan(ge):
            ax.errorbar(i - 0.15, ge,
                        yerr=[[ge - gci[0]], [gci[1] - ge]],
                        fmt="o", color="#CCB974", capsize=4, ms=8,
                        label="GenAI level" if i == 0 else "")
        if not np.isnan(ae):
            ax.errorbar(i + 0.15, ae,
                        yerr=[[ae - aci[0]], [aci[1] - ae]],
                        fmt="s", color="#C44E52", capsize=4, ms=8,
                        label="Automation level" if i == 0 else "")
    ax.set_xticks(x)
    ax.set_xticklabels([o.replace("_", "\n") for o in outcomes], fontsize=9)
    ax.set_ylabel("Standardized coefficient (beta)")
    ax.set_title(
        "Marginal effects of GenAI level and automation level\n"
        "on token market outcomes (OLS, standardized predictors)"
    )
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_coefficients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: regression_coefficients.png")


# ══════════════════════════════════════════════════════════════════════════════
# STATISTICS + REGRESSION
# ══════════════════════════════════════════════════════════════════════════════

def run_kruskal_cluster(df: pd.DataFrame) -> str:
    cols = [c for c in ["reply_count", "mcap", "desc_ai_score", "automation_level"]
            if c in df.columns]
    lines = [
        "Kruskal-Wallis H tests: token outcomes across 4 behavioral clusters",
        "=" * 60,
    ]
    for col in cols:
        groups = [df[df["cluster"] == cl][col].dropna().values
                  for cl in CLUSTER_ORDER if cl in df["cluster"].unique()]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) < 2:
            continue
        h, p = stats.kruskal(*groups)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        lines.append(f"  {col:<32} H={h:.2f}  p={p:.2e}  {sig}")

    lines.append("\nMann-Whitney U: High-Velocity Bots vs Organic Creators")
    for col in cols:
        a = df[df["cluster"] == "High-Velocity Bots"][col].dropna()
        b = df[df["cluster"] == "Organic Creators"][col].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
        lines.append(
            f"  {col:<32} U={u:.0f}  p={p:.3e}  {sig}  "
            f"(median: {a.median():.3f} vs {b.median():.3f})"
        )
    return "\n".join(lines)


def run_regressions(df: pd.DataFrame) -> dict:
    """OLS: outcome ~ genai_score + automation_level + log_velocity (standardized)."""
    if not HAS_SM:
        return {}

    sub = df.dropna(subset=["desc_ai_score", "automation_level", "log_velocity"]).copy()
    for src, dst in [("desc_ai_score",   "genai_score_std"),
                     ("automation_level", "automation_std"),
                     ("log_velocity",     "log_velocity_std")]:
        mu, sigma = sub[src].mean(), sub[src].std()
        sub[dst] = (sub[src] - mu) / (sigma if sigma > 0 else 1)

    X_cols = ["genai_score_std", "automation_std", "log_velocity_std"]
    outcomes = []
    if "reply_count" in sub.columns:
        outcomes.append(("log_reply",   np.log1p(sub["reply_count"].fillna(0))))
    if "mcap" in sub.columns:
        outcomes.append(("log_mcap",    np.log1p(sub["mcap"].fillna(0))))
    if "is_complete" in sub.columns:
        outcomes.append(("is_complete", sub["is_complete"].astype(float)))

    X = sm.add_constant(sub[X_cols])
    results = {}
    lines = [
        "OLS Regression Results (standardized predictors)", "=" * 60,
        "Outcome ~ GenAI_level + Automation_level + log(velocity)", "",
    ]

    for name, y in outcomes:
        try:
            res = sm.OLS(y, X).fit()
            results[name] = res
            lines += [
                f"--- {name} ---",
                f"  R2 = {res.rsquared:.4f}  |  N = {res.nobs:,.0f}",
                f"  {'Predictor':<25} {'beta':>8} {'SE':>8} {'p':>12}",
                f"  {'-'*57}",
            ]
            for var in X_cols:
                if var in res.params.index:
                    b, se, p = res.params[var], res.bse[var], res.pvalues[var]
                    sig = ("***" if p < 0.001 else
                           ("**" if p < 0.01 else ("*" if p < 0.05 else "")))
                    lines.append(f"  {var:<25} {b:>8.4f} {se:>8.4f} {p:>12.4e} {sig}")
            lines.append("")
        except Exception as e:
            lines.append(f"  {name}: failed -- {e}\n")

    report = "\n".join(lines)
    print(report)
    (PROC_DIR / "regression_results.txt").write_text(report)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("K-means Behavioral Cluster Analysis")
    print("=" * 60)

    print("\nLoading data...")
    df, creator_feats = load_data()

    print("\nFitting K-means clusters...")
    df, creator_feats = assign_cluster(df, creator_feats)

    print("\nCluster token distribution:")
    for cl in CLUSTER_ORDER:
        n = (df["cluster"] == cl).sum()
        nw = (creator_feats["cluster"] == cl).sum()
        print(f"  {cl:<25} {n:>8,} tokens  ({n/len(df)*100:.1f}%)  "
              f"{nw:>6,} wallets")

    print("\n[1/5] Cluster summary table...")
    summary = build_cluster_summary(df, creator_feats)
    cols = ["cluster", "n_tokens", "pct_of_tokens", "n_wallets",
            "graduation_rate_pct", "pct_any_reply", "median_vel_dune"]
    print(summary[[c for c in cols if c in summary.columns]].to_string(index=False))

    print("\n[2/5] Kruskal-Wallis tests across clusters...")
    kruskal = run_kruskal_cluster(df)
    print(kruskal)
    (PROC_DIR / "kruskal_cluster.txt").write_text(kruskal)

    print("\n[3/5] Regression analysis...")
    results = run_regressions(df)

    print("\n[4/5] Figures...")
    plot_density_2d(df)
    plot_quadrant_outcomes(df, summary)
    if "is_complete" in df.columns:
        plot_graduation_heatmap_2d(df)
    if results:
        plot_regression_coefficients(results)

    print(f"\nDone. Outputs in {PROC_DIR}")


if __name__ == "__main__":
    main()
