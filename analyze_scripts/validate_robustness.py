"""
validate_robustness.py
----------------------
Addresses two classes of reviewer concerns:

A. K-means clustering validation
   A1. k-selection: inertia, silhouette, Calinski-Harabasz, Davies-Bouldin for k=2..8
   A2. Bootstrap stability: ARI between k=4 full-fit and 80%-subsample fits (n=50)
   A3. Alternative methods: GMM (BIC), hierarchical Ward, HDBSCAN
   A4. Feature ablation: leave-one-feature-out, measure ARI against full k=4 fit
   A5. Cluster feature distributions: boxplots of the 4 K-means features per cluster

B. Regression robustness
   B1. Logistic regression for is_complete (graduation, binary outcome)
   B2. OLS with month-of-launch fixed effects (28 months Jan 2024–Apr 2026)
   B3. Controls added: description length, image_empty

Outputs:
  data/processed/
    clustering_k_selection.csv      -- metrics across k=2..8
    clustering_bootstrap_ari.csv    -- ARI distribution over 50 bootstraps
    clustering_alt_methods.csv      -- GMM BIC, hierarchical + HDBSCAN confusion
    clustering_feature_ablation.csv -- ARI for each leave-one-out feature set
    regression_robustness.txt       -- logistic + month-FE OLS results

  paper/figures/
    k_selection.png                 -- elbow + silhouette plot
    cluster_feature_boxplots.png    -- 4-panel feature distributions by cluster
    regression_robustness_coef.png  -- coefficient comparison across models
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

try:
    import statsmodels.api as sm
    from statsmodels.discrete.discrete_model import Logit
    HAS_SM = True
except ImportError:
    HAS_SM = False
    print("  statsmodels not available — regression robustness will be skipped")

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False
    print("  hdbscan not installed — HDBSCAN comparison will be skipped")

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
PROC_DIR    = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "paper" / "figures"
SCORES_CSV  = PROC_DIR / "collected_ai_scores.csv"
CREATOR_CSV = PROC_DIR / "creator_profiles.csv"
CREATOR_SUM = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.0)

KMEANS_FEATURES = ["log_vel", "empty_rate", "frac_ai", "desc_diversity"]
KMEANS_SEED     = 42
CLUSTER_ORDER   = ["High-Velocity Bots", "Passive Launchers",
                   "AI-Content Creators", "Organic Creators"]
CLUSTER_COLORS  = {
    "High-Velocity Bots":  "#C44E52",
    "Passive Launchers":   "#DD8452",
    "AI-Content Creators": "#CCB974",
    "Organic Creators":    "#55A868",
}

# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING (creator-level features)
# ══════════════════════════════════════════════════════════════════════════════

def load_creator_features() -> pd.DataFrame:
    """Build creator-level feature matrix (same as analyze_continuous.py)."""
    scores = pd.read_csv(SCORES_CSV, usecols=["token_address", "creator_wallet",
                                              "desc_ai_score"], low_memory=False)
    scores["desc_ai_score"] = pd.to_numeric(
        scores["desc_ai_score"], errors="coerce").fillna(0.0)

    frac_ai = (
        scores.groupby("creator_wallet")["desc_ai_score"]
        .apply(lambda x: (x > 0).mean()).rename("frac_ai").reset_index()
    )

    creator = pd.read_csv(CREATOR_CSV, usecols=["creator_wallet", "empty_rate",
                                                "desc_diversity"], low_memory=False)
    creator.columns = [c.strip() for c in creator.columns]
    for col in ["empty_rate", "desc_diversity"]:
        creator[col] = pd.to_numeric(creator[col], errors="coerce").fillna(0.0).clip(0, 1)

    creator = creator.merge(frac_ai, on="creator_wallet", how="left")
    creator["frac_ai"] = creator["frac_ai"].fillna(0.0)

    csum = pd.read_csv(CREATOR_SUM,
                       usecols=["creator_wallet", "tokens_created", "active_days"],
                       low_memory=False)
    csum["active_days"] = pd.to_numeric(csum["active_days"], errors="coerce").fillna(1).clip(1)
    csum["tokens_created"] = pd.to_numeric(csum["tokens_created"], errors="coerce").fillna(0)
    csum["vel_dune"] = csum["tokens_created"] / csum["active_days"]
    creator = creator.merge(csum[["creator_wallet", "vel_dune"]], on="creator_wallet", how="left")
    creator["vel_dune"] = creator["vel_dune"].fillna(1.0).clip(lower=0)
    creator["log_vel"]  = np.log1p(creator["vel_dune"])

    for f in KMEANS_FEATURES:
        creator[f] = creator[f].fillna(0.0)

    return creator.drop_duplicates("creator_wallet").reset_index(drop=True)


def name_clusters(creator_df: pd.DataFrame, raw_labels: np.ndarray) -> pd.Series:
    """Map raw KMeans label integers to stable cluster names."""
    tmp = creator_df.copy()
    tmp["_raw"] = raw_labels
    cs = tmp.groupby("_raw").agg(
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
    return pd.Series(raw_labels).map(name_map)


# ══════════════════════════════════════════════════════════════════════════════
# A. CLUSTERING VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def run_k_selection(X_s: np.ndarray) -> pd.DataFrame:
    """A1: Compute cluster quality metrics for k=2..8."""
    print("\n[A1] K-selection metrics (k=2..8)...")
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=KMEANS_SEED, n_init=20)
        labels = km.fit_predict(X_s)
        sil = silhouette_score(X_s, labels, sample_size=min(10000, len(X_s)),
                               random_state=KMEANS_SEED)
        ch  = calinski_harabasz_score(X_s, labels)
        db  = davies_bouldin_score(X_s, labels)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": sil, "calinski_harabasz": ch, "davies_bouldin": db})
        print(f"  k={k}: sil={sil:.4f}  CH={ch:.1f}  DB={db:.4f}  inertia={km.inertia_:.1f}")
    return pd.DataFrame(rows)


def run_bootstrap_stability(creator_df: pd.DataFrame, X_s: np.ndarray,
                            n_boot: int = 50) -> pd.DataFrame:
    """A2: Bootstrap stability — ARI between full k=4 fit and 80%-subsample fits."""
    print(f"\n[A2] Bootstrap stability (k=4, n={n_boot} bootstraps)...")
    km_full = KMeans(n_clusters=4, random_state=KMEANS_SEED, n_init=20)
    full_labels = km_full.fit_predict(X_s)

    rng = np.random.default_rng(KMEANS_SEED)
    aris = []
    n = len(X_s)
    for i in range(n_boot):
        idx = rng.choice(n, size=int(0.80 * n), replace=False)
        km_sub = KMeans(n_clusters=4, random_state=int(rng.integers(1000)), n_init=10)
        sub_labels = np.full(n, -1, dtype=int)
        sub_labels[idx] = km_sub.fit_predict(X_s[idx])
        mask = sub_labels >= 0
        ari = adjusted_rand_score(full_labels[mask], sub_labels[mask])
        aris.append(ari)
        if (i + 1) % 10 == 0:
            print(f"  bootstrap {i+1}/{n_boot}  ARI so far: mean={np.mean(aris):.4f}")

    result = pd.DataFrame({"bootstrap_ari": aris})
    print(f"  ARI: mean={result['bootstrap_ari'].mean():.4f}  "
          f"std={result['bootstrap_ari'].std():.4f}  "
          f"min={result['bootstrap_ari'].min():.4f}")
    return result


def run_alternative_methods(creator_df: pd.DataFrame, X_s: np.ndarray,
                            X_raw: np.ndarray) -> pd.DataFrame:
    """A3: Compare GMM, hierarchical Ward, HDBSCAN against K-means k=4."""
    print("\n[A3] Alternative clustering methods...")
    km_labels = KMeans(n_clusters=4, random_state=KMEANS_SEED, n_init=20).fit_predict(X_s)

    rows = []

    # GMM BIC for k=2..8
    print("  GMM BIC scan...")
    for k in range(2, 9):
        gm = GaussianMixture(n_components=k, covariance_type="full",
                             random_state=KMEANS_SEED, n_init=3)
        gm.fit(X_s)
        ari = adjusted_rand_score(km_labels, gm.predict(X_s)) if k == 4 else np.nan
        rows.append({"method": f"GMM_k{k}", "bic": gm.bic(X_s), "ari_vs_kmeans": ari})
        print(f"    GMM k={k}: BIC={gm.bic(X_s):.1f}", end="")
        if k == 4:
            print(f"  ARI vs K-means={ari:.4f}")
        else:
            print()

    # Hierarchical Ward at k=4
    print("  Hierarchical Ward k=4 (subsample 5000)...")
    sub_idx = np.random.default_rng(KMEANS_SEED).choice(len(X_s), size=min(5000, len(X_s)),
                                                          replace=False)
    hc = AgglomerativeClustering(n_clusters=4, linkage="ward")
    hc_labels = hc.fit_predict(X_s[sub_idx])
    ari_hc = adjusted_rand_score(km_labels[sub_idx], hc_labels)
    rows.append({"method": "Hierarchical_Ward_k4", "bic": np.nan, "ari_vs_kmeans": ari_hc})
    print(f"    Hierarchical Ward ARI vs K-means = {ari_hc:.4f}")

    # HDBSCAN (optional)
    if HAS_HDBSCAN:
        print("  HDBSCAN (min_cluster_size=500)...")
        hdb = hdbscan.HDBSCAN(min_cluster_size=500, min_samples=50)
        hdb_labels = hdb.fit_predict(X_s[sub_idx])
        n_noise = (hdb_labels == -1).sum()
        n_clusters = len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)
        valid_mask = hdb_labels >= 0
        ari_hdb = (adjusted_rand_score(km_labels[sub_idx][valid_mask], hdb_labels[valid_mask])
                   if valid_mask.sum() > 10 else np.nan)
        rows.append({"method": f"HDBSCAN_n{n_clusters}cl", "bic": np.nan,
                     "ari_vs_kmeans": ari_hdb})
        print(f"    HDBSCAN: {n_clusters} clusters, {n_noise} noise pts, ARI={ari_hdb:.4f}")

    return pd.DataFrame(rows)


def run_feature_ablation(creator_df: pd.DataFrame, X_s: np.ndarray,
                         scaler: StandardScaler) -> pd.DataFrame:
    """A4: Leave-one-feature-out ARI against full k=4 fit."""
    print("\n[A4] Feature ablation (leave-one-feature-out)...")
    km_full = KMeans(n_clusters=4, random_state=KMEANS_SEED, n_init=20)
    full_labels = km_full.fit_predict(X_s)

    rows = []
    for drop_f in KMEANS_FEATURES:
        remaining = [f for f in KMEANS_FEATURES if f != drop_f]
        X_sub = creator_df[remaining].fillna(0).values
        X_sub_s = StandardScaler().fit_transform(X_sub)
        km_sub = KMeans(n_clusters=4, random_state=KMEANS_SEED, n_init=20)
        sub_labels = km_sub.fit_predict(X_sub_s)
        ari = adjusted_rand_score(full_labels, sub_labels)
        sil = silhouette_score(X_sub_s, sub_labels, sample_size=min(10000, len(X_sub_s)),
                               random_state=KMEANS_SEED)
        rows.append({"dropped_feature": drop_f, "remaining_features": str(remaining),
                     "ari_vs_full": ari, "silhouette": sil})
        print(f"  Drop '{drop_f}': ARI={ari:.4f}  sil={sil:.4f}")

    return pd.DataFrame(rows)


def plot_k_selection(df: pd.DataFrame) -> None:
    """A1: Two-panel elbow + silhouette figure."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    inertia_norm = df["inertia"] / df["inertia"].iloc[0]
    ax.plot(df["k"], inertia_norm, "o-", color="#4C72B0", lw=2, ms=7)
    ax.axvline(4, color="#C44E52", lw=1.5, ls="--", alpha=0.8, label="k=4 (chosen)")
    ax2 = ax.twinx()
    ax2.plot(df["k"], df["davies_bouldin"], "s--", color="#DD8452", lw=1.5, ms=6,
             alpha=0.8, label="Davies-Bouldin (lower=better)")
    ax2.set_ylabel("Davies-Bouldin index", fontsize=9.5)
    ax.set_xlabel("Number of clusters k", fontsize=9.5)
    ax.set_ylabel("Normalized inertia", fontsize=9.5)
    ax.set_title("K-selection: inertia (elbow) and Davies-Bouldin", fontsize=9.5)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")
    ax.set_xticks(df["k"])

    ax3 = axes[1]
    ax3.plot(df["k"], df["silhouette"], "o-", color="#55A868", lw=2, ms=7,
             label="Silhouette (higher=better)")
    ch_norm = df["calinski_harabasz"] / df["calinski_harabasz"].max()
    ax3b = ax3.twinx()
    ax3b.plot(df["k"], ch_norm, "s--", color="#8172B2", lw=1.5, ms=6, alpha=0.8,
              label="CH index (normalized)")
    ax3b.set_ylabel("Calinski-Harabasz (normalized)", fontsize=9.5)
    ax3.axvline(4, color="#C44E52", lw=1.5, ls="--", alpha=0.8, label="k=4 (chosen)")
    ax3.set_xlabel("Number of clusters k", fontsize=9.5)
    ax3.set_ylabel("Silhouette score", fontsize=9.5)
    ax3.set_title("K-selection: silhouette and Calinski-Harabasz", fontsize=9.5)
    lines3, labels3 = ax3.get_legend_handles_labels()
    lines4, labels4 = ax3b.get_legend_handles_labels()
    ax3.legend(lines3 + lines4, labels3 + labels4, fontsize=8, loc="upper right")
    ax3.set_xticks(df["k"])

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "k_selection.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: k_selection.png")


def plot_cluster_feature_boxplots(creator_df: pd.DataFrame,
                                  cluster_labels: pd.Series) -> None:
    """A5: 4-panel boxplots of each K-means feature per cluster."""
    df = creator_df.copy()
    df["cluster"] = cluster_labels.values

    feature_meta = [
        ("log_vel",        "log(1 + tokens/active day)",   "Launch velocity"),
        ("empty_rate",     "Empty-description rate",        "Automation level"),
        ("frac_ai",        "Fraction of tokens with AI-scored desc", "AI-content fraction"),
        ("desc_diversity", "Unique-description rate",       "Description diversity"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    colors = [CLUSTER_COLORS[cl] for cl in CLUSTER_ORDER]

    for ax, (feat, ylabel, title) in zip(axes, feature_meta):
        data = [df[df["cluster"] == cl][feat].dropna().values for cl in CLUSTER_ORDER]
        bp = ax.boxplot(data, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=2))
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col); patch.set_alpha(0.78)
        short = ["HV Bots", "Passive", "AI-Cont.", "Organic"]
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(short, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.5)

    plt.suptitle("K-means cluster feature distributions (k=4)", fontsize=10.5, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "cluster_feature_boxplots.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: cluster_feature_boxplots.png")


# ══════════════════════════════════════════════════════════════════════════════
# B. REGRESSION ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════════

def load_token_data() -> pd.DataFrame:
    """Load token-level data with all controls."""
    df = pd.read_csv(SCORES_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["desc_ai_score"] = pd.to_numeric(df["desc_ai_score"], errors="coerce").fillna(0.0).clip(0, 1)

    creator = pd.read_csv(CREATOR_CSV, usecols=["creator_wallet", "empty_rate",
                                                "desc_diversity"], low_memory=False)
    creator.columns = [c.strip() for c in creator.columns]
    creator["empty_rate"] = pd.to_numeric(creator["empty_rate"], errors="coerce").fillna(0.0)

    csum = pd.read_csv(CREATOR_SUM,
                       usecols=["creator_wallet", "tokens_created", "active_days"],
                       low_memory=False)
    csum["active_days"] = pd.to_numeric(csum["active_days"], errors="coerce").fillna(1).clip(1)
    csum["tokens_created"] = pd.to_numeric(csum["tokens_created"], errors="coerce").fillna(0)
    csum["vel_dune"] = csum["tokens_created"] / csum["active_days"]
    creator = creator.merge(csum[["creator_wallet", "vel_dune"]], on="creator_wallet", how="left")
    creator["vel_dune"] = creator["vel_dune"].fillna(1.0).clip(lower=0)

    df = df.merge(creator[["creator_wallet", "empty_rate", "vel_dune"]], on="creator_wallet", how="left")
    df.rename(columns={"empty_rate": "automation_level"}, inplace=True)

    # Time control: month of launch
    ts = pd.to_numeric(df["created_timestamp"], errors="coerce")
    df["launch_month"] = pd.to_datetime(ts, unit="ms").dt.to_period("M").astype(str)

    # Controls
    df["log_velocity"]    = np.log1p(df["vel_dune"].fillna(1).clip(0))
    df["desc_length"]     = pd.to_numeric(df.get("length", pd.Series(0, index=df.index)),
                                           errors="coerce").fillna(0)
    df["image_present"]   = (~df.get("image_empty", pd.Series(True, index=df.index))
                             .astype(bool)).astype(float)
    df["automation_level"] = df["automation_level"].fillna(0).clip(0, 1)
    df["is_complete"]     = df["is_complete"].astype(bool) if "is_complete" in df else False
    df["log_reply"]       = np.log1p(pd.to_numeric(df.get("reply_count", 0), errors="coerce").fillna(0))

    cap_col = "usd_market_cap" if "usd_market_cap" in df else "market_cap"
    df["mcap"] = pd.to_numeric(df.get(cap_col, pd.Series(np.nan, index=df.index)),
                                errors="coerce").clip(0)
    df["log_mcap"] = np.log1p(df["mcap"].fillna(0))

    print(f"  Token data: {len(df):,} rows, launch months: {df['launch_month'].nunique()}")
    return df


def run_regression_robustness(df: pd.DataFrame) -> str:
    """B1+B2+B3: Logistic + month-FE OLS + extended controls."""
    if not HAS_SM:
        return "statsmodels not available."

    # Standardize continuous predictors
    sub = df.dropna(subset=["desc_ai_score", "automation_level", "log_velocity",
                             "desc_length", "image_present", "launch_month"]).copy()
    for src, dst in [("desc_ai_score",    "genai_std"),
                     ("automation_level", "auto_std"),
                     ("log_velocity",     "vel_std"),
                     ("desc_length",      "len_std"),
                     ("image_present",    "img_std")]:
        mu, sigma = sub[src].mean(), sub[src].std()
        sub[dst] = (sub[src] - mu) / (sigma if sigma > 0 else 1)

    lines = [
        "=" * 70,
        "Regression Robustness Results",
        "=" * 70,
        "",
    ]

    # ── B1. Logistic regression for is_complete ───────────────────────────────
    lines += ["B1. Logistic regression: is_complete (graduation)",
              "-" * 55]
    X_base = sm.add_constant(sub[["genai_std", "auto_std", "vel_std"]])
    try:
        logit_res = Logit(sub["is_complete"].astype(float), X_base).fit(
            disp=False, method="bfgs", maxiter=200
        )
        lines += [
            f"  N = {int(logit_res.nobs):,}  |  Pseudo-R2 = {logit_res.prsquared:.4f}",
            f"  {'Predictor':<22} {'coef':>8} {'OR':>8} {'p':>12}",
            f"  {'-'*52}",
        ]
        for var in ["genai_std", "auto_std", "vel_std"]:
            if var in logit_res.params.index:
                b, p = logit_res.params[var], logit_res.pvalues[var]
                sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                lines.append(f"  {var:<22} {b:>8.4f} {np.exp(b):>8.4f} {p:>12.4e} {sig}")
        lines.append("")
    except Exception as e:
        lines.append(f"  Logistic failed: {e}\n")

    # ── B2+B3. OLS with month FE + extended controls ──────────────────────────
    month_dummies = pd.get_dummies(sub["launch_month"], drop_first=True).astype(float)
    X_extended = sm.add_constant(
        pd.concat([sub[["genai_std", "auto_std", "vel_std", "len_std", "img_std"]],
                   month_dummies], axis=1)
    )
    outcomes = [("log_reply",     "log(1+reply_count)"),
                ("log_mcap",      "log(1+market_cap)"),
                ("is_complete",   "graduation (LPM)")]

    lines.append("B2+B3. OLS with month fixed effects + extended controls")
    lines.append(f"  Controls added: desc_length (std), image_present (std)")
    lines.append(f"  Month FE: {month_dummies.shape[1]+1} levels (Jan2024–Apr2026)")
    lines.append("-" * 55)

    for outcome_col, outcome_name in outcomes:
        y = sub[outcome_col].astype(float)
        try:
            res = sm.OLS(y, X_extended).fit()
            lines += [
                f"\n  --- Outcome: {outcome_name} ---",
                f"  R2={res.rsquared:.4f}  R2-adj={res.rsquared_adj:.4f}  N={res.nobs:,.0f}",
                f"  {'Predictor':<22} {'beta':>8} {'SE':>8} {'p':>12}",
                f"  {'-'*52}",
            ]
            for var in ["genai_std", "auto_std", "vel_std", "len_std", "img_std"]:
                if var in res.params.index:
                    b, se, p = res.params[var], res.bse[var], res.pvalues[var]
                    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
                    lines.append(f"  {var:<22} {b:>8.4f} {se:>8.4f} {p:>12.4e} {sig}")
        except Exception as e:
            lines.append(f"  {outcome_name}: failed -- {e}")

    # Compare base vs extended genai/auto betas for log_reply
    lines += ["", "B4. Beta stability check: baseline vs month-FE+controls (log_reply)",
              "-" * 55]
    try:
        X_base_reply = sm.add_constant(sub[["genai_std", "auto_std", "vel_std"]])
        base_res = sm.OLS(sub["log_reply"].astype(float), X_base_reply).fit()
        ext_res  = sm.OLS(sub["log_reply"].astype(float), X_extended).fit()
        for var in ["genai_std", "auto_std"]:
            b_base = base_res.params.get(var, np.nan)
            b_ext  = ext_res.params.get(var, np.nan)
            lines.append(f"  {var:<22} base={b_base:+.4f}  extended={b_ext:+.4f}  "
                         f"delta={b_ext-b_base:+.4f}")
    except Exception as e:
        lines.append(f"  Beta stability check failed: {e}")

    return "\n".join(lines)


def plot_coef_comparison(token_df: pd.DataFrame) -> None:
    """Plot coefficient comparison: base vs month-FE+controls for 3 outcomes."""
    if not HAS_SM:
        return
    sub = token_df.dropna(subset=["desc_ai_score", "automation_level", "log_velocity",
                                   "desc_length", "image_present", "launch_month"]).copy()
    for src, dst in [("desc_ai_score", "genai_std"), ("automation_level", "auto_std"),
                     ("log_velocity", "vel_std"), ("desc_length", "len_std"),
                     ("image_present", "img_std")]:
        mu, sigma = sub[src].mean(), sub[src].std()
        sub[dst] = (sub[src] - mu) / (sigma if sigma > 0 else 1)

    month_dummies = pd.get_dummies(sub["launch_month"], drop_first=True).astype(float)
    models = {
        "Base OLS": sm.add_constant(sub[["genai_std", "auto_std", "vel_std"]]),
        "+Month FE\n+Controls": sm.add_constant(
            pd.concat([sub[["genai_std", "auto_std", "vel_std", "len_std", "img_std"]],
                       month_dummies], axis=1)),
    }
    outcomes    = [("log_reply", "log(1+replies)"),
                   ("log_mcap",  "log(1+mcap)"),
                   ("is_complete", "Graduation")]
    focus_vars  = ["genai_std", "auto_std"]
    colors_m    = {"Base OLS": "#4C72B0", "+Month FE\n+Controls": "#C44E52"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
    x = np.arange(len(focus_vars)); w = 0.3

    for ax, (col, title) in zip(axes, outcomes):
        y_col = sub[col].astype(float)
        for mi, (mname, X) in enumerate(models.items()):
            try:
                res = sm.OLS(y_col, X).fit()
                betas  = [res.params.get(v, np.nan) for v in focus_vars]
                lo     = [res.conf_int().loc[v, 0] if v in res.conf_int().index
                          else np.nan for v in focus_vars]
                hi     = [res.conf_int().loc[v, 1] if v in res.conf_int().index
                          else np.nan for v in focus_vars]
                yerr = [[b - l for b, l in zip(betas, lo)],
                        [h - b for b, h in zip(betas, hi)]]
                offset = (mi - 0.5) * w
                ax.errorbar(x + offset, betas, yerr=yerr, fmt="o", capsize=4,
                            color=colors_m[mname], ms=7, lw=1.8,
                            label=mname if ax == axes[0] else "")
            except Exception:
                pass

        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xticks(x)
        ax.set_xticklabels(["GenAI score", "Automation level"], fontsize=9)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylabel("Standardized beta" if ax == axes[0] else "")
        ax.grid(alpha=0.22)

    axes[0].legend(fontsize=8.5, loc="upper right")
    plt.suptitle("Regression robustness: baseline vs. month FE + controls",
                 fontsize=10.5, y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "regression_robustness_coef.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: regression_robustness_coef.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 70)
    print("Robustness Validation: K-means + Regression")
    print("=" * 70)

    # ── Load creator features ─────────────────────────────────────────────────
    print("\nLoading creator-level features...")
    creator_df = load_creator_features()
    print(f"  {len(creator_df):,} creator wallets")

    X_raw = creator_df[KMEANS_FEATURES].fillna(0).values
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X_raw)

    # Reference K-means k=4 labels
    km4 = KMeans(n_clusters=4, random_state=KMEANS_SEED, n_init=20)
    ref_labels = km4.fit_predict(X_s)
    cluster_labels = name_clusters(creator_df, ref_labels)

    # ── A1: K-selection ───────────────────────────────────────────────────────
    k_df = run_k_selection(X_s)
    k_df.to_csv(PROC_DIR / "clustering_k_selection.csv", index=False)
    plot_k_selection(k_df)

    # ── A2: Bootstrap stability ───────────────────────────────────────────────
    boot_df = run_bootstrap_stability(creator_df, X_s, n_boot=50)
    boot_df.to_csv(PROC_DIR / "clustering_bootstrap_ari.csv", index=False)

    # ── A3: Alternative methods ───────────────────────────────────────────────
    alt_df = run_alternative_methods(creator_df, X_s, X_raw)
    alt_df.to_csv(PROC_DIR / "clustering_alt_methods.csv", index=False)

    # ── A4: Feature ablation ──────────────────────────────────────────────────
    abl_df = run_feature_ablation(creator_df, X_s, scaler)
    abl_df.to_csv(PROC_DIR / "clustering_feature_ablation.csv", index=False)

    # ── A5: Cluster feature boxplots ──────────────────────────────────────────
    print("\n[A5] Cluster feature boxplots...")
    plot_cluster_feature_boxplots(creator_df, cluster_labels)

    # ── B: Regression robustness ──────────────────────────────────────────────
    print("\n[B] Regression robustness (logistic + month FE + controls)...")
    token_df = load_token_data()
    reg_report = run_regression_robustness(token_df)
    print(reg_report)
    (PROC_DIR / "regression_robustness.txt").write_text(reg_report)
    plot_coef_comparison(token_df)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print("\nK-selection (k=2..8):")
    print(k_df[["k", "silhouette", "davies_bouldin", "calinski_harabasz"]].to_string(index=False))
    print(f"\nBootstrap stability (k=4, n=50):")
    print(f"  ARI mean={boot_df['bootstrap_ari'].mean():.4f}  "
          f"std={boot_df['bootstrap_ari'].std():.4f}  "
          f"min={boot_df['bootstrap_ari'].min():.4f}")
    print("\nFeature ablation:")
    print(abl_df[["dropped_feature", "ari_vs_full", "silhouette"]].to_string(index=False))
    print(f"\nAll outputs saved to {PROC_DIR} and {FIGURES_DIR}")


if __name__ == "__main__":
    main()
