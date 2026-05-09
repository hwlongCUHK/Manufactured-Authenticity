"""
run_ai_analysis.py  —  fully self-contained
--------------------------------------------
AI-generation detection on data/collected_metadata.csv.

Classification framework (content × creator axes):
  ┌──────────────────────┬──────────────────────────┬────────────────────┐
  │                      │  Automated creator        │  Human creator     │
  │                      │  (≥100 tokens created)    │  (<100 tokens)     │
  ├──────────────────────┼──────────────────────────┼────────────────────┤
  │ Empty / Dup / Script │  Automated Script/Bot     │  Script + Human    │
  │ GenAI content        │  GenAI Agent              │  Human+GenAI Hybrid│
  │ Organic content      │  Bot + Human Hybrid       │  Organic Human     │
  └──────────────────────┴──────────────────────────┴────────────────────┘

Outputs → ../results/
  collected_ai_scores.csv       per-token scores + class label
  class_summary.csv             count / % per class
  desc_near_dupes.csv
  desc_exact_dupes.csv
  common_phrases.csv
  figures_collected/
  analysis_report.txt
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).parent.parent          # botfarm_AIES_ver2/
RAW_DIR       = ROOT / "data" / "raw"
PROC_DIR      = ROOT / "data" / "processed"
FIGURES_DIR   = ROOT / "paper" / "figures"
COLLECTED_CSV = RAW_DIR / "collected_metadata.csv"
GRADUATED_CSV = RAW_DIR / "all_structured_data.csv"

PROC_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── Bot-farm velocity threshold (mirrors paper definition) ────────────────────
BOT_FARM_THRESHOLD = 100

# ── Class order / palette ─────────────────────────────────────────────────────
CLASS_ORDER = [
    "Automated Script/Bot",
    "GenAI Agent",
    "Bot + Human Hybrid",
    "Human + GenAI Hybrid",
    "Script + Human",
    "Organic Human",
]
CLASS_PALETTE = {
    "Automated Script/Bot":  "#8B1A1A",
    "GenAI Agent":           "#C44E52",
    "Bot + Human Hybrid":    "#DD8452",
    "Human + GenAI Hybrid":  "#CCB974",
    "Script + Human":        "#8172B3",
    "Organic Human":         "#55A868",
}

# ══════════════════════════════════════════════════════════════════════════════
# TEXT ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

LLM_OPENER_PATTERNS: List[Tuple[str, str]] = [
    (r"(?i)^\s*welcome\s+to\b",                           "opener_welcome"),
    (r"(?i)^\s*introducing\b",                            "opener_introducing"),
    (r"(?i)^\s*meet\s+the\b",                             "opener_meet_the"),
    (r"(?i)^\s*this\s+is\s+the\b",                        "opener_this_is_the"),
    (r"(?i)^\s*the\s+(first|official|ultimate|premier)\b","opener_the_first"),
    (r"(?i)^\s*\$?\w+\s+is\s+(a|the|taking|here|now)\b",  "opener_ticker_is"),
    (r"(?i)^\s*say\s+hello\s+to\b",                       "opener_say_hello"),
    (r"(?i)^\s*join\s+(us|our|the)\b",                    "opener_join_us"),
    (r"(?i)^\s*we\s+are\s+(the|here|proud|excited)\b",    "opener_we_are"),
    (r"(?i)^\s*get\s+ready\b",                            "opener_get_ready"),
    (r"(?i)^\s*in\s+the\s+(world|realm|land|heart)\s+of\b","opener_in_the_realm"),
    (r"(?i)^\s*imagine\s+(a|an|if|living)\b",             "opener_imagine"),
    (r"(?i)^\s*behold\b",                                 "opener_behold"),
]

LLM_BODY_PATTERNS: List[Tuple[str, str]] = [
    (r"(?i)\bunleash\b",                                          "phrase_unleash"),
    (r"(?i)\bembark\b",                                           "phrase_embark"),
    (r"(?i)\brevolutionar(y|ize)\b",                              "phrase_revolutionary"),
    (r"(?i)\bgroundbreaking\b",                                   "phrase_groundbreaking"),
    (r"(?i)\bcutting.?edge\b",                                    "phrase_cutting_edge"),
    (r"(?i)\binnovati(ve|on)\b",                                  "phrase_innovative"),
    (r"(?i)\bjoin\s+(us|our)\s+(community|journey|movement)\b",   "phrase_join_community"),
    (r"(?i)\btransform(ing|ation)?\s+(the\s+)?(world|crypto)\b",  "phrase_transform"),
    (r"(?i)\bto\s+the\s+moon\b",                                  "phrase_to_the_moon"),
    (r"(?i)\bdecentralized\s+(future|finance|ecosystem)\b",       "phrase_defi_future"),
    (r"(?i)\btokenomics\b",                                       "phrase_tokenomics"),
    (r"(?i)\bcommunity.?driven\b",                                "phrase_community_driven"),
    (r"(?i)\bunlock\s+(the\s+)?(potential|power|future)\b",       "phrase_unlock"),
    (r"(?i)\bchanging\s+the\s+(game|world)\b",                    "phrase_changing_game"),
    (r"(?i)\bempowering\s+(users|community|holders)\b",           "phrase_empowering"),
    (r"(?i)\bai\s+agent\b",                                       "phrase_ai_agent"),
    (r"(?i)\bartificial\s+intelligence\b",                        "phrase_artificial_intelligence"),
    (r"(?i)\bblockchain\s+technology\b",                          "phrase_blockchain_technology"),
]

TEMPLATE_PATTERNS: List[Tuple[str, str]] = [
    (r"(?i)the\s+official\s+(meme\s+)?coin\s+of\b",               "template_official_coin_of"),
    (r"(?i)the\s+(first|only|original)\s+\w+\s+(on|of)\s+solana", "template_first_on_solana"),
    (r"(?i)\w+\s+wif\s+(a\s+)?\w+",                               "template_x_wif_y"),
    (r"(?i)(most\s+)?(bullish|based|chad)\s+(coin|token)\s+on\b", "template_bullish_on"),
    (r"(?i)just\s+a\s+\w+\s+\w+",                                 "template_just_a_x"),
    (r"(?i)100\%\s+(community|fair|safu)\b",                      "template_100pct"),
    (r"(?i)tax\s*[:=]?\s*0\%",                                    "template_zero_tax"),
    (r"(?i)the\s+\w+\s+(of|on)\s+solana",                         "template_x_of_solana"),
    (r"(?i)\w+'s\s+(dog|cat|pet|friend|son|daughter)",            "template_famous_pet"),
    (r"(?i)(make|making)\s+\w+\s+(great|pump|moon)\s+again\b",    "template_maga"),
]

# Tool/platform signatures in descriptions (strong bot signal)
BOT_TOOL_SIGNATURES = [
    r"(?i)j7tracker",
    r"(?i)deployed\s+using\s+https",
    r"(?i)created\s+(with|using|by)\s+(a\s+)?(bot|script|tool|generator)",
    r"(?i)auto.?generated",
    r"(?i)pump\.fun\s+bot",
]


def _md5(t: str) -> str:
    return hashlib.md5(t.strip().lower().encode()).hexdigest()


def _ttr(text: str) -> float:
    tokens = re.findall(r"\b\w+\b", text.lower())
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def _avg_word_len(text: str) -> float:
    words = re.findall(r"\b\w+\b", text)
    return float(np.mean([len(w) for w in words])) if words else 0.0


def analyze_description(desc) -> Dict:
    d = str(desc).strip() if pd.notna(desc) and str(desc).strip() else ""
    res: Dict = {}
    res["is_empty"]            = len(d) == 0
    res["length"]              = len(d)
    res["word_count"]          = len(d.split())
    res["ttr"]                 = round(_ttr(d), 4)
    res["avg_word_len"]        = round(_avg_word_len(d), 2)
    res["has_url"]             = bool(re.search(r"https?://\S+", d))
    res["desc_hash"]           = _md5(d) if d else ""
    res["has_tool_signature"]  = any(re.search(p, d) for p in BOT_TOOL_SIGNATURES)

    opener_hits = [tag for pat, tag in LLM_OPENER_PATTERNS if re.search(pat, d)]
    body_hits   = [tag for pat, tag in LLM_BODY_PATTERNS   if re.search(pat, d)]
    tmpl_hits   = [tag for pat, tag in TEMPLATE_PATTERNS   if re.search(pat, d)]

    res["llm_opener_hits"]  = "|".join(opener_hits)
    res["llm_opener_count"] = len(opener_hits)
    res["llm_body_hits"]    = "|".join(body_hits)
    res["llm_body_count"]   = len(body_hits)
    res["template_hits"]    = "|".join(tmpl_hits)
    res["template_count"]   = len(tmpl_hits)

    score = 0.0
    if not res["is_empty"]:
        if res["length"] >= 80:          score += 0.10
        if res["llm_opener_count"] >= 1: score += 0.25
        score += min(0.25, res["llm_body_count"] * 0.05)
        score += min(0.20, res["template_count"] * 0.10)
        if 0 < res["ttr"] < 0.4:        score += 0.10
        if res["avg_word_len"] > 6.5:    score += 0.10
    res["desc_ai_score"] = round(min(1.0, score), 4)
    return res


def run_text_analysis(df: pd.DataFrame) -> pd.DataFrame:
    desc_feats = df["description"].apply(analyze_description).apply(pd.Series)
    return pd.concat([df[["token_address"]], desc_feats], axis=1)


def find_exact_duplicates(descriptions: pd.Series) -> pd.DataFrame:
    clean = descriptions.fillna("").str.strip().str.lower()
    hmap: Dict[str, List[int]] = defaultdict(list)
    for idx, text in clean.items():
        if text:
            hmap[_md5(text)].append(idx)
    rows = [{"desc_hash": h, "duplicate_count": len(idx), "indices": idx}
            for h, idx in hmap.items() if len(idx) > 1]
    return (pd.DataFrame(rows).sort_values("duplicate_count", ascending=False)
            if rows else pd.DataFrame())


def find_near_duplicates(descriptions: pd.Series, threshold: float = 0.75,
                          max_sample: int = 20_000) -> pd.DataFrame:
    clean = descriptions.fillna("").str.strip()
    valid = clean[clean.str.len() > 10]
    if len(valid) < 2:
        return pd.DataFrame(columns=["idx_a", "idx_b", "similarity"])
    if len(valid) > max_sample:
        print(f"  Near-dup: sampling {max_sample:,} of {len(valid):,}")
        valid = valid.sample(n=max_sample, random_state=42)
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                          min_df=2, sublinear_tf=True, lowercase=True)
    mat = vec.fit_transform(valid.tolist())
    valid_idx = valid.index.tolist()
    rows, block = [], 500
    n = len(valid_idx)
    for start in range(0, n, block):
        end = min(start + block, n)
        sim = cosine_similarity(mat[start:end], mat)
        for i, gi in enumerate(range(start, end)):
            for j in range(gi + 1, n):
                if sim[i, j] >= threshold:
                    rows.append({"idx_a": valid_idx[gi], "idx_b": valid_idx[j],
                                 "similarity": round(float(sim[i, j]), 4)})
    df = pd.DataFrame(rows, columns=["idx_a", "idx_b", "similarity"])
    return df.sort_values("similarity", ascending=False).reset_index(drop=True)


# ── URL-aware phrase extraction ───────────────────────────────────────────────

_URL_NOISE = frozenset({
    "https", "http", "www", "com", "net", "org", "io", "fun", "co", "xyz",
    "gg", "me", "app", "site", "link", "url",
    # social handles / platforms
    "twitter", "telegram", "discord", "tg", "t", "x",
    # generic filler
    "using", "deployed", "visit", "check", "follow", "click",
    "token", "coin",            # too generic for phrases
})

def get_common_phrases(descriptions: pd.Series, n: int = 50) -> pd.DataFrame:
    # Strip URLs entirely before tokenising
    clean = (descriptions.fillna("")
             .str.replace(r"https?://\S+", " ", regex=True)
             .str.replace(r"www\.\S+",     " ", regex=True)
             .str.strip().str.lower())
    clean = clean[clean.str.len() > 5]

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    stop = set(ENGLISH_STOP_WORDS) | _URL_NOISE

    rows = []
    for ng in [(2, 2), (3, 3), (4, 4)]:
        try:
            cv = CountVectorizer(
                ngram_range=ng,
                max_features=1000,
                min_df=5,
                stop_words=list(stop),
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b",  # 3+ alpha chars only
            )
            mat = cv.fit_transform(clean)
            cnt = np.asarray(mat.sum(axis=0)).flatten()
            for phrase, c in zip(cv.get_feature_names_out(), cnt):
                # Final filter: skip if any token is in noise set
                tokens = phrase.split()
                if not any(t in _URL_NOISE for t in tokens) and c >= 5:
                    rows.append({"phrase": phrase, "count": int(c), "ngram": ng[0]})
        except Exception:
            pass
    df = pd.DataFrame(rows)
    return (df.sort_values("count", ascending=False).head(n).reset_index(drop=True)
            if not df.empty else df)


# ══════════════════════════════════════════════════════════════════════════════
# CLASSIFICATION  (content axis × creator axis)
# ══════════════════════════════════════════════════════════════════════════════

def _content_type(row: pd.Series) -> str:
    """Classify description content: 'script', 'genai', or 'organic'."""
    if (row["is_empty"]
            or row["is_exact_desc_dup"]
            or row["has_tool_signature"]):
        return "script"

    # Strong GenAI: promotional opener + at least one body marker
    if row["llm_opener_count"] >= 1 and row["llm_body_count"] >= 1:
        return "genai"
    # Or high AI score (multiple weaker signals)
    if row["desc_ai_score"] >= 0.30:
        return "genai"

    # Near-duplicate with short text → scripted template
    if row["is_near_desc_dup"] and row["length"] < 80:
        return "script"

    return "organic"


def classify_token(row: pd.Series) -> str:
    """
    5+1 class taxonomy:
      content type  × creator type → class label
      script        × automated    → Automated Script/Bot
      genai         × automated    → GenAI Agent
      organic       × automated    → Bot + Human Hybrid
      genai         × human        → Human + GenAI Hybrid
      script        × human        → Script + Human
      organic       × human        → Organic Human
    """
    content  = _content_type(row)
    velocity = int(row.get("tokens_created_by_creator", 0) or 0)
    automated = velocity >= BOT_FARM_THRESHOLD

    if automated:
        if content == "script":   return "Automated Script/Bot"
        if content == "genai":    return "GenAI Agent"
        return "Bot + Human Hybrid"
    else:
        if content == "genai":    return "Human + GenAI Hybrid"
        if content == "script":   return "Script + Human"
        return "Organic Human"


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df["class_label"].value_counts().reindex(CLASS_ORDER).dropna()
    pcts   = counts / counts.sum() * 100
    colors = [CLASS_PALETTE[c] for c in counts.index]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Bar chart
    bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor="white")
    for bar, pct in zip(bars, pcts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                     f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("Number of tokens")
    axes[0].set_title("Token count by production class")
    axes[0].set_xticklabels(counts.index, rotation=20, ha="right")

    # Pie chart
    axes[1].pie(counts.values, labels=counts.index, colors=colors,
                autopct="%1.1f%%", startangle=140,
                textprops={"fontsize": 9})
    axes[1].set_title("Share by production class")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved: class_distribution.png")


def plot_creator_velocity_distribution(df: pd.DataFrame) -> None:
    """
    Continuous distribution of creator token-creation volume (log scale).
    Overlaid by class composition.
    """
    velocity = df["tokens_created_by_creator"].clip(1)   # avoid log(0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ── Left: overall log-scale histogram ────────────────────────────────────
    axes[0].hist(np.log10(velocity), bins=60, color="#4C72B0",
                 edgecolor="white", linewidth=0.3)
    axes[0].axvline(np.log10(BOT_FARM_THRESHOLD), color="red", linestyle="--",
                    label=f"Bot-farm threshold ({BOT_FARM_THRESHOLD})")
    axes[0].set_xlabel("Creator token count (log₁₀ scale)")
    axes[0].set_ylabel("Number of tokens")
    axes[0].set_title("Distribution of creator token-creation volume")
    axes[0].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"10^{x:.0f}={10**x:,.0f}"))
    axes[0].legend()

    # ── Right: stacked bar — class composition in velocity deciles ───────────
    df2 = df.copy()
    df2["vel_log10"] = np.log10(velocity)
    df2["vel_bin"]   = pd.cut(df2["vel_log10"],
                              bins=np.arange(0, df2["vel_log10"].max() + 0.5, 0.5),
                              right=False)
    grp = (df2.groupby(["vel_bin", "class_label"], observed=True)
              .size().unstack(fill_value=0))
    grp = grp.reindex(columns=[c for c in CLASS_ORDER if c in grp.columns])
    grp_pct = grp.div(grp.sum(axis=1), axis=0) * 100

    bot_line = np.log10(BOT_FARM_THRESHOLD)
    colors_stack = [CLASS_PALETTE[c] for c in grp_pct.columns]
    grp_pct.plot(kind="bar", stacked=True, color=colors_stack,
                 ax=axes[1], legend=True, width=0.9)
    # Mark bot-farm threshold on x-axis
    tick_values = [float(str(b).split(",")[0].replace("(","").replace("[",""))
                   for b in grp_pct.index]
    try:
        threshold_pos = next(i for i, v in enumerate(tick_values) if v >= bot_line - 0.5)
        axes[1].axvline(threshold_pos - 0.5, color="red", linestyle="--",
                        linewidth=1.5, label="Bot-farm threshold")
    except StopIteration:
        pass
    xtick_labels = [f"{10**float(str(b).split(',')[0].strip('([')):.0f}–"
                    f"{10**float(str(b).split(',')[1].strip('])'):.0f}"
                    for b in grp_pct.index]
    axes[1].set_xticklabels(xtick_labels, rotation=45, ha="right", fontsize=7)
    axes[1].set_xlabel("Creator token count (range)")
    axes[1].set_ylabel("% of tokens")
    axes[1].set_title("Class composition by creator velocity")
    axes[1].legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "creator_velocity_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved: creator_velocity_distribution.png")


def plot_class_vs_graduated(coll_df: pd.DataFrame, grad_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    coll_counts = coll_df["class_label"].value_counts().reindex(CLASS_ORDER).fillna(0)
    grad_counts = grad_df["class_label"].value_counts().reindex(CLASS_ORDER).fillna(0)
    coll_pct = coll_counts / coll_counts.sum() * 100
    grad_pct = grad_counts / grad_counts.sum() * 100

    x = np.arange(len(CLASS_ORDER))
    w = 0.35
    ax.bar(x - w/2, coll_pct.values, w,
           label="Bot-farm collected", color=[CLASS_PALETTE[c] for c in CLASS_ORDER], alpha=0.9)
    ax.bar(x + w/2, grad_pct.values, w,
           label="Graduated tokens", color=[CLASS_PALETTE[c] for c in CLASS_ORDER],
           alpha=0.4, edgecolor="black", linewidth=0.8)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_ORDER, rotation=20, ha="right")
    ax.set_ylabel("% of tokens"); ax.set_title("Production class: bot-farm vs graduated tokens")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "class_botfarm_vs_graduated.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved: class_botfarm_vs_graduated.png")


def plot_empty_desc_vs_velocity(df: pd.DataFrame) -> None:
    """Scatter: creator velocity vs empty-description rate (binned)."""
    df2 = df.copy()
    df2["vel_log10"] = np.log10(df2["tokens_created_by_creator"].clip(1))
    df2["vel_bin"]   = pd.cut(df2["vel_log10"], bins=20)
    grp = df2.groupby("vel_bin", observed=True).agg(
        empty_rate=("is_empty", "mean"),
        n_tokens=("token_address", "count"),
    ).reset_index()
    grp["bin_mid"] = grp["vel_bin"].apply(
        lambda b: 10 ** ((b.left + b.right) / 2))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.scatter(grp["bin_mid"], grp["empty_rate"] * 100,
               s=grp["n_tokens"] / grp["n_tokens"].max() * 300 + 10,
               color="#4C72B0", alpha=0.7, edgecolors="white")
    ax.axvline(BOT_FARM_THRESHOLD, color="red", linestyle="--",
               label=f"Bot-farm threshold ({BOT_FARM_THRESHOLD})")
    ax.set_xscale("log"); ax.set_xlabel("Creator token count (log scale)")
    ax.set_ylabel("% empty descriptions")
    ax.set_title("Empty description rate vs creator velocity\n(bubble size ∝ token count in bin)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "empty_vs_velocity.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved: empty_vs_velocity.png")


def plot_top_phrases(phrase_df: pd.DataFrame) -> None:
    if phrase_df.empty:
        return
    top = phrase_df.head(25)
    fig, ax = plt.subplots(figsize=(11, 7))
    # Colour by ngram length
    colors = ["#4C72B0" if r["ngram"] == 2 else
              "#DD8452" if r["ngram"] == 3 else "#55A868"
              for _, r in top.iterrows()]
    ax.barh(top["phrase"][::-1], top["count"][::-1], color=colors[::-1])
    ax.set_xlabel("Frequency across token descriptions")
    ax.set_title("Top recurring phrases (URLs stripped)\n"
                 "Blue=bigram  Orange=trigram  Green=4-gram")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "top_phrases.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved: top_phrases.png")


def plot_signal_heatmap(df: pd.DataFrame) -> None:
    """Heatmap of mean signal values per class."""
    signal_cols = ["is_empty", "is_exact_desc_dup", "is_near_desc_dup",
                   "has_tool_signature", "llm_opener_count",
                   "llm_body_count", "template_count", "desc_ai_score"]
    available = [c for c in signal_cols if c in df.columns]
    classes   = [c for c in CLASS_ORDER if c in df["class_label"].values]

    mat = pd.DataFrame(index=classes, columns=available, dtype=float)
    for cls in classes:
        g = df[df["class_label"] == cls]
        for col in available:
            mat.loc[cls, col] = g[col].astype(float).mean()

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(mat.astype(float), annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Mean signal value per production class")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "signal_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig); print("  Saved: signal_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

def build_class_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(df)
    for cls in CLASS_ORDER:
        g = df[df["class_label"] == cls]
        if len(g) == 0:
            continue
        rows.append({
            "class":              cls,
            "n_tokens":           len(g),
            "pct_of_total":       round(len(g) / total * 100, 2),
            "n_creators":         g["creator_wallet"].nunique(),
            "empty_desc_pct":     round(g["is_empty"].mean() * 100, 2),
            "exact_dup_pct":      round(g["is_exact_desc_dup"].mean() * 100, 2),
            "near_dup_pct":       round(g["is_near_desc_dup"].mean() * 100, 2),
            "tool_sig_pct":       round(g["has_tool_signature"].mean() * 100, 2),
            "llm_opener_pct":     round((g["llm_opener_count"] >= 1).mean() * 100, 2),
            "llm_body_pct":       round((g["llm_body_count"] >= 1).mean() * 100, 2),
            "template_pct":       round((g["template_count"] >= 1).mean() * 100, 2),
            "mean_desc_len":      round(g["length"].mean(), 1),
            "mean_creator_vel":   round(g["tokens_created_by_creator"].mean(), 1),
            "median_creator_vel": int(g["tokens_created_by_creator"].median()),
        })
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# REPORT
# ══════════════════════════════════════════════════════════════════════════════

def write_report(df: pd.DataFrame, class_df: pd.DataFrame,
                 exact_df: pd.DataFrame, near_df: pd.DataFrame,
                 phrase_df: pd.DataFrame) -> None:
    n = len(df)

    def pct(mask):
        c = int(mask.sum()) if hasattr(mask, "sum") else int(mask)
        return f"{c:,} ({c/n*100:.1f}%)"

    lines = [
        "=" * 72,
        "AI-GENERATION DETECTION — COLLECTED BOT-FARM METADATA",
        f"Total tokens : {n:,}  |  Unique creators : {df['creator_wallet'].nunique():,}",
        "=" * 72,
        "",
        "── I. PRODUCTION CLASS DISTRIBUTION ───────────────────────────────",
        "",
        "  Framework: content type (what made the description) ×",
        "             creator type (how many tokens they created)",
        "",
        f"  Bot-farm velocity threshold: ≥{BOT_FARM_THRESHOLD} tokens created",
        "",
    ]

    if not class_df.empty:
        hdr = (f"  {'Class':<26} {'Tokens':>9} {'%Total':>7} {'Creators':>10} "
               f"{'MedVel':>8} {'Empty%':>8} {'ExDup%':>8} {'ToolSig%':>9}")
        lines += [hdr, "  " + "-" * (len(hdr)-2)]
        for _, r in class_df.iterrows():
            lines.append(
                f"  {r['class']:<26} {r['n_tokens']:>9,} {r['pct_of_total']:>6.1f}% "
                f"{r['n_creators']:>10,} {r['median_creator_vel']:>8,} "
                f"{r['empty_desc_pct']:>7.1f}% {r['exact_dup_pct']:>7.1f}% "
                f"{r['tool_sig_pct']:>8.1f}%"
            )

    lines += [
        "",
        "── II. RAW SIGNAL SUMMARY ──────────────────────────────────────────",
        f"  Empty descriptions     : {pct(df['is_empty'])}",
        f"  Tool-signature detected: {pct(df['has_tool_signature'])}",
        f"  Exact-duplicate desc   : {pct(df['is_exact_desc_dup'])}  ({len(exact_df):,} groups)",
        f"  Near-duplicate desc    : {pct(df['is_near_desc_dup'])}  ({len(near_df):,} pairs, 20K sample)",
        f"  LLM-style opener       : {pct(df['llm_opener_count'] >= 1)}",
        f"  LLM marketing phrases  : {pct(df['llm_body_count'] >= 1)}",
        f"  Fill-in templates      : {pct(df['template_count'] >= 1)}",
        "",
        "── III. CREATOR VELOCITY DISTRIBUTION ──────────────────────────────",
        f"  Median tokens/creator  : {int(df['tokens_created_by_creator'].median()):,}",
        f"  Mean tokens/creator    : {df['tokens_created_by_creator'].mean():.1f}",
        f"  Max tokens/creator     : {int(df['tokens_created_by_creator'].max()):,}",
        f"  Automated creators (≥{BOT_FARM_THRESHOLD}): "
        f"{(df['tokens_created_by_creator'] >= BOT_FARM_THRESHOLD).mean()*100:.1f}% of tokens",
        "",
        "── IV. TOP RECURRING PHRASES (URLs stripped) ───────────────────────",
    ]

    if not phrase_df.empty:
        for _, r in phrase_df.head(20).iterrows():
            lines.append(f"  {r['count']:5d}×  \"{r['phrase']}\"")

    lines += ["", "=" * 72]
    report = "\n".join(lines)
    path = PROC_DIR / "analysis_report.txt"
    path.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nReport saved → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print("=" * 60)
    print("AI-Generation Analysis — collected_metadata.csv")
    print("=" * 60)

    if not COLLECTED_CSV.exists():
        print(f"ERROR: {COLLECTED_CSV} not found.")
        return

    # 1. Load & clean
    print(f"\nLoading {COLLECTED_CSV} ...")
    df = pd.read_csv(COLLECTED_CSV, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df = df.drop_duplicates(subset=["token_address"]).reset_index(drop=True)
    df["description"]  = df["description"].fillna("").astype(str).str.strip()
    df["token_name"]   = df["token_name"].fillna("").astype(str).str.strip()
    df["token_ticker"] = df["token_ticker"].fillna("").astype(str).str.strip()
    df["tokens_created_by_creator"] = (
        pd.to_numeric(df["tokens_created_by_creator"], errors="coerce").fillna(0).astype(int))
    print(f"  {len(df):,} unique tokens, {df['creator_wallet'].nunique():,} creators")

    # 2. Text analysis
    print("\n[1/5] Text analysis...")
    text_df = run_text_analysis(df)
    text_df["creator_wallet"]             = df["creator_wallet"].values
    text_df["tokens_created_by_creator"]  = df["tokens_created_by_creator"].values

    # 3. Duplicates
    print("[2/5] Duplicate detection...")
    exact_df = find_exact_duplicates(df["description"])
    exact_hashes = set(exact_df["desc_hash"]) if not exact_df.empty else set()
    text_df["is_exact_desc_dup"] = (
        text_df["desc_hash"].isin(exact_hashes) & (text_df["desc_hash"] != ""))

    near_df = find_near_duplicates(df["description"], threshold=0.75)
    near_idx = (set(near_df["idx_a"].tolist() + near_df["idx_b"].tolist())
                if not near_df.empty else set())
    text_df["is_near_desc_dup"] = text_df.index.isin(near_idx)

    # 4. Classify
    print("[3/5] Classifying tokens...")
    text_df["class_label"] = text_df.apply(classify_token, axis=1)

    # 5. Phrases
    print("[4/5] Common phrases (URL-stripped)...")
    phrase_df = get_common_phrases(df["description"], n=50)

    # 6. Class summary
    print("[5/5] Class summary & figures...")
    class_df = build_class_summary(text_df)

    # Load graduated for comparison
    grad_classified = None
    if GRADUATED_CSV.exists():
        try:
            gdf = pd.read_csv(GRADUATED_CSV, low_memory=False)
            gdf.columns = [c.strip() for c in gdf.columns]
            gdf["description"] = gdf["description"].fillna("").astype(str).str.strip()
            gdf["token_name"]   = gdf["token_name"].fillna("").astype(str).str.strip()
            gdf["token_ticker"] = gdf["token_ticker"].fillna("").astype(str).str.strip()
            # graduated dataset uses "token_address" as creator proxy; no velocity col
            gdf["tokens_created_by_creator"] = 1  # treat as human-velocity
            gt = run_text_analysis(gdf)
            gt["creator_wallet"]            = gdf["token_address"].values
            gt["tokens_created_by_creator"] = 1
            gt["is_exact_desc_dup"]         = False
            gt["is_near_desc_dup"]          = False
            gt["has_tool_signature"]        = gdf["description"].apply(
                lambda d: any(re.search(p, str(d)) for p in BOT_TOOL_SIGNATURES))
            gt["class_label"] = gt.apply(classify_token, axis=1)
            grad_classified = gt
            print(f"  Graduated: {len(gt):,} tokens classified")
        except Exception as e:
            print(f"  Graduated load failed: {e}")

    # Save
    print("\nSaving outputs...")
    out = pd.concat([
        text_df,
        df[["token_name", "token_ticker", "description",
            "market_cap", "created_timestamp", "is_complete"]],
    ], axis=1)
    out.to_csv(PROC_DIR / "collected_ai_scores.csv", index=False)
    print(f"  collected_ai_scores.csv ({len(out):,} rows)")

    class_df.to_csv(PROC_DIR / "class_summary.csv", index=False)
    near_df.to_csv(PROC_DIR / "desc_near_dupes.csv", index=False)
    exact_df.to_csv(PROC_DIR / "desc_exact_dupes.csv", index=False)
    phrase_df.to_csv(PROC_DIR / "common_phrases.csv", index=False)
    print(f"  class_summary.csv | near_dupes {len(near_df):,} pairs | exact_dupes {len(exact_df)} groups")

    # Figures
    print("\nGenerating figures...")
    plot_class_distribution(text_df)
    plot_creator_velocity_distribution(text_df)
    plot_empty_desc_vs_velocity(text_df)
    plot_signal_heatmap(text_df)
    plot_top_phrases(phrase_df)
    if grad_classified is not None:
        plot_class_vs_graduated(text_df, grad_classified)

    write_report(text_df, class_df, exact_df, near_df, phrase_df)


if __name__ == "__main__":
    main()
