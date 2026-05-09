"""
plot_creator_concentration.py
-----------------------------
Simple single-panel Lorenz curve of token production concentration
across all creator wallets (no quadrant breakdown).

Input : data/raw/pumpfun_data/creator_summary.csv
Output: paper/figures/creator_concentration.png
"""
from __future__ import annotations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT         = Path(__file__).parent.parent
CREATOR_DATA = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
FIGURES_DIR  = ROOT / "paper" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(CREATOR_DATA, usecols=["creator_wallet", "tokens_created"])
    df["tokens_created"] = pd.to_numeric(df["tokens_created"], errors="coerce").fillna(0)
    df = df.sort_values("tokens_created").reset_index(drop=True)

    n     = len(df)
    total = df["tokens_created"].sum()

    x = np.r_[0.0, np.arange(1, n + 1) / n * 100]
    y = np.r_[0.0, df["tokens_created"].cumsum().values / total * 100]

    fig, ax = plt.subplots(figsize=(5.5, 5.0))

    # equality diagonal
    ax.plot([0, 100], [0, 100], color="#aaaaaa", lw=1.4, ls="--", label="Perfect equality")

    # Lorenz curve with shading
    ax.fill_between(x, x, y, alpha=0.18, color="#4C72B0")
    ax.plot(x, y, color="#4C72B0", lw=2.2, label="Lorenz curve")

    # annotation: top 13.8% → 67%
    idx = int(np.argmin(np.abs(x - 86.2)))
    ax.scatter([x[idx]], [y[idx]], color="#222222", s=48, zorder=5)
    ax.annotate(
        "Top 13.8% of creators\nproduce 67.0% of tokens",
        xy=(x[idx], y[idx]),
        xytext=(35, 12),
        fontsize=9.5,
        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.3),
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.30", fc="white", alpha=0.92),
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Cumulative % of creator wallets\n(sorted ascending by tokens launched)", fontsize=10.5)
    ax.set_ylabel("Cumulative % of total tokens produced", fontsize=10.5)
    ax.set_title(
        r"Token production concentration ($N=51{,}475$ creator wallets)",
        fontsize=10.5,
    )
    ax.legend(fontsize=9.5, loc="upper left", framealpha=0.95, edgecolor="lightgrey")
    ax.tick_params(labelsize=9.5)
    ax.grid(alpha=0.22)

    fig.tight_layout()
    out = FIGURES_DIR / "creator_concentration.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")
    print(f"  N wallets : {n:,}")
    print(f"  Total tokens: {int(total):,}")


if __name__ == "__main__":
    main()
