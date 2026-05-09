"""
plot_network_topology.py
Bipartite production-exposure network structure.
(a) Buyer degree distribution (log-log) with power-law fit
(b) Operator hub structure by token tier
Output: paper/figures/network_topology.{pdf,png}
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats
from collections import Counter
from pathlib import Path

ROOT         = Path(__file__).parent.parent
CREATOR_DATA = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
VICTIM_DATA  = ROOT / "data" / "raw" / "pumpfun_data" / ">=15.csv"
OUT          = str(ROOT / "paper" / "figures" / "network_topology")

C_BOT  = '#d62728'
C_MID  = '#ff7f0e'
C_LOW  = '#2ca02c'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8,
})

# ── Load ───────────────────────────────────────────────────────────
bot_farm = []
with open(CREATOR_DATA) as f:
    for row in csv.DictReader(f):
        try:
            t = int(row['tokens_created'])
            if t >= 100:
                bot_farm.append(t)
        except:
            pass

degrees = []
with open(VICTIM_DATA) as f:
    reader = csv.DictReader(f)
    cols = None
    for i, row in enumerate(reader):
        if i == 0:
            cols = list(row.keys())
        try:
            degrees.append(int(row[cols[2]]))
        except:
            pass

# ── Power-law fit on victim degree distribution ────────────────────
deg_counter = Counter(degrees)
deg_vals    = sorted(deg_counter.keys())
deg_counts  = [deg_counter[d] for d in deg_vals]
log_d = np.log10(deg_vals)
log_c = np.log10(deg_counts)
slope, intercept, r, _, _ = scipy_stats.linregress(log_d, log_c)

# ── Operator hub tiers ─────────────────────────────────────────────
hub_keys   = ['≥10K\n(mega)', '1K–9.9K\n(large)', '500–999', '200–499', '100–199\n(mid)']
hub_ranges = [(10000, 99999), (1000, 9999), (500, 999), (200, 499), (100, 199)]
hub_counts = [sum(1 for t in bot_farm if lo <= t <= hi) for lo, hi in hub_ranges]
hub_tokens = [sum(t for t in bot_farm if lo <= t <= hi) for lo, hi in hub_ranges]
hub_colors = [C_BOT, '#e05c00', C_MID, '#c5b000', C_LOW]
total_tok  = sum(hub_tokens)

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

# (a) victim degree distribution
ax = axes[0]
bin_edges = np.logspace(np.log10(15), np.log10(max(degrees) + 1), 30)
counts, edges = np.histogram(degrees, bins=bin_edges)
centers = (edges[:-1] + edges[1:]) / 2
mask = counts > 0
ax.scatter(centers[mask], counts[mask], s=20, color=C_BOT, alpha=0.8, zorder=3,
           label='Observed')
x_fit = np.logspace(np.log10(15), np.log10(max(degrees)), 50)
y_fit = 10 ** intercept * x_fit ** slope
ax.plot(x_fit, y_fit, '--', color='black', linewidth=1.2,
        label=f'Power-law fit\nα={-slope:.2f}, R²={r**2:.2f}')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Victim degree\n(distinct operators encountered)', fontsize=8)
ax.set_ylabel('Number of victims', fontsize=8)
ax.set_title('(a) Victim degree distribution\n(bipartite graph, victim side)',
             fontsize=9, fontweight='bold', pad=4)
ax.legend(fontsize=7, frameon=False)

# (b) operator hub structure
ax2 = axes[1]
bars = ax2.bar(range(5), hub_counts, color=hub_colors,
               edgecolor='white', linewidth=0.5)
ax2.set_xticks(range(5))
ax2.set_xticklabels(hub_keys, fontsize=7.5)
ax2.set_ylabel('Number of operators', fontsize=8)
ax2.set_title('(b) Operator hub structure\n(token count as reach proxy)',
              fontsize=9, fontweight='bold', pad=4)
for bar, tok in zip(bars, hub_tokens):
    ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
             f'{100*tok/total_tok:.0f}%\nof tokens', ha='center', fontsize=6.5)

plt.tight_layout(pad=1.4)
plt.savefig(OUT + '.pdf', bbox_inches='tight', dpi=150)
plt.savefig(OUT + '.png', bbox_inches='tight', dpi=150)
plt.close()
print(f"Saved {OUT}.pdf / .png")
print(f"Power-law exponent α={-slope:.2f}, R²={r**2:.3f}")
