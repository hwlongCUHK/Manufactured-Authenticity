"""
plot_dose_response.py
Dose-response: operator exposure vs SOL spent (buyer wallets).
(a) Scatter plot (log-log) with regression fit
(b) Binned mean/median SOL with 95% CI
Output: paper/figures/dose_response.{pdf,png}
"""
import csv
import math
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats as scipy_stats

ROOT        = Path(__file__).parent.parent
VICTIM_DATA = ROOT / "data" / "raw" / "pumpfun_data" / ">=15.csv"
OUT         = str(ROOT / "paper" / "figures" / "dose_response")

C_BOT  = '#d62728'
C_MID  = '#ff7f0e'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8,
})

# ── Load ───────────────────────────────────────────────────────────
victims = []
with open(VICTIM_DATA) as f:
    reader = csv.DictReader(f)
    cols = None
    for i, row in enumerate(reader):
        if i == 0:
            cols = list(row.keys())
        try:
            victims.append({
                'operators': int(row[cols[2]]),
                'sol':       float(row[cols[4]]),
                'tier':      row[cols[7]],
            })
        except:
            pass

ops_arr = np.array([v['operators'] for v in victims], dtype=float)
sol_arr = np.array([v['sol']       for v in victims], dtype=float)
log_ops = np.log10(ops_arr)
log_sol = np.log10(sol_arr + 0.01)

rho, pval  = scipy_stats.spearmanr(ops_arr, sol_arr)
slope, intercept, r, p_ols, _ = scipy_stats.linregress(log_ops, log_sol)

# Binned stats
bins = [15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 500, 1200]
bin_means = []; bin_medians = []; bin_cis = []; bin_centers = []
for i in range(len(bins) - 1):
    lo, hi = bins[i], bins[i + 1]
    subset = [v['sol'] for v in victims if lo <= v['operators'] < hi]
    if len(subset) >= 5:
        bin_means.append(statistics.mean(subset))
        bin_medians.append(statistics.median(subset))
        bin_cis.append(1.96 * statistics.stdev(subset) / math.sqrt(len(subset)))
        bin_centers.append((lo + hi) / 2)

serial = [v for v in victims if v['tier'] == 'serial_victim']
mid_v  = [v for v in victims if v['tier'] == 'multi_operator_mid']

fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

# (a) scatter + regression
ax = axes[0]
ax.scatter([v['operators'] for v in mid_v],  [v['sol'] for v in mid_v],
           s=2, alpha=0.15, color=C_MID, rasterized=True, label='Multi-op mid')
ax.scatter([v['operators'] for v in serial], [v['sol'] for v in serial],
           s=2, alpha=0.15, color=C_BOT, rasterized=True, label='Serial victim')
x_line = np.linspace(log_ops.min(), log_ops.max(), 100)
ax.plot(10 ** x_line, 10 ** (slope * x_line + intercept),
        color='black', linewidth=1.8, zorder=5,
        label=f'Log-log fit (ρ={rho:.2f})')
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Distinct bot-farm operators encountered', fontsize=8)
ax.set_ylabel('Total SOL spent', fontsize=8)
ax.set_title('(a) Dose-response: operators → SOL', fontsize=9, fontweight='bold', pad=4)
ax.legend(fontsize=7, frameon=False, markerscale=3)

# (b) binned mean/median
ax2 = axes[1]
ax2.errorbar(bin_centers, bin_means, yerr=bin_cis, fmt='o-', color=C_BOT,
             linewidth=1.5, markersize=5, capsize=3, label='Mean ± 95% CI')
ax2.plot(bin_centers, bin_medians, 's--', color=C_MID,
         linewidth=1.2, markersize=4, label='Median')
ax2.set_xlabel('Operators encountered (binned)', fontsize=8)
ax2.set_ylabel('SOL spent', fontsize=8)
ax2.set_title('(b) Mean/median SOL by operator bin', fontsize=9, fontweight='bold', pad=4)
ax2.legend(fontsize=7, frameon=False)

plt.tight_layout(pad=1.4)
plt.savefig(OUT + '.pdf', bbox_inches='tight', dpi=150)
plt.savefig(OUT + '.png', bbox_inches='tight', dpi=150)
plt.close()
print(f"Saved {OUT}.pdf / .png")
print(f"Spearman rho={rho:.3f} p={pval:.2e} | log-log slope={slope:.3f} R²={r**2:.3f}")
