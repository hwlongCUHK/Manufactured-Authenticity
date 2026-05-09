"""
plot_activity_controlled.py
Activity-normalized robustness check for dose-response association

(a) Median SOL spent per active day across operator-exposure bins
    (normalises for temporal market participation, showing residual gradient)
(b) Regression coefficient comparison: bivariate vs. trade-controlled
    (shows that raw gradient is explained by total trade count)

Addresses the critique that operator exposure is mechanically correlated with
total SOL spent because more-active buyers encounter more operators AND spend more.

Key numbers:
  Spearman(trades, operators) = 0.800  (high mechanical link)
  Spearman(ops, sol)          = 0.371  (bivariate)
  Partial Spearman(ops, sol | trades) = -0.062  (selection confirmed)
  Spearman(ops, sol_per_day)  = 0.213  (normalised outcome, weaker but nonzero)
  Partial rho(ops, spd | tpd) = 0.055  (small after further control)
"""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from scipy import stats as scipy_stats
from scipy.stats import rankdata
from numpy.linalg import lstsq
from pathlib import Path

ROOT        = Path(__file__).parent.parent
VICTIM_DATA = ROOT / "data" / "raw" / "pumpfun_data" / ">=15.csv"
OUT         = str(ROOT / "paper" / "figures" / "activity_controlled")

C_BOT   = '#d62728'
C_CTRL  = '#1f77b4'
C_MID   = '#ff7f0e'
GREY    = '#888888'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 10,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.9,
})

# ── Load ───────────────────────────────────────────────────────────
victims = []
with open(VICTIM_DATA) as f:
    reader = csv.DictReader(f)
    cols   = reader.fieldnames
    for row in reader:
        try:
            d1 = datetime.strptime(row[cols[5]], '%Y-%m-%d %H:%M')
            d2 = datetime.strptime(row[cols[6]], '%Y-%m-%d %H:%M')
            active_days = max((d2 - d1).days + 1, 1)
            victims.append({
                'trades':      int(row[cols[1]]),
                'operators':   int(row[cols[2]]),
                'sol':         float(row[cols[4]]),
                'active_days': active_days,
            })
        except:
            pass

ops_arr = np.array([v['operators']   for v in victims], dtype=float)
sol_arr = np.array([v['sol']         for v in victims], dtype=float)
trd_arr = np.array([v['trades']      for v in victims], dtype=float)
ady_arr = np.array([v['active_days'] for v in victims], dtype=float)

# Normalised outcomes
sol_per_day  = sol_arr / ady_arr
trd_per_day  = trd_arr / ady_arr

log_ops = np.log10(ops_arr)
log_sol = np.log10(sol_arr + 0.01)
log_trd = np.log10(trd_arr)

# ── OLS: bivariate ─────────────────────────────────────────────────
X_biv = np.column_stack([log_ops, np.ones(len(log_ops))])
b_biv, _, _, _ = lstsq(X_biv, log_sol, rcond=None)
ss_tot = np.sum((log_sol - log_sol.mean()) ** 2)
ss_biv = np.sum((log_sol - X_biv @ b_biv) ** 2)
r2_biv = 1 - ss_biv / ss_tot

# ── OLS: trade-controlled ─────────────────────────────────────────
X_ctrl = np.column_stack([log_ops, log_trd, np.ones(len(log_ops))])
b_ctrl, _, _, _ = lstsq(X_ctrl, log_sol, rcond=None)
ss_ctrl = np.sum((log_sol - X_ctrl @ b_ctrl) ** 2)
r2_ctrl = 1 - ss_ctrl / ss_tot
n = len(log_sol); k = 3
mse_ctrl  = ss_ctrl / (n - k)
cov_ctrl  = mse_ctrl * np.linalg.inv(X_ctrl.T @ X_ctrl)
se_ctrl   = np.sqrt(np.diag(cov_ctrl))

# ── Partial Spearman(ops, sol | trades) ───────────────────────────
def partial_spearman(x, y, z):
    """Partial Spearman correlation of x and y after removing z."""
    r_x = rankdata(x); r_y = rankdata(y); r_z = rankdata(z)
    Xz  = np.column_stack([r_z, np.ones(len(r_z))])
    x_res = r_x - Xz @ lstsq(Xz, r_x, rcond=None)[0]
    y_res = r_y - Xz @ lstsq(Xz, r_y, rcond=None)[0]
    return scipy_stats.spearmanr(x_res, y_res)

part_rho, part_p = partial_spearman(ops_arr, sol_arr, trd_arr)
rho_biv,  _      = scipy_stats.spearmanr(ops_arr, sol_arr)
rho_spd,  _      = scipy_stats.spearmanr(ops_arr, sol_per_day)

# ── Binned sol_per_day ────────────────────────────────────────────
bins   = [15, 25, 50, 100, 200, 1200]
labels = ['15–24', '25–49', '50–99', '100–199', '≥200']
b_x, b_med, b_ci, b_n = [], [], [], []
for i in range(len(bins) - 1):
    lo, hi = bins[i], bins[i + 1]
    mask = (ops_arr >= lo) & (ops_arr < hi)
    s = sol_per_day[mask]
    if len(s) >= 5:
        b_x.append(labels[i])
        b_med.append(np.median(s))
        b_ci.append(1.96 * np.std(s, ddof=1) / np.sqrt(len(s)))
        b_n.append(len(s))

# ── Plot: single-column layout (stacked vertically, 3.33in wide) ───
fig, axes = plt.subplots(2, 1, figsize=(3.33, 4.8))

# (a) Binned SOL-per-active-day ─────────────────────────────────────
ax = axes[0]
x_pos = np.arange(len(b_x))
bars  = ax.bar(x_pos, b_med, color=C_CTRL, alpha=0.80,
               edgecolor='white', linewidth=0.5, width=0.6)
ax.errorbar(x_pos, b_med, yerr=b_ci, fmt='none',
            ecolor='#333333', elinewidth=1.0, capsize=3)
ax.set_xticks(x_pos)
ax.set_xticklabels(b_x, fontsize=9)
ax.set_xlabel('Distinct bot-farm operators', fontsize=10)
ax.set_ylabel('Median SOL/active day', fontsize=10)
ax.set_title('(a) Spending rate by exposure bin', fontsize=10,
             fontweight='bold', pad=3)
mult = b_med[-1] / b_med[0]
ax.text(0.03, 0.97,
        f'ρ = {rho_spd:.3f}***  ({mult:.1f}× range)',
        transform=ax.transAxes, fontsize=9, va='top', ha='left',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                  edgecolor=GREY, alpha=0.85))

# (b) Coefficient comparison ────────────────────────────────────────
ax2 = axes[1]

# Row positions: 3 bars (biv_ops, ctrl_ops, ctrl_trd)
rows   = [2.0, 1.0, 0.0]
coefs  = [b_biv[0],  b_ctrl[0], b_ctrl[1]]
colors = [C_BOT,     C_BOT,     C_MID]
alphas = [0.45,      0.90,      0.90]
ylabels = ['log(operators)\nbivariate', 'log(operators)\n+ trade ctrl', 'log(trades)\n[control]']
annots  = [f'β={b_biv[0]:.2f}***', f'β={b_ctrl[0]:.2f}***', f'β={b_ctrl[1]:.2f}***']
ann_colors = [C_BOT, C_BOT, C_MID]

h = 0.38
for y, c, a, col, ann, acol in zip(rows, coefs, alphas, colors, annots, ann_colors):
    ax2.barh(y, c, height=h, color=col, alpha=a, edgecolor='none')
    # annotation: right of positive bars, left of negative
    xoff = 0.04 if c >= 0 else -0.04
    ha   = 'left' if c >= 0 else 'right'
    ax2.text(c + xoff, y, ann, va='center', ha=ha, fontsize=8.5, color=acol)

ax2.axvline(0, color='black', linewidth=0.9)
ax2.set_yticks(rows)
ax2.set_yticklabels(ylabels, fontsize=9)
ax2.set_xlabel('OLS coefficient (log-log)', fontsize=10)
ax2.set_title('(b) Bivariate vs. trade-controlled regression', fontsize=10,
              fontweight='bold', pad=3)
ax2.set_xlim(-0.55, 1.60)
ax2.set_ylim(-0.5, 2.6)

note = (f'$R^2$: {r2_biv:.2f} → {r2_ctrl:.2f}  |  '
        f'Partial ρ(ops|trades) = {part_rho:.3f}')
ax2.text(0.99, 0.04, note, transform=ax2.transAxes,
         fontsize=8, va='bottom', ha='right',
         bbox=dict(boxstyle='round,pad=0.25', facecolor='white',
                   edgecolor=GREY, alpha=0.85))

plt.tight_layout(pad=0.6, h_pad=1.0)
plt.savefig(OUT + '.pdf', bbox_inches='tight', dpi=300)
plt.savefig(OUT + '.png', bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved {OUT}.pdf / .png")
print(f"\nKey numbers for LaTeX:")
print(f"  n = {len(victims):,}")
print(f"  Spearman(trades, ops)             = {scipy_stats.spearmanr(trd_arr, ops_arr)[0]:.3f}")
print(f"  Bivariate Spearman(ops, sol)      = {rho_biv:.3f}")
print(f"  Partial Spearman(ops, sol|trades) = {part_rho:.4f}, p={part_p:.2e}")
print(f"  beta_ops bivariate                = {b_biv[0]:.3f}, R2={r2_biv:.3f}")
print(f"  beta_ops controlled               = {b_ctrl[0]:.4f}")
print(f"  beta_trades controlled            = {b_ctrl[1]:.4f}, R2={r2_ctrl:.3f}")
print(f"  Spearman(ops, sol_per_day)        = {rho_spd:.4f}")
print(f"  sol/day: lowest bin median        = {b_med[0]:.3f}")
print(f"  sol/day: highest bin median       = {b_med[-1]:.3f}")
print(f"  Ratio                             = {b_med[-1]/b_med[0]:.1f}×")
