"""
plot_velocity_lifespan.py
Bot-farm launch velocity and operational lifespan distributions.
(a) Histogram of tokens launched per active day
(b) Histogram of operational lifespan (active_days)
Output: paper/figures/velocity_lifespan.{pdf,png}
"""
import csv
import statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "raw" / "pumpfun_data" / "creator_summary.csv"
OUT  = str(ROOT / "paper" / "figures" / "velocity_lifespan")

C_BOT = '#d62728'

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.8,
})

bot_farm = []
with open(DATA) as f:
    for row in csv.DictReader(f):
        try:
            tokens = int(row['tokens_created'])
            ad     = float(row['active_days']) if row['active_days'] else 0
            if tokens >= 100:
                bot_farm.append({'tokens': tokens, 'active_days': ad})
        except:
            pass

vel = [c['tokens'] / c['active_days'] for c in bot_farm if c['active_days'] > 0]
ad  = [c['active_days']               for c in bot_farm if c['active_days'] > 0]

med_vel = statistics.median(vel)
med_ad  = statistics.median(ad)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))

# (a) velocity
ax = axes[0]
ax.hist(vel, bins=50, range=(0, 200), color=C_BOT, alpha=0.85,
        edgecolor='white', linewidth=0.3)
ax.axvline(med_vel, color='black', linestyle='--', linewidth=1.0)
ax.text(med_vel + 2, ax.get_ylim()[1] * 0.85 if ax.get_ylim()[1] > 0 else 500,
        f'median={med_vel:.1f}', fontsize=7)
ax.set_xlabel('Tokens launched per active day', fontsize=8)
ax.set_ylabel('Number of bot-farm wallets', fontsize=8)
ax.set_title('(a) Bot-farm launch velocity', fontsize=9, fontweight='bold', pad=4)

# (b) lifespan
ax2 = axes[1]
ax2.hist(ad, bins=50, range=(0, 200), color=C_BOT, alpha=0.85,
         edgecolor='white', linewidth=0.3)
ax2.axvline(med_ad, color='black', linestyle='--', linewidth=1.0)
ax2.text(med_ad + 2, 1, f'median={med_ad:.0f}d', fontsize=7)
ax2.set_xlabel('Active days (first → last launch)', fontsize=8)
ax2.set_ylabel('Number of bot-farm wallets', fontsize=8)
ax2.set_title('(b) Bot-farm operational lifespan', fontsize=9, fontweight='bold', pad=4)

plt.tight_layout(pad=1.2)
plt.savefig(OUT + '.pdf', bbox_inches='tight', dpi=300)
plt.savefig(OUT + '.png', bbox_inches='tight', dpi=200)
plt.close()
print(f"Saved {OUT}.pdf / .png")
