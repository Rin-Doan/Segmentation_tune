"""Summary of where the 'sequential' run loses to zero-shot TotalSegmentator (18 val scans)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

S = '/home/rindoan/Documents/PhD/Code/segmentation/training/experiment1/combine/analysis/'
RUN = '/home/rindoan/Documents/PhD/Data/segmentation/experiment1/sequential/eval/per_study.csv'
ZS, SEQ = '#257de0', '#f47230'
TXT, GRID = '#333333', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#999999', 'axes.labelcolor': TXT, 'xtick.color': TXT,
                     'ytick.color': TXT, 'axes.spines.top': False, 'axes.spines.right': False})

w = pd.read_csv(S + 'vert_wide.csv')
order = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'T1', 'T2', 'T3']
lv = w[w.level.isin(order)].groupby('level')[['dice_zero_shot', 'dice_sequential']].mean().reindex(order)
nlev = w.groupby('level').size().reindex(order)

bins = ['0-5', '5-10', '10-15', '15-20', '20-30', '30-50', '>50']
rec_zs = [0.944, 0.947, 0.950, 0.944, 0.951, 0.942, 0.931]
rec_seq = [0.502, 0.785, 0.822, 0.857, 0.917, 0.906, 0.890]

d = pd.read_csv(RUN)
cut = d.pivot_table(index='cut', columns='output', values='dice_ordered')

e = pd.read_csv(S + 'err_rows.csv')
cats = {'missed bone,\nsurface (<=1.5 mm)': ['fn_bg_surf'], 'missed bone,\ndeep (holes, cut-off)': ['fn_bg_deep'],
        'extra bone\n(over-segmented)': ['fp_bg_surf', 'fp_bg_far'],
        'given to / taken from\nneighbour vertebra': ['fn_nb_junc', 'fn_nb_gross', 'fp_nb_junc', 'fp_nb_gross']}
allc = sum(cats.values(), [])
g = e.groupby('output')[['tp'] + allc].sum()
den = 2 * g.tp + g[allc].sum(1)
budget = {k: (g[v].sum(1) / den * 100) for k, v in cats.items()}

fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

a = ax[0, 0]
x = np.arange(len(order))
for col, c, lab in (('dice_zero_shot', ZS, 'zero-shot'), ('dice_sequential', SEQ, 'sequential')):
    a.plot(x, lv[col], '-o', color=c, lw=2, ms=6, label=lab)
a.set_xticks(x, [f'{o}\n(n={nlev[o]})' for o in order], fontsize=8)
a.set_ylabel('mean Dice (0.7 mm)')
a.set_ylim(0.82, 0.96)
a.grid(axis='y', color=GRID)
a.legend(frameon=False, loc='lower left')
a.set_title('Dice per level, full scans', loc='left', fontsize=10, color=TXT)

a = ax[0, 1]
x = np.arange(len(bins))
a.plot(x, rec_zs, '-o', color=ZS, lw=2, ms=6, label='zero-shot')
a.plot(x, rec_seq, '-o', color=SEQ, lw=2, ms=6, label='sequential')
a.set_xticks(x, bins)
a.set_xlabel('distance above the lower edge of the scan (mm)')
a.set_ylabel('share of GT bone found, correct label')
a.set_ylim(0.4, 1.0)
a.grid(axis='y', color=GRID)
a.legend(frameon=False, loc='lower right')
a.set_title('Bone found vs distance from the scan bottom, full scans', loc='left', fontsize=10, color=TXT)

a = ax[1, 0]
x = np.arange(8)
a.plot(x, cut['zero_shot'], '-o', color=ZS, lw=2, ms=6, label='zero-shot')
a.plot(x, cut['sequential'], '-o', color=SEQ, lw=2, ms=6, label='sequential')
a.set_xticks(x, ['full', 'C1/C2', 'C2/C3', 'C3/C4', 'C4/C5', 'C5/C6', 'C6/C7', 'C7/T1'], fontsize=8)
a.set_xlabel('scan top (cut between)')
a.set_ylabel('mean ordered Dice')
a.set_ylim(0.74, 0.94)
a.grid(axis='y', color=GRID)
a.legend(frameon=False, loc='lower left')
a.set_title('Ordered Dice per top cut (18 scans each)', loc='left', fontsize=10, color=TXT)

a = ax[1, 1]
names = list(cats)
y = np.arange(len(names))
h = 0.36
a.barh(y - h / 2, [budget[n]['zero_shot'] for n in names], h, color=ZS, label='zero-shot')
a.barh(y + h / 2, [budget[n]['sequential'] for n in names], h, color=SEQ, label='sequential')
for i, n in enumerate(names):
    for o, dy in (('zero_shot', -h / 2), ('sequential', h / 2)):
        a.text(budget[n][o] + 0.08, i + dy, f'{budget[n][o]:.2f}', va='center', fontsize=8, color=TXT)
a.set_yticks(y, names, fontsize=8)
a.invert_yaxis()
a.set_xlabel('Dice points lost (pooled over 174 vertebrae)')
a.set_xlim(0, 6.2)
a.grid(axis='x', color=GRID)
a.legend(frameon=False, loc='lower right')
a.set_title('Where the Dice is lost, full scans', loc='left', fontsize=10, color=TXT)

fig.suptitle("Experiment 1 'sequential' vs zero-shot TotalSegmentator, 18 val scans", fontsize=11, color=TXT)
fig.tight_layout()
fig.savefig(S + 'fig_summary.png', dpi=110)
