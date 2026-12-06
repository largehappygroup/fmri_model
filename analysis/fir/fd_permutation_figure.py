"""Figure panel for the FD-vs-embedding permutation tests run by confounds.py --permute 1.

A: between-participant test (FD vectors shuffled across participants)
B: within-participant test (FD circularly shifted in time)

Each row is a model (plus all models pooled). The bar is the middle 95% of the null
distribution of the group mean adjusted R2, the tick is the null median, and the dot is
the observed group mean. Numbers at the right are one-sided permutation p-values.
"""
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--results_dir", default=".", help="Folder holding the fd_permutation_* outputs of confounds.py")
parser.add_argument("--ndelays", default=0, type=int)
parser.add_argument("--n_perm", default=1000, type=int)
parser.add_argument("--out", default="/tank/home/zachkaras/fmri_model_data/plots/FD_permutation_tests")
args = parser.parse_args()

suffix = f"ndelays_{args.ndelays}-nperm_{args.n_perm}"
nulls = np.load(os.path.join(args.results_dir, f"fd_permutation_nulls-{suffix}.npz"))
group = pd.read_csv(os.path.join(args.results_dir, f"fd_permutation_group-{suffix}.csv"))

TASK_COLOR = {'code': '#257de0', 'prose': '#f47230'}
NULL_ALPHA = 0.28
TEXT, TEXT_2, GRID = '#191919', '#666666', '#e6e6e6'

MODEL_ORDER = ['bert_base', 'bert_large', 'codebert', 'gpt2', 'gpt2_xl',
               'codegemma_2b', 'codegemma_7b', 'deepseek_2b', 'deepseek_6b',
               'starcoder2_3b', 'starcoder2_7b', 'ALL']
MODEL_LABEL = {'bert_base': 'BERT-base', 'bert_large': 'BERT-large', 'codebert': 'CodeBERT',
               'gpt2': 'GPT-2', 'gpt2_xl': 'GPT-2 XL', 'codegemma_2b': 'CodeGemma 2B',
               'codegemma_7b': 'CodeGemma 7B', 'deepseek_2b': 'DeepSeek 2B',
               'deepseek_6b': 'DeepSeek 6B', 'starcoder2_3b': 'StarCoder2 3B',
               'starcoder2_7b': 'StarCoder2 7B', 'ALL': 'All models'}
models = [m for m in MODEL_ORDER if m in set(group['model'])]

keys = list(nulls['group_keys'])
row_of = {k: i for i, k in enumerate(keys)}
obs = nulls['group_obs']

def p_label(p):
    if p < 0.001:
        return "p < .001"
    if p > 0.99:
        return "p > .99"
    return f"p = {p:.2f}".replace("0.", ".")

plt.rcParams.update({'font.size': 9, 'axes.edgecolor': TEXT_2, 'axes.labelcolor': TEXT,
                     'xtick.color': TEXT_2, 'ytick.color': TEXT, 'font.family': 'sans-serif'})
fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
panels = [('between', 'group_between_null', 'A   Between participants (FD shuffled)'),
          ('circ', 'group_circ_null', 'B   Within participants (FD circularly shifted)')]
offset = {'code': -0.18, 'prose': 0.18}
y_pos = {m: i for i, m in enumerate(models)}

for ax, (test, null_key, title) in zip(axes, panels):
    null_all = nulls[null_key]
    for m in models:
        for task in ['code', 'prose']:
            k = f"{m}|{task}"
            if k not in row_of:
                continue
            i = row_of[k]
            null = null_all[i][~np.isnan(null_all[i])]
            lo, med, hi = np.percentile(null, [2.5, 50, 97.5])
            y = y_pos[m] + offset[task]
            c = TASK_COLOR[task]
            ax.plot([lo, hi], [y, y], color=c, alpha=NULL_ALPHA, lw=6, solid_capstyle='round', zorder=1)
            ax.plot([med, med], [y - 0.11, y + 0.11], color=TEXT_2, lw=1.2, zorder=2)
            ax.scatter(obs[i], y, s=34, color=c, edgecolor='white', linewidth=1.2, zorder=3)
            p = group.loc[(group.model == m) & (group.task == task), f'{test}_p'].iloc[0]
            ax.text(1.01, y, p_label(p), transform=ax.get_yaxis_transform(),
                    va='center', ha='left', fontsize=7.5, color=TEXT_2)
    # separate the pooled row from the individual models
    if 'ALL' in y_pos:
        ax.axhline(y_pos['ALL'] - 0.5, color=TEXT_2, lw=0.6)
    ax.set_title(title, loc='left', fontsize=10, color=TEXT, pad=8)
    ax.set_xlabel('Group mean adjusted $R^2$ (embeddings → FD)')
    ax.grid(axis='x', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ['top', 'right', 'left']:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)

axes[0].set_yticks(range(len(models)))
axes[0].set_yticklabels([MODEL_LABEL.get(m, m) for m in models])
axes[0].invert_yaxis()
for lbl in axes[0].get_yticklabels():
    if lbl.get_text() == 'All models':
        lbl.set_fontweight('bold')

# shared x range so the two tests are directly comparable
xmin = min(a.get_xlim()[0] for a in axes)
xmax = max(a.get_xlim()[1] for a in axes)
for a in axes:
    a.set_xlim(xmin, xmax)
    a.axvline(0, color=TEXT_2, lw=0.6, zorder=0)

from matplotlib.lines import Line2D
handles = []
for task in ['code', 'prose']:
    c = TASK_COLOR[task]
    handles.append(Line2D([], [], marker='o', ls='', color=c, markeredgecolor='white', markersize=7,
                          label=f'{task.capitalize()}: observed'))
    handles.append(Line2D([], [], color=c, alpha=NULL_ALPHA, lw=6, solid_capstyle='round',
                          label=f'{task.capitalize()}: null 95% interval'))
handles.append(Line2D([], [], color=TEXT_2, lw=1.2, marker='|', ls='', markersize=8, label='Null median'))
fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.06, 0.97, 1))
fig.subplots_adjust(wspace=0.22)
for ext in ['png', 'pdf']:
    fig.savefig(f"{args.out}-{suffix}.{ext}", dpi=300, bbox_inches='tight')
print(f"saved {args.out}-{suffix}.png/.pdf")
