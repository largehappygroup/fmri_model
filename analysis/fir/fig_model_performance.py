"""Average modelling performance as banded line plots.

Fig A: performance vs relative layer depth, one panel per model, Code vs Prose.
Fig B: performance vs FIR parameters (delays, look-ahead), averaged over models.

Bands = variability ACROSS PARTICIPANTS (each participant contributes one value
per x-position), not across pooled voxels.
"""
import argparse
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import pub_plots as pp

BASE = "/tank/home/zachkaras/fmri_model_data"
EXCLUDE = {'101', '130'}


def load(path):
    with open(path, 'rb') as f:
        df = pickle.load(f)
    df = df[~df['participant'].isin(EXCLUDE)].copy()
    print("Num participants: ", len(df['participant'].unique()))
    df = df.drop(columns=[c for c in df.columns if c.startswith('top_')])
    df['layer_num'] = df['layer'].str.split('_').str[1].astype(int)
    df['ndelays_num'] = df['ndelays'].str.split('_').str[-1].astype(int)
    df['look_ahead_num'] = df['look_ahead'].str.split('_').str[-1].astype(int)
    max_layer = df.groupby('model')['layer_num'].transform('max')
    df['depth'] = df['layer_num'] / max_layer
    return df


def fig_layers(df, err, out):
    # One value per participant x model x task x layer (mean over FIR params).
    subj = (df.groupby(['model', 'task', 'participant', 'depth'])['participant_means']
              .mean().reset_index())
    models = [m for m in pp.MODEL_ORDER if m in subj['model'].unique()]
    ncol = 4
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=pp.figsize('double', aspect=0.55),
                             sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, model in zip(axes, models):
        for task in ['code', 'prose']:
            s = pp.summarize(subj[(subj.model == model) & (subj.task == task)],
                             'depth', 'participant_means', err=err)
            pp.banded_line(ax, s['depth'], s['mean'], s['err'],
                           color=pp.TASK_COLORS[task], label=pp.TASK_LABELS[task])
        ax.set_title(pp.MODEL_LABELS[model], pad=2)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlim(-0.03, 1.03)
    for ax in axes[len(models):]:
        ax.axis('off')
    # Legend lives in the empty slot.
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc='center', title=f'Band: ±{err.upper()}\nacross participants',
                    title_fontsize=5.5)
    for ax in axes[::ncol]:
        ax.set_ylabel('Prediction accuracy (Pearson $r$)')
    for ax in axes[(nrow - 1) * ncol:]:
        if ax.axison:
            ax.set_xlabel('Relative layer depth')
    # bottom row may have empties; label the last real panel in each column
    for c in range(ncol):
        col = [i for i in range(c, len(models), ncol)]
        axes[col[-1]].set_xlabel('Relative layer depth')
        axes[col[-1]].xaxis.set_tick_params(labelbottom=True)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    pp.save(fig, f'{out}/fig_layer_depth_{err}')
    return fig


def fig_params(df, err, out):
    fig, axes = plt.subplots(1, 2, figsize=pp.figsize('single', aspect=0.45), sharey=True)
    for ax, (col, xlabel), letter in zip(
            axes, [('ndelays_num', 'Delayed copies'), ('look_ahead_num', 'Look-ahead volumes')], 'ab'):
        subj = (df.groupby(['task', 'participant', col])['participant_means']
                  .mean().reset_index())
        for task in ['code', 'prose']:
            s = pp.summarize(subj[subj.task == task], col, 'participant_means', err=err)
            pp.banded_line(ax, s[col], s['mean'], s['err'],
                           color=pp.TASK_COLORS[task], label=pp.TASK_LABELS[task])
        ax.set_xlabel(xlabel)
        ax.set_xticks(sorted(subj[col].unique()))
        pp.panel_label(ax, letter, x=-0.25 if letter == 'a' else -0.1)
    axes[0].set_ylabel('Prediction accuracy (Pearson $r$)')
    axes[1].legend(loc='lower right')
    fig.tight_layout(w_pad=0.8)
    pp.save(fig, f'{out}/fig_fir_params_{err}')
    return fig


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=f'{BASE}/intermediate_results/all_results_banded_ridge_preliminary.pkl')
    ap.add_argument('--out', default=f'{BASE}/plots')
    ap.add_argument('--err', default='sd', choices=['sd', 'sem', 'ci95'])
    a = ap.parse_args()
    print('font:', pp.set_style())
    df = load(a.results)
    fig_layers(df, a.err, a.out)
    fig_params(df, a.err, a.out)
