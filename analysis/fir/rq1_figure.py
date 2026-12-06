"""RQ1 composite figure: encoding-model parameters across all 11 language models.

Main figure (double column):
  b  Effect of # delayed stimulus copies   (Code | Prose)
  c  Effect of look-ahead                  (Code | Prose)
  d  Layer profile vs relative depth       (Code | Prose)
  e  Code - Prose difference per model (forest plot)
  Panel a (parameter schematic) is left for Illustrator/Inkscape.

Extended Data:
  Grid of 5x5 heatmaps (delays x look-ahead), one per model x task, centred on each
  model x task mean so the shared colour scale shows parameter effects, not
  baseline differences between models.

Thin lines = individual models (mean over participants). Thick line + band = mean over
models, +/- 95% within-participant CI (Cousineau-Morey) across participants.

Run:  python rq1_figure.py
"""
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats

import pub_plots as pp

RESULTS = "/tank/home/zachkaras/fmri_model_data/intermediate_results/all_results_banded_ridge.pkl"
OUT_DIR = os.environ.get("RQ1_OUT_DIR", "/tank/home/zachkaras/fmri_model_data/plots/rq1_composite")
EXCLUDE = {'101', '130', '109'}
VALUE = 'participant_means'
TASKS = ['code', 'prose']

# Model families (order follows pp.MODEL_ORDER). Colours: validated categorical slots 1-3
# (all-pairs CVD-safe on white).
FAMILIES = {
    'Encoders': ['bert_base', 'bert_large', 'codebert'],
    'General decoders': ['gpt2', 'gpt2_xl'],
    'Code LLMs': ['codegemma_2b', 'codegemma_7b', 'deepseek_2b', 'deepseek_6b',
                  'starcoder2_3b', 'starcoder2_7b'],
}
FAMILY_COLORS = {'Encoders': '#257de0', 'General decoders': '#f47230', 'Code LLMs': '#00b894'}
MODEL_FAMILY = {m: f for f, ms in FAMILIES.items() for m in ms}

# Per-model style, shared by panels b-d and e (so e doubles as the legend):
#   hue   = family,  shade = size (smaller model = family base colour, larger = darker step),
#   line  = lineage (BERT/GPT-2/CodeGemma solid, CodeBERT/DeepSeek dashed, StarCoder2 dotted).
# Light/dark pairs validated: normal-vision dE >= 17 within every family.
DARK = {'Encoders': '#0f4a96', 'General decoders': '#a8440f', 'Code LLMs': '#00735c'}
SOLID, DASHED, DOTTED = '-', (0, (4, 1.5)), (0, (1, 1.2))
_STYLE_SPEC = {   # model: (dark shade?, linestyle)
    'bert_base': (False, SOLID), 'bert_large': (True, SOLID), 'codebert': (False, DASHED),
    'gpt2': (False, SOLID), 'gpt2_xl': (True, SOLID),
    'codegemma_2b': (False, SOLID), 'codegemma_7b': (True, SOLID),
    'deepseek_2b': (False, DASHED), 'deepseek_6b': (True, DASHED),
    'starcoder2_3b': (False, DOTTED), 'starcoder2_7b': (True, DOTTED),
}
MODEL_STYLE = {m: dict(color=(DARK if dark else FAMILY_COLORS)[MODEL_FAMILY[m]], ls=ls)
               for m, (dark, ls) in _STYLE_SPEC.items()}
MODEL_LW = 0.8
INK = '#191919'
INK2 = '#666666'
DIVERGING = LinearSegmentedColormap.from_list('div', ['#1757ac', '#84b9f3', '#efefef',
                                                     '#f39a9a', '#c42f30'])


def load():
    with open(RESULTS, 'rb') as f:
        df = pickle.load(f)
    df = df[~df['participant'].isin(EXCLUDE)].copy()
    df['ndelays_num'] = df['ndelays'].str.split('_').str[-1].astype(int)
    df['look_ahead_num'] = df['look_ahead'].str.split('_').str[-1].astype(int)
    df['layer_num'] = df['layer'].str.split('_').str[1].astype(int)
    # Same degenerate-fit filter as rq1_parameter_comparison.ipynb (cell 20).
    pt_mean = df.groupby(['participant', 'task'])[VALUE].transform('mean')
    bad = df.loc[pt_mean < 1e-4, ['participant', 'task']].drop_duplicates()
    if len(bad):
        print("Dropping degenerate participant/task fits:\n", bad.to_string(index=False))
    df = df[pt_mean >= 1e-4].dropna(subset=[VALUE])
    # Relative depth: layer / deepest sampled layer of that model; rank = position 0..9.
    df['depth'] = df['layer_num'] / df.groupby('model')['layer_num'].transform('max')
    df['layer_rank'] = df.groupby('model')['layer_num'].rank(method='dense').astype(int)
    return df


def models_present(df):
    return [m for m in pp.MODEL_ORDER if m in df['model'].unique()]


def per_subject(df, x):
    """One value per model x task x participant x level of `x` (mean over everything else)."""
    return df.groupby(['model', 'task', 'participant', x])[VALUE].mean().reset_index()


def marginal_panel(ax, df, task, x, xticks, xlabel):
    """Thin line per model + thick across-model mean with within-participant CI."""
    subj = per_subject(df[df['task'] == task], x)
    for model in models_present(subj):
        m = subj[subj['model'] == model].groupby(x)[VALUE].mean()
        ax.plot(m.index, m.values, color=MODEL_STYLE[model]['color'],
                ls=MODEL_STYLE[model]['ls'], lw=MODEL_LW, zorder=2)
    # Across-model mean: average the models within each participant, then CI across participants.
    pooled = subj.groupby(['participant', x])[VALUE].mean().reset_index()
    s = pp.summarize_within(pooled, 'participant', [x], VALUE).sort_values(x)
    pp.banded_line(ax, s[x], s['mean'], s['err'], color=INK, lw=1.2, ms=2.8,
                   alpha=0.18, zorder=4)
    ax.set_xticks(xticks)
    ax.set_xlabel(xlabel)
    return int(s['count'].min())


def depth_panel(ax, df, task):
    sub = df[df['task'] == task]
    subj = (sub.groupby(['model', 'participant', 'layer_rank', 'depth'])[VALUE]
               .mean().reset_index())
    for model in models_present(subj):
        m = subj[subj['model'] == model].groupby('depth')[VALUE].mean()
        ax.plot(m.index, m.values, color=MODEL_STYLE[model]['color'],
                ls=MODEL_STYLE[model]['ls'], lw=MODEL_LW, zorder=2)
    # Mean over models at each sampled-layer position; x = mean relative depth of that position.
    pooled = subj.groupby(['participant', 'layer_rank'])[VALUE].mean().reset_index()
    s = pp.summarize_within(pooled, 'participant', ['layer_rank'], VALUE)
    xpos = subj.groupby('layer_rank')['depth'].mean()
    s['depth'] = s['layer_rank'].map(xpos)
    s = s.sort_values('depth')
    pp.banded_line(ax, s['depth'], s['mean'], s['err'], color=INK, lw=1.2, ms=2.8,
                   alpha=0.18, zorder=4)
    ax.set_xlim(0, 1.02)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.5', '0.75', '1'])
    ax.set_xlabel('Relative layer depth')
    return int(s['count'].min())


def forest_panel(ax, df):
    """Code - Prose per participant (mean over all parameters and layers), mean +/- 95% CI.

    Each model's CI line uses that model's colour and line style from panels b-d, and
    models are grouped under family headers, so this panel doubles as the legend.
    """
    subj = df.groupby(['model', 'participant', 'task'])[VALUE].mean().unstack('task').dropna()
    present = models_present(df)

    def ci(d):
        return d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))

    y, ticks, labels = 0.0, [], []
    for fam, members in FAMILIES.items():
        members = [m for m in members if m in present]
        if not members:
            continue
        ax.text(-0.02, y, fam, transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontsize=5.5, fontstyle='italic', color=INK2)
        y -= 1
        for model in members:
            d = (subj.loc[model, 'code'] - subj.loc[model, 'prose']).values
            mean, half = ci(d)
            st = MODEL_STYLE[model]
            ax.plot([mean - half, mean + half], [y, y], color=st['color'], ls=st['ls'],
                    lw=1.0, zorder=2, solid_capstyle='butt', dash_capstyle='butt')
            ax.plot(mean, y, 'o', color=st['color'], ms=3.0, mec='white', mew=0.4, zorder=3)
            ticks.append(y); labels.append(pp.MODEL_LABELS[model])
            y -= 1
        y -= 0.35   # gap between families
    allm = subj.groupby('participant').mean()
    mean, half = ci((allm['code'] - allm['prose']).values)
    ax.plot([mean - half, mean + half], [y, y], color=INK, lw=1.2, zorder=2,
            solid_capstyle='butt')
    ax.plot(mean, y, 'D', color=INK, ms=3.4, mec='white', mew=0.4, zorder=3)
    ticks.append(y); labels.append('All models')

    ax.axvline(0, color=INK2, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(ticks, labels)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.tick_params(axis='y', length=0, pad=6)
    ax.spines['left'].set_visible(False)
    ax.set_ylim(y - 0.6, 0.6)
    ax.set_xlabel('Code − Prose (Pearson $r$), mean ± 95% CI')
    return len(allm)


def main_figure(df):
    fig = plt.figure(figsize=pp.figsize('double', aspect=0.56), layout='constrained')
    # Rows get their own sub-grids so panel e's long model names don't widen panel c.
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.05])
    top = gs[0].subgridspec(1, 4)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1, 1, 2])
    ax_b = [fig.add_subplot(top[0])]
    ax_b.append(fig.add_subplot(top[1], sharey=ax_b[0]))
    ax_c = [fig.add_subplot(top[2], sharey=ax_b[0])]
    ax_c.append(fig.add_subplot(top[3], sharey=ax_b[0]))
    ax_d = [fig.add_subplot(bot[0])]
    ax_d.append(fig.add_subplot(bot[1], sharey=ax_d[0]))
    ax_e = fig.add_subplot(bot[2])

    delays = sorted(df['ndelays_num'].unique())
    looks = sorted(df['look_ahead_num'].unique())
    for ax, task in zip(ax_b, TASKS):
        n = marginal_panel(ax, df, task, 'ndelays_num', delays, 'Delayed copies')
        ax.set_title(f"{pp.TASK_LABELS[task]} (n = {n})", pad=3)
    for ax, task in zip(ax_c, TASKS):
        n = marginal_panel(ax, df, task, 'look_ahead_num', looks, 'Look-ahead (volumes)')
        ax.set_title(f"{pp.TASK_LABELS[task]} (n = {n})", pad=3)
    for ax, task in zip(ax_d, TASKS):
        n = depth_panel(ax, df, task)
        ax.set_title(f"{pp.TASK_LABELS[task]} (n = {n})", pad=3)
    n = forest_panel(ax_e, df)
    ax_e.set_title(f"Code vs Prose, per model (n = {n})", pad=3)

    for ax in [ax_b[0], ax_d[0]]:
        ax.set_ylabel('Prediction accuracy (Pearson $r$)')
    for ax in [ax_b[1], ax_c[0], ax_c[1], ax_d[1]]:
        ax.tick_params(labelleft=False)

    handles = [Line2D([], [], color=INK, lw=1.2, marker='o', ms=2.8, mec='white',
                      mew=0.4, label='Mean of models ± 95% within-participant CI'),
               Line2D([], [], color=INK2, lw=MODEL_LW, ls=DASHED,
                      label='Individual models (colour and line style as in e)')]
    fig.legend(handles=handles, loc='outside upper center', ncol=2, handlelength=2.2,
               columnspacing=2.0)

    # Panel letters: settle the layout, freeze it, then put each letter at the left edge of
    # its panel's full extent (tick labels included) so it never overlaps or gets clipped.
    fig.canvas.draw()
    fig.set_layout_engine('none')
    inv = fig.transFigure.inverted()
    for ax, letter in [(ax_b[0], 'b'), (ax_c[0], 'c'), (ax_d[0], 'd'), (ax_e, 'e')]:
        bb = ax.get_tightbbox().transformed(inv)
        fig.text(bb.x0, bb.y1, letter, fontsize=8, fontweight='bold', ha='left', va='top')
    return fig



def heatmap_grid(df):
    """Extended Data: 5x5 delays x look-ahead heatmaps, centred per model x task."""
    delays = sorted(df['ndelays_num'].unique())
    looks = sorted(df['look_ahead_num'].unique())
    models = models_present(df)
    cell = (df.groupby(['model', 'task', 'participant', 'ndelays_num', 'look_ahead_num'])[VALUE]
              .mean().groupby(['model', 'task', 'ndelays_num', 'look_ahead_num']).mean())
    centred = cell - cell.groupby(['model', 'task']).transform('mean')
    vmax = np.ceil(np.abs(centred).max() * 100) / 100

    ncol = 6
    nrow_task = int(np.ceil(len(models) / ncol))
    fig = plt.figure(figsize=pp.figsize('double', aspect=0.78), layout='constrained')
    subfigs = fig.subfigures(len(TASKS), 1, hspace=0.04)
    im = None
    spares = {}
    for sf, task in zip(subfigs, TASKS):
        sf.suptitle(pp.TASK_LABELS[task], fontsize=7, fontweight='bold', x=0.01, ha='left')
        axes = sf.subplots(nrow_task, ncol)
        for k, ax in enumerate(axes.flat):
            if k >= len(models):
                ax.set_axis_off()
                continue
            model = models[k]
            M = centred.loc[(model, task)].unstack('look_ahead_num').loc[delays, looks].values
            raw = cell.loc[(model, task)]
            im = ax.imshow(M, cmap=DIVERGING, vmin=-vmax, vmax=vmax, origin='lower',
                           aspect='equal')
            # Mark the best parameter combination.
            bi, bj = np.unravel_index(np.nanargmax(M), M.shape)
            ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False,
                                       ec=INK, lw=0.8))
            ax.set_title(f"{pp.MODEL_LABELS[model]}\nmean r = {raw.mean():.3f}",
                         fontsize=5.5, pad=2, linespacing=1.1)
            row, col = divmod(k, ncol)
            ax.set_xticks(range(len(looks)), [str(v) for v in looks])
            ax.set_yticks(range(len(delays)), [str(v) for v in delays])
            ax.tick_params(length=1.5, labelsize=5, pad=1)
            if col != 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel('Delayed copies', fontsize=5.5)
            if row == nrow_task - 1 or col == 0:
                ax.set_xlabel('Look-ahead (vol.)', fontsize=5.5, labelpad=1)
            for sp in ax.spines.values():
                sp.set_visible(False)
        spares[task] = axes.flat[-1]

    # Colour bar in the spare Code slot, key for the outline in the spare Prose slot.
    cax = spares[TASKS[0]].inset_axes([0.25, 0.08, 0.12, 0.84])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Δr from model × task mean', fontsize=5.5)
    cb.ax.tick_params(labelsize=5, length=1.5, width=0.5)
    cb.outline.set_linewidth(0.4)
    kax = spares[TASKS[1]]
    kax.add_patch(plt.Rectangle((0.08, 0.62), 0.14, 0.14, fill=False, ec=INK, lw=0.8,
                                transform=kax.transAxes))
    kax.text(0.28, 0.69, 'Best parameter\ncombination', transform=kax.transAxes,
             fontsize=5.5, va='center')
    return fig


def main():
    pp.set_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    df = load()
    fig = main_figure(df)
    pp.save(fig, f"{OUT_DIR}/rq1_main")
    plt.close(fig)
    fig = heatmap_grid(df)
    pp.save(fig, f"{OUT_DIR}/rq1_extended_heatmaps")
    plt.close(fig)
    print(f"Saved to {OUT_DIR}")


if __name__ == '__main__':
    main()
