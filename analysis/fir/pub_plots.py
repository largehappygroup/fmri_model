"""Publication-quality plotting helpers (Nature-style).

Nature figure specs this module follows:
  * widths: single column 89 mm, 1.5 column 120 mm, double column 183 mm
  * sans-serif font (Arial/Helvetica), 5-7 pt; panel letters 8 pt bold lowercase
  * thin lines (0.5-1 pt), no top/right spines, no gridlines
  * vector output (PDF/SVG) with editable text (TrueType, fonttype 42)

Usage
-----
    import pub_plots as pp
    pp.set_style()
    fig, ax = plt.subplots(figsize=pp.figsize('single', aspect=0.75))
    pp.banded_line(ax, x, mean, spread, color=pp.TASK_COLORS['code'], label='Code')
    pp.save(fig, 'myfig')   # writes myfig.pdf + myfig.png
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

MM = 1 / 25.4
WIDTHS = {'single': 89 * MM, 'onehalf': 120 * MM, 'double': 183 * MM}

# Colourblind-safe pair (validated categorical slots 1 & 2).
TASK_COLORS = {'code': '#2a78d6', 'prose': '#eb6834'}
TASK_LABELS = {'code': 'Code', 'prose': 'Prose'}

MODEL_LABELS = {
    'codegemma_2b': 'CodeGemma 2B', 'codegemma_7b': 'CodeGemma 7B',
    'deepseek_2b': 'DeepSeek 2B', 'deepseek_6b': 'DeepSeek 6B',
    'starcoder2_3b': 'StarCoder2 3B', 'starcoder2_7b': 'StarCoder2 7B',
    'codebert': 'CodeBERT', 'gpt2': 'GPT-2', 'gpt2_xl': 'GPT-2 XL',
    'bert_base': 'BERT Base', 'bert_large': 'BERT Large',
}
# Ordered so a facet grid reads by family: encoders, general decoders, code LLMs.
MODEL_ORDER = ['bert_base', 'bert_large', 'codebert', 'gpt2', 'gpt2_xl',
               'codegemma_2b', 'codegemma_7b', 'deepseek_2b', 'deepseek_6b',
               'starcoder2_3b', 'starcoder2_7b']


def set_style(base_size=6):
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans']
                   if f in available), 'sans-serif')
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [family],
        'font.size': base_size,
        'axes.titlesize': base_size + 1,
        'axes.labelsize': base_size,
        'xtick.labelsize': base_size - 0.5,
        'ytick.labelsize': base_size - 0.5,
        'legend.fontsize': base_size - 0.5,
        'legend.frameon': False,
        'axes.linewidth': 0.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#333333',
        'axes.labelcolor': '#111111',
        'axes.titleweight': 'normal',
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.color': '#333333', 'ytick.color': '#333333',
        'lines.linewidth': 1.0,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        'figure.dpi': 150,
    })
    return family


def figsize(width='single', aspect=0.75):
    w = WIDTHS.get(width, width)
    return (w, w * aspect)


def banded_line(ax, x, mean, spread, color, label=None, alpha=0.2,
                lw=1.0, marker='o', ms=2.5, zorder=2):
    """Mean line with a lighter band of +/- spread (SD, SEM or CI half-width)."""
    x, mean, spread = map(np.asarray, (x, mean, spread))
    ax.fill_between(x, mean - spread, mean + spread, color=color, alpha=alpha,
                    linewidth=0, zorder=zorder)
    line, = ax.plot(x, mean, color=color, lw=lw, label=label, zorder=zorder + 1,
                    marker=marker, ms=ms, mec='white', mew=0.4)
    return line


def summarize(per_subject, x_col, value_col, err='sd'):
    """Collapse a per-participant table to mean +/- error across participants.

    err: 'sd' (spread of participants), 'sem', or 'ci95' (t-based half-width).
    """
    from scipy import stats
    g = per_subject.groupby(x_col)[value_col]
    out = g.agg(['mean', 'std', 'count']).reset_index()
    if err == 'sd':
        out['err'] = out['std']
    elif err == 'sem':
        out['err'] = out['std'] / np.sqrt(out['count'])
    elif err == 'ci95':
        out['err'] = stats.t.ppf(0.975, out['count'] - 1) * out['std'] / np.sqrt(out['count'])
    else:
        raise ValueError(err)
    return out


def summarize_within(per_subject, subject_col, cond_cols, value_col, group_cols=(),
                     conf=0.95):
    """Mean +/- within-participant CI (Cousineau 2005 with Morey 2008 correction).

    Removes between-participant baseline differences before computing the CI, so
    error bars reflect the repeated-measures comparison across `cond_cols` that a
    paired test makes. Normalisation and the correction are done separately within
    each combination of `group_cols` (e.g. model x task).

    per_subject: one row per participant x condition (x group).
    Participants missing any condition within a group are dropped from that group.
    Returns columns: group_cols + cond_cols, mean, err, count.
    """
    from scipy import stats
    cond_cols, group_cols = list(cond_cols), list(group_cols)
    d = per_subject[[subject_col, value_col] + cond_cols + group_cols].copy()
    if not group_cols:
        d['_g'] = 0
        group_cols_eff = ['_g']
    else:
        group_cols_eff = group_cols
    d['_cond'] = list(zip(*[d[c] for c in cond_cols]))

    # Keep only participants with every condition in their group (balanced design).
    n_cond = d.groupby(group_cols_eff)['_cond'].transform('nunique')
    n_have = d.groupby(group_cols_eff + [subject_col])['_cond'].transform('nunique')
    dropped = d.loc[n_have < n_cond, group_cols_eff + [subject_col]].drop_duplicates()
    if len(dropped):
        print(f"summarize_within: dropping {len(dropped)} incomplete participant/group rows")
    d = d[n_have == n_cond].copy()
    n_cond = n_cond[d.index]

    subj_mean = d.groupby(group_cols_eff + [subject_col])[value_col].transform('mean')
    grand = d.groupby(group_cols_eff)[value_col].transform('mean')
    d['_norm'] = d[value_col] - subj_mean + grand
    d['_J'] = n_cond

    out = (d.groupby(group_cols_eff + cond_cols)
             .agg(mean=(value_col, 'mean'), sd_norm=('_norm', 'std'),
                  count=(value_col, 'count'), J=('_J', 'first'))
             .reset_index())
    morey = np.sqrt(out['J'] / (out['J'] - 1))
    tcrit = stats.t.ppf(0.5 + conf / 2, out['count'] - 1)
    out['err'] = tcrit * out['sd_norm'] / np.sqrt(out['count']) * morey
    out = out.drop(columns=['sd_norm', 'J'] + (['_g'] if not group_cols else []))
    return out


def panel_label(ax, letter, x=-0.18, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight='bold',
            va='bottom', ha='left')


def save(fig, path_stem, formats=('pdf', 'png', 'svg')):
    for fmt in formats:
        fig.savefig(f'{path_stem}.{fmt}')
