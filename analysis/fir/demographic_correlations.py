"""Per-participant modeling performance (mean of top-10K voxels) for every model, correlated with
demographic / behavioral variables. One figure per task; one panel per variable; within a panel,
dots + a least-squares line for each model.

Performance for a participant/model/task = mean over layers of (mean feature_correlations across that
layer's top-k voxels, ranked by feature_correlations). This matches how `top_voxel_vals_features` /
`participant_means` are computed in organizing_top_performing_voxels_and_parcels.py, but reads the
.npz files directly so the 37 GB results pickle never has to be loaded.
"""

# What explains the difference in modeling performance between code and prose
# look at code and prose ratings
import os
import glob
import pickle
import confounds
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor


DATAPATH = "/tank/home/zachkaras/fmri_model_data/ridge_regression_pca_params"
SURVEY_PATH = "/tank/home/zachkaras/fmri_model/master-survey-data.csv"
TYPING_PATH = "/tank/home/zachkaras/fmri_model/analysis/fir/typing_counts.pkl"
CACHE_PATH = "/tank/home/zachkaras/fmri_model_data/intermediate_results/participant_model_means.csv"
PLOT_DIR = "/tank/home/zachkaras/fmri_model_data/plots"

EXCLUDE = {'101', '109', '130'}

VARIABLES = {
    'GPA': 'GPA',
    'Age': 'age',
    'Years of Experience': 'years_experience',
    'Code Editing': 'code_editing_rate',
    'Prose Editing': 'prose_editing_rate',
    'Code Total Keystrokes': 'code_total_keystrokes',
    'Prose Total Keystrokes': 'prose_total_keystrokes',
    'Code Correct': 'code_correct',
}
# Behavioral confounds from confounds.py. Kept as a separate family so they get their own
# multiple-comparison correction and don't change the corrected p-values of VARIABLES.
CONFOUND_VARIABLES = {
    'Code Typing Speed': 'code_typing_speed',          # mean keystrokes per second
    'Prose Typing Speed': 'prose_typing_speed',
    'Code Typing Ratio': 'code_typing_ratio',          # typing volumes / non-typing volumes
    'Prose Typing Ratio': 'prose_typing_ratio',
    'Code Perplexity': 'code_mean_ppl_z',              # mean z-scored log perplexity
    'Prose Perplexity': 'prose_mean_ppl_z',
    'Code Frame. Disp.': 'code_fd',
    'Prose Frame. Disp.': 'prose_fd',
    'Code Text Length' : 'code_text',
    'Prose Text Length': 'prose_text'
}
TASK_EXCLUDE = {
    'code': {'Prose Editing', 'Prose Total Keystrokes',
             'Prose Typing Speed', 'Prose Typing Ratio', 'Prose Perplexity', 
             'Prose Frame. Disp.', 'Prose Text Length'},
    'prose': {'Code Editing', 'Code Total Keystrokes', 'Code Correct',
              'Code Typing Speed', 'Code Typing Ratio', 'Code Perplexity', 
              'Code Frame. Disp.', 'Code Text Length'},
}

# Color = model family, marker/line style = size within family (composite encoding, since
# 11 distinct hues on one scatter can't be told apart).
FAMILY_COLORS = {
    'BERT': '#257de0', 'CodeBERT': '#f47230', 'GPT-2': '#00b894',
    'CodeGemma': '#f2a600', 'DeepSeek': '#ee7fac', 'StarCoder': '#008a17',
}
# model key -> (label, family, is_large)
MODELS = {
    'bert_base':     ('BERT Base',    'BERT',      False),
    'bert_large':    ('BERT Large',   'BERT',      True),
    'codebert':      ('CodeBERT',     'CodeBERT',  False),
    'gpt2':          ('GPT-2',        'GPT-2',     False),
    'gpt2_xl':       ('GPT-2 XL',     'GPT-2',     True),
    'codegemma_2b':  ('CodeGemma 2B', 'CodeGemma', False),
    'codegemma_7b':  ('CodeGemma 7B', 'CodeGemma', True),
    'deepseek_2b':   ('DeepSeek 2B',  'DeepSeek',  False),
    'deepseek_6b':   ('DeepSeek 6B',  'DeepSeek',  True),
    'starcoder2_3b': ('StarCoder 3B', 'StarCoder', False),
    'starcoder2_7b': ('StarCoder 7B', 'StarCoder', True),
}


def _style(model):
    label, family, large = MODELS[model]
    return dict(color=FAMILY_COLORS[family],
                marker='^' if large else 'o',
                linestyle='-' if large else '--',
                label=label)


def top_k_mean(vec, k=10**4):
    ranked = np.where(np.isnan(vec), -np.inf, vec)
    top = ranked[np.argpartition(ranked, -k)[-k:]]
    return float(np.mean(top[np.isfinite(top)]))


def collect_participant_means(look_ahead=0, ndelays=28, k=10**4, datapath=DATAPATH,
                              cache_path=CACHE_PATH, recompute=False):
    """Long DataFrame: participant, model, task, n_layers, performance. Cached per (look_ahead, ndelays, k)."""
    if cache_path and os.path.exists(cache_path) and not recompute:
        cached = pd.read_csv(cache_path, dtype={'participant': str})
        sel = cached[(cached.look_ahead == look_ahead) & (cached.ndelays == ndelays) & (cached.k == k)]
        if len(sel):
            return sel.reset_index(drop=True)

    rows = []
    participants = sorted(p for p in os.listdir(datapath) if p not in EXCLUDE)
    for p in participants:
        for model in MODELS:
            for task in ('code', 'prose'):
                files = glob.glob(f"{datapath}/{p}/{model}-{task}-look_ahead_by_{look_ahead}-ndelays_{ndelays}-layer_*")
                if not files:
                    continue
                layer_means = []
                for f in files:
                    with np.load(f) as d:
                        layer_means.append(top_k_mean(d['feature_correlations'], k))
                rows.append(dict(participant=p, model=model, task=task, n_layers=len(files),
                                 performance=np.mean(layer_means),
                                 look_ahead=look_ahead, ndelays=ndelays, k=k))
    df = pd.DataFrame(rows)

    if cache_path:
        if os.path.exists(cache_path):
            old = pd.read_csv(cache_path, dtype={'participant': str})
            old = old[~((old.look_ahead == look_ahead) & (old.ndelays == ndelays) & (old.k == k))]
            df_all = pd.concat([old, df], ignore_index=True)
        else:
            df_all = df
        df_all.to_csv(cache_path, index=False)
    return df


def load_demographics(survey_path=SURVEY_PATH, typing_path=TYPING_PATH):
    demo = pd.read_csv(survey_path)
    demo['years_experience'] = demo['semesters_experience'] / 2
    demo = demo.set_index('id')
    with open(typing_path, 'rb') as f:
        typing_counts = pickle.load(f)
    for pid_str, tasks in typing_counts.items():
        pid = int(pid_str)
        if pid not in demo.index:
            continue
        for task in ('code', 'prose'):
            if task not in tasks:
                continue
            keys = tasks[task]['total_keys_pressed']
            demo.loc[pid, f'{task}_total_keystrokes'] = keys
            demo.loc[pid, f'{task}_editing_rate'] = tasks[task]['total_backspaces'] / keys if keys > 0 else np.nan
    return demo


def load_confounds(participants, look_ahead=0):
    """One row per participant (int index) with typing speed, typing/non-typing ratio and mean
    perplexity for each task, computed with confounds.Data.

    Perplexity: log perplexity z-scored within (model, look_ahead) across all participants and
    both tasks (confounds.z_score_perplexity), then averaged over every volume and every
    generative model at `look_ahead`. Use the same look_ahead as the performance scores. The
    encoders (BERT, CodeBERT) have no perplexity, so their performance is correlated with the
    perplexity averaged over the other models."""
    ppl = confounds.z_score_perplexity(confounds.load_perplexity_table())
    ppl = ppl[ppl.look_ahead == look_ahead]
    rows = {}
    for p in participants:
        d = confounds.Data(participant=p, perplexity_df=ppl)
        rows[int(p)] = {
            'code_typing_speed': d.code_typing_speed[0],
            'prose_typing_speed': d.prose_typing_speed[0],
            'code_typing_ratio': d.code_typing_ratio,
            'prose_typing_ratio': d.prose_typing_ratio,
            'code_mean_ppl_z': d.code_perplexity['ppl_z'].mean(),
            'prose_mean_ppl_z': d.prose_perplexity['ppl_z'].mean(),
            'code_fd' : d.code_fd.mean(),
            'prose_fd': d.prose_fd.mean(),
            'code_text': d.code_text_on_screen.mean(),
            'prose_text':d.prose_text_on_screen.mean(),
        }
    return pd.DataFrame.from_dict(rows, orient='index')


def correct_pvalues(corr, family='task'):
    """Add multiple-comparison-corrected p-values to a correlation table.

    p_fdr  : Benjamini-Hochberg FDR (valid under the positive dependence between models here)
    p_bonf : Bonferroni (very conservative, since the 11 models' scores are highly correlated)
    family : 'task' corrects within each task (code: 11 models x 6 vars = 66 tests,
             prose: 11 x 5 = 55); 'all' corrects across both tasks together (121 tests).
    """
    corr = corr.copy()
    corr['p_fdr'] = np.nan
    corr['p_bonf'] = np.nan
    groups = [corr.index] if family == 'all' else [g.index for _, g in corr.groupby('task')]
    for idx in groups:
        idx = corr.loc[idx].dropna(subset=['p']).index
        if len(idx) == 0:
            continue
        corr.loc[idx, 'p_fdr'] = multipletests(corr.loc[idx, 'p'], method='fdr_bh')[1]
        corr.loc[idx, 'p_bonf'] = multipletests(corr.loc[idx, 'p'], method='bonferroni')[1]
    corr['n_tests'] = corr.groupby('task')['p'].transform('count') if family == 'task' else corr['p'].count()
    return corr


def correlation_table(perf, demo, variables=VARIABLES, family='task', include_mean=True):
    """Pearson r / p / n for every task x model x variable, plus FDR and Bonferroni corrected p.

    include_mean adds model == 'mean' rows: each participant's performance averaged over all
    models. Those rows are corrected as their own family, so the per-model q-values are the same
    with or without them."""
    corr = _correlations(perf, demo, variables, family)
    if include_mean:
        mean_perf = (perf.groupby(['participant', 'task'], as_index=False).performance.mean()
                     .assign(model='mean'))
        corr = pd.concat([corr, _correlations(mean_perf, demo, variables, family)], ignore_index=True)
    return corr


def _correlations(perf, demo, variables, family):
    out = []
    for (task, model), g in perf.groupby(['task', 'model']):
        for var_label, col in variables.items():
            if var_label in TASK_EXCLUDE[task]:
                continue
            ids = [int(p) for p in g.participant if int(p) in demo.index]
            y = g.set_index(g.participant.astype(int)).loc[ids, 'performance'].values
            x = demo.loc[ids, col].values.astype(float)
            ok = ~np.isnan(x) & ~np.isnan(y)
            r, pval = stats.pearsonr(x[ok], y[ok]) if ok.sum() > 2 else (np.nan, np.nan)
            out.append(dict(task=task, model=model, variable=var_label, r=r, p=pval, n=int(ok.sum())))
    return correct_pvalues(pd.DataFrame(out), family=family)


# Dropped from the regressions only (correlations/plots still use them): total keystrokes is
# collinear with typing speed (code r = 1.00, prose r = 0.99), so typing speed is kept.
REGRESSION_EXCLUDE = {
    'code': {'Code Total Keystrokes'},
    'prose': {'Prose Total Keystrokes'},
}


def task_predictors(task, variables=None, exclude=REGRESSION_EXCLUDE):
    """{label: column} of the independent variables used for `task` (task-irrelevant ones and
    `exclude[task]` dropped)."""
    variables = variables or {**VARIABLES, **CONFOUND_VARIABLES}
    drop = TASK_EXCLUDE[task] | (exclude or {}).get(task, set())
    return {k: v for k, v in variables.items() if k not in drop}


def best_model(perf):
    """Model with the highest mean performance, averaged over participants and both tasks."""
    return perf.groupby('model').performance.mean().idxmax()


def performance_target(perf, target):
    """Wide participant x task table of performance for one model, or the mean over all models
    when target == 'mean'. Index is the int participant id."""
    p = perf if target == 'mean' else perf[perf.model == target]
    wide = p.pivot_table(index='participant', columns='task', values='performance', aggfunc='mean')
    wide.index = wide.index.astype(int)
    return wide


def fit_regression(perf, demo, task, target, variables=None):
    """OLS of performance on all of the task's predictors at once (complete cases only).

    Outcome and predictors are z-scored, so coefficients are standardized betas and directly
    comparable across predictors. Returns (fitted statsmodels result, coefficient table)."""
    preds = task_predictors(task, variables)
    y = performance_target(perf, target)[task].rename('performance')
    df = demo[list(preds.values())].join(y, how='inner').dropna()
    z = (df - df.mean()) / df.std(ddof=1)
    res = smf.ols('performance ~ ' + ' + '.join(preds.values()), data=z).fit()

    X = z[list(preds.values())].assign(const=1.0)
    label = {v: k for k, v in preds.items()}
    ci = res.conf_int()
    coefs = pd.DataFrame({
        'task': task, 'target': target,
        'variable': [label[c] for c in preds.values()],
        'beta': res.params[list(preds.values())].values,
        'se': res.bse[list(preds.values())].values,
        'ci_low': ci.loc[list(preds.values()), 0].values,
        'ci_high': ci.loc[list(preds.values()), 1].values,
        't': res.tvalues[list(preds.values())].values,
        'p': res.pvalues[list(preds.values())].values,
        'vif': [variance_inflation_factor(X.values, i) for i in range(len(preds))],
    })
    coefs['p_fdr'] = multipletests(coefs.p, method='fdr_bh')[1]   # within this regression
    coefs['n'] = int(res.nobs)
    coefs['k'] = len(preds)
    coefs['r2'] = res.rsquared
    coefs['adj_r2'] = res.rsquared_adj
    coefs['F_p'] = res.f_pvalue
    return res, coefs


def regression_tables(perf, demo, targets, variables=None, verbose=True):
    """Fit fit_regression for every task x target; returns one long coefficient table."""
    out = []
    for target in targets:
        for task in ('code', 'prose'):
            res, coefs = fit_regression(perf, demo, task, target, variables)
            out.append(coefs)
            if verbose:
                name = 'mean of all models' if target == 'mean' else MODELS[target][0]
                print(f"\n=== {task.upper()} | {name} | n = {int(res.nobs)}, k = {coefs.k[0]} predictors, "
                      f"R2 = {res.rsquared:.3f}, adj R2 = {res.rsquared_adj:.3f}, "
                      f"F({res.df_model:.0f}, {res.df_resid:.0f}) = {res.fvalue:.2f}, p = {res.f_pvalue:.4f}")
                print(coefs[['variable', 'beta', 'ci_low', 'ci_high', 'p', 'p_fdr', 'vif']]
                      .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return pd.concat(out, ignore_index=True)


def code_prose_correlation(perf, targets):
    """Across participants, correlate code-task with prose-task performance (Pearson and Spearman),
    and paired t-test the code - prose difference, for each target (a model key or 'mean')."""
    out = []
    for target in targets:
        w = performance_target(perf, target).dropna()
        r, p = stats.pearsonr(w.code, w.prose)
        rho, p_s = stats.spearmanr(w.code, w.prose)
        t, p_t = stats.ttest_rel(w.code, w.prose)
        out.append(dict(target=target, n=len(w), pearson_r=r, pearson_p=p, spearman_rho=rho,
                        spearman_p=p_s, mean_code=w.code.mean(), mean_prose=w.prose.mean(),
                        paired_t=t, paired_p=p_t))
    return pd.DataFrame(out)


def plot_task(perf, demo, task, variables=VARIABLES, ncols=3, save=True, suffix='', corr=None):
    vars_ = {k: v for k, v in variables.items() if k not in TASK_EXCLUDE[task]}
    nrows = int(np.ceil(len(vars_) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows), squeeze=False)
    tp = perf[perf.task == task]

    for ax, (var_label, col) in zip(axes.flat, vars_.items()):
        for model in MODELS:
            g = tp[tp.model == model]
            if g.empty:
                continue
            ids = [int(p) for p in g.participant if int(p) in demo.index]
            y = g.set_index(g.participant.astype(int)).loc[ids, 'performance'].values
            x = demo.loc[ids, col].values.astype(float)
            ok = ~np.isnan(x)
            x, y = x[ok], y[ok]
            s = _style(model)
            ax.scatter(x, y, color=s['color'], marker=s['marker'], s=42, alpha=0.75,
                       edgecolors='white', linewidths=0.6, zorder=3)
            if len(x) > 2 and np.ptp(x) > 0:
                slope, icpt = np.polyfit(x, y, 1)
                xl = np.linspace(x.min(), x.max(), 50)
                ax.plot(xl, slope * xl + icpt, color=s['color'], linestyle=s['linestyle'],
                        linewidth=2, zorder=4)
        ax.set_xlabel(var_label, fontsize=12)
        title = var_label
        if corr is not None:
            c = corr[(corr.task == task) & (corr.variable == var_label) & (corr.model != 'mean')]
            if len(c):
                n_sig = int((c.p_fdr < 0.05).sum())
                stats_line = (f"r = {c.r.min():.2f} to {c.r.max():.2f}\n"
                              f"min FDR q = {c.p_fdr.min():.3f}; {n_sig}/{len(c)} models q < .05")
                ax.text(0.5, 1.02, stats_line, transform=ax.transAxes, ha='center', va='bottom',
                        fontsize=9.5, color='#444')
        ax.set_title(title, fontsize=13, fontweight='bold', pad=34 if corr is not None else 6)
        ax.grid(alpha=0.25, linewidth=0.6)
        ax.spines[['top', 'right']].set_visible(False)
    for i, ax in enumerate(axes.flat):
        if i >= len(vars_):
            ax.set_visible(False)
        elif i % ncols == 0:
            ax.set_ylabel('Mean feature correlation\n(top 10K voxels)', fontsize=11)

    handles = [Line2D([0], [0], color=_style(m)['color'], marker=_style(m)['marker'],
                      linestyle=_style(m)['linestyle'], linewidth=2, markersize=7,
                      label=_style(m)['label']) for m in MODELS]
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=10, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{task.capitalize()}: modeling performance vs. participant variables",
                 fontsize=16, fontweight='bold')
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    if save:
        os.makedirs(PLOT_DIR, exist_ok=True)
        fig.savefig(f"{PLOT_DIR}/corr_all_models_{task}{suffix}.png", dpi=200, bbox_inches='tight')
    return fig


def plot_r_heatmap(corr, task, variables=VARIABLES, save=True, suffix=''):
    """Companion view: model x variable grid of Pearson r, easier to scan than 11 lines.
    A 'mean' model in `corr` (see correlation_table) is drawn as a bottom row, set off by a line.
    * = FDR q < .05, ** = also Bonferroni p < .05 (both corrected within the family used in correlation_table)."""
    t = corr[corr.task == task]
    rows = [m for m in list(MODELS) + ['mean'] if m in set(t.model)]
    r = t.pivot(index='model', columns='variable', values='r').reindex(rows)
    q = t.pivot(index='model', columns='variable', values='p_fdr').reindex(rows)
    pb = t.pivot(index='model', columns='variable', values='p_bonf').reindex(rows)
    cols = [v for v in variables if v in r.columns]
    r, q, pb = r[cols], q[cols], pb[cols]
    fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2, 0.45 * len(r) + 1.5))
    im = ax.imshow(r.values, cmap='viridis', vmin=-0.6, vmax=0.6, aspect='auto')
    for i in range(r.shape[0]):
        for j in range(r.shape[1]):
            v, qv, bv = r.values[i, j], q.values[i, j], pb.values[i, j]
            if np.isfinite(v):
                star = '***' if qv < 0.001 else '**' if qv < 0.01 else '*' if qv < 0.05 else ''
                ax.text(j, i, f"{v:.2f}{star}", ha='center', va='center',
                        fontsize=9, color='white' if abs(v) > 0.4 else '#222')
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha='right')
    ax.set_yticks(range(len(r)), [MODELS[m][0] if m in MODELS else 'Mean of models' for m in r.index])
    if 'mean' in r.index:   # separate the summary row from the individual models
        ax.axhline(list(r.index).index('mean') - 0.5, color='white', linewidth=3)
        ax.get_yticklabels()[list(r.index).index('mean')].set_fontweight('bold')
    ax.set_title(f"{task.capitalize()}: Pearson r  (* FDR q < .05, ** FDR q < .01, *** q < 0.001)", fontweight='bold')
    fig.colorbar(im, ax=ax, label='r', shrink=0.8)
    fig.tight_layout()
    if save:
        fig.savefig(f"{PLOT_DIR}/corr_all_models_heatmap_{task}{suffix}.png", dpi=200, bbox_inches='tight')
    return fig


if __name__ == '__main__':
    perf = collect_participant_means(look_ahead=0, ndelays=28)
    print(perf.groupby(['task', 'model']).agg(n=('participant', 'size'), layers=('n_layers', 'median'),
                                              mean=('performance', 'mean')))
    # demographics + behavioral confounds (typing speed, typing/non-typing ratio, perplexity)
    demo = load_demographics()
    conf = load_confounds(sorted(perf.participant.unique()), look_ahead=0)
    demo = demo.join(conf, how='outer')

    # best single model, then the per-participant mean over all models
    best = best_model(perf)
    targets = [best, 'mean']
    print(f"\nBest-performing model: {MODELS[best][0]}")

    # code vs. prose performance
    cp = code_prose_correlation(perf, targets)
    print("\nCode vs. prose performance across participants:")
    print(cp.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    cp.to_csv(f"{PLOT_DIR}/code_vs_prose_performance.csv", index=False)

    # multiple regression: all of each task's variables of interest as simultaneous predictors
    reg = regression_tables(perf, demo, targets)
    reg.to_csv(f"{PLOT_DIR}/regression_all_predictors.csv", index=False)

    # each family is corrected separately, so adding the confounds doesn't change the
    # corrected p-values of the demographic variables
    corr = correlation_table(perf, demo)
    corr_conf = correlation_table(perf, demo, variables=CONFOUND_VARIABLES)
    print(corr.sort_values('p').head(15).to_string())
    print(corr_conf.sort_values('p').head(15).to_string())
    corr.to_csv(f"{PLOT_DIR}/corr_all_models_stats.csv", index=False)
    corr_conf.to_csv(f"{PLOT_DIR}/corr_all_models_confounds_stats.csv", index=False)

    # plotted together
    all_vars = {**VARIABLES, **CONFOUND_VARIABLES}
    corr_all = pd.concat([corr, corr_conf], ignore_index=True)
    for task in ('code', 'prose'):
        plot_task(perf, demo, task, variables=all_vars, corr=corr_all)
        plot_r_heatmap(corr_all, task, variables=all_vars)