import os
# thousands of small OLS fits run far faster single-threaded (BLAS thread overhead dominates otherwise)
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import re
import glob
import pickle
import argparse
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

parser = argparse.ArgumentParser(description="To regress or not to regress.")
parser.add_argument("--regress", required=False, default=0, help="Whether or not to run regressions between motion and features")
parser.add_argument("--ndelays", required=False, default=0, help="Which ndelays feature matrices to regress FD on (held fixed across models)")
parser.add_argument("--permute", required=False, default=0, help="Run the between-participant FD shuffle and within-participant circular-shift permutation tests (implies --regress)")
parser.add_argument("--n_perm", required=False, default=1000, help="Number of permutations for each test")
parser.add_argument("--min_shift", required=False, default=20, help="Smallest circular shift (in volumes) allowed in the within-participant test")
parser.add_argument("--n_jobs", required=False, default=8, help="Number of worker processes (one job per participant x task)")
parser.add_argument("--seed", required=False, default=0, help="Random seed for shifts and shuffles")

args = parser.parse_args()
regress = int(args.regress)
ndelays = int(args.ndelays)
permute = int(args.permute)
regress = regress or permute
n_perm = int(args.n_perm)
min_shift = int(args.min_shift)
n_jobs = int(args.n_jobs)
seed = int(args.seed)

bass_path = "/tank/home/zachkaras/fmri_model/analysis/fir/midprocess"
data_path = "/tank/home/zachkaras/fmri_model_data"

def read_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

# argument for regressing motion with embeddings

#############################################################################
############################## Perplexity ###################################
#############################################################################

# encoders don't have a perplexity
no_perplexity = ['bert_base', 'bert_large', 'codebert']

def load_perplexity_table(path=f"{data_path}/fir_embeddings_params"):
    """Long-format table of every saved perplexity value: one row per
    (model, participant, task, look_ahead, entry). `entry` is the position of the
    value in its pickle, and is only roughly a volume index (see the note on
    perplexity keys in create_sequential_embeddings.py)."""
    pattern = re.compile(r"(?P<task>\w+)_look_ahead_by_(?P<look_ahead>\d+)-perplexity\.pkl")
    rows = []
    models = [m for m in sorted(os.listdir(path)) if m not in no_perplexity]
    for model in models:
        for pkl in glob.glob(f"{path}/{model}/*/*perplexity.pkl"):
            match = pattern.fullmatch(os.path.basename(pkl))
            if match is None:
                continue
            participant = os.path.basename(os.path.dirname(pkl))
            for entry, ppl in enumerate(read_pickle(pkl).values()):
                rows.append({
                    'model': model,
                    'family': model.split('_')[0],   # gpt2/gpt2_xl -> gpt2, starcoder2_3b -> starcoder2, ...
                    'participant': participant,
                    'task': match['task'],
                    'look_ahead': int(match['look_ahead']),
                    'entry': entry,
                    'ppl': ppl,
                })
    return pd.DataFrame(rows)

def z_score_perplexity(df):
    """Adds log_ppl and ppl_z. Perplexity is put on a log scale (it's exponential
    and right-skewed), then z-scored within each (model, look_ahead), pooling all
    participants and both tasks so that participant and code-vs-prose differences
    are kept. After this, values are comparable across models and can be averaged."""
    df = df.copy()
    df['log_ppl'] = np.log(df['ppl'])
    # one-token prompts give NaN; drop non-finite values so they don't skew the stats
    df.loc[~np.isfinite(df['log_ppl']), 'log_ppl'] = np.nan
    grouped = df.groupby(['model', 'look_ahead'])['log_ppl']
    df['ppl_z'] = (df['log_ppl'] - grouped.transform('mean')) / grouped.transform('std')
    return df

class Data():

    def __init__(self, participant, perplexity_df, tr=0.8):
        self.participant: str = participant
        self.code_keys:  list = self.load_keystrokes(f"{bass_path}/{participant}/code_num_keystrokes_regressor.pkl")
        self.prose_keys: list = self.load_keystrokes(f"{bass_path}/{participant}/prose_num_keystrokes_regressor.pkl")

        # keystroke speed - mean, std
        self.code_typing_speed:  tuple = self.calculate_typing_speed(self.code_keys, tr)
        self.prose_typing_speed: tuple = self.calculate_typing_speed(self.prose_keys, tr)

        # time spent thinking/typing - overall ratio
        # will calculate averages etc. downstream
        self.code_typing_ratio: tuple = self.calculate_typing_vs_not_typing(self.code_keys)
        self.prose_typing_ratio:tuple = self.calculate_typing_vs_not_typing(self.prose_keys)

        # perplexity - z-scored rows for this participant (per model, look-ahead, entry);
        # average ppl_z downstream for per-participant/per-task summaries
        self.code_perplexity: pd.DataFrame = self.organize_perplexity(perplexity_df, task='code')
        self.prose_perplexity: pd.DataFrame = self.organize_perplexity(perplexity_df, task='prose')

        # head motion - load in parameters, save as dictionary
        self.code_motion, self.code_fd   = self.organize_motion_recordings(f"{data_path}/midprocess/{participant}/mc/prefiltered_func_data_mcf.par")
        self.prose_motion, self.prose_fd = self.organize_motion_recordings(f"{data_path}/midprocess_prose/{participant}/mc/prefiltered_func_data_mcf.par")

        # amount of text on screen - list
        self.code_text_on_screen: list = self.compute_text_on_screen(f"{bass_path}/{participant}/code-look_ahead_by_0-formatted_keystrokes.pkl")
        self.prose_text_on_screen: list = self.compute_text_on_screen(f"{bass_path}/{participant}/prose-look_ahead_by_0-formatted_keystrokes.pkl")


    def load_keystrokes(self, path):
        return read_pickle(path)

    def calculate_typing_speed(self, keys, tr):
        mean_keys = np.mean(keys)
        std_keys  = np.std(keys)
        # x/tr = y/1.0
        return (mean_keys/tr, std_keys/tr)

    def calculate_typing_vs_not_typing(self, keys):
        typing_mask = keys != 0
        typing_timepoints = len(keys[typing_mask])
        non_typing_timepoints = len(keys[~typing_mask])
        return typing_timepoints/non_typing_timepoints

    def organize_perplexity(self, perplexity_df, task):
        # perplexity_df is already z-scored across all participants (z_score_perplexity),
        # so this participant's values are on the shared scale
        mask = (perplexity_df['participant'] == self.participant) & (perplexity_df['task'] == task)
        return perplexity_df[mask].reset_index(drop=True)

    def organize_motion_recordings(self, path):

        def framewise_displacement(par, radius=50.0):
            d = np.abs(np.diff(par, axis=0))
            d[:, :3] *= radius
            fd = d.sum(axis=1)
            return np.concatenate([[0.0], fd])

        motion = np.loadtxt(path)
        fd_vector = framewise_displacement(motion)
        return motion, fd_vector

    def compute_text_on_screen(self, path, include_question=False):
        """Characters on screen at the start of each volume (the response so far, after
        backspaces, arrow keys and so on are applied). Volumes outside a question are 0."""
        counts = []
        for vol in read_pickle(path).values():
            if not vol:                       # no question on screen
                counts.append(0)
                continue
            question, _, response = vol['prefix'].partition('\n')   # prompts contain no '\n' (checked)
            response = re.sub(r'<K:[A-Z]+[^>]*>', '', response)     # remove only keystroke tags (a few <K:ESC> got in)
            text = f"{question}{response}" if include_question else response
            counts.append(len(text.replace('\n', '')))
        return np.array(counts)


#############################################################################
######################## Motion vs. feature regressions #####################
#############################################################################

feature_pattern = re.compile(
    r"(?P<model>\w+)-(?P<task>code|prose)-look_ahead_by_(?P<look_ahead>\d+)"
    r"-ndelays_(?P<ndelays>\d+)-fir_embedding-layer_(?P<layer>\d+)-features\.pkl"
)

def drop_skipped_volumes(vec, participant, task):
    """Removes the outlier volumes that prepare_embeddings_for_fir.py dropped from the
    feature matrices, so `vec` lines up row-for-row with them."""
    vols_to_skip = read_pickle(f"{data_path}/vols_to_skip/{participant}_{task}_vols_to_skip.pkl")
    keep = np.ones(len(vec), dtype=bool)
    keep[vols_to_skip] = False
    return vec[keep]

def orthonormal_basis(X):
    """Orthonormal basis of the centered columns of X (QR; SVD if X is rank
    deficient, where QR would span extra directions and overstate R2)."""
    Xc = X - X.mean(axis=0)
    Q, R = np.linalg.qr(Xc)
    d = np.abs(np.diag(R))
    tol = max(Xc.shape) * np.finfo(float).eps
    if d.size and d.min() <= d.max() * tol:
        U, s, _ = np.linalg.svd(Xc, full_matrices=False)
        Q = U[:, s > s.max() * tol]
    return Q

def r2_many(X, Y, Q=None):
    """R2 of the OLS fit (with intercept) of each column of Y (T x m) on X (T x k).
    With Q an orthonormal basis of the centered X, R2 = ||Q'y_c||^2 / ||y_c||^2, so
    m columns cost one matrix multiply rather than m separate fits."""
    if Q is None:
        Q = orthonormal_basis(X)
    Yc = Y - Y.mean(axis=0)
    ss_reg = ((Q.T @ Yc) ** 2).sum(axis=0)
    ss_tot = (Yc ** 2).sum(axis=0)
    return ss_reg / ss_tot

def adjust_r2(r2, T, k):
    """Adjusted R2 for T volumes and k features (NaN when T - k - 1 <= 0)."""
    df_resid = T - k - 1
    if df_resid <= 0:
        return np.full_like(np.asarray(r2, dtype=float), np.nan)
    return 1 - (1 - r2) * (T - 1) / df_resid

def adjusted_r2(X, y, Q=None):
    """OLS of y on X (with intercept). Returns R2, adjusted R2, k, T and the p-value
    of the overall F-test (are the features, taken together, related to y at all?)."""
    T, k = X.shape
    r2 = r2_many(X, y[:, None], Q)[0]
    df_resid = T - k - 1
    if df_resid <= 0:   # more features than volumes: adjusted R2 is undefined
        return r2, np.nan, k, T, np.nan
    adj_r2 = adjust_r2(r2, T, k)
    f_stat = (r2 / k) / ((1 - r2) / df_resid)
    p = stats.f.sf(f_stat, k, df_resid)
    return r2, adj_r2, k, T, p

def regress_fd_on_features(job):
    """One row per (model, look_ahead, layer) at the given ndelays: how much of this
    participant's framewise displacement (skipped volumes already dropped) their
    feature matrix explains.

    job = (participant, task, ndelays, fd_pool, donors, shifts). fd_pool maps
    (participant, task) -> FD vector; donors is the fixed order of its keys. With
    shifts=None only the observed fits are run. Otherwise, for every feature matrix
    this also returns:
      circ    (n_fits x n_perm): adj R2 against this run's FD circularly shifted by
              each entry of `shifts` (same shifts for every fit of this run)
      between (n_fits x n_donors): adj R2 against every other participant's FD (either
              task); NaN for this participant's own two runs.
    Lengths are matched with as little clipping as possible: for each pairing
    L = min(len(X), len(donor FD)), and only the longer of the two is cut to L."""
    participant, task, ndelays, fd_pool, donors, shifts = job
    fd = fd_pool[(participant, task)]
    rows, circ, between = [], [], []

    if shifts is not None:
        T_fd = len(fd)
        # column n is np.roll(fd, shifts[n])
        Y_shift = fd[(np.arange(T_fd)[:, None] - shifts[None, :]) % T_fd]

    feature_files = glob.glob(f"{data_path}/fir_vectors_pca_params/{participant}/*-{task}-look_ahead_by_*-ndelays_{ndelays}-fir_embedding-layer_*-features.pkl")
    for path in sorted(feature_files):
        match = feature_pattern.fullmatch(os.path.basename(path))
        if match is None:
            continue
        X = read_pickle(path)
        assert X.shape[0] == len(fd), f"{participant} {task} {os.path.basename(path)}: {X.shape[0]} feature vols vs {len(fd)} FD vols"
        Q = orthonormal_basis(X)
        r2, adj_r2, k, T, p = adjusted_r2(X, fd, Q)
        rows.append({
            'participant': participant,
            'task': task,
            'model': match['model'],
            'look_ahead': int(match['look_ahead']),
            'layer': int(match['layer']),
            'ndelays': ndelays,
            'n_features': k,
            'n_volumes': T,
            'r2': r2,
            'adj_r2': adj_r2,
            'f_pvalue': p,
        })
        if shifts is None:
            continue

        circ.append(adjust_r2(r2_many(X, Y_shift, Q), T, k).astype(np.float32))

        b = np.full(len(donors), np.nan)
        by_length = defaultdict(list)
        for j, donor in enumerate(donors):
            if donor[0] == participant:
                continue
            by_length[min(T, len(fd_pool[donor]))].append(j)
        for L, js in by_length.items():
            Y = np.column_stack([fd_pool[donors[j]][:L] for j in js])
            # reuse the full-length basis when no clipping is needed
            b[js] = adjust_r2(r2_many(X[:L], Y, Q if L == T else None), L, k)
        between.append(b)

    if shifts is None:
        return rows, None, None
    return rows, np.vstack(circ), np.vstack(between)

#############################################################################
############################ Permutation tests ##############################
#############################################################################

def constrained_shuffles(donors, n_perm, rng):
    """(n_runs x n_perm) donor indices: column n is a shuffle of all FD vectors in
    which no run receives an FD vector from its own participant (rejection sampled)."""
    owners = np.array([d[0] for d in donors])
    out = np.empty((len(donors), n_perm), dtype=int)
    for n in range(n_perm):
        while True:
            perm = rng.permutation(len(donors))
            if not np.any(owners[perm] == owners):
                break
        out[:, n] = perm
    return out

def group_stat(fits, V):
    """Group statistic for each column of V (n_fits x m): adj R2 averaged over fits
    within each participant (so each counts once), then over participants. Same
    averaging as summarize_fd_by_model's mean_adj_r2. Rows are (model, task), plus
    model='ALL' (every fit of that task). NaNs are skipped."""
    V = pd.DataFrame(V, index=fits.index)
    by_model = (V.groupby([fits['model'], fits['task'], fits['participant']]).mean()
                 .groupby(level=['model', 'task']).mean())
    pooled = (V.groupby([fits['task'], fits['participant']]).mean()
                .groupby(level='task').mean())
    pooled.index = pd.MultiIndex.from_product([['ALL'], pooled.index], names=['model', 'task'])
    return pd.concat([by_model, pooled])

def perm_pvalue(obs, null):
    """One-sided p-value (null >= observed), counting the observed value: (1 + #) / (1 + n)."""
    null = np.asarray(null)
    valid = ~np.isnan(null)
    return (1 + np.sum(null[valid] >= obs)) / (1 + valid.sum())

def null_summary(obs, null, prefix):
    null = np.asarray(null, dtype=float)
    return {
        f'{prefix}_null_mean': np.nanmean(null),
        f'{prefix}_null_sd': np.nanstd(null),
        f'{prefix}_null_95': np.nanpercentile(null, 95),
        f'{prefix}_gap': obs - np.nanmean(null),
        f'{prefix}_p': perm_pvalue(obs, null),
    }

def run_permutation_tests(fits, circ, between, donors, assign):
    """fits: one row per observed fit (in the same order as circ/between rows).
    Returns (group table, participant table, fit table, null distributions)."""
    obs = fits[['adj_r2']].to_numpy()
    recipient = np.array([donors.index((p, t)) for p, t in zip(fits['participant'], fits['task'])])
    # between-participant null for every fit and permutation: the adj R2 of that fit
    # against the FD vector its run was given in that shuffle
    between_perm = between[np.arange(len(fits))[:, None], assign[recipient]].astype(np.float32)

    obs_group = group_stat(fits, obs)[0]
    circ_group = group_stat(fits, circ)
    between_group = group_stat(fits, between_perm)
    group_rows = []
    for key in obs_group.index:
        o = obs_group[key]
        group_rows.append({'model': key[0], 'task': key[1], 'obs_mean_adj_r2': o,
                           **null_summary(o, between_group.loc[key], 'between'),
                           **null_summary(o, circ_group.loc[key], 'circ')})
    group_df = pd.DataFrame(group_rows)

    # participant-level: per participant x task x model, adj R2 averaged over fits.
    # 'between' here uses every eligible donor FD rather than shuffles.
    keys = [fits['participant'], fits['task'], fits['model']]
    obs_pt = pd.Series(fits['adj_r2'].to_numpy()).groupby(keys).mean()
    circ_pt = pd.DataFrame(circ).groupby(keys).mean()
    between_pt = pd.DataFrame(between).groupby(keys).mean()
    part_rows = []
    for key in obs_pt.index:
        o = obs_pt[key]
        part_rows.append({'participant': key[0], 'task': key[1], 'model': key[2], 'obs_mean_adj_r2': o,
                          **null_summary(o, between_pt.loc[key].to_numpy(), 'between_alldonors'),
                          **null_summary(o, circ_pt.loc[key].to_numpy(), 'circ')})
    part_df = pd.DataFrame(part_rows)

    fit_df = fits.copy()
    fit_df['circ_null_mean'] = np.nanmean(circ, axis=1)
    fit_df['circ_null_95'] = np.nanpercentile(circ, 95, axis=1)
    fit_df['circ_p'] = [perm_pvalue(o, n) for o, n in zip(obs[:, 0], circ)]
    fit_df['between_alldonors_null_mean'] = np.nanmean(between, axis=1)
    fit_df['between_alldonors_p'] = [perm_pvalue(o, n) for o, n in zip(obs[:, 0], between)]

    nulls = {'group_keys': np.array([f"{m}|{t}" for m, t in obs_group.index]),
             'group_obs': obs_group.to_numpy(),
             'group_between_null': between_group.to_numpy(),
             'group_circ_null': circ_group.to_numpy()}
    return group_df, part_df, fit_df, nulls

def summarize_fd_by_model(df):
    """Per model and task: average adj R2 over layers and look-aheads within each
    participant first (so each participant counts once), then summarize across
    participants. Also reports the share of individual fits with F-test p < .05
    (about 5% is what you'd expect if the features were unrelated to FD)."""
    per_participant = (df.groupby(['model', 'task', 'participant'])
                         .agg(adj_r2=('adj_r2', 'mean'), r2=('r2', 'mean'))
                         .reset_index())
    summary = (per_participant.groupby(['model', 'task'])
                 .agg(mean_adj_r2=('adj_r2', 'mean'),
                      sd_adj_r2=('adj_r2', 'std'),
                      median_adj_r2=('adj_r2', 'median'),
                      mean_r2=('r2', 'mean'),
                      n_participants=('participant', 'nunique')))
    summary['sem_adj_r2'] = summary['sd_adj_r2'] / np.sqrt(summary['n_participants'])
    summary['max_adj_r2_any_fit'] = df.groupby(['model', 'task'])['adj_r2'].max()
    summary['prop_fits_p_lt_05'] = df.groupby(['model', 'task'])['f_pvalue'].apply(lambda p: (p < 0.05).mean())
    return summary.reset_index()


def participant_correlations(data, participants, task):
    n = len(participants)
    matrix = pd.DataFrame(
        np.zeros((n, n)),
        index=participants,
        columns=participants
    )

    for p1 in participants:
        for p2 in participants:
            try:
                r,p = pearsonr(data[p1][task], data[p2][task])
            except:
                r = np.nan
            matrix.loc[p1, p2] = r

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(matrix, annot_kws={"size":14, "weight":"bold"}, fmt= '', cmap='rainbow', ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Participant")
    ax.set_ylabel("Participant")
    plt.tight_layout()       
    plt.savefig(f'/tank/home/zachkaras/fmri_model_data/plots/Framewise_Displacement_Correlations_{task}.png', dpi=200)
    plt.show()
    return matrix
    

def main():
    # iterate through participants
    participants = sorted(os.listdir(bass_path))
    participants = [p for p in participants if p not in ['101', '109', '130']]
    # z-scoring pools all participants, so it's done once up front
    perplexity_df = z_score_perplexity(load_perplexity_table())
    all_fd = {}
    fd_pool = {}   # (participant, task) -> FD with that run's skipped volumes dropped (lines up with its features)

    for p in participants:
        print(p)
        data = Data(participant=p, perplexity_df=perplexity_df)
        all_fd[p] = {
            'code' : data.code_fd,
            'prose': data.prose_fd
        }
        for task in ['code', 'prose']:
            fd_pool[(p, task)] = drop_skipped_volumes(all_fd[p][task], p, task)

    # heatmap of correlations between FDs
    code_fd_correlations = participant_correlations(all_fd, participants, 'code') # code
    prose_fd_correlations = participant_correlations(all_fd, participants, 'prose') # prose

    if not regress:
        return

    donors = list(fd_pool)
    rng = np.random.default_rng(seed)
    shifts = {}
    if permute:
        for key, fd in fd_pool.items():
            T = len(fd)
            assert T > 2 * min_shift, f"{key}: {T} volumes is too short for min_shift={min_shift}"
            shifts[key] = rng.integers(min_shift, T - min_shift + 1, size=n_perm)

    jobs = [(p, task, ndelays, fd_pool, donors, shifts.get((p, task))) for (p, task) in donors]
    with Pool(n_jobs) as pool:
        results = []
        for res in pool.imap(regress_fd_on_features, jobs):
            results.append(res)
            print(f"{res[0][0]['participant']} {res[0][0]['task']}: {len(res[0])} fits" if res[0] else "no fits")

    fd_df = pd.DataFrame([row for rows, _, _ in results for row in rows])
    fd_df.to_csv(f"fd_vs_features-ndelays_{ndelays}.csv", index=False)
    summary = summarize_fd_by_model(fd_df)
    summary.to_csv(f"fd_vs_features_summary-ndelays_{ndelays}.csv", index=False)
    with pd.option_context('display.max_columns', None, 'display.width', 200):
        print(summary.round(4))

    if not permute:
        return

    circ = np.vstack([c for rows, c, _ in results if rows])
    between = np.vstack([b for rows, _, b in results if rows])
    assign = constrained_shuffles(donors, n_perm, rng)
    group_df, part_df, fit_df, nulls = run_permutation_tests(fd_df, circ, between, donors, assign)

    suffix = f"ndelays_{ndelays}-nperm_{n_perm}"
    group_df.to_csv(f"fd_permutation_group-{suffix}.csv", index=False)
    part_df.to_csv(f"fd_permutation_participants-{suffix}.csv", index=False)
    fit_df.to_csv(f"fd_permutation_fits-{suffix}.csv", index=False)
    np.savez(f"fd_permutation_nulls-{suffix}.npz", **nulls,
             donors=np.array([f"{p}|{t}" for p, t in donors]), assign=assign,
             shifts=np.array([shifts[d] for d in donors]))
    with pd.option_context('display.max_columns', None, 'display.width', 250):
        print(group_df[['model', 'task', 'obs_mean_adj_r2',
                        'between_null_mean', 'between_null_95', 'between_p',
                        'circ_null_mean', 'circ_null_95', 'circ_p']].round(4))

if __name__ == "__main__":
    main()
