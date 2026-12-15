"""
Lightweight probing analysis (RQ3): what information do the different LLM layers carry?

For every participant x task x model x layer, a cross-validated ridge probe predicts a
per-volume property of the text from that layer's embedding. Plotting probe accuracy
against relative layer depth shows where each kind of information peaks.

Properties
----------
Code
  lexical category   category of the token at the cursor (keyword/identifier/literal/operator/punctuation)
  AST depth          depth of the node at the cursor in a tree-sitter C++ parse
                     (falls back to bracket-nesting depth if tree-sitter isn't installed)
  perplexity         log perplexity from a fixed reference model (see PPL_REFERENCE)
  weighted survival  s_trial * (2 * survival - 1): s_trial = +1 if the final answer is correct, -1 if not;
                     survival = fraction of characters typed this volume that remain in the final answer
  correctness        s_trial alone, on the same volumes as weighted survival (the comparison check)
Prose
  lexical category   coarse part of speech of the word at the cursor (spaCy)
  syntactic depth    dependency-tree depth of that word (hops to the sentence root)
  perplexity         log perplexity from a fixed reference model
  coherence          cosine similarity between the last COHERENCE_WORDS words and the words
                     before them (sentence-transformers, a model that isn't being probed)
Controls (both tasks)
  num_keystrokes, doc_length (characters written so far), time_in_trial (volumes since question onset)

Method (per participant, task, model, layer)
  - X: the look_ahead_by_0 embedding at each volume (the undelayed features; no FIR delays)
  - outer CV: leave one question (trial) out; inner CV: 3 group folds over the remaining trials
    to choose the ridge penalty for each target
  - score: Pearson r between held-out predictions and the target
  - null: the same probe on N_NULL circularly shifted copies of each target

Usage (run from analysis/fir)
  python lightweight_probing_analysis.py --stage metrics            # per-volume properties -> CSV
  python lightweight_probing_analysis.py --stage probe --workers 16 # probes -> CSV
  python lightweight_probing_analysis.py --stage plot               # figures + center-of-mass summary
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import re
import sys
import ast
import pickle
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(SCRIPT_DIR)  # the imported pipeline modules load files relative to this folder
sys.path.insert(0, SCRIPT_DIR)

# Reuse the pipeline's own keystroke replay, so the text here is exactly the text the models saw.
# prepare_prompts_from_keystrokes parses sys.argv on import, so hide this script's arguments from it.
_argv, sys.argv = sys.argv, [sys.argv[0]]
import prepare_prompts_from_keystrokes as ppk
from prepare_embeddings_for_fir import format_keystrokes, outlier_vols
sys.argv = _argv

############################################################################
# CONFIG
############################################################################
BASE = "/tank/home/zachkaras"
EMB_DIR = f"{BASE}/fmri_model_data/fir_embeddings_params"
MIDPROCESS = f"{BASE}/fmri_model/analysis/fir/midprocess"
CORRECT_DIR = f"{BASE}/fmri_model_data/data_resolved_ties_3/b3_correct"
OUT_DIR = f"{BASE}/fmri_model_data/probing"

LOOK_AHEAD = 0
EXCLUDE = ['101', '109', '130']  # same exclusions as rq3_layer_comparison.ipynb
TASKS = ['code', 'prose']

# Perplexity comes from one fixed reference model per task, so it's the same target for every probed model
PPL_REFERENCE = {'code': 'starcoder2_7b', 'prose': 'gpt2_xl'}

MIN_CHARS_TYPED = 3      # volumes with fewer typed characters get no survival value
COHERENCE_WORDS = 10     # window size (words) for semantic coherence
MIN_CONTEXT_WORDS = 5    # coherence needs at least this many words before the window
SENTENCE_MODEL = 'all-MiniLM-L6-v2'

N_NULL = 50              # circular shifts per target
MIN_SHIFT = 20           # minimum shift (volumes) for the null
ALPHA_GRID = np.logspace(-3, 3, 13)  # multiplied by the mean kernel eigenvalue, so it adapts to each model
SEED = 0

CONTROLS = ['num_keystrokes', 'doc_length', 'time_in_trial']
TARGETS = {
    'code':  ['lexical_category', 'ast_depth', 'log_perplexity', 'weighted_survival', 'correctness'] + CONTROLS,
    'prose': ['lexical_category', 'syntactic_depth', 'log_perplexity', 'coherence'] + CONTROLS,
}
CODE_LEX = ['keyword', 'identifier', 'literal', 'operator', 'punctuation']
PROSE_LEX = ['noun', 'verb', 'adjective', 'adverb', 'function', 'punct']


############################################################################
# KEYSTROKE REPLAY WITH CHARACTER PROVENANCE
############################################################################
class TLine(list):
    """A line of text stored as (char, volume) pairs.

    Text from the pipeline only slices, concatenates and appends strings, so a list subclass
    whose string additions are tagged with the current volume reproduces the same edits
    while recording which volume typed each character.
    """
    current_vol = None
    typed = Counter()

    @classmethod
    def _tag(cls, s):
        cls.typed[cls.current_vol] += len(s)
        return [(c, cls.current_vol) for c in s]

    def __getitem__(self, k):
        r = list.__getitem__(self, k)
        return TLine(r) if isinstance(k, slice) else r

    def __add__(self, other):
        return TLine(list(self) + (self._tag(other) if isinstance(other, str) else list(other)))

    def __radd__(self, other):
        return TLine((self._tag(other) if isinstance(other, str) else list(other)) + list(self))

    def __iadd__(self, other):
        # return a new object, like str +=, so lines shared between dict keys aren't changed together
        return self.__add__(other)

    def string(self):
        return ''.join(c for c, _ in self)


class TaggedText(ppk.Text):
    def __init__(self):
        super().__init__()
        self.text = {0: TLine()}

    def to_string(self):
        # same line order as Text.to_string (dict insertion order)
        return '\n'.join(line.string() for line in self.text.values())

    def cursor_offset(self):
        off = 0
        for k, line in self.text.items():
            if k == self.line:
                return off + min(self.col, len(line))
            off += len(line) + 1
        return off

    def vol_counts(self):
        # Text can leave the same line object under two keys after a line is deleted; count it once
        unique_lines = {id(line): line for line in self.text.values()}.values()
        return Counter(v for line in unique_lines for _, v in line)


def replay_participant(task, person):
    """Replay keystrokes volume by volume. Returns one row per volume with the document state."""
    df = pd.read_csv(f"{MIDPROCESS}/{person}/{task}_keystrokes_by_volume.csv")
    formatted = pickle.load(open(f"{MIDPROCESS}/{person}/{task}-look_ahead_by_{LOOK_AHEAD}-formatted_keystrokes.pkl", 'rb'))
    TLine.typed = Counter()

    rows, survival = [], {}
    answer, prev_question, question_num, onset = TaggedText(), -1, None, 0

    def close_trial():
        if question_num is None:
            return
        final = answer.vol_counts()
        for r in rows:
            if r['question'] == question_num and r['trial_id'] == onset:
                typed = TLine.typed[r['vol']]
                survival[r['vol']] = min(1.0, final[r['vol']] / typed) if typed >= MIN_CHARS_TYPED else np.nan

    for i, row in df.iterrows():
        curr_question = ast.literal_eval(row['question_num'])
        if curr_question != prev_question and curr_question != []:
            close_trial()
            prev_question, question_num, onset = curr_question, curr_question[0], i
            answer = TaggedText()
            answer.question_text = ppk.get_question_text(task, question_num)

        prefix = f"{answer.question_text}\n{answer.to_string()}"
        if formatted[i] != '':
            assert formatted[i]['prefix'] == prefix, f"replay mismatch: {person} {task} vol {i}"

        TLine.current_vol = i
        vol_text = ast.literal_eval(row['keystrokes'])
        n_keys = 0
        if len(vol_text) > 0:
            shift_combined = ppk.combine_shift_sequences(vol_text)
            n_keys = ppk.count_keystrokes(shift_combined)
            ppk.update_text_and_cursor_position(shift_combined, answer)

        if curr_question == [] or formatted[i] == '':
            continue
        doc = answer.to_string()
        rows.append({
            'participant': person, 'task': task, 'vol': i, 'question': question_num, 'trial_id': onset,
            'time_in_trial': i - onset, 'num_keystrokes': n_keys, 'doc_length': len(doc),
            'doc': doc, 'cursor': answer.cursor_offset(), 'prompt_key': formatted[i],
        })
    close_trial()

    out = pd.DataFrame(rows)
    out['survival'] = out['vol'].map(survival)
    skip = {int(v) for v in outlier_vols[task].get(person, [])}
    return out[~out['vol'].isin(skip)].reset_index(drop=True)


############################################################################
# CODE METRICS
############################################################################
CPP_KEYWORDS = set("""alignas alignof and asm auto bool break case catch char class const constexpr continue
decltype default delete do double else enum explicit extern float for friend goto if inline int long
mutable namespace new noexcept not operator or private protected public register return short signed
sizeof static struct switch template this throw try typedef typename union unsigned using virtual void
volatile while string cout cin endl std include""".split())
CPP_LITERAL_WORDS = {'true', 'false', 'nullptr', 'NULL'}
CODE_TOKEN_RE = re.compile(r'''"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|\d+\.?\d*|[A-Za-z_]\w*|==|!=|<=|>=|&&|\|\||\+\+|--|<<|>>|->|::|[+\-*/%=<>!&|^~?:]|[{}()\[\];,.#]|\S''')


def code_token_category(tok):
    if tok[0] in '"\'' or tok[0].isdigit() or tok in CPP_LITERAL_WORDS:
        return 'literal'
    if re.match(r'[A-Za-z_]', tok):
        return 'keyword' if tok in CPP_KEYWORDS else 'identifier'
    if tok in '{}()[];,.#':
        return 'punctuation'
    return 'operator'


def code_lexical_category(doc, cursor):
    toks = CODE_TOKEN_RE.findall(doc[:cursor])
    return code_token_category(toks[-1]) if toks else None


_ts_parser = None
def get_ts_parser():
    global _ts_parser
    if _ts_parser is None:
        try:
            import tree_sitter_cpp
            from tree_sitter import Language, Parser
            _ts_parser = Parser(Language(tree_sitter_cpp.language()))
        except ImportError:
            print("WARNING: tree-sitter not installed; using bracket-nesting depth for ast_depth")
            _ts_parser = False
    return _ts_parser


def bracket_depth(text):
    depth, in_str = 0, None
    for c in text:
        if in_str:
            in_str = None if c == in_str else in_str
        elif c in '"\'':
            in_str = c
        elif c in '{([':
            depth += 1
        elif c in '})]':
            depth = max(0, depth - 1)
    return depth


def ast_depth(doc, cursor):
    before = doc[:cursor].rstrip()
    if not before:
        return np.nan
    parser = get_ts_parser()
    if not parser:
        return bracket_depth(before)
    tree = parser.parse(doc.encode('utf8'))
    b = len(before.encode('utf8')) - 1  # last non-space character before the cursor
    node = tree.root_node.descendant_for_byte_range(b, b + 1)
    depth = 0
    while node.parent is not None:
        node, depth = node.parent, depth + 1
    return depth


def load_correctness(person):
    path = f"{CORRECT_DIR}/b3_correct_{person}.csv"
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, skipinitialspace=True)
    sign = {'y': 1.0, 'n': -1.0}
    return {int(q): sign.get(str(f).strip().lower(), np.nan) for q, f in zip(df['qid'], df['final'])}


############################################################################
# PROSE METRICS
############################################################################
POS_MAP = {'NOUN': 'noun', 'PROPN': 'noun', 'VERB': 'verb', 'AUX': 'verb', 'ADJ': 'adjective', 'ADV': 'adverb',
           'DET': 'function', 'ADP': 'function', 'PRON': 'function', 'CCONJ': 'function', 'SCONJ': 'function',
           'PART': 'function', 'PUNCT': 'punct'}
_nlp, _st = None, None


def get_nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load('en_core_web_sm')
    return _nlp


def get_sentence_model():
    global _st
    if _st is None:
        from sentence_transformers import SentenceTransformer
        _st = SentenceTransformer(SENTENCE_MODEL)
    return _st


def prose_pos_and_depth(text_before_cursor, cache):
    if text_before_cursor not in cache:
        toks = [t for t in get_nlp()(text_before_cursor) if not t.is_space]
        if not toks:
            cache[text_before_cursor] = (None, np.nan)
        else:
            tok, depth = toks[-1], 0
            while tok.head.i != tok.i:  # compare indices: spaCy makes a new Token object on every access
                tok, depth = tok.head, depth + 1
            cache[text_before_cursor] = (POS_MAP.get(toks[-1].pos_), depth)
    return cache[text_before_cursor]


def add_coherence(df):
    pairs = []
    for doc, cur in zip(df['doc'], df['cursor']):
        words = doc[:cur].split()
        if len(words) < COHERENCE_WORDS + MIN_CONTEXT_WORDS:
            pairs.append(None)
        else:
            window = ' '.join(words[-COHERENCE_WORDS:])
            context = ' '.join(words[-2 * COHERENCE_WORDS:-COHERENCE_WORDS])
            pairs.append((window, context))
    uniq = sorted({s for p in pairs if p for s in p})
    coh = np.full(len(df), np.nan)
    if uniq:
        embs = get_sentence_model().encode(uniq, normalize_embeddings=True, batch_size=64)
        lookup = dict(zip(uniq, embs))
        for i, p in enumerate(pairs):
            if p:
                coh[i] = float(lookup[p[0]] @ lookup[p[1]])
    df['coherence'] = coh


############################################################################
# STAGE 1: PER-VOLUME METRICS
############################################################################
def participants_for(task):
    people = set(os.listdir(MIDPROCESS)) - set(EXCLUDE)
    return sorted(p for p in people if os.path.exists(f"{MIDPROCESS}/{p}/{task}_keystrokes_by_volume.csv"))


def compute_metrics(task):
    frames = []
    ref = PPL_REFERENCE[task]
    for person in participants_for(task):
        print(f"metrics {task} {person}")
        df = replay_participant(task, person)
        if df.empty:
            continue

        ppl_path = f"{EMB_DIR}/{ref}/{person}/{task}_look_ahead_by_{LOOK_AHEAD}-perplexity.pkl"
        if os.path.exists(ppl_path):
            ppl = pickle.load(open(ppl_path, 'rb'))
            df['log_perplexity'] = [np.log(ppl.get(format_keystrokes(k, ref), np.nan)) for k in df['prompt_key']]
        else:
            print(f"  no {ref} perplexity for {person}")
            df['log_perplexity'] = np.nan

        if task == 'code':
            df['lexical_category'] = [code_lexical_category(d, c) for d, c in zip(df['doc'], df['cursor'])]
            df['ast_depth'] = [ast_depth(d, c) for d, c in zip(df['doc'], df['cursor'])]
            sign = df['question'].map(load_correctness(person)).astype(float)
            keep = df['survival'].notna() & sign.notna()
            df['correctness'] = sign.where(keep)
            df['weighted_survival'] = (sign * (2 * df['survival'] - 1)).where(keep)
        else:
            cache = {}
            res = [prose_pos_and_depth(d[:c], cache) for d, c in zip(df['doc'], df['cursor'])]
            df['lexical_category'] = [r[0] for r in res]
            df['syntactic_depth'] = [r[1] for r in res]
            add_coherence(df)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    out.drop(columns=['prompt_key']).to_csv(f"{OUT_DIR}/{task}_volume_metrics.csv", index=False)
    out[['participant', 'vol', 'prompt_key']].to_pickle(f"{OUT_DIR}/{task}_prompt_keys.pkl")
    print(f"saved {len(out)} volumes to {OUT_DIR}/{task}_volume_metrics.csv")
    print(out[[t for t in TARGETS[task] if t != 'lexical_category']].describe().T)
    return out


############################################################################
# STAGE 2: PROBES
############################################################################
def target_matrix(df, task):
    """Numeric target columns. Lexical category becomes one-hot columns named lex_<category>."""
    cols = {}
    cats = CODE_LEX if task == 'code' else PROSE_LEX
    lex = df['lexical_category']
    for c in cats:
        cols[f"lex_{c}"] = np.where(lex.isna(), np.nan, (lex == c).astype(float))
    for t in TARGETS[task]:
        if t != 'lexical_category':
            cols[t] = df[t].to_numpy(dtype=float)
    return pd.DataFrame(cols)


def center_kernel(G, tr, te):
    K, Kt = G[np.ix_(tr, tr)], G[np.ix_(te, tr)]
    kr, kall = K.mean(0), K.mean()
    Kc = K - kr[None, :] - kr[:, None] + kall
    Ktc = Kt - Kt.mean(1, keepdims=True) - kr[None, :] + kall
    return Kc, Ktc


def ridge_all_alphas(G, tr, te, Y, intercept):
    """Kernel ridge predictions on te for every alpha in the grid: shape (n_alpha, len(te), n_targets).

    The kernel is centered, so the fitted function averages zero over the training volumes and the
    intercept is added separately. The caller passes it in so outer folds can share one constant.
    """
    Kc, Ktc = center_kernel(G, tr, te)
    s, V = np.linalg.eigh(Kc)
    s = np.clip(s, 0, None)
    ym = intercept
    VtY = V.T @ (Y[tr] - Y[tr].mean(0))
    KtV = Ktc @ V
    alphas = ALPHA_GRID * max(s.mean(), 1e-12)
    return np.stack([KtV @ (VtY / (s + a)[:, None]) + ym for a in alphas])


def column_r(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    den = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (a * b).sum(0) / den, np.nan)


def nested_cv_r(G, Y, groups):
    """Leave-one-trial-out predictions with the penalty chosen per target by inner group CV.

    Outer predictions get no intercept. A training-set mean intercept differs between folds and is
    anticorrelated with the held-out trial's value, which pushes r strongly negative for targets that
    are constant within a trial (e.g. correctness). r is unaffected by a shared constant, so dropping it
    costs nothing.
    """
    zero = np.zeros(Y.shape[1])
    pred = np.full_like(Y, np.nan)
    for g in np.unique(groups):
        te, tr = np.where(groups == g)[0], np.where(groups != g)[0]
        n_inner = min(3, len(np.unique(groups[tr])))
        if n_inner < 2:
            continue
        mse = np.zeros((len(ALPHA_GRID), Y.shape[1]))
        for itr, ite in GroupKFold(n_splits=n_inner).split(tr, groups=groups[tr]):
            p = ridge_all_alphas(G, tr[itr], tr[ite], Y, Y[tr].mean(0))
            mse += ((p - Y[tr[ite]][None]) ** 2).sum(1)
        best = mse.argmin(0)
        p = ridge_all_alphas(G, tr, te, Y, zero)
        pred[te] = p[best, :, np.arange(Y.shape[1])].T
    ok = ~np.isnan(pred[:, 0])
    return column_r(pred[ok], Y[ok])


def probe_layer(X, T, groups, rng):
    """Probe every target column of T from X. Returns {column: (r, null_rs)}."""
    results = {}
    # targets with the same missing-value pattern share one fit
    masks = {}
    for col in T.columns:
        key = (~np.isnan(T[col].to_numpy())).tobytes()
        masks.setdefault(key, []).append(col)
    for key, cols in masks.items():
        m = np.frombuffer(key, dtype=bool)
        n = m.sum()
        if n < 2 * MIN_SHIFT + 10 or len(np.unique(groups[m])) < 3:
            continue
        Xm = X[m] - X[m].mean(0)
        G = Xm @ Xm.T
        Y0 = T.loc[m, cols].to_numpy()
        shifts = rng.integers(MIN_SHIFT, n - MIN_SHIFT, size=N_NULL)
        Y = np.hstack([Y0] + [np.roll(Y0, s, axis=0) for s in shifts])
        r = nested_cv_r(G, Y, groups[m]).reshape(N_NULL + 1, len(cols))
        for j, col in enumerate(cols):
            results[col] = (r[0, j], r[1:, j], n)
    return results


def layer_index(label):
    return int(label.split('_')[1])


def probe_job(task, model, person, metrics):
    emb_path = f"{EMB_DIR}/{model}/{person}/{task}_look_ahead_by_{LOOK_AHEAD}-keystroke_embeddings.pkl"
    if not os.path.exists(emb_path):
        return []
    emb = pickle.load(open(emb_path, 'rb'))
    keys = [format_keystrokes(k, model) for k in metrics['prompt_key']]
    layers = sorted(emb[keys[0]].keys(), key=layer_index)
    max_idx = max(layer_index(l) for l in layers)
    T = target_matrix(metrics, task)
    groups = metrics['trial_id'].to_numpy()
    lex_cols = [c for c in T.columns if c.startswith('lex_')]

    rows = []
    for l in layers:
        X = np.vstack([emb[k][l] for k in keys]).astype(np.float64)
        rng = np.random.default_rng(SEED)  # same shifts for every layer
        res = probe_layer(X, T, groups, rng)
        if all(c in res for c in lex_cols):  # one summary row for lexical category: mean r over categories
            res['lexical_category'] = (np.nanmean([res[c][0] for c in lex_cols]),
                                       np.nanmean([res[c][1] for c in lex_cols], axis=0),
                                       res[lex_cols[0]][2])
        for col, (r, null, n) in res.items():
            rows.append({
                'task': task, 'model': model, 'participant': person, 'layer': l,
                'layer_idx': layer_index(l), 'rel_depth': layer_index(l) / max_idx,
                'target': col, 'r': r, 'null_mean': np.nanmean(null), 'null_p95': np.nanpercentile(null, 95),
                'p_value': (np.sum(null >= r) + 1) / (len(null) + 1), 'n_volumes': n,
            })
    return rows


def run_probes(task, models, workers):
    metrics = pd.read_csv(f"{OUT_DIR}/{task}_volume_metrics.csv", dtype={'participant': str},
                          keep_default_na=False, na_values=[''])
    keys = pd.read_pickle(f"{OUT_DIR}/{task}_prompt_keys.pkl")
    keys['participant'] = keys['participant'].astype(str)
    metrics = metrics.merge(keys, on=['participant', 'vol'])
    metrics['lexical_category'] = metrics['lexical_category'].replace('', np.nan)

    jobs = [(task, m, p, d.reset_index(drop=True)) for m in models for p, d in metrics.groupby('participant')]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(probe_job, *j): j[:3] for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                rows.extend(fut.result())
                print(f"[{i}/{len(jobs)}] done {futures[fut]}")
            except Exception as e:
                print(f"[{i}/{len(jobs)}] error {futures[fut]}: {e}")
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/{task}_probe_results.csv", index=False)
    print(f"saved {len(out)} rows to {OUT_DIR}/{task}_probe_results.csv")
    return out


############################################################################
# STAGE 3: SUMMARY + PLOTS
############################################################################
def summarize_and_plot(task):
    import matplotlib.pyplot as plt
    res = pd.read_csv(f"{OUT_DIR}/{task}_probe_results.csv", dtype={'participant': str})
    res = res[~res['target'].str.startswith('lex_')]

    # center of mass over relative depth, per participant (negative r clipped to 0)
    def com(d):
        w = d['r'].clip(lower=0)
        return (w * d['rel_depth']).sum() / w.sum() if w.sum() > 0 else np.nan
    com_df = (res.groupby(['model', 'target', 'participant']).apply(com).rename('center_of_mass').reset_index())
    com_df.to_csv(f"{OUT_DIR}/{task}_center_of_mass.csv", index=False)
    print(com_df.groupby(['model', 'target'])['center_of_mass'].agg(['mean', 'sem']).round(3))

    targets = TARGETS[task]
    colors = dict(zip(targets, plt.cm.tab10.colors))
    models = sorted(res['model'].unique())
    ncol = 4
    nrow = int(np.ceil(len(models) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), sharey=True, squeeze=False)
    for ax, model in zip(axes.flat, models):
        d = res[res['model'] == model]
        for t in targets:
            g = d[d['target'] == t].groupby('rel_depth')
            if not len(g):
                continue
            mean, sem, null = g['r'].mean(), g['r'].sem(), g['null_p95'].mean()
            ls = ':' if t in CONTROLS else '-'
            ax.plot(mean.index, mean.values, ls, color=colors[t], label=t, marker='o', ms=3)
            ax.fill_between(mean.index, mean - sem, mean + sem, color=colors[t], alpha=0.15)
            ax.plot(null.index, null.values, '--', color=colors[t], lw=0.7, alpha=0.6)
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title(model)
        ax.set_xlabel('relative layer depth')
    for ax in axes.flat[len(models):]:
        ax.axis('off')
    axes[0, 0].set_ylabel('probe r (held-out)')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False)
    fig.suptitle(f"{task}: probe accuracy by layer (dashed = 95th percentile of circular-shift null)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    path = f"{OUT_DIR}/{task}_probe_by_layer.png"
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


############################################################################
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['metrics', 'probe', 'plot', 'all'], default='all')
    parser.add_argument('--task', choices=TASKS + ['both'], default='both')
    parser.add_argument('--models', nargs='*', default=None, help="default: every model in fir_embeddings_params")
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()

    tasks = TASKS if args.task == 'both' else [args.task]
    models = args.models or sorted(os.listdir(EMB_DIR))
    for task in tasks:
        if args.stage in ('metrics', 'all'):
            compute_metrics(task)
        if args.stage in ('probe', 'all'):
            run_probes(task, models, args.workers)
        if args.stage in ('plot', 'all'):
            summarize_and_plot(task)


if __name__ == '__main__':
    main()
