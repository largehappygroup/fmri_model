import os
import re
import glob
import pickle
import numpy as np
import pandas as pd

bass_path = "/tank/home/zachkaras/fmri_model/analysis/fir/midprocess"
data_path = "/tank/home/zachkaras/fmri_model_data"

def read_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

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
        self.code_motion: dict = self.organize_motion_recordings(f"{data_path}/midprocess/{participant}/mc/prefiltered_func_data_mcf.par")
        self.prose_motion: dict = self.organize_motion_recordings(f"{data_path}/midprocess_prose/{participant}/mc/prefiltered_func_data_mcf.par")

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
        motion = np.loadtxt(path)
        return motion
        # print("MOTION: ", motion.shape)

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
        return counts


def main():
    # iterate through participants
    participants = os.listdir(bass_path)
    participants = [p for p in participants if p not in ['101', '109', '130']]
    # z-scoring pools all participants, so it's done once up front
    perplexity_df = z_score_perplexity(load_perplexity_table())
    records = []
    for p in participants:
        data = Data(participant=p, perplexity_df=perplexity_df)
        break

if __name__ == "__main__":
    main()
