import os
import glob
import pickle
import numpy as np
import pandas as pd

bass_path = "/tank/home/zachkaras/fmri_model/analysis/fir/midprocess"
data_path = "/tank/home/zachkaras/fmri_model_data/"

def read_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

class Data():

    def __init__(self, participant, tr=0.8):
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

        # perplexity - per volume (list), can calculate downstream stats from there
        # (downstream) calculate totals for code vs. prose
        self.code_perplexity: list = self.organize_perplexity(self, path=f"{data_path}/fir_embeddings_params", task='code')
        self.prose_perplexity: list = self.organize_perplexity(self, path=f"{data_path}/fir_embeddings_params", task='prose')

        # head motion - load in parameters, save as dictionary
        self.code_motion: dict = self.organize_motion_recordings(f"{data_path}/midprocess/{participant}/mc/prefiltered_func_data_mcf.par")
        self.prose_motion: dict = self.organize_motion_recordings(f"{data_path}/midprocess_prose/{participant}/mc/prefiltered_func_data_mcf.par")

        # amount of text on screen - list
        self.code_text_on_screen: list = self.compute_text_on_screen()
        self.prose_text_on_screen: list = self.compute_text_on_screen()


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

    def organize_perplexity(self, path, task):
        # perplexity for each model, but not the BERT models
        models = os.listdir(path)
        no_perplexity = ['bert_base', 'bert_large', 'codebert']
        models = [m for m in models if m not in no_perplexity]



        for m in models:
            # perplexity for each look ahead
            average_dict = {}
            # glob all the files for the specific task

            pass
        # calculate averages across look-aheads and models
        # need to iterate through and calculate
        pass

    def organize_motion_recordings(self, path):
        motion = np.loadtxt(path)
        print("MOTION: ", motion.shape)

    def compute_text_on_screen(self, path=''):
        # count number of characters on screen at a given time
        # is this meaningful?
        pass


def main():
    # iterate through participants
    participants = os.listdir(bass_path)
    records = []
    for p in participants:
        data = Data(participant=p)
        break

if __name__ == "__main__":
    main()
