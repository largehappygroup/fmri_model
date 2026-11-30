import os
import pickle
import numpy as np
import pandas as pd

bass_path = "/tank/home/zachkaras/fmri_model/analysis/fir/midprocess"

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

        # time spent thinking/typing - mean, std
        self.code_typing_ratio: tuple = self.calculate_typing_vs_not_typing(self.code_keys, tr)
        self.prose_typing_ratio:tuple = self.calculate_typing_vs_not_typing(self.prose_keys, tr)

        # perplexity - per volume (list), can calculate downstream stats from there
        # (downstream) calculate totals for code vs. prose
        self.code_perplexity: list = self.organize_perplexity()
        self.prose_perplexity: list = self.organize_perplexity()

        # head motion - load in parameters, save as dictionary
        self.code_motion: dict = self.organize_motion_recordings()
        self.prose_motion: dict = self.organize_motion_recordings()

        # amount of text on screen - list
        self.code_text_on_screen: list = self.compute_text_on_screen()
        self.prose_text_on_screen: list = self.compute_text_on_screen()


    def load_keystrokes(self, path):
        return read_pickle(path)

    def calculate_typing_speed(self):
        pass

    def calculate_typing_vs_not_typing(self):
        pass

    def organize_perplexity():
        pass

    def organize_motion_recordings():
        pass

    def compute_text_on_screen():
        pass


def main():
    # iterate through participants
    participants = os.listdir(bass_path)
    records = []
    for p in participants:
        # code_num_keystrokes_regressor
        data = Data()
        break
    # need keystroke regressor files
    # head motion files
    # perplexity files
    # 

if __name__ == "__main__":
    main()
