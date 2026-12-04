import os
import re
import json
import pickle
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import datasets
from collections import defaultdict
import xml.etree.ElementTree as ET

# THIS SCRIPT READS IN ALL THE RESULTS, FORMATTED AS NIFTI FILES WHERE THE VALUE OF EACH VOXEL
# CORRESPONDS TO THE CORRELATION COEFFICIENT BETWEEN THE PREDICTED AND ACTUAL SIGNAL.
# THOSE RESULTS ARE ORGANIZED IN TWO HEAVILY NESTED (ARGUABLY TOO MUCH SO) DICTIONARIES WHERE VALUES
# ARE THE TOP 10,000 CORRELATION COEFFICIENTS, AND SEPARATELY, THE SCHAEFER PARCEL NUMBERS ASSOCIATED WITH 
# THOSE CORRELATION COEFFICIENTS. 

def read_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def write_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

# read in atlases
atlas_base_path = "/tank/home/zachkaras/fmri_model/analysis/pipeline/atlases"

# read in 2d mni mask
mask = nib.load(f"{atlas_base_path}/MNI152_T1_2mm_brain_mask.nii.gz")
og_shape = mask.shape
mask = mask.get_fdata().flatten()
brain_idx = np.where(mask>0)[0]

atlas = nib.load(f"{atlas_base_path}/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
atlas_vec = atlas.get_fdata().flatten()
atlas_only_brain = atlas_vec[brain_idx] # contains the schaefer parcel numbers
cortex_vx = np.where(atlas_only_brain != 0)[0]

# Making empty templates to save output
empty_mni = np.zeros(atlas_vec.shape)

class Regression_Info(object):
    # [model_name, task, look_ahead, n_delays, layer]
    def __init__(self, model_name=None, task=None, look_ahead=None, n_delays=None, layer=None):
        self.model_name = model_name
        self.task       = task
        self.look_ahead = look_ahead
        self.n_delays   = n_delays
        self.layer      = layer
        
    def __str__(self):
        return f"{self.model_name}, {self.task}, {self.look_ahead}, {self.n_delays}, {self.layer}"

def parse_regression_info(path):
    
    parts = path.split('-') 
    # example: ['codegemma_7b', 'code', 'look_ahead_by_1', 'ndelays_0', 'layer_28', 'output.pkl']
    info = Regression_Info()
    info.model_name = parts[0]
    info.task       = parts[1]
    info.look_ahead = parts[2]
    info.n_delays   = parts[3]
    info.layer      = parts[4]
    
    return info


def top_k_mask(vec, k=10**4):
    # Boolean mask of the k largest values. NaNs can never be "top": they're ranked as -inf
    # and dropped from the mask. (The old sort-based cutoff put NaNs at the end of the sorted
    # array, so any NaN in the file could make the cutoff NaN and select zero voxels.)
    vec = np.asarray(vec)
    ranked = np.where(np.isnan(vec), -np.inf, vec)
    top_idx = np.argpartition(ranked, -k)[-k:]
    mask = np.zeros(vec.shape, dtype=bool)
    mask[top_idx] = True
    return mask & np.isfinite(vec)


def iterate_through_participants(filepath):
    participants = os.listdir(filepath)
    
    records = []
    # iterating through participants
    
    for p in participants:
        print(p)
        datapath = f"{filepath}/{p}"
        files = os.listdir(datapath)
    
        # iterating through the stat files
        # these are vectors of correlation coefficients between predicted and recorded signal
        # Different parameters were adjusted, so the folder contains all the possibilities
        # [model_name, task, look_ahead, n_delays, layer, stat]
        for sf in files:
            
            info = parse_regression_info(sf)
            
            stat_file = f"{datapath}/{sf}"

            with np.load(stat_file) as data:
                correlations = data['correlations']
                feature_correlations = data['feature_correlations']
                r2_split = data['r2_split']
            key_regressor_idx = 0
            task_regressor_idx = 1
            feature_idx = 2
            
            # filter to top 10k, 10k is default parameter but can be changed with the k argument
            top_voxel_idx = np.where(top_k_mask(feature_correlations))[0]
            
            top_voxel_vals_full_model = correlations[top_voxel_idx]
            top_voxel_vals_features = feature_correlations[top_voxel_idx]
            top_r2_key_regressors = r2_split[key_regressor_idx][top_voxel_idx]
            top_r2_task_regressors = r2_split[task_regressor_idx][top_voxel_idx]
            top_r2_features = r2_split[feature_idx][top_voxel_idx]
            
            participant_means = float(np.mean(top_voxel_vals_features))
    
            new_record = {
                'participant' : p,
                'task' : info.task,
                'model' : info.model_name,
                'ndelays' : info.n_delays,
                'look_ahead' : info.look_ahead,
                'layer' : info.layer,
                'top_voxel_idx' : top_voxel_idx,
                'top_voxel_vals_features' : top_voxel_vals_features,
                'top_voxel_vals_full_model': top_voxel_vals_full_model,
                'participant_means' : participant_means,
                'top_r2_key_regressors' : top_r2_key_regressors,
                'top_r2_task_regressors': top_r2_task_regressors,
                'top_r2_features' : top_r2_features
            }
            records.append(new_record)
        #     break
        # break
            
    records = pd.DataFrame(records)
    return records


def main():
    # iterate through directories, parse the file names, and accumulate stats
    # parsing file names [model_name, task, look_ahead, n_delays, layer, stat]

    filepath = "/tank/home/zachkaras/fmri_model_data/ridge_regression_pca_params"
    
    records = iterate_through_participants(filepath)

    outpath = "/tank/home/zachkaras/fmri_model_data/intermediate_results"

    write_pickle(records, f"{outpath}/all_results_banded_ridge.pkl")

if __name__ == "__main__":
    main()
        