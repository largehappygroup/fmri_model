import os
import glob
import json
import time
import cortex
import pickle
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn import datasets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
EXCLUDED = ['101', '109', '130']


atlas_base_path = "/home/zachkaras/fmri_model/analysis/pipeline/atlases"
datapath = "/tank/home/zachkaras/fmri_model_data/ridge_regression_pca_params"
band_labels = {
    'keys_regressor': 0,
    'task_regressor': 1,
    'features'      : 2
}

# read in 2d mni mask
mask = nib.load(f"{atlas_base_path}/MNI152_T1_2mm_brain_mask.nii.gz")
og_shape = mask.shape
mask = mask.get_fdata().flatten()
brain_idx = np.where(mask>0)[0]

atlas = nib.load(f"{atlas_base_path}/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
atlas_vec = atlas.get_fdata().flatten()
atlas_only_brain = atlas_vec[brain_idx] # contains the schaefer parcel numbers
cortex_vx = np.where(atlas_only_brain != 0)[0]
schaefer_voxels = atlas_only_brain[cortex_vx]

# Making empty templates to save output
empty_schaefer = np.zeros(atlas_only_brain.shape)
empty_mni = np.zeros(atlas_vec.shape)

# Top-performing model
top_model = 'codebert'
top_delay = 28
top_look_ahead = 0


def convert_to_nifti(values):
    # working backwards to save correlation values as voxels in MNI space
    new_schaefer = empty_schaefer.copy()
    new_mni = empty_mni.copy()
    
    new_schaefer[cortex_vx] = values
    new_mni[brain_idx] = new_schaefer
    result_brain = np.reshape(new_mni, og_shape)

    # Saving results
    nifti_result = nib.Nifti1Image(result_brain, affine=atlas.affine, header=atlas.header)
    # nib.save(nifti_result, "test_plotting.nii.gz")
    return result_brain, nifti_result

def save_schaefer_maps(values, task, vmin=-0.25, vmax=0.25):
        
    npy_brain, nifti_brain = convert_to_nifti(values)
    npy_brain = npy_brain.transpose(2,1,0)

    vol = cortex.Volume(
            npy_brain,
            subject='fsaverage',
            xfmname='mni2py2',
            # vmin=vmin,
            # vmax=vmax,
            description=f"{task}",
            # cmap='jet', # This fits the rest of the color scheme
            # cmap='plasma',
            # cmap='inferno',
            cmap='spectral_r',
        )
    cortex.webshow(vol, overlays_visible=('sulci'),labels_visible=())

def get_metric(data, metric, regressor_idx):
    if metric == 'r2_split':
        return data['r2_split'][regressor_idx]
    if metric in ('feature_correlations', 'correlations', 'r2'):
        return data[metric]
    raise ValueError(f"Unknown metric: {metric}")

def nanmean_quiet(stacked):
    # all-NaN voxels stay NaN; silence numpy's "Mean of empty slice" warning for them
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(stacked, axis=0)

def organize_metrics(datapath, metric, model=top_model, look_ahead=top_look_ahead, delay=top_delay, 
                     regressor_idx=-1, top_third=False, all_params=False):
    # For each participant and task: average the top-performing model's layers, then
    # nanmean across participants to get one value per voxel.
    tasks = ['code', 'prose']
    participant_values = {t: {} for t in tasks}

    participants = sorted(p for p in os.listdir(datapath) if p not in EXCLUDED)
    if top_third:
        participants = [p for p in  participants if p in ['121', '117', '111', '118', '112', '122', '204', '133']]
    for p in participants:
        for t in tasks:
            layer_files = glob.glob(f"{datapath}/{p}/{model}-{t}-look_ahead_by_{look_ahead}-ndelays_{delay}-layer_*")
            if len(layer_files) == 0:
                print(f"No files for participant {p}, task {t}; skipping")
                continue

            layer_values = []
            for f in layer_files:
                with np.load(f) as data:
                    layer_values.append(get_metric(data, metric, regressor_idx))

            participant_values[t][p] = nanmean_quiet(np.stack(layer_values))

    if all_params:
        return participant_values
    return {t: nanmean_quiet(np.stack(list(participant_values[t].values()))) for t in tasks}

def participant_layer_mean(p, t, model, look_ahead, delay, metric='feature_correlations', regressor_idx=-1):
    # One participant x task x parameter combination: nanmean over layers -> (n_vox,)
    layer_files = glob.glob(f"{datapath}/{p}/{model}-{t}-look_ahead_by_{look_ahead}-ndelays_{delay}-layer_*")
    if len(layer_files) == 0:
        return p, t, None
    layer_values = []
    for f in layer_files:
        with np.load(f) as data:
            layer_values.append(get_metric(data, metric, regressor_idx))
    return p, t, nanmean_quiet(np.stack(layer_values))

# Dataset mean
# iterate over model, look ahead, delay
look_aheads = [0, 1, 3, 5, 10]
ndelays = [0, 4, 10, 18, 28]
tasks = ['code', 'prose']

participants = sorted(p for p in os.listdir(datapath) if p not in EXCLUDED)
models = sorted({f.split('-')[0] for f in os.listdir(f"{datapath}/{participants[0]}")})
p_index = {p: i for i, p in enumerate(participants)}

example = glob.glob(f"{datapath}/{participants[0]}/*.npz")[0]
with np.load(example) as data:
    n_vox = data['feature_correlations'].shape[0]

outdir = "/tank/home/zachkaras/fmri_model_data/intermediate_results"
ckpt_dir = f"{outdir}/all_feature_correlations_by_model"
os.makedirs(ckpt_dir, exist_ok=True)

jobs = [(p, t) for p in participants for t in tasks]

# Reads are NFS-latency bound, so threads load many files in parallel
with ThreadPoolExecutor(max_workers=16) as pool:
    for m in models:
        ckpt_files = {t: f"{ckpt_dir}/{m}-{t}.npy" for t in tasks}
        if all(os.path.exists(f) for f in ckpt_files.values()):
            print(f"{m}: checkpoint exists, skipping", flush=True)
            continue

        t0 = time.time()
        # One model at a time: (look_ahead, delay, participant, voxel), ~290 MB per task
        model_vals = {t: np.full((len(look_aheads), len(ndelays), len(participants), n_vox),
                                 np.nan, dtype=np.float32) for t in tasks}

        for j, lh in enumerate(look_aheads):
            for k, d in enumerate(ndelays):
                results = pool.map(lambda pt: participant_layer_mean(pt[0], pt[1], m, lh, d), jobs)
                for p, t, vec in results:
                    if vec is None:
                        print(f"  missing: {p} {t} {m} la={lh} d={d}", flush=True)
                        continue
                    model_vals[t][j, k, p_index[p]] = vec
                print(f"  {m} la={lh} d={d}  ({time.time() - t0:.0f}s elapsed)", flush=True)

        # Write to a temp file then rename, so a crash mid-write can't leave a half-written checkpoint
        for t in tasks:
            tmp = ckpt_files[t].replace('.npy', '.tmp.npy')
            np.save(tmp, model_vals[t])
            os.replace(tmp, ckpt_files[t])
        print(f"{m}: done in {time.time() - t0:.0f}s", flush=True)
        del model_vals

# Put the per-model checkpoints together into (model, look_ahead, delay, participant, voxel)
for t in tasks:
    full = np.stack([np.load(f"{ckpt_dir}/{m}-{t}.npy") for m in models])
    np.save(f"{outdir}/all_feature_correlations_{t}.npy", full)
    del full

with open(f"{outdir}/all_feature_correlations_axes.json", "w") as f:
    json.dump({'dims': ['model', 'look_ahead', 'delay', 'participant', 'voxel'],
               'model': models, 'look_ahead': look_aheads, 'delay': ndelays,
               'participant': participants}, f)