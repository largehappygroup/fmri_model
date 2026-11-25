import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
import re
import gc
import math
import json
import pickle
# import logging
import warnings
import numpy as np
import argparse
import nibabel as nib
from npp import zscore
import matplotlib.pyplot as plt
from himalaya.backend import set_backend
from himalaya.kernel_ridge import MultipleKernelRidgeCV, Kernelizer, ColumnKernelizer
from himalaya.scoring import correlation_score, r2_score, r2_score_split
# from ridge import bootstrap_ridge
from collections import defaultdict
from matplotlib.pyplot import figure, cm
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics.pairwise import cosine_similarity
from concurrent.futures import ProcessPoolExecutor, as_completed

# TODO - differences between the two tasks
# TODO - correct correlations for multiple comparisons

# RQs
# How well does the approach work (compared to baselines and confounds)
# Where does it perform well - intersections between participants? Keep as voxels? Check overlap between participants
#   check for confounds (on/off structure of task)
# Layer investigation

# Necessities:
# I want to answer the question of whether modern LLMs represent different information in different layers
# I suspect that they don't. I can compute the variance explained. 
# I can compare against BERT and GPT-2 and prior research
# the linguistic information encoded within - I'd also need to compute this for code somehow


# Confounding factors

# ALLOWED_CORES = list(range(0,40))
ALLOWED_CORES = list(range(0,25))
WORKERS_PER_GPU = 2 # processes sharing each GPU; each one batches over many voxels already
# Voxels processed at once on the GPU. Larger = faster but more GPU memory per worker.
# Lower this if you hit CUDA out-of-memory errors (e.g. when other people are using the GPU).
GPU_TARGETS_BATCH = 10000
CPU_TARGETS_BATCH = 2000

parser = argparse.ArgumentParser(description="Toggling GPU usage")
parser.add_argument("--gpu", required=False, default=0, help="Set to 1 if using the GPU.")
parser.add_argument("--gpus", required=False, default=None,
                    help="Comma-separated GPU ids to use, e.g. '0,1'. Defaults to all visible GPUs.")
parser.add_argument("--server", required=True, help="(walla, wakka, behemoth) Splitting up participants across different servers.")
# logger = logging.getLogger(__name__)

args = parser.parse_args()
using_gpu = int(args.gpu)
server = args.server
# print(using_gpu, type(using_gpu))

# himalaya moves arrays to the GPU itself, so the data can stay as numpy arrays.
# torch_cuda is used rather than cupy because torch (with CUDA) is what's installed.
backend = set_backend("torch_cuda" if using_gpu == 1 else "numpy")

# float32 eigh on CUDA sometimes fails to converge on near-singular kernels (e.g. when the random search
# weights the low-rank regressor band heavily, giving many repeated ~0 eigenvalues). Retry only those
# decompositions in float64 with a tiny diagonal jitter, then cast back so everything else stays float32.
_original_eigh = backend.eigh
def _robust_eigh(K):
    try:
        return _original_eigh(K)
    except Exception:
        if using_gpu == 1:
            import torch
            K64 = K.double()
            n = K64.shape[-1]
            scale = K64.diagonal(dim1=-2, dim2=-1).abs().mean().clamp_min(1e-12)
            K64 = K64 + 1e-8 * scale * torch.eye(n, dtype=K64.dtype, device=K64.device)
            w, v = torch.linalg.eigh(K64)
            return w.to(K.dtype), v.to(K.dtype)
        K64 = np.asarray(K, dtype=np.float64)
        n = K64.shape[-1]
        scale = max(np.abs(np.diagonal(K64, axis1=-2, axis2=-1)).mean(), 1e-12)
        w, v = np.linalg.eigh(K64 + 1e-8 * scale * np.eye(n))
        return w.astype(K.dtype), v.astype(K.dtype)
backend.eigh = _robust_eigh

# fMRI arrays shared by all workers of a pool. They're loaded once per worker (memory-mapped from
# /dev/shm) in init_worker instead of being pickled and sent along with every single job.
FMRI = {}
warnings.filterwarnings("ignore", message="The given NumPy array is not writable") # mmap arrays are read-only; himalaya only reads them
warnings.filterwarnings("ignore", message=".*force_int_remainder_cols.*")

#############################################################################
############## Loading Atlases ##############################################
#############################################################################

atlas_base_path = "/tank/home/zachkaras/fmri_model/analysis/pipeline/atlases"

# read in 2d mni mask
mask = nib.load(f"{atlas_base_path}/MNI152_T1_2mm_brain_mask.nii.gz")
og_shape = mask.shape
mask = mask.get_fdata().flatten()
brain_idx = np.where(mask>0)[0]

atlas = nib.load(f"{atlas_base_path}/Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
atlas_vec = atlas.get_fdata().flatten()
atlas_only_brain = atlas_vec[brain_idx]
cortex = np.where(atlas_only_brain != 0)[0]

# Making empty templates to save output
empty_schaefer = np.zeros(atlas_only_brain.shape)
empty_mni = np.zeros(atlas_vec.shape)

#############################################################################
############## Functions ####################################################
#############################################################################
    
# Using cosine similarity as a performance metric between predicted and actual brain signal
def calculate_voxelwise_cosine_similarity(recorded, predicted):
    similarities = []
    for i in range(predicted.shape[1]):
        rec = [recorded[:,i]]
        pre = [predicted[:,i]]
        cos = float((cosine_similarity(rec, pre))[0][0])
        similarities.append(cos)
    return similarities
    
# For plotting purposes, finding the voxels with the highest performance
def find_top_voxels(corrs):
    max_corrs = corrs.copy()
    max_corrs.sort()
    max_corrs = max_corrs[-5:]
    top_inds = [int(np.where(corrs == c)[0][0]) for c in max_corrs]
    
    return top_inds
    
# Making plots for correlations and predicted vs. actual signal
def make_and_save_plots(outpath, meta_data, bscorrs, fmri_test, stat, predicted_signal, emb_test, keys_test, stat_used):
    
    warnings.filterwarnings("ignore", message="No artists with labels found")
    warnings.filterwarnings("ignore", message="Glyph.*missing from font")
    
    model_name = meta_data[0]
    task = meta_data[1]
    look = meta_data[2]
    delays = meta_data[3]
    layer = (meta_data[5])[:-4]
    
    # Plotting training performance
    f = figure()
    ax = f.add_subplot(1,1,1)
    ax.semilogx( np.logspace(1,4,12), bscorrs.mean(2).mean(1), 'o-')
    plt.savefig(f"{outpath}/{model_name}-{task}-{look}-{delays}-{layer}-training_performance.png", dpi=150)
    
    # Plotting top 5 timecourses along with keystrokes
    top_voxels = find_top_voxels(stat)
    f = figure(figsize=(15,15))
    
    for i in range(1,6):
        
        ax = f.add_subplot(5,1,i)
        selvox = top_voxels[i-1]

        realresp = ax.plot(fmri_test[:,selvox], 'k')[0]
        predresp = ax.plot(zscore(predicted_signal[:,selvox]), 'r')[0]
        ax.set_ylabel(f"Voxel {selvox}")

        ax.set_xlim(0, len(keys_test))
        ax.set_xlabel(f"Time (fMRI time points)")
        ax.legend()
        if i == 5:
            x_labels = list(keys_test.values())
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=90)

        ax.legend((realresp, predresp), ("Actual response", "Predicted response (scaled)"));
    plt.savefig(f"{outpath}/{model_name}-{task}-{look}-{delays}-{layer}-{stat_used}-top_5_voxels.png", dpi=150)
    plt.close('all')
    gc.collect()

def get_band_slices(features, regressors):
    feature_names = ["num_keys_regressor", "task_design_regressor", "features"]
    features_width = features.shape[1]
    regressors_width = regressors.shape[1]
    keys_regressor_width = regressors.shape[1]//2
    task_regressor_width = regressors.shape[1]//2
    return {
        "keys_regressor": slice(0, keys_regressor_width),
        "task_regressor": slice(keys_regressor_width,keys_regressor_width+task_regressor_width),
        "features": slice(regressors_width, regressors_width+features_width)
    }

# Banded ridge regression: the regressor and the LLM features each get their own regularization,
# so the single regressor column isn't drowned out by (or forced to share an alpha with) thousands of features
def run_banded_ridge_regression(X_train, Y_train, X_test, Y_test, band_slices):
    # n_iter - 100, tutorial uses 20 but says you could/should use more. Another repo uses 100 
    # alphas - np.logspace(1,20,20) - zaid zada paper
    # local_alpha - True, default is True and repos I've found don't overwrite to False
    # score_func - can use default of l2_neg_loss
    # fit_intercept - False because we use centering in make_pipeline
    # n_targets_batch
    # n_alphas_batch
    # n_targets_batch_refit
    targets_batch = GPU_TARGETS_BATCH if using_gpu == 1 else CPU_TARGETS_BATCH
    solver_params = dict(n_iter=100, alphas=np.logspace(1, 20, 20), n_targets_batch=targets_batch, n_alphas_batch=20, n_targets_batch_refit=targets_batch, progress_bar=False)

    # fMRI data is autocorrelated, so CV folds are contiguous blocks of time rather than shuffled TRs
    cv = KFold(n_splits=5, shuffle=False)

    column_kernelizer = ColumnKernelizer([(name, Kernelizer(kernel="linear"), idx)
                                          for name, idx in band_slices.items()])
    model = MultipleKernelRidgeCV(kernels="precomputed", solver="random_search",
                                  solver_params=solver_params, cv=cv)

    pipeline = make_pipeline(StandardScaler(with_mean=True, with_std=False), column_kernelizer, model)

    X_train = X_train.astype("float32")
    X_test = X_test.astype("float32")
    # Move the fMRI data to the backend (GPU) once, so the fit and every scoring call reuse the same copy
    Y_train = backend.asarray(np.asarray(Y_train, dtype="float32"))
    Y_test = backend.asarray(np.asarray(Y_test, dtype="float32"))

    pipeline.fit(X_train, Y_train)

    predicted_signal = pipeline.predict(X_test)
    predicted_split = pipeline.predict(X_test, split=True) # per-band predictions, (n_bands, n_TRs, n_voxels)

    # Feature-specific predictions
    band_names = list(band_slices)
    feature_idx = band_names.index("features")
    predicted_from_features = predicted_split[feature_idx]
    feature_correlations = backend.to_numpy(correlation_score(Y_test, predicted_from_features))
    feature_correlations = np.nan_to_num(feature_correlations)

    corrs = backend.to_numpy(correlation_score(Y_test, predicted_signal))
    R2 = backend.to_numpy(r2_score(Y_test, predicted_signal))
    # How much of the R^2 is attributable to each band. r2_score_split needs zero-mean data, and the fMRI
    # was z-scored over the whole run, so the test segment is centered first (bands sum to R^2 of centered test data)
    R2_split = backend.to_numpy(r2_score_split(Y_test - Y_test.mean(0), predicted_split))
    R2_split = {name: R2_split[i] for i, name in enumerate(band_slices)}
    cv_scores = backend.to_numpy(model.cv_scores_) # (n_iter, n_voxels)
    deltas = backend.to_numpy(model.deltas_)
    band_alphas = np.exp(-deltas)  #{name: float(np.exp(-deltas[i, :])) for i, name in enumerate(band_slices)}
    corrs = np.nan_to_num(corrs)

    return corrs, feature_correlations, R2, R2_split, cv_scores, band_alphas


# For parallel processing, does all the setup for ridge regression, though the parameter list is grossly long
def ridge_regression_wrapper(feat, participant_embedding_base_path, participant, base_outpath,
                             code_split_point, prose_split_point):
    code_fmri_train, code_fmri_test = FMRI.get('code_train'), FMRI.get('code_test')
    prose_fmri_train, prose_fmri_test = FMRI.get('prose_train'), FMRI.get('prose_test')

    meta_data = re.split('-', feat)
    model_name = meta_data[0]
    task = meta_data[1]
    look = meta_data[2]
    delays = meta_data[3]
    layer = meta_data[5]
    regressor = (meta_data[6])[:-4]
    
    outfile = f"{base_outpath}/{model_name}-{task}-{look}-{delays}-{layer}-output.npz"
    if os.path.isfile(outfile):
        return

    # Splitting the data based on the task
    split_point = code_split_point if task == 'code' else prose_split_point
    fmri_train = code_fmri_train if task == 'code' else prose_fmri_train
    fmri_test = code_fmri_test if task == 'code' else prose_fmri_test
    if fmri_train is None:
        raise RuntimeError(f"no {task} fMRI data loaded for participant {participant}")

    feature_path = f"{participant_embedding_base_path}/{feat}"
    regressor_path = feature_path[:-len('features.pkl')] + 'regressors.pkl'
    # re.sub('features', 'regressors', feature_path)

    X_train, X_test, band_slices = load_and_split_embeddings(feature_path, regressor_path, split_point)
    # n_delays = int(re.search(r'ndelays_(\d+)', delays).group(1))

    print(f"Participant {participant} Ridge Regression for {model_name}, {task}, {layer}, {look}, {delays}")
    corrs,feature_corrs, R2,R2_split,cv_scores,band_alphas = run_banded_ridge_regression(X_train, fmri_train, X_test, fmri_test, band_slices)
    np.savez_compressed(outfile, 
                        correlations=corrs, 
                        feature_correlations=feature_corrs,
                        r2=R2, 
                        r2_split=np.stack([R2_split[n] for n in band_slices]), 
                        band_labels=np.array(list(band_slices)), 
                        band_alphas=band_alphas)
    del corrs, cv_scores, X_train, X_test, fmri_train, fmri_test
    gc.collect()
    if using_gpu == 1:
        import torch
        torch.cuda.empty_cache() # hand cached GPU memory back so the other workers on this GPU can use it
    
def load_and_split_embeddings(feature_path, regressor_path, split_point):
    
    with open(feature_path, 'rb') as f:
        features = pickle.load(f)
    with open(regressor_path, 'rb') as f:
        regressors = pickle.load(f)

    # for regressors, num_keys is first, task_design is second
    band_slices = get_band_slices(features, regressors)

    # Combining into one matrix
    X = np.hstack((regressors, features))

    # print("embedding type: ", type(embedding))
    X_train = X[:split_point, :] # delRstim from pickle files
    X_test = X[split_point:, :] # delPstim is prediction
    
    return X_train, X_test, band_slices

def load_keystrokes(keystroke_path, split_point, vol_nums):
    with open(keystroke_path, 'rb') as f:
        keystrokes = pickle.load(f)
    
    filtered_keystrokes = {kv[0]:kv[1] for i,kv in enumerate(keystrokes.items()) if vol_nums[i] == 1}
    
    Rkeys = {kv[0]:kv[1] for i,kv in enumerate(filtered_keystrokes.items()) if i < split_point}
    Pkeys = {kv[0]:kv[1] for i,kv in enumerate(filtered_keystrokes.items()) if i >= split_point}
    
    return Rkeys,Pkeys

def fmri_train_test_split(reshaped_scan):
    split_point = math.floor((reshaped_scan.shape)[0]*0.9)
    zRresp = reshaped_scan[:split_point,:] # zRresp is fMRI data
    zPresp = reshaped_scan[split_point:, :] # zPresp is fMRI data for prediction
    return zRresp, zPresp, split_point
    
def load_and_reshape_fmri_data(fmripath, vols_to_skip):
    fmri_data = nib.load(fmripath)
    scan = fmri_data.get_fdata(dtype=np.float32, caching='unchanged') # don't keep a cached copy of the full volume

    scan_2d = (np.reshape(scan, [scan.shape[0]*scan.shape[1]*scan.shape[2], scan.shape[3]]))

    # Only looking at voxels in the MNI brain that are labeled in the Schaefer Atlas.
    # Selecting these before z-scoring avoids making full-volume copies (z-scoring is per voxel, so results are the same)
    scan_2d_schaefer = scan_2d[brain_idx[cortex], :]
    del scan, scan_2d

    means = scan_2d_schaefer.mean(axis=1, keepdims=True)
    stds = scan_2d_schaefer.std(axis=1, keepdims=True)

    scan_2d_schaefer = (scan_2d_schaefer - means) / np.where(stds==0, 1, stds)
    scan_2d_schaefer = scan_2d_schaefer.T
    
    vol_nums = np.ones((scan_2d_schaefer.shape)[0])
    vol_nums[vols_to_skip] = 0
    
    scan_2d_schaefer_filtered = scan_2d_schaefer[np.where(vol_nums == 1)]
    
    return scan_2d_schaefer_filtered, vol_nums

def load_task_specific_data(p, task):
    # base = "/data/zachkaras"
    base = "/tank/home/zachkaras"
    participant_fmri_path = f"{base}/fmri_model_data/clean_{task}/{p}.nii.gz"
    participant_keystroke_path = f"{base}/fmri_model/analysis/fir/midprocess/{p}/{task}_new_keystrokes.pkl" # behemoth path
    vols_to_skip_path = f"{base}/fmri_model_data/vols_to_skip/{p}_{task}_vols_to_skip.pkl"
    
    # try:
    with open(vols_to_skip_path, 'rb') as f:
        vols_to_skip = pickle.load(f)
    # except:
    #     print(f"No data for participant {p}")
    #     return
        
    atlas_voxels_2d,vol_nums = load_and_reshape_fmri_data(participant_fmri_path, vols_to_skip)
    fmri_train,fmri_test,split_point = fmri_train_test_split(atlas_voxels_2d)
    keys_train,keys_test = load_keystrokes(participant_keystroke_path, split_point, vol_nums)
        
    return fmri_train, fmri_test, keys_train, keys_test, split_point 

def init_worker(fmri_paths, gpu_ids=None, worker_counter=None):
    os.sched_setaffinity(0,ALLOWED_CORES)

    # Spread workers evenly over the GPUs: worker 0 -> gpu_ids[0], worker 1 -> gpu_ids[1], ...
    if gpu_ids:
        import torch
        with worker_counter.get_lock():
            idx = worker_counter.value
            worker_counter.value += 1
        torch.cuda.set_device(gpu_ids[idx % len(gpu_ids)])

    # Memory-mapped from /dev/shm (RAM), so all workers share one copy instead of each holding their own
    for name, path in fmri_paths.items():
        FMRI[name] = np.load(path, mmap_mode='r')

def stage_fmri_arrays(arrays, participant):
    """Writes the fMRI arrays to /dev/shm once so workers can memory-map them. Returns {name: path}."""
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix=f"fir_{participant}_", dir="/dev/shm")
    paths = {}
    for name, arr in arrays.items():
        if arr is None:
            continue
        paths[name] = f"{tmpdir}/{name}.npy"
        np.save(paths[name], np.ascontiguousarray(arr, dtype=np.float32))
    return tmpdir, paths

def main():
    base = "/tank/home/zachkaras"
    participant_path = f"{base}/fmri_model_data/fir_vectors_pca_params" # behemoth path
    participants = sorted(os.listdir(participant_path))
    chunk_len = math.ceil(len(participants)/3)
    participant_lists = [participants[i:i+chunk_len] for i in range(0,len(participants), chunk_len)]
    participants = participant_lists[0] if server == 'wakka' else participant_lists[1] if server == 'behemoth' else participant_lists[2]


    num_participants = len(participants)

    for i,p in enumerate(participants):     
        print(f"Participant {p} ({i+1}/{num_participants}): Loading fMRI data")
        base_outpath = f"/tank/home/zachkaras/fmri_model_data/ridge_regression_pca_params/{p}"
        # continue    
        # if os.path.isdir(base_outpath):
        #     print(f"Participant output already exists. Skipping")
        #     continue
        
        try:
            code_fmri_train, code_fmri_test, code_keys_train, code_keys_test, code_split_point = load_task_specific_data(p, 'code')
        except:
            code_fmri_train,code_fmri_test,code_keys_test, code_split_point = None, None, None, None
            print(f"Could not find data for participant {p} on code")
        
        try:
            prose_fmri_train, prose_fmri_test, prose_keys_train, prose_keys_test, prose_split_point = load_task_specific_data(p, 'prose')
        except:
            prose_fmri_train, prose_fmri_test, prose_keys_test, prose_split_point = None, None, None, None
            print(f"Could not find date for participant {p} on prose")
            
        participant_embedding_base_path = f"{base}/fmri_model_data/fir_vectors_pca_params/{p}"
        embeddings = os.listdir(participant_embedding_base_path)
        features = [e for e in embeddings if re.search(r'features', e)]
        num_embeddings = len(features)

        base_outpath = f"/tank/home/zachkaras/fmri_model_data/ridge_regression_pca_params/{p}"
        if not os.path.isdir(base_outpath):
            os.mkdir(base_outpath)

        if using_gpu == 1:
            import torch
            gpu_ids = ([int(g) for g in args.gpus.split(',')] if args.gpus
                       else list(range(torch.cuda.device_count())))
            num_workers = WORKERS_PER_GPU * len(gpu_ids)
        else:
            gpu_ids = None
            num_workers = len(ALLOWED_CORES)
        print(f"Participant {p} ({i+1}/{num_participants}): "
            f"processing {num_embeddings} embeddings with {num_workers} workers"
            + (f" on GPUs {gpu_ids}" if gpu_ids else ""))

        # Write the fMRI data to shared memory once; workers memory-map it rather than receiving a copy per job
        shm_dir, fmri_paths = stage_fmri_arrays({'code_train': code_fmri_train, 'code_test': code_fmri_test,
                                                 'prose_train': prose_fmri_train, 'prose_test': prose_fmri_test}, p)
        del code_fmri_train, code_fmri_test, prose_fmri_train, prose_fmri_test
        gc.collect()

        import multiprocessing as mp
        worker_counter = mp.get_context("spawn").Value('i', 0)
        try:
            with ProcessPoolExecutor(max_workers=num_workers, initializer=init_worker,
                                     initargs=(fmri_paths, gpu_ids, worker_counter)) as ex:
                futures = {
                    ex.submit(
                        ridge_regression_wrapper,
                        feat, participant_embedding_base_path, p, base_outpath,
                        code_split_point, prose_split_point
                    ): feat
                    for feat in features
                }

                for ii, fut in enumerate(as_completed(futures), start=1):
                    emb = futures[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f"Error for {emb} (participant {p}): {e}")
                    if ii % 50 == 0:
                        print(f"Participant {p}: {ii}/{num_embeddings} done")
                    # break
        finally:
            import shutil
            shutil.rmtree(shm_dir, ignore_errors=True)
        # break
        

if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)
    main()
