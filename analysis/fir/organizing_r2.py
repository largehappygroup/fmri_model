import os
import re
import glob
import pickle
import numpy as np
import pandas as pd


bass_path = "/tank/home/zachkaras/fmri_model_data/ridge_regression_pca_params"
EXCLUDE = ['101', '109', '130']

participants = [p for p in os.listdir(bass_path) if p not in EXCLUDE]
look_aheads = [0, 1, 3, 5, 10]
ndelays = [0, 4, 10, 18, 28]
tasks = ['code', 'prose']
models = sorted({f.split('-')[0] for f in os.listdir(f"{bass_path}/{participants[0]}")})
example = glob.glob(f"{bass_path}/{participants[0]}/*.npz")[0]
with np.load(example) as data:
    n_vox = data['feature_correlations'].shape[0]

best_model = {
    'model' : ['codebert'],
    'look_aheads' : [0],
    'ndelays' : [28],
}

def write_pickle(obj, path):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_results_wrapper(task, models=models, look_aheads=look_aheads, ndelays=ndelays):

    def isolate_layer_num(f):
        layer = re.search(r'layer_(\d+)', f)
        return int(layer.group(1))

    results = []
    for p in participants:
        print(p)
        for m in models:
            for lh in look_aheads:
                for d in ndelays:
                    files = glob.glob(f"{bass_path}/{p}/{m}-{task}-look_ahead_by_{lh}-ndelays_{d}*")
                    files = list(sorted(files, key=lambda f: isolate_layer_num(f))) # find layer in string, isolate layer num
                    for i, file in enumerate(files):
                        with np.load(file) as data:
                            # thresholded_r2 = np.full(n_vox, np.nan)
                            # r2 = data['r2_split'][2] # r2 of features
                            # top_r2_idx = np.where(top_k_mask(r2))[0]
                            # thresholded_r2[top_r2_idx] = r2[top_r2_idx]
                            feature_correlations = data['feature_correlations']
                            results.append({
                                'participant' : p,
                                'model' : m,
                                'look_ahead': lh,
                                'ndelays' : d,
                                'relative_layer': i,
                                # 'r2_vals' : r2,
                                'feature_correlations': feature_correlations
                            })

    return pd.DataFrame(results)


def main():
    outpath = "/tank/home/zachkaras/fmri_model_data"

    # best model
    print("best model")
    code_best = load_results_wrapper('code', models=best_model['model'], look_aheads=best_model['look_aheads'], ndelays=best_model['ndelays'])
    write_pickle(code_best, f"{outpath}/code_best_model_organized_correlations.pkl")
    del code_best
    
    prose_best = load_results_wrapper('prose', models=best_model['model'], look_aheads=best_model['look_aheads'], ndelays=best_model['ndelays'])
    write_pickle(prose_best, f"{outpath}/prose_best_model_organized_correlations.pkl")
    del prose_best

    # all results
    print("all models")
    code_all = load_results_wrapper('code')
    write_pickle(code_all, f"{outpath}/code_all_models_organized_correlations.pkl")
    del code_all

    prose_all = load_results_wrapper('prose')
    write_pickle(prose_all, f"{outpath}/prose_all_models_organized_correlations.pkl")
    del prose_all


if __name__ == "__main__":
    main()