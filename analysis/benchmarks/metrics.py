from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from scipy.spatial.distance import cdist
import numpy as np
from numpy.linalg import norm
import pandas as pd
import tqdm
import matplotlib.pyplot as plt
import torch
from geomloss import SamplesLoss
import pertpy as pt
import warnings
warnings.filterwarnings("ignore", message="Explicitly requested dtype float64 requested in.*")
import os
# 1. Suppress TensorFlow/XLA warnings below error level.
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
# 2. Disable autotuning or keep it at a fixed level for JAX/XLA.
os.environ['XLA_FLAGS'] = '--xla_gpu_autotune_level=0'

def top_k_recall(x: np.ndarray, y: np.ndarray, k: int = 100) -> float:
    """
    Compute the top k recall between x and y where x is the reference and y is the prediction
    """
    x = np.argsort(np.abs(x))[::-1]
    y = np.argsort(np.abs(y))[::-1]
    
    recall = len(set(x[:k]).intersection(set(y[:k]))) / k
    return recall

def common_degs(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute the overlaped DEG fraction between x and y where x and y are boolean arrays indicating whether each gene is a DEG or not.
    """
    if x.shape != y.shape:
        raise ValueError('Input arrays must have the same shape')
    
    if np.sum(x) == 0:
        return -1
    else:
        common = np.sum(np.logical_and(x, y))/ np.sum(x)
    return common


# def _read_positive_int_env(name: str, default: int) -> int:
#     value = os.environ.get(name)
#     if value is None:
#         return default
#     try:
#         parsed = int(value)
#     except ValueError:
#         return default
#     return parsed if parsed > 0 else default


# WASSERSTEIN_NUM_SAMPLES = _read_positive_int_env(
#     "PERTURBENCH_WASSERSTEIN_SAMPLES",
#     256,
# )
# WASSERSTEIN_BATCH_SIZE = _read_positive_int_env(
#     "PERTURBENCH_WASSERSTEIN_BATCH_SIZE",
#     128,
# )


# def _to_dense_array(arr) -> np.ndarray:
#     if hasattr(arr, "toarray"):
#         arr = arr.toarray()
#     return np.asarray(arr)


# def _resample_rows(arr: np.ndarray, n_rows: int) -> np.ndarray:
#     """Return a deterministic fixed-size empirical distribution for OT."""
#     if arr.shape[0] == n_rows:
#         return arr

#     if arr.shape[0] > n_rows:
#         idx = np.linspace(0, arr.shape[0] - 1, num=n_rows, dtype=np.int64)
#         return arr[idx]

#     repeats, remainder = divmod(n_rows, arr.shape[0])
#     parts = []

#     if repeats > 0:
#         parts.append(np.repeat(arr, repeats, axis=0))

#     if remainder > 0:
#         idx = np.linspace(0, arr.shape[0] - 1, num=remainder, dtype=np.int64)
#         parts.append(arr[idx])

#     return np.concatenate(parts, axis=0)


# def _prepare_wasserstein_array(arr) -> np.ndarray:
#     arr = _to_dense_array(arr)
#     if arr.ndim != 2:
#         raise ValueError("Wasserstein distance requires a 2D array")
#     arr = np.asarray(arr, dtype=np.float32)
#     return _resample_rows(arr, WASSERSTEIN_NUM_SAMPLES)


# @lru_cache(maxsize=1)
# def _get_wasserstein_solver():
#     from ott.geometry.pointcloud import PointCloud
#     from ott.problems.linear.linear_problem import LinearProblem
#     from ott.solvers.linear.sinkhorn import Sinkhorn

#     return PointCloud, LinearProblem, Sinkhorn()


# def _compute_wasserstein_distance(x, y) -> float:
#     x = _prepare_wasserstein_array(x)
#     y = _prepare_wasserstein_array(y)

#     PointCloud, LinearProblem, solver = _get_wasserstein_solver()
#     geom = PointCloud(x, y, batch_size=WASSERSTEIN_BATCH_SIZE)
#     ot = solver(LinearProblem(geom))
#     score = float(ot.reg_ot_cost)

#     # Keep historical behaviour for failed / numerically unstable solves.
#     return 1.0 if not np.isfinite(score) else score

def compute_metric(x, y, metric):
    """Compute specified similarity/distance metric between x and y vectors"""
    if metric in ['mmd','wasserstein','sym_kldiv']:
        if x.ndim == 1 or y.ndim == 1:
            raise ValueError('MMD/Wasserstein/SymKLDivergence requires 2D arrays - check your aggregation method (must be pca or none)')
        if type(x) is not np.ndarray:
            x = x.toarray()
        if type(y) is not np.ndarray:
            y = y.toarray()

        if metric == 'mmd':
            score_fn = SamplesLoss(loss="energy", p=2)
            score = score_fn(torch.from_numpy(x).float(), torch.from_numpy(y).float()).numpy()
            score = float(score)
        elif metric == 'wasserstein':
            score_fn = pt.tools.Distance(metric="wasserstein")
            score = float(score_fn(x, y))
        elif metric == 'sym_kldiv':
            score_fn = pt.tools.Distance(metric="sym_kldiv")
            score = float(score_fn(x, y))
    
    else:
        if x.ndim == 2 or y.ndim == 2:
            raise ValueError('Metrics require 1D arrays - check your aggregation method')
        
        if metric == 'pearson':
            score = pearsonr(x, y)[0]
        elif metric == 'r2_score':
            score = r2_score(x, y)
        elif metric == 'cosine':
            score = np.dot(x, y)/(norm(x)*norm(y))
        elif metric == 'mse':
            score = np.mean(np.square(x - y))
        elif metric == 'rmse':
            score = np.sqrt(np.mean(np.square(x - y)))
        elif metric == 'mae':
            score = np.mean(np.abs(x - y))
        elif metric == 'top_k_recall':
            score = top_k_recall(x, y, k=100)
        elif metric == 'common_degs':
            # x and y are True or False for whether gene is DEG or not. We investigate for all DEG in y, how many are overlapped x
            score = common_degs(x, y)
    
    return(score)


def compare_perts(pred_aggr_dict, ref_aggr_dict, perts=None, metric='pearson', deg_mask=None):
    """Compare expression similarities between `pred` and `ref` DataFrames using the specified metric"""
    
    if perts is None:
        perts = list(set(pred_aggr_dict.keys()).intersection(ref_aggr_dict.keys()))
        if len(perts) == 0:
            raise ValueError('No perturbations in common between pred and ref')
    else:
        perts = list(perts)
    
    vectorizable_metrics = ['pearson', 'mse', 'rmse', 'mae', 'cosine', 'r2_score']
    
    if metric in vectorizable_metrics:
        try:
            # Prepare matrices
            if deg_mask is not None:
                # When using deg_mask, we collect top-k genes for each perturbation.
                # Effectively we are building (N_perts, K_genes) matrices where K is the number of DEGs.
                # Since K is constant for top-k recall or similar slicing, we can stack them.
                # We assume deg_mask[p] returns a consistent number of indices.
                
                P_list = []
                R_list = []
                
                # Pre-fetch to avoid repeated dict lookups inside loop if possible 
                # (though dict lookup is fast)
                for p in perts:
                    idxs = deg_mask[p]
                    
                    # Handle sparse vs dense
                    val_p = pred_aggr_dict[p]
                    val_r = ref_aggr_dict[p]
                    
                    if hasattr(val_p, "toarray"): val_p = val_p.toarray().flatten()
                    if hasattr(val_r, "toarray"): val_r = val_r.toarray().flatten()
                    
                    # Apply mask. Expecting 1D arrays after masking if original was 1D or flattened.
                    # If original was 2D (1, Genes), we index columns.
                    if val_p.ndim > 1:
                        p_vec = val_p[:, idxs].flatten()
                    else:
                        p_vec = val_p[idxs]
                        
                    if val_r.ndim > 1:
                        r_vec = val_r[:, idxs].flatten()
                    else:
                        r_vec = val_r[idxs]
                        
                    P_list.append(p_vec)
                    R_list.append(r_vec)
                    
                P = np.vstack(P_list)
                R = np.vstack(R_list)
            
            else:
                first_val = pred_aggr_dict[perts[0]]
                is_sparse = hasattr(first_val, "toarray")
                
                if is_sparse:
                     P = np.vstack([pred_aggr_dict[p].toarray().flatten() for p in perts])
                     R = np.vstack([ref_aggr_dict[p].toarray().flatten() for p in perts])
                else:
                     P = np.vstack([pred_aggr_dict[p] for p in perts])
                     R = np.vstack([ref_aggr_dict[p] for p in perts])
            
            if metric == 'pearson':
                # Center row-wise
                P_mean = P.mean(axis=1, keepdims=True)
                R_mean = R.mean(axis=1, keepdims=True)
                P_c = P - P_mean
                R_c = R - R_mean
                
                # Pearson = sum(x*y) / (sqrt(sum x^2) * sqrt(sum y^2))
                numer = np.sum(P_c * R_c, axis=1)
                
                # Add epsilon to avoid divide by zero if constant vector
                denom = norm(P_c, axis=1) * norm(R_c, axis=1)
                denom[denom == 0] = 1e-10 
                
                scores = numer / denom
            elif metric == 'cosine':
                numer = np.sum(P * R, axis=1)
                denom = norm(P, axis=1) * norm(R, axis=1)
                denom[denom == 0] = 1e-10
                scores = numer / denom
            elif metric == 'mse':
                scores = np.mean((P - R)**2, axis=1)
            elif metric == 'rmse':
                scores = np.sqrt(np.mean((P - R)**2, axis=1))
            elif metric == 'mae':
                scores = np.mean(np.abs(P - R), axis=1)
            elif metric == 'r2_score':
                ss_res = np.sum((R - P)**2, axis=1)
                ss_tot = np.sum((R - R.mean(axis=1, keepdims=True))**2, axis=1)
                ss_tot[ss_tot == 0] = 1e-10
                scores = 1 - ss_res / ss_tot
                
            return pd.Series(index=perts, data=scores, dtype=np.float64)
        except Exception as e:
            # Fallback to loop if vectorization fails (e.g. ragged arrays with deg_mask, or OOM)
            pass

    eval_metric = []
    for p in perts:
        pred_p = pred_aggr_dict[p]
        ref_p = ref_aggr_dict[p]
        
        if deg_mask is not None:
            if ref_p.ndim == 1:
                gene_idxs = deg_mask[p]
                ref_p = ref_p[gene_idxs]
                pred_p = pred_p[gene_idxs]
            else:
                gene_idxs = deg_mask[p]
                ref_p = ref_p[:,gene_idxs]
                pred_p = pred_p[:,gene_idxs]
        
        eval_metric.append(
            compute_metric(pred_p, ref_p, metric)
        )
    
    eval_scores = pd.Series(index=perts, data=eval_metric, dtype=np.float64)
    return(eval_scores)


def pairwise_metric_helper(
    aggr_dict1, 
    aggr_dict2=None,
    perts=None,
    metric='rmse', 
    verbose=False,
):
    if aggr_dict2 is None:
        aggr_dict2 = aggr_dict1
    
    if perts is not None:
        perts_unique1 = perts
        perts_unique2 = perts
    else:
        perts_unique1 = list(aggr_dict1.keys())
        perts_unique2 = list(aggr_dict2.keys())
        
    vectorizable_metrics = ['pearson', 'mse', 'rmse', 'mae', 'cosine', 'r2_score']
    
    if metric in vectorizable_metrics:
        try:
            # Check for sparsity
            p1_0 = aggr_dict1[perts_unique1[0]]
            is_sparse1 = hasattr(p1_0, "toarray")
            
            p2_0 = aggr_dict2[perts_unique2[0]]
            is_sparse2 = hasattr(p2_0, "toarray")
            
            if is_sparse1:
                 P1 = np.vstack([aggr_dict1[p].toarray().flatten() for p in perts_unique1])
            else:
                 P1 = np.vstack([aggr_dict1[p] for p in perts_unique1])
                 
            if is_sparse2:
                 P2 = np.vstack([aggr_dict2[p].toarray().flatten() for p in perts_unique2])
            else:
                 P2 = np.vstack([aggr_dict2[p] for p in perts_unique2])
            
            n_features = P1.shape[1]
            
            if metric == 'pearson':
                # cdist with correlation returns 1 - r
                dists = cdist(P1, P2, metric='correlation')
                mat_data = 1 - dists
            elif metric == 'cosine':
                # cdist with cosine returns 1 - cos
                dists = cdist(P1, P2, metric='cosine')
                mat_data = 1 - dists
            elif metric == 'mse':
                dists = cdist(P1, P2, metric='sqeuclidean')
                mat_data = dists / n_features
            elif metric == 'rmse':
                dists = cdist(P1, P2, metric='sqeuclidean')
                mat_data = np.sqrt(dists / n_features)
            elif metric == 'mae':
                dists = cdist(P1, P2, metric='cityblock')
                mat_data = dists / n_features
            elif metric == 'r2_score':
                # MSE matrix (N, M)
                mse_mat = cdist(P1, P2, metric='sqeuclidean') / n_features
                
                # Variance of P2 rows
                var_p2 = np.var(P2, axis=1) # (M,)
                
                # Avoid division by zero
                var_p2[var_p2 == 0] = np.inf 
                
                # Broadcast division: (N, M) / (1, M)
                mat_data = 1 - (mse_mat / var_p2.reshape(1, -1))

            return pd.DataFrame(mat_data, index=perts_unique1, columns=perts_unique2)
            
        except Exception:
            pass # Fallback
    
    mat = pd.DataFrame(0.0, index=perts_unique1, columns=perts_unique2)
    for p1 in tqdm.tqdm(perts_unique1, disable=not verbose):
        for p2 in perts_unique2:
            m = compute_metric(
                aggr_dict1[p1],
                aggr_dict2[p2],
                metric=metric,
            )
            mat.at[p1,p2] = m
    
    return(mat)


def rank_helper(pred_ref_mat, metric_type):
    # Optimized vectorized implementation
    mat_np = pred_ref_mat.values
    n, m = mat_np.shape
    
    # Add tiny noise to break ties randomly, similar to original sample(frac=1.0)
    # Using a small standard deviation relative to data scale? 
    # Or just very small number. 1e-10 is safe for floats.
    noise = np.random.uniform(low=-1e-10, high=1e-10, size=mat_np.shape)
    
    if metric_type == 'distance':
        # Lower variance/distance is better (rank 0).
        # We want rank 0 to be the smallest value.
        # argsort gives indices of sorted elements.
        # argsort().argsort() gives the rank of each element in the sorted list.
        ranks_matrix = np.argsort(np.argsort(mat_np + noise, axis=0), axis=0)
    
    elif metric_type == 'similarity':
        # Higher score is better (rank 0).
        # We sort descending.
        ranks_matrix = np.argsort(np.argsort(-(mat_np + noise), axis=0), axis=0)
        
    else:
        raise ValueError('Invalid metric_type, should be either distance or similarity')

    # The original code looks for 'p' in the index.
    # pred_ref_mat: rows=Model Perts, cols=Ref Perts.
    # For column 'p' (Ref Pert), we look for the rank of Row 'p' (Model Pert).
    # Since pairwise_metric_helper creates square matrices with same index/columns order
    # (when called from evaluate_pairwise with perts_common),
    # we can simply take the diagonal.
    
    # Identify row indices corresponding to column names
    # In case they are not aligned (though usually they are)
    if not np.array_equal(pred_ref_mat.index, pred_ref_mat.columns):
        # Fallback to slower method or smarter indexing
        # Create a map from row name to row index
        row_map = {name: i for i, name in enumerate(pred_ref_mat.index)}
        
        rel_ranks = []
        for col_name in pred_ref_mat.columns:
            if col_name in row_map:
                row_idx = row_map[col_name]
                col_idx = pred_ref_mat.columns.get_loc(col_name)
                # Rank of this element
                r = ranks_matrix[row_idx, col_idx]
                rel_ranks.append(r)
            else:
                rel_ranks.append(np.nan) # Should not happen in standard flow
        
        result_ranks = np.array(rel_ranks)
    else:
        result_ranks = np.diag(ranks_matrix)

    # Normalize
    # Handle case where len is 1 (avoid div by zero)
    if n > 1:
        norm_ranks = result_ranks / (n - 1)
    else:
        norm_ranks = np.zeros_like(result_ranks, dtype=float)
        
    return pd.Series(norm_ranks, index=pred_ref_mat.columns)


def deg_pairwise_jaccard_similarity_helper(
    eval,  # an Evaluation objective
    model_name: str,
    k: int = 50,
    visualize_heatmaps: bool = False,
) -> np.array:

    # only works when aggr=scores and metrics=top_k_recall
    pred = np.argsort(eval.aggr['scores'][model_name].X, axis=-1)[:, ::-1][:, :k]
    truth = np.argsort(eval.aggr['scores']['ref'].X, axis=-1)[:, ::-1][:, :k]

    gene_names = eval.aggr['scores']['ref'].var_names
    obs_names = eval.aggr['scores']['ref'].obs_names
    deg_recalled_list = [set(gene_names[indices_pred]).intersection(gene_names[indices_truth])
           for indices_pred, indices_truth in zip(pred, truth)]
    deg_recalled_pd = pd.DataFrame.from_dict({name: pd.Series(list(li)) for name, li in zip(obs_names, deg_recalled_list)})
    deg_recalled_pd = deg_recalled_pd.T

    pairwise_jaccard_similarity = np.zeros((len(deg_recalled_pd), len(deg_recalled_pd)), dtype=np.float32)
    pairwise_jaccard_similarity.fill(np.NaN)

    for i in range(len(deg_recalled_pd)):
        for j in range(i + 1, len(deg_recalled_pd)):
            pert_i = deg_recalled_pd.iloc[i][~pd.isna(deg_recalled_pd.iloc[i])].values
            pert_j = deg_recalled_pd.iloc[j][~pd.isna(deg_recalled_pd.iloc[j])].values
            pert_intersection = set(pert_i).intersection(pert_j)
            pert_union = set(pert_i).union(pert_j)
            if len(pert_union) > 0:
                pairwise_jaccard_similarity[i][j] = len(pert_intersection) / len(pert_union)

    if not visualize_heatmaps:
        return deg_recalled_pd, pairwise_jaccard_similarity
    else:
        f, ax = plt.subplots()
        f.set_figheight(80)
        f.set_figwidth(80)
        im = ax.imshow(pairwise_jaccard_similarity, vmin=0, vmax=1)
        cbar = ax.figure.colorbar(im, ax=ax, shrink=0.5)
        cbar.ax.tick_params(labelsize=18)
        # Show all ticks and label them with the respective list entries
        ax.set_xticks(range(len(deg_recalled_pd)), labels=deg_recalled_pd.index, rotation=45, va='bottom',
                      ha='left')
        ax.set_yticks(range(len(deg_recalled_pd)), ha="left", labels=deg_recalled_pd.index)
        ax.yaxis.tick_right()
        ax.xaxis.tick_top()
        ax.grid(visible=False, which='major')

        return deg_recalled_pd, pairwise_jaccard_similarity, f
