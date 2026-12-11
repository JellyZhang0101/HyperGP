"""Training entry point for the HyperGP multimodal phenotype workflow. Configure paths and experiment flags below, then run from the repository root. Each target and modality combination is fitted separately; preprocessing and target scaling are learned within training folds. Saved artifacts include the selected fold weights and the matching fitted transformations.
"""

import os
import time
import copy
import random
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from utils.load_data import load_phenotype, load_snp, load_metabol, load_spectral, align_modalities
from utils.Datasets import create_dataloaders_by_index
from utils.EarlyStopping import EarlyStopping
from utils.preprocess import merge_preprocess_config
from utils.shap import compute_fold_shap_values, save_combined_shap_csv
from models.Transformer import TransformerModel

# ============================== Dataset configuration ==============================
# Dataset to run: choose "rice490" or "maize342".
DATASET_NAME = "maize342"

DATASET_CONFIGS = {
    "rice490": {
        "phenotypes": [
            "Heading_date", "Plant_height", "Yield", "Grain_length", "Grain_width", "Grain_weight",
            "Grain_thickness", "Spikelet_length", "Num_panicles", "Num_effective_panicles",
        ],

        "phenos_path": "data/phenos.csv",
        "snp_path": "data/490_SNPs/regulatory_8000.csv",
        "metab_path": "data/metabAndPhelo.xlsx",
        "spectral_path": "data/490_Hyperspectral indices.xlsx",
    },
    "maize342": {
        "phenotypes": [
            "Plantheight", "Earheight", "Earleafwidth", "Earleaflength", "Tasselmainaxislength", "Tasselbranchnumber",
            "Leafnumberaboveear", "Earlength", "Eardiameter", "Cobdiameter", "Kernernumberperrow", "100grainweight",
            "cobweight", "Kernelwidth", "Silkingtime", "Pollenshed", "Headingdate",
        ],
        "phenos_path": "data/maize/phenos342.csv",
        "snp_path": "data/maize/SNP_filters/SNPs/10000_snps/pca_10000.csv",
        "metab_path": "data/maize/meta342.xlsx",
        "spectral_path": "data/maize/Hyper342.xlsx",
    },
}

DATASET = DATASET_CONFIGS[DATASET_NAME]
PHENOTYPES = DATASET["phenotypes"]
PHENOS_PATH = DATASET["phenos_path"]
SNP_PATH = DATASET["snp_path"]
METAB_PATH = DATASET["metab_path"]
SPECTRAL_PATH = DATASET["spectral_path"]
SNP_FILE_ABS_PATH = str(Path(SNP_PATH).resolve())

MODALITY_COMBINATIONS = [["snp"], ["metab"], ["spectral"],
                         ["snp", "metab"], ["snp", "spectral"], ["metab", "spectral"],
                         ["snp", "metab", "spectral"], ]

# ============================== Training hyperparameters ==============================
# Maximum epochs per fold; early stopping can terminate a fold sooner.
EPOCHS = 100
# Batch size; lower to 16 for limited GPU memory, or consider 64 when memory permits.
BATCH_SIZE = 32
# Early-stopping patience: consecutive epochs without lower validation loss.
EARLY_STOP_PATIENCE = 10
# Initial Adam learning rate used by the current training configuration.
LEARNING_RATE = 0.001
# ReduceLROnPlateau patience: validation-loss stagnation before reducing the learning rate.
SCHEDULER_PATIENCE = 5
# Learning-rate multiplier on a scheduler reduction; 0.5 halves the rate.
SCHEDULER_FACTOR = 0.5
# Number of cross-validation folds; the current setting is tenfold CV.
KFOLD_SPLITS = 10
# Requested CUDA device; main() falls back to CPU when CUDA is unavailable.
DEVICE_ID = "cuda:0"

ENABLE_SHAP = True
SHAP_BACKGROUND_SIZE = 64
SHAP_SNP_BEESWARM_TOP_N = 50
# Number of modality-local top metabolic features exported for beeswarm plots; zero disables it.
SHAP_METAB_BEESWARM_TOP_N = 30
ENABLE_MODALITY_WEIGHTS = True
SAVE_CV_SCATTER = True
SAVE_PREPROCESS_REPORTS = True
SAVE_MODELS = True

MODALITY_ORDER = ["snp", "metab", "spectral"]

# ============================== Preprocessing configuration ==============================
# Metabolic preprocessing combines filtering, clipping, log transformation and robust scaling.
# missing_rate_threshold: discard features exceeding training-fold missingness.
# winsorize / winsor_limits: clip extremes at training-derived quantile limits.
# log_transform: apply a training-fitted shift followed by log1p.
# impute_strategy: use feature-wise training medians to fill missing observations.
# scaler: robust scaling uses the training median and interquartile range.
PREPROCESS_CONFIG = merge_preprocess_config({
    "metab": {
        "missing_rate_threshold": 0.40,
        "winsorize": True,
        "winsor_limits": (0.01, 0.99),
        "log_transform": True,
        "log_mode": "auto_shift_log1p",
        "impute_strategy": "median",
        "scaler": "robust",
    },
    # Spectral preprocessing uses the D_smooth_off_mlp configuration.
    # smooth=False: do not smooth the supplied table of spectral features globally.
    # reduction="none": preserve retained spectral feature identities rather than PCA scores.
    # n_components is used only when reduction="pca".
    "spectral": {
        "missing_rate_threshold": 0.30,
        "smooth": False,
        "sg_window": 7,
        "sg_polyorder": 2,
        "derivative_order": 0,
        "scaler": "standard",
        "reduction": "none",
        "n_components": 128,
    },
})

ENCODER_TYPES = {
    "snp": "mlp",
    "metab": "feature_dropout_mlp",
    "spectral": "mlp",
}

USE_TRANSFORMER = True
FUSION_CONFIG = {
    "fusion_type": "prediction_moe",
    "moe_hidden": 128,
    "moe_dropout": 0.10,
    "moe_temperature": 0.70,
}

# Gate-entropy coefficient; a positive minimized term favors less uniform weights.
ENTROPY_LAMBDA = 0.0005
# Auxiliary expert-loss coefficient; supervise every expert against the same target.
AUX_LOSS_LAMBDA = 0.20
# Optional ablation-alignment coefficient; zero disables alignment to masking sensitivity.
ABLATION_ALIGN_LAMBDA = 0.0
# Soft-target temperature for masking sensitivity; used only when alignment is enabled.
ABLATION_ALIGN_TEMPERATURE = 0.10


def set_seed(seed=42):
    """Implementation notes
    --------------------
    Seed Python, NumPy and PyTorch random generators before creating folds and models. CUDA generators are seeded when available; deterministic cuDNN is requested, but complete cross-platform reproducibility is not guaranteed.
    
    Parameter notes
    ---------------
    seed: Random seed controlling the random-number generator used here.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def pred_vec(pred):
    """Implementation notes
    --------------------
    Normalize scalar or single-output predictions to a one-dimensional batch vector. Preserve a length-one batch instead of returning a zero-dimensional tensor, so losses and concatenation remain well-defined.
    """
    if pred.dim() > 1 and pred.shape[1] == 1:
        pred = pred.squeeze(1)
    else:
        pred = pred.squeeze()
    if pred.dim() == 0:
        pred = pred.unsqueeze(0)
    return pred


def gate_entropy(w):
    """Implementation notes
    --------------------
    Compute the batch mean of categorical entropy over competitive modality weights. Return zero for a missing or single-modality gate. The small logarithm offset prevents log(0); this quantity remains differentiable for multi-modality weights.
    """
    if w is None or w.shape[1] <= 1:
        device = w.device if w is not None else "cpu"
        return torch.tensor(0.0, device=device)
    return -(w * torch.log(w + 1e-8)).sum(dim=1).mean()


def ablation_target_weights(model, x, pred_full):
    """Implementation notes
    --------------------
    Build optional soft gate targets from absolute prediction changes after zeroing each contiguous modality block. Temporarily evaluate without gradients, restore the previous training flag, and normalize sensitivities using the configured temperature. This is a training heuristic, not a causal intervention.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
    """
    if len(model.modality_order) <= 1:
        return None
    was_training = model.training
    model.eval()
    out = []
    start = 0
    with torch.no_grad():
        for m in model.modality_order:
            d = model.input_dims[m]
            xm = x.clone()
            xm[:, start:start + d] = 0.0
            start += d
            out.append(torch.abs(pred_vec(pred_full.detach()) - pred_vec(model(xm))))
    if was_training:
        model.train()
    return torch.softmax(torch.stack(out, dim=1) / ABLATION_ALIGN_TEMPERATURE, dim=1)


def calc_loss(model, x, y, loss_fn):
    """Implementation notes
    --------------------
    Evaluate the fused prediction and expert diagnostics, then combine phenotype MSE, positive gate-entropy regularization, auxiliary expert MSE and optional KL alignment. A positive entropy coefficient in a minimized loss favors more concentrated gates. Return the differentiable total and detached scalar diagnostics.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
    """
    pred, info = model(x, return_weights=True)
    p = pred_vec(pred)
    y = y.view(-1)
    mse = loss_fn(p, y)
    w = info.get("combined_weights")
    ent = gate_entropy(w)
    ep = info.get("expert_predictions")
    aux = loss_fn(ep, y.unsqueeze(1).expand_as(ep)) if ep is not None else torch.tensor(0.0, device=x.device)
    if ABLATION_ALIGN_LAMBDA > 0 and w is not None and w.shape[1] > 1:
        tw = ablation_target_weights(model, x, p)
        align = F.kl_div(torch.log(w + 1e-8), tw, reduction="batchmean") if tw is not None else torch.tensor(0.0,
                                                                                                             device=x.device)
    else:
        align = torch.tensor(0.0, device=x.device)
    # The fused MSE supervises the final prediction; auxiliary MSE also trains each
    # expert. Gate entropy is added with a positive sign, not subtracted.
    loss = mse + ENTROPY_LAMBDA * ent + AUX_LOSS_LAMBDA * aux + ABLATION_ALIGN_LAMBDA * align
    parts = {"mse": float(mse.detach().cpu()), "entropy": float(ent.detach().cpu()), "aux": float(aux.detach().cpu()),
             "align": float(align.detach().cpu())}
    return loss, parts


def train_model(model, train_loader, val_loader, device):
    """Implementation notes
    --------------------
    Train one cross-validation fold using Adam. Validation MSE drives learning-rate scheduling and early stopping, while validation Pearson correlation selects the returned deep-copied snapshot. The same validation fold serves these purposes; no independent inner holdout is created here.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    train_loader: Training data loader; tensors and model must be on compatible devices.
    val_loader: Validation loader used for evaluation, scheduling and checkpoint selection.
    device: PyTorch device used for tensor/model placement.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=SCHEDULER_FACTOR,
                                                           patience=SCHEDULER_PATIENCE, verbose=True)
    loss_fn = torch.nn.MSELoss()
    stopper = EarlyStopping(patience=EARLY_STOP_PATIENCE)
    best_model = copy.deepcopy(model)
    best_pearson = -1e18
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        meters = {"mse": 0.0, "entropy": 0.0, "aux": 0.0, "align": 0.0}
        for x, y in train_loader:
            optimizer.zero_grad()
            loss, parts = calc_loss(model, x, y, loss_fn)
            loss.backward()
            optimizer.step()
            total += loss.item()
            for k in meters:
                meters[k] += parts[k]
        model.eval()
        val_loss = 0.0
        ps, ys = [], []
        with torch.no_grad():
            for x, y in val_loader:
                p = pred_vec(model(x))
                val_loss += loss_fn(p, y.view(-1)).item()
                ps.append(p.detach().cpu().numpy())
                ys.append(y.view(-1).detach().cpu().numpy())
        total /= max(len(train_loader), 1)
        val_loss /= max(len(val_loader), 1)
        ps = np.concatenate(ps)
        ys = np.concatenate(ys)
        pearson, pval = pearsonr(ys, ps)
        r2 = r2_score(ys, ps)
        if pearson > best_pearson:
            best_pearson = pearson
            best_model = copy.deepcopy(model)
        # Loss-based scheduling/stopping and Pearson-based snapshot selection are
        # deliberately separate: the returned model is the Pearson-best snapshot.
        scheduler.step(val_loss)
        print(
            f"Epoch {epoch + 1}/{EPOCHS} Train={total:.4f} MSE={meters['mse'] / max(len(train_loader), 1):.4f} Aux={meters['aux'] / max(len(train_loader), 1):.4f} Ent={meters['entropy'] / max(len(train_loader), 1):.4f} Val={val_loss:.4f} Pearson={pearson:.4f} R2={r2:.4f} p={pval:.4e}")
        if stopper.step(val_loss, model):
            print("Early stopping triggered.")
            break
    return best_model


def evaluate(model, loader, sample_ids, true_values, scaler, fold, save_dir):
    """Implementation notes
    --------------------
    Run inference without gradients, inverse-transform predictions to original phenotype units, compute R-squared and Pearson statistics, and export sample-level validation predictions. Loader order must match sample_ids and true_values.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    loader: Data loader whose deterministic evaluation order must match supplied identifiers.
    sample_ids: Accession identifiers in the same order as the associated data rows or loader.
    true_values: Observed phenotype values aligned with prediction records.
    scaler: Fitted target scaler used to restore predictions to original phenotype units.
    fold: Fold identifier used in diagnostic records and output filenames.
    """
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds.append(pred_vec(model(x)).detach().cpu())
    preds = torch.cat(preds).numpy()
    preds = scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
    true_values = np.asarray(true_values).flatten()
    r2 = r2_score(true_values, preds)
    pearson, pval = pearsonr(true_values, preds)
    os.makedirs(save_dir, exist_ok=True)
    pd.DataFrame({"Sample": sample_ids, "True": true_values, "Pred": preds}).to_csv(
        os.path.join(save_dir, f"fold{fold}_preds.csv"), index=False)
    return r2, pearson, pval, preds


def collect_weights(model, loader, sample_ids, true_values, scaler, trait, modality_str, fold):
    """Implementation notes
    --------------------
    Collect sample-level gate weights, expert outputs and gate diagnostics in validation-loader order. Keep the target scaler available for interpretation in original phenotype units; these weights describe contextual prediction branches rather than causal modality effects.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    loader: Data loader whose deterministic evaluation order must match supplied identifiers.
    sample_ids: Accession identifiers in the same order as the associated data rows or loader.
    true_values: Observed phenotype values aligned with prediction records.
    scaler: Fitted target scaler used to restore predictions to original phenotype units.
    trait: Target phenotype label used to select data and organize outputs.
    modality_str: Filesystem/table label identifying the current modality configuration.
    fold: Fold identifier used in diagnostic records and output filenames.
    """
    model.eval()
    sample_ids = np.asarray(sample_ids)
    true_values = np.asarray(true_values)
    preds, attn, gate, combined, experts, entropy, max_w, max_i = [], [], [], [], [], [], [], []
    modalities = None
    with torch.no_grad():
        for x, _ in loader:
            out, info = model(x, return_weights=True)
            preds.append(pred_vec(out).detach().cpu().numpy())
            attn.append(info["attention_weights"].detach().cpu().numpy())
            gate.append(info["gate_values"].detach().cpu().numpy())
            combined.append(info["combined_weights"].detach().cpu().numpy())
            experts.append(info["expert_predictions"].detach().cpu().numpy())
            entropy.append(info["gate_entropy"].detach().cpu().numpy())
            max_w.append(info["max_weight"].detach().cpu().numpy())
            max_i.append(info["max_modality_index"].detach().cpu().numpy())
            modalities = info["modalities"]
    preds = np.concatenate(preds)
    attn = np.concatenate(attn)
    gate = np.concatenate(gate)
    combined = np.concatenate(combined)
    experts = np.concatenate(experts)
    entropy = np.concatenate(entropy)
    max_w = np.concatenate(max_w)
    max_i = np.concatenate(max_i)
    preds = scaler.inverse_transform(preds.reshape(-1, 1)).flatten()
    experts = scaler.inverse_transform(experts.reshape(-1, 1)).reshape(experts.shape)
    rows = []
    for i in range(len(sample_ids)):
        mi = int(max_i[i]) if int(max_i[i]) >= 0 else -1
        mm = modalities[mi] if 0 <= mi < len(modalities) else ""
        for j, m in enumerate(modalities):
            rows.append({
                "Sample": sample_ids[i], "Fold": fold, "Trait": trait, "Modality_Combination": modality_str,
                "Modality": m, "True": true_values[i], "Pred": preds[i],
                "Attention_Weight": float(attn[i, j]), "Gate_Value": float(gate[i, j]),
                "Combined_Weight": float(combined[i, j]),
                "Expert_Prediction": float(experts[i, j]), "Gate_Entropy": float(entropy[i]),
                "Max_Weight": float(max_w[i]), "Max_Modality": mm,
            })
    return pd.DataFrame(rows)


def summarize_weights(df):
    """Implementation notes
    --------------------
    Aggregate sample-level weight records into modality summaries. Group identifiers distinguish traits, folds and input configurations so outputs can be combined without mixing prediction tasks.
    """
    summary = df.groupby(["Trait", "Modality_Combination", "Modality"], as_index=False).agg(
        N_Samples=("Sample", "count"),
        Mean_Attention=("Attention_Weight", "mean"), Std_Attention=("Attention_Weight", "std"),
        Mean_Gate=("Gate_Value", "mean"), Std_Gate=("Gate_Value", "std"),
        Mean_Combined_Weight=("Combined_Weight", "mean"), Std_Combined_Weight=("Combined_Weight", "std"),
        Median_Combined_Weight=("Combined_Weight", "median"), Min_Combined_Weight=("Combined_Weight", "min"),
        Max_Combined_Weight=("Combined_Weight", "max"),
        Mean_Expert_Prediction=("Expert_Prediction", "mean"), Std_Expert_Prediction=("Expert_Prediction", "std"),
        Mean_Gate_Entropy=("Gate_Entropy", "mean"), Std_Gate_Entropy=("Gate_Entropy", "std"),
        Mean_Max_Weight=("Max_Weight", "mean"), Std_Max_Weight=("Max_Weight", "std"),
        Mean_True=("True", "mean"), Mean_Pred=("Pred", "mean"),
    )
    diag = df.drop_duplicates(["Sample", "Fold", "Trait", "Modality_Combination"]).groupby(
        ["Trait", "Modality_Combination"], as_index=False).agg(
        Trait_Mean_Gate_Entropy=("Gate_Entropy", "mean"), Trait_Std_Gate_Entropy=("Gate_Entropy", "std"),
        Trait_Mean_Max_Weight=("Max_Weight", "mean"), Trait_Std_Max_Weight=("Max_Weight", "std"),
    )
    summary = summary.merge(diag, on=["Trait", "Modality_Combination"], how="left")
    order = {m: i for i, m in enumerate(MODALITY_ORDER)}
    summary["Modality_Order"] = summary["Modality"].map(order).fillna(999).astype(int)
    return summary.sort_values(["Trait", "Modality_Order"]).reset_index(drop=True)


def expert_performance(weight_df):
    """Implementation notes
    --------------------
    Summarize standalone expert predictions against the observed target. Expert inputs have already undergone cross-modal interaction and are not equivalent to separately trained single-modality baselines.
    """
    rows = []
    for (trait, combo, modality), g in weight_df.groupby(["Trait", "Modality_Combination", "Modality"]):
        pearson, pval = pearsonr(g["True"].values, g["Expert_Prediction"].values)
        rows.append({
            "Trait": trait, "Modality_Combination": combo, "Modality": modality,
            "Expert_Pearson": float(pearson), "Expert_Pvalue": float(pval),
            "Expert_R2": float(r2_score(g["True"].values, g["Expert_Prediction"].values)),
            "Mean_Combined_Weight": float(g["Combined_Weight"].mean()),
            "Mean_Gate_Entropy": float(g["Gate_Entropy"].mean()), "Mean_Max_Weight": float(g["Max_Weight"].mean()),
        })
    return pd.DataFrame(rows)


def save_weight_outputs(weight_dfs, exp_dir, trait, modality_str):
    """Implementation notes
    --------------------
    Combine fold-wise diagnostic records for one trait/configuration and write per-sample, summary and expert-performance tables. Returned records support later cross-trait exports.
    
    Parameter notes
    ---------------
    trait: Target phenotype label used to select data and organize outputs.
    modality_str: Filesystem/table label identifying the current modality configuration.
    """
    out_dir = os.path.join(exp_dir, "modality_weights")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.concat(weight_dfs, axis=0, ignore_index=True)
    df.to_csv(os.path.join(out_dir, f"{trait}_modality_weights_{modality_str}.csv"), index=False, encoding="utf-8-sig")
    summary = summarize_weights(df)
    summary.to_csv(os.path.join(out_dir, f"{trait}_modality_weights_{modality_str}_summary.csv"), index=False,
                   encoding="utf-8-sig")
    diag = df.drop_duplicates(["Sample", "Fold", "Trait", "Modality_Combination"])[
        ["Sample", "Fold", "Trait", "Modality_Combination", "Pred", "True", "Gate_Entropy", "Max_Weight",
         "Max_Modality"]]
    diag.to_csv(os.path.join(out_dir, f"{trait}_moe_gate_diagnostics_{modality_str}.csv"), index=False,
                encoding="utf-8-sig")
    ep = expert_performance(df)
    ep.to_csv(os.path.join(out_dir, f"{trait}_expert_prediction_performance_{modality_str}.csv"), index=False,
              encoding="utf-8-sig")
    merged = summary.merge(ep, on=["Trait", "Modality_Combination", "Modality"], how="left")
    return merged.to_dict(orient="records")


def save_all_weight_tables(model_dir, modality_str, records):
    """Implementation notes
    --------------------
    Export cross-trait gate and expert tables for one input configuration. Preserve modality identifiers in the exported matrices so plotting code can recover column meaning.
    
    Parameter notes
    ---------------
    modality_str: Filesystem/table label identifying the current modality configuration.
    """
    if not records:
        return
    out_dir = os.path.join(model_dir, modality_str, "modality_weights")
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(records)
    df["Trait_Order"] = df["Trait"].apply(lambda x: PHENOTYPES.index(x) if x in PHENOTYPES else 999)
    order = {m: i for i, m in enumerate(MODALITY_ORDER)}
    df["Modality_Order"] = df["Modality"].map(order).fillna(999).astype(int)
    df = df.sort_values(["Trait_Order", "Modality_Order"]).reset_index(drop=True)
    df.to_csv(os.path.join(out_dir, "modality_weights_summary_all_traits.csv"), index=False, encoding="utf-8-sig")
    diag_cols = ["Trait", "Modality_Combination", "Trait_Mean_Gate_Entropy", "Trait_Std_Gate_Entropy",
                 "Trait_Mean_Max_Weight", "Trait_Std_Max_Weight"]
    df[[c for c in diag_cols if c in df.columns]].drop_duplicates().to_csv(
        os.path.join(out_dir, "moe_gate_diagnostics_all_traits.csv"), index=False, encoding="utf-8-sig")
    metrics = {
        "Mean_Combined_Weight": "modality_combined_weight_matrix_all_traits.csv",
        "Mean_Attention": "modality_attention_weight_matrix_all_traits.csv",
        "Mean_Gate": "modality_gate_value_matrix_all_traits.csv",
        "Mean_Expert_Prediction": "modality_expert_prediction_matrix_all_traits.csv",
        "Expert_Pearson": "expert_pearson_matrix_all_traits.csv",
        "Expert_R2": "expert_r2_matrix_all_traits.csv",
        "Trait_Mean_Gate_Entropy": "moe_gate_entropy_matrix_all_traits.csv",
        "Trait_Mean_Max_Weight": "moe_max_weight_matrix_all_traits.csv",
    }
    for metric, name in metrics.items():
        if metric not in df.columns:
            continue
        mat = df.pivot_table(index="Trait", columns="Modality", values=metric, aggfunc="mean").reindex(index=PHENOTYPES)
        cols = [m for m in MODALITY_ORDER if m in mat.columns]
        mat[cols].to_csv(os.path.join(out_dir, name), encoding="utf-8-sig")


def save_scatter(true_values, preds, mean_r2, std_r2, mean_p, std_p, trait, exp_dir):
    """Implementation notes
    --------------------
    Write an observed-versus-predicted cross-validation scatter plot with summary metrics. The supplied predictions are already restored to original phenotype units; plotting does not refit or select a model.
    
    Parameter notes
    ---------------
    true_values: Observed phenotype values aligned with prediction records.
    trait: Target phenotype label used to select data and organize outputs.
    """
    if not SAVE_CV_SCATTER:
        return
    plt.figure(figsize=(6, 6))
    plt.scatter(true_values, preds, alpha=0.6)
    plt.xlabel("True")
    plt.ylabel("Predicted")
    plt.title(f"{KFOLD_SPLITS}-Fold CV ({trait})")
    lo = min(min(true_values), min(preds))
    hi = max(max(true_values), max(preds))
    plt.plot([lo, hi], [lo, hi], "r--")
    plt.text(0.05, 0.95, f"R2={mean_r2:.3f}±{std_r2:.3f}\nPearson={mean_p:.3f}±{std_p:.3f}",
             transform=plt.gca().transAxes, va="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    plt.tight_layout()
    plt.savefig(os.path.join(exp_dir, "cv_scatter.png"), dpi=300)
    plt.close()


def save_best_model_artifacts(
        model,
        preprocessor,
        y_scaler,
        input_dims,
        input_modalities,
        trait,
        modality_str,
        fold,
        fold_pearson,
        fold_r2,
        exp_dir,
        train_idx,
        val_idx,
        sample_ids,
):
    """Implementation notes
    --------------------
    Serialize the selected fold model, its fitted input preprocessor and its target scaler using fixed output filenames. The caller decides whether the fold improves validation Pearson correlation. CPU state tensors support loading on another device. This is not a refit on the entire population.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    preprocessor: Fitted fold-specific transformation container; reused rather than independently refitted.
    y_scaler: Target StandardScaler fitted on the selected training fold.
    input_dims: Mapping from modality name to its retained feature count.
    input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
    trait: Target phenotype label used to select data and organize outputs.
    modality_str: Filesystem/table label identifying the current modality configuration.
    fold: Fold identifier used in diagnostic records and output filenames.
    train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
    val_idx: Integer row positions held out for validation and attribution in this fold.
    sample_ids: Accession identifiers in the same order as the associated data rows or loader.
    """
    save_dir = os.path.join(exp_dir, "saved_model")
    os.makedirs(save_dir, exist_ok=True)

    checkpoint_path = os.path.join(save_dir, "best_model.pt")
    preprocessor_path = os.path.join(save_dir, "best_preprocessor.joblib")
    y_scaler_path = os.path.join(save_dir, "best_y_scaler.joblib")

    # Serialize detached CPU tensors for portability across CPU/GPU configurations.
    cpu_state_dict = {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
    }

    checkpoint = {
        "format_version": 1,
        "dataset_name": DATASET_NAME,
        "trait": trait,
        "modality_str": modality_str,
        "input_modalities": list(input_modalities),
        "fold": int(fold),
        "selection_metric": "fold_validation_pearson",
        "fold_pearson": float(fold_pearson),
        "fold_r2": float(fold_r2),
        "input_dims": dict(input_dims),
        "encoder_types": copy.deepcopy(ENCODER_TYPES),
        "use_transformer": bool(USE_TRANSFORMER),
        "fusion_config": copy.deepcopy(FUSION_CONFIG),
        "preprocess_config": copy.deepcopy(PREPROCESS_CONFIG),
        "model_state_dict": cpu_state_dict,
        "feature_names_by_modality": preprocessor.get_feature_names_by_modality(),
        "train_indices": np.asarray(train_idx, dtype=np.int64),
        "val_indices": np.asarray(val_idx, dtype=np.int64),
        "train_sample_ids": np.asarray(sample_ids)[train_idx].astype(str),
        "val_sample_ids": np.asarray(sample_ids)[val_idx].astype(str),
        "y_scaler_mean": np.asarray(y_scaler.mean_, dtype=np.float64),
        "y_scaler_scale": np.asarray(y_scaler.scale_, dtype=np.float64),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "torch_version": torch.__version__,
    }
    # Weights alone are insufficient for inference: callers also need identical
    # input feature order, the fitted input transforms and the fitted target scaler.
    torch.save(checkpoint, checkpoint_path)
    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(y_scaler, y_scaler_path)

    print(
        f"[MODEL] Best updated: fold={fold}, Pearson={fold_pearson:.4f}, "
        f"R2={fold_r2:.4f} -> {checkpoint_path}"
    )
    return checkpoint_path


def run_experiment(input_modalities, trait, model_dir, shap_root, device):
    """Implementation notes
    --------------------
    Execute one phenotype and modality configuration: load and align accessions, create tenfold splits, fit target and input transformations within each training fold, train/evaluate, optionally explain predictions, and aggregate exports. A single best fold is saved across folds; reported CV metrics still summarize all folds.
    
    Parameter notes
    ---------------
    input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
    trait: Target phenotype label used to select data and organize outputs.
    device: PyTorch device used for tensor/model placement.
    """
    start = time.time()
    print(f"\n{DATASET_NAME} | {input_modalities} | {trait}")
    phenos_df = load_phenotype(PHENOS_PATH, trait)
    spectral_df, spectral_meta = load_spectral(SPECTRAL_PATH, return_meta=True) if "spectral" in input_modalities else (
    None, None)
    metab_df, metab_meta = load_metabol(METAB_PATH, return_meta=True) if "metab" in input_modalities else (None, None)
    snp_df, _, snp_names = load_snp(SNP_PATH)
    metab_names = list(metab_df.columns) if metab_df is not None else None
    spectral_names = list(spectral_df.columns) if spectral_df is not None else None
    snp, metab, spectral, phenos, sample_ids = align_modalities(snp_df, phenos_df, metab_df, spectral_df)
    phenos = np.asarray(phenos).flatten()
    sample_ids = np.asarray(sample_ids)
    modality_str = "_".join(input_modalities)
    exp_dir = os.path.join(model_dir, modality_str, trait)
    report_dir = os.path.join(exp_dir, "preprocess_reports")
    os.makedirs(exp_dir, exist_ok=True)
    if SAVE_PREPROCESS_REPORTS:
        os.makedirs(report_dir, exist_ok=True)
    if spectral_meta is not None:
        spectral_meta.to_csv(os.path.join(exp_dir, "spectral_feature_meta.csv"), index=False, encoding="utf-8-sig")
    if metab_meta is not None:
        metab_meta.to_csv(os.path.join(exp_dir, "metab_feature_meta.csv"), index=False, encoding="utf-8-sig")
    kf = KFold(n_splits=KFOLD_SPLITS, shuffle=True, random_state=42)
    feature_names = {"snp": snp_names, "metab": metab_names, "spectral": spectral_names}
    all_true, all_pred, all_ids, all_r2, all_p = [], [], [], [], []
    shap_vals, shap_x, shap_raw, shap_ids, shap_names, shap_mods = [], [], [], [], [], []
    weight_dfs = []
    processed_dims = None
    best_saved_pearson = -np.inf
    best_saved_fold = None
    best_saved_r2 = None
    for fold, (train_idx, val_idx) in enumerate(kf.split(snp), start=1):
        print(f"Fold {fold}/{KFOLD_SPLITS}")
        # Learn the target location/scale from training rows only. Reuse that same
        # scaler for held-out rows and for restoring predictions to original units.
        y_scaler = StandardScaler().fit(phenos[train_idx].reshape(-1, 1))
        y_scaled = np.zeros_like(phenos, dtype=np.float32)
        y_scaled[train_idx] = y_scaler.transform(phenos[train_idx].reshape(-1, 1)).flatten()
        y_scaled[val_idx] = y_scaler.transform(phenos[val_idx].reshape(-1, 1)).flatten()
        train_loader, val_loader, prep, info = create_dataloaders_by_index(
            snp, metab, spectral, y_scaled, train_idx, val_idx,
            device=device, batch_size=BATCH_SIZE, input_modalities=input_modalities,
            preprocess_config=PREPROCESS_CONFIG, feature_names_by_modality=feature_names,
            return_preprocessors=True,
        )
        if SAVE_PREPROCESS_REPORTS:
            prep.save_reports(report_dir, fold=fold)
        # QC can retain different columns in different folds. Construct encoder
        # input widths from this fold rather than from the unfiltered matrices.
        input_dims = info["input_dims"]
        if processed_dims is None:
            processed_dims = dict(input_dims)
        model = TransformerModel(input_dims=input_dims, encoder_types=ENCODER_TYPES, use_transformer=USE_TRANSFORMER,
                                 **FUSION_CONFIG)
        best = train_model(model, train_loader, val_loader, device)
        val_ids = sample_ids[val_idx]
        val_true = phenos[val_idx]
        r2, pearson, pval, preds = evaluate(best, val_loader, val_ids, val_true, y_scaler, fold, exp_dir)
        print(f"Fold {fold} Pearson={pearson:.4f} R2={r2:.4f} p={pval:.4e}")

        # Retain the fold with the highest validation Pearson for this trait/configuration.
        # Fixed filenames replace earlier candidates rather than storing every fold checkpoint.
        if SAVE_MODELS and np.isfinite(pearson) and pearson > best_saved_pearson:
            save_best_model_artifacts(
                model=best,
                preprocessor=prep,
                y_scaler=y_scaler,
                input_dims=input_dims,
                input_modalities=input_modalities,
                trait=trait,
                modality_str=modality_str,
                fold=fold,
                fold_pearson=pearson,
                fold_r2=r2,
                exp_dir=exp_dir,
                train_idx=train_idx,
                val_idx=val_idx,
                sample_ids=sample_ids,
            )
            best_saved_pearson = float(pearson)
            best_saved_fold = int(fold)
            best_saved_r2 = float(r2)
        all_r2.append(r2)
        all_p.append(pearson)
        all_true.extend(val_true)
        all_pred.extend(preds)
        all_ids.extend(val_ids)
        if ENABLE_MODALITY_WEIGHTS:
            weight_dfs.append(collect_weights(best, val_loader, val_ids, val_true, y_scaler, trait, modality_str, fold))
        if ENABLE_SHAP:
            s = compute_fold_shap_values(
                model=best, snp=snp, metab=metab, spectral=spectral, train_idx=train_idx, val_idx=val_idx,
                input_modalities=input_modalities, snp_names=snp_names, metab_names=metab_names,
                spectral_names=spectral_names,
                device=device, background_size=SHAP_BACKGROUND_SIZE, random_state=42 + fold, return_details=True,
                preprocessor=prep,
            )
            shap_vals.append(s["shap_values"])
            shap_x.append(s["feature_values"])
            shap_raw.append(s["feature_values_raw"])
            shap_names.append(s["feature_names"])
            shap_mods.append(s["feature_modalities"])
            shap_ids.extend(list(val_ids))
    pd.DataFrame({"Sample": all_ids, "True": all_true, "Pred": all_pred}).sort_values("Sample").to_csv(
        os.path.join(exp_dir, "val_all_folds.csv"), index=False)
    mean_r2, std_r2 = float(np.mean(all_r2)), float(np.std(all_r2))
    mean_p, std_p = float(np.mean(all_p)), float(np.std(all_p))
    save_scatter(all_true, all_pred, mean_r2, std_r2, mean_p, std_p, trait, exp_dir)
    weight_records = save_weight_outputs(weight_dfs, exp_dir, trait,
                                         modality_str) if ENABLE_MODALITY_WEIGHTS and weight_dfs else []
    if ENABLE_SHAP and shap_vals and shap_root is not None:
        shap_dir = os.path.join(shap_root, modality_str, trait)
        save_combined_shap_csv(
            feature_names=shap_names, shap_matrices=shap_vals,
            save_path=os.path.join(shap_dir, f"{trait}_shap_values_{modality_str}.csv"),
            feature_modalities=shap_mods, sample_ids=shap_ids,
            feature_value_matrices=shap_x, raw_feature_value_matrices=shap_raw,
            snp_beeswarm_top_n=SHAP_SNP_BEESWARM_TOP_N,
            metab_beeswarm_top_n=SHAP_METAB_BEESWARM_TOP_N,
        )
    result = {
        "Dataset": DATASET_NAME, "Model": "Transformer", "Modalities": "+".join(input_modalities),
        "Modality_Dir": modality_str,
        "Trait": trait, "N": len(sample_ids), "Mean_R2": mean_r2, "Std_R2": std_r2,
        "Mean_Pearson": mean_p, "Std_Pearson": std_p, "Processed_Dims": str(processed_dims),
        "Raw_SNP": str(tuple(snp.shape)) if snp is not None else "",
        "Raw_Metab": str(tuple(metab.shape)) if metab is not None else "",
        "Raw_Spectral": str(tuple(spectral.shape)) if spectral is not None else "",
        "Duration": f"{int((time.time() - start) // 60)}min{int((time.time() - start) % 60)}s",
        "Saved_Best_Fold": best_saved_fold if SAVE_MODELS else "",
        "Saved_Best_Fold_Pearson": best_saved_pearson if SAVE_MODELS and best_saved_fold is not None else "",
        "Saved_Best_Fold_R2": best_saved_r2 if SAVE_MODELS and best_saved_fold is not None else "",
        "Weight_Records": weight_records,
    }
    pd.DataFrame([{k: v for k, v in result.items() if k != "Weight_Records"}]).to_csv(
        os.path.join(exp_dir, "metrics.csv"), index=False)
    print(f"Done {input_modalities} {trait}: Pearson={mean_p:.4f}±{std_p:.4f}, R2={mean_r2:.4f}±{std_r2:.4f}")
    return result


def main():
    """Implementation notes
    --------------------
    Run the configured trait-by-modality experiment grid. Select CUDA when available, create a timestamped output directory, and export combined CSV, Excel and text summaries. Paths are resolved relative to the process working directory.
    """
    set_seed(42)
    device = DEVICE_ID if torch.cuda.is_available() else "cpu"
    t = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join("logs", f"{DATASET_NAME}_{t}")
    model_dir = os.path.join(log_dir, "Transformer")
    os.makedirs(model_dir, exist_ok=True)
    shap_root = os.path.join(log_dir, "shap") if ENABLE_SHAP else None
    if shap_root:
        os.makedirs(shap_root, exist_ok=True)
    results = []
    for modalities in MODALITY_COMBINATIONS:
        modality_str = "_".join(modalities)
        records = []
        for trait in PHENOTYPES:
            r = run_experiment(modalities, trait, model_dir, shap_root, device)
            results.append({k: v for k, v in r.items() if k != "Weight_Records"})
            records.extend(r.get("Weight_Records", []))
        if ENABLE_MODALITY_WEIGHTS:
            save_all_weight_tables(model_dir, modality_str, records)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(log_dir, "metrics_all.csv"), index=False)
    pivot = df.pivot_table(index="Trait", columns="Modalities", values="Mean_Pearson", aggfunc="mean").reindex(
        index=PHENOTYPES)
    with pd.ExcelWriter(os.path.join(log_dir, "pearson_results.xlsx")) as writer:
        pivot.to_excel(writer, sheet_name="Pearson")
        df.to_excel(writer, sheet_name="All_Metrics", index=False)
    with open(os.path.join(log_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"训练汇总报告 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"数据集：{DATASET_NAME}\n")
        f.write(f"SNP输入文件：{SNP_FILE_ABS_PATH}\n")
        f.write(
            f"MoE配置：{FUSION_CONFIG}, USE_TRANSFORMER={USE_TRANSFORMER}, ENTROPY_LAMBDA={ENTROPY_LAMBDA}, AUX_LOSS_LAMBDA={AUX_LOSS_LAMBDA}, ABLATION_ALIGN_LAMBDA={ABLATION_ALIGN_LAMBDA}\n")
        f.write(f"是否运行SHAP：{ENABLE_SHAP}\n")
        f.write(f"是否输出模态权重：{ENABLE_MODALITY_WEIGHTS}\n")
        f.write(f"是否保存QC报告：{SAVE_PREPROCESS_REPORTS}\n")
        f.write(f"是否保存散点图：{SAVE_CV_SCATTER}\n")
        f.write(f"是否保存每个模态组合/表型的单一最佳折模型：{SAVE_MODELS}\n")
        f.write(f"Metab beeswarm Top-N：{SHAP_METAB_BEESWARM_TOP_N}\n")
        f.write("=" * 60 + "\n")
        for _, row in df.iterrows():
            f.write(
                f"{row['Modalities']} | {row['Trait']} | Pearson={row['Mean_Pearson']:.4f}±{row['Std_Pearson']:.4f} | R2={row['Mean_R2']:.4f}±{row['Std_R2']:.4f} | Processed={row['Processed_Dims']}\n")
    print(f"All done: {log_dir}")


if __name__ == "__main__":
    main()
