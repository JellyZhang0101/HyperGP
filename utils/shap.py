"""Gradient-based SHAP attribution and cross-fold export utilities. Reuse training-fitted preprocessing, sample reference observations only from the training fold and align feature identities when fold-specific QC changes matrix width. Attributions describe model predictions, not causal biological effects.
"""

import os
import numpy as np
import pandas as pd
import torch
import shap
from sklearn.preprocessing import StandardScaler


class _TorchModelWrapper(torch.nn.Module):
    """Implementation role: _TorchModelWrapper stores reusable state for the operations documented in its methods. Keep this instance associated with the fold/configuration for which it was created.
    """
    def __init__(self, model):
        """Implementation notes
        --------------------
        Initialize _TorchModelWrapper, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        model: PyTorch regression model being trained, evaluated, explained or serialized.
        """
        super().__init__()
        self.model = model

    def forward(self, x):
        """Implementation notes
        --------------------
        Apply the layers defined by _TorchModelWrapper to the supplied input. Standard dropout follows the module training/evaluation flag. Tensor layout follows the explicit reshape/transpose operations below; the calling trainer owns target scaling and optimization.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        y = self.model(x)
        if y.dim() == 1:
            y = y.unsqueeze(1)
        return y


def _safe_names(names, prefix, n_features):
    """Implementation notes
    --------------------
    Use supplied feature labels when their length matches the matrix width; otherwise generate deterministic fallback names.
    """
    if names is None or len(names) != n_features:
        return [f"{prefix}_{i}" for i in range(n_features)]
    return [str(x) for x in names]


def _make_unique_names(names):
    """Make feature names unique for plotting / wide-format compatibility.
    
    Implementation notes
    --------------------
    Create unique attribution labels so duplicate input names do not ambiguously map to the same exported feature.
    """
    seen = {}
    unique = []
    for name in names:
        name = str(name)
        if name not in seen:
            seen[name] = 0
            unique.append(name)
        else:
            seen[name] += 1
            unique.append(f"{name}__{seen[name]}")
    return unique


def _normalize_shap_output(shap_values):
    """Compatible with multiple SHAP output formats:
    - list[(N, F)]
    - (N, F)
    - (N, F, 1)
    - (1, N, F)
    
    Implementation notes
    --------------------
    Normalize supported SHAP return conventions to a sample-by-feature attribution array for the single regression output. SHAP versions may wrap outputs or add an output dimension.
    """
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    if torch.is_tensor(shap_values):
        shap_values = shap_values.detach().cpu().numpy()

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
        shap_values = shap_values[..., 0]
    elif shap_values.ndim == 3 and shap_values.shape[0] == 1:
        shap_values = shap_values[0]

    if shap_values.ndim != 2:
        raise ValueError(f"Unexpected SHAP shape: {shap_values.shape}")

    return shap_values.astype(np.float32)


def _legacy_build_scaled_matrix(
    snp,
    metab,
    spectral,
    train_idx,
    input_modalities,
    snp_names=None,
    metab_names=None,
    spectral_names=None,
):
    """Backwards-compatible fallback when no fold preprocessor is supplied.
    Prefer passing `preprocessor` from create_dataloaders_by_index so SHAP uses exactly
    the same preprocessing as training.
    
    Implementation notes
    --------------------
    Construct concatenated inputs through the backward-compatible scaling path when a fitted preprocessor was not supplied. The main training workflow supplies its existing fold preprocessor instead.
    
    Parameter notes
    ---------------
    snp: Aligned SNP input matrix; marker columns retain their defined order.
    metab: Aligned metabolic input matrix, or None when the modality is unavailable.
    spectral: Aligned spectral input matrix, or None when the modality is unavailable.
    train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
    input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
    """
    scaled_blocks = []
    raw_blocks = []
    feature_names = []
    feature_modalities = []

    def fit_scale(arr):
        """Implementation notes
        --------------------
        Fit the local legacy scaling operation on the enclosing training subset and transform the full modality block. This nested helper shares its fold indices with the outer function.
        
        Parameter notes
        ---------------
        arr: Numerical feature array with rows representing samples and columns representing features.
        """
        arr = np.asarray(arr, dtype=np.float32)
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr[train_idx], axis=0)
        med = np.where(np.isnan(med), 0.0, med).astype(np.float32)
        arr = np.where(np.isnan(arr), med, arr).astype(np.float32)
        scaler = StandardScaler()
        scaler.fit(arr[train_idx])
        return scaler.transform(arr).astype(np.float32), arr.astype(np.float32)

    if "snp" in input_modalities:
        snp_scaled, snp_raw = fit_scale(snp)
        scaled_blocks.append(snp_scaled)
        raw_blocks.append(snp_raw)
        names = _safe_names(snp_names, "snp", snp_scaled.shape[1])
        feature_names.extend(names)
        feature_modalities.extend(["snp"] * snp_scaled.shape[1])

    if "metab" in input_modalities and metab is not None:
        metab_scaled, metab_raw = fit_scale(metab)
        scaled_blocks.append(metab_scaled)
        raw_blocks.append(metab_raw)
        names = _safe_names(metab_names, "metab", metab_scaled.shape[1])
        feature_names.extend(names)
        feature_modalities.extend(["metab"] * metab_scaled.shape[1])

    if "spectral" in input_modalities and spectral is not None:
        spectral_scaled, spectral_raw = fit_scale(spectral)
        scaled_blocks.append(spectral_scaled)
        raw_blocks.append(spectral_raw)
        names = _safe_names(spectral_names, "spectral", spectral_scaled.shape[1])
        feature_names.extend(names)
        feature_modalities.extend(["spectral"] * spectral_scaled.shape[1])

    if len(scaled_blocks) == 0:
        raise ValueError("No valid modalities found for SHAP.")

    X_scaled = np.concatenate(scaled_blocks, axis=1).astype(np.float32)
    X_raw = np.concatenate(raw_blocks, axis=1).astype(np.float32)
    return X_scaled, feature_names, feature_modalities, X_raw


def _build_matrix_with_preprocessor(preprocessor, data_by_modality, input_modalities):
    """Use exactly the fold-fitted preprocessing object used by train.py.
    
    Implementation notes
    --------------------
    Transform selected modality arrays using the supplied fitted preprocessor and concatenate them in the declared order. Return matching feature names, modality labels and retained raw-feature values for export.
    
    Parameter notes
    ---------------
    preprocessor: Fitted fold-specific transformation container; reused rather than independently refitted.
    input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
    """
    X_scaled = preprocessor.transform_concat(data_by_modality).astype(np.float32)
    feature_names, feature_modalities = preprocessor.get_flat_feature_names_and_modalities()

    # Raw values are only kept for feature-value coloring. When feature selection/PCA changes
    # dimensionality, raw values may not match SHAP dimensions. In that case, use processed
    # values as a safe color matrix.
    if X_scaled.shape[1] == len(feature_names):
        X_raw = X_scaled.copy()
    else:
        X_raw = X_scaled.copy()
    return X_scaled, feature_names, feature_modalities, X_raw


def _sample_background(X_train, background_size=64, seed=42):
    """Implementation notes
    --------------------
    Select up to background_size training rows with a seeded generator for gradient-based SHAP reference values. Validation rows must not be passed as the background pool.
    
    Parameter notes
    ---------------
    background_size: Maximum number of training observations used as SHAP background.
    seed: Random seed controlling the random-number generator used here.
    """
    if background_size is None or background_size <= 0 or len(X_train) <= background_size:
        return X_train
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_train), size=background_size, replace=False)
    return X_train[idx]


def compute_fold_shap_values(
    model,
    snp,
    metab,
    spectral,
    train_idx,
    val_idx,
    input_modalities,
    snp_names=None,
    metab_names=None,
    spectral_names=None,
    device="cuda",
    background_size=64,
    random_state=42,
    return_details=False,
    preprocessor=None,
):
    """Compute SHAP values for one fold validation set.
    
    Important upgrade:
    - If `preprocessor` is supplied, SHAP uses the exact same fold-fitted preprocessing
      object as model training. This avoids the previous mismatch where train.py and
      utils/shap.py scaled/imputed inputs independently.
    
    Implementation notes
    --------------------
    Compute GradientExplainer attributions for validation rows using training-row background samples and the same fitted preprocessing used by the model. Run the network in evaluation mode and explain its standardized phenotype output. Detailed output includes names, modality labels, feature values and validation indices.
    
    Parameter notes
    ---------------
    model: PyTorch regression model being trained, evaluated, explained or serialized.
    snp: Aligned SNP input matrix; marker columns retain their defined order.
    metab: Aligned metabolic input matrix, or None when the modality is unavailable.
    spectral: Aligned spectral input matrix, or None when the modality is unavailable.
    train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
    val_idx: Integer row positions held out for validation and attribution in this fold.
    input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
    device: PyTorch device used for tensor/model placement.
    background_size: Maximum number of training observations used as SHAP background.
    random_state: Seed used by the sampling or decomposition routine.
    return_details: Whether to return the detailed attribution payload rather than the legacy compact result.
    preprocessor: Fitted fold-specific transformation container; reused rather than independently refitted.
    """
    data_by_modality = {"snp": snp, "metab": metab, "spectral": spectral}

    if preprocessor is not None:
        X, feature_names, feature_modalities, X_raw = _build_matrix_with_preprocessor(
            preprocessor=preprocessor,
            data_by_modality=data_by_modality,
            input_modalities=input_modalities,
        )
    else:
        X, feature_names, feature_modalities, X_raw = _legacy_build_scaled_matrix(
            snp=snp,
            metab=metab,
            spectral=spectral,
            train_idx=train_idx,
            input_modalities=input_modalities,
            snp_names=snp_names,
            metab_names=metab_names,
            spectral_names=spectral_names,
        )

    X_train = X[train_idx]
    X_val = X[val_idx]
    X_val_raw = X_raw[val_idx]
    # Background rows are drawn exclusively from training data; validation rows
    # are the observations to explain, not the reference distribution.
    background = _sample_background(X_train, background_size=background_size, seed=random_state)

    model = model.to(device)
    model.eval()
    wrapped_model = _TorchModelWrapper(model).to(device)

    background_tensor = torch.tensor(background, dtype=torch.float32, device=device)
    val_tensor = torch.tensor(X_val, dtype=torch.float32, device=device)

    # Attribution is computed for the model output in standardized phenotype units.
    # It is not an independently estimated biological effect size.
    explainer = shap.GradientExplainer(wrapped_model, background_tensor)
    shap_values = explainer.shap_values(val_tensor)
    shap_values = _normalize_shap_output(shap_values)

    if shap_values.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP feature dimension mismatch after preprocessing: "
            f"shap_values.shape[1]={shap_values.shape[1]}, len(feature_names)={len(feature_names)}"
        )

    if not return_details:
        return feature_names, shap_values

    return {
        "feature_names": feature_names,
        "feature_modalities": feature_modalities,
        "shap_values": shap_values,
        "feature_values": X_val.astype(np.float32),
        "feature_values_raw": X_val_raw.astype(np.float32),
        "val_idx": np.asarray(val_idx),
    }


def _concat_or_none(matrices):
    """Implementation notes
    --------------------
    Concatenate available fold arrays when present; return None for an absent or empty collection.
    """
    if matrices is None or len(matrices) == 0:
        return None
    return np.concatenate(matrices, axis=0)


def _is_nested_feature_list(feature_names):
    """Return True when feature_names is a per-fold list of feature-name lists.
    
    Implementation notes
    --------------------
    Distinguish fold-specific feature-name lists from a single shared name list before cross-fold alignment.
    
    Parameter notes
    ---------------
    feature_names: Feature identifiers aligned with the columns of the corresponding matrix.
    """
    if feature_names is None or len(feature_names) == 0:
        return False
    first = feature_names[0]
    return isinstance(first, (list, tuple, np.ndarray, pd.Index))


def _align_kfold_matrices_by_feature_name(
    feature_name_lists,
    shap_matrices,
    feature_modality_lists=None,
    feature_value_matrices=None,
    raw_feature_value_matrices=None,
):
    """Align fold-specific SHAP matrices by feature name before concatenation.
    
    This is needed when preprocessing performs fold-fitted feature filtering. A SNP,
    metabolite, or spectral feature can be removed in one fold but retained in another,
    so the SHAP matrices can have different numbers of columns. We build the union of
    feature names, place each fold's SHAP values into the matching columns, and fill
    missing fold-feature pairs with 0 SHAP contribution. Feature-value matrices are
    filled with NaN for missing fold-feature pairs.
    
    Implementation notes
    --------------------
    Build a common feature-name basis across folds whose QC masks may differ. Align attribution and feature-value columns before stacking samples; absent features follow the explicit fill rules in this implementation.
    """
    if len(feature_name_lists) != len(shap_matrices):
        raise ValueError(
            f"feature_name_lists and shap_matrices length mismatch: "
            f"{len(feature_name_lists)} vs {len(shap_matrices)}"
        )

    if feature_modality_lists is None:
        feature_modality_lists = [["unknown"] * len(names) for names in feature_name_lists]
    if len(feature_modality_lists) != len(feature_name_lists):
        raise ValueError(
            f"feature_modality_lists and feature_name_lists length mismatch: "
            f"{len(feature_modality_lists)} vs {len(feature_name_lists)}"
        )

    union_names = []
    union_modalities = []
    name_to_col = {}
    for names, modalities in zip(feature_name_lists, feature_modality_lists):
        names = [str(x) for x in names]
        modalities = [str(x) for x in modalities]
        if len(names) != len(modalities):
            raise ValueError(
                f"feature names/modalities length mismatch within one fold: "
                f"{len(names)} vs {len(modalities)}"
            )
        for name, modality in zip(names, modalities):
            if name not in name_to_col:
                name_to_col[name] = len(union_names)
                union_names.append(name)
                union_modalities.append(modality)

    n_features = len(union_names)
    aligned_shap = []
    aligned_values = [] if feature_value_matrices is not None else None
    aligned_raw_values = [] if raw_feature_value_matrices is not None else None

    for fold_i, names in enumerate(feature_name_lists):
        names = [str(x) for x in names]
        shap_arr = np.asarray(shap_matrices[fold_i], dtype=np.float32)
        if shap_arr.ndim != 2:
            raise ValueError(f"SHAP matrix at fold {fold_i + 1} is not 2D: {shap_arr.shape}")
        if shap_arr.shape[1] != len(names):
            raise ValueError(
                f"SHAP/feature-name dimension mismatch at fold {fold_i + 1}: "
                f"{shap_arr.shape[1]} vs {len(names)}"
            )

        cols = [name_to_col[name] for name in names]
        out = np.zeros((shap_arr.shape[0], n_features), dtype=np.float32)
        out[:, cols] = shap_arr
        aligned_shap.append(out)

        if feature_value_matrices is not None:
            val_arr = np.asarray(feature_value_matrices[fold_i], dtype=np.float32)
            if val_arr.shape[0] != shap_arr.shape[0] or val_arr.shape[1] != len(names):
                raise ValueError(
                    f"feature_value matrix mismatch at fold {fold_i + 1}: "
                    f"values={val_arr.shape}, shap={shap_arr.shape}, names={len(names)}"
                )
            val_out = np.full((val_arr.shape[0], n_features), np.nan, dtype=np.float32)
            val_out[:, cols] = val_arr
            aligned_values.append(val_out)

        if raw_feature_value_matrices is not None:
            raw_arr = np.asarray(raw_feature_value_matrices[fold_i], dtype=np.float32)
            if raw_arr.shape[0] != shap_arr.shape[0] or raw_arr.shape[1] != len(names):
                raise ValueError(
                    f"raw_feature_value matrix mismatch at fold {fold_i + 1}: "
                    f"raw={raw_arr.shape}, shap={shap_arr.shape}, names={len(names)}"
                )
            raw_out = np.full((raw_arr.shape[0], n_features), np.nan, dtype=np.float32)
            raw_out[:, cols] = raw_arr
            aligned_raw_values.append(raw_out)

    all_shap = np.concatenate(aligned_shap, axis=0).astype(np.float32)
    all_feature_values = np.concatenate(aligned_values, axis=0).astype(np.float32) if aligned_values is not None else None
    all_raw_feature_values = np.concatenate(aligned_raw_values, axis=0).astype(np.float32) if aligned_raw_values is not None else None
    return union_names, union_modalities, all_shap, all_feature_values, all_raw_feature_values


def _prepare_shap_inputs_for_saving(
    feature_names,
    shap_matrices,
    feature_modalities=None,
    feature_value_matrices=None,
    raw_feature_value_matrices=None,
):
    """Return feature metadata and matrices ready for summary saving.
    
    Implementation notes
    --------------------
    Normalize shared-name and fold-specific-name export inputs into aligned arrays and labels. This separates cross-fold bookkeeping from numerical attribution.
    
    Parameter notes
    ---------------
    feature_names: Feature identifiers aligned with the columns of the corresponding matrix.
    """
    if _is_nested_feature_list(feature_names):
        feature_name_lists = [[str(x) for x in names] for names in feature_names]
        if feature_modalities is not None and _is_nested_feature_list(feature_modalities):
            feature_modality_lists = [[str(x) for x in mods] for mods in feature_modalities]
        else:
            feature_modality_lists = None
        return _align_kfold_matrices_by_feature_name(
            feature_name_lists=feature_name_lists,
            shap_matrices=shap_matrices,
            feature_modality_lists=feature_modality_lists,
            feature_value_matrices=feature_value_matrices,
            raw_feature_value_matrices=raw_feature_value_matrices,
        )

    all_shap = np.concatenate(shap_matrices, axis=0).astype(np.float32)
    feature_names = [str(x) for x in feature_names]
    if feature_modalities is None:
        feature_modalities = ["unknown"] * len(feature_names)
    else:
        feature_modalities = [str(x) for x in feature_modalities]
    all_feature_values = _concat_or_none(feature_value_matrices)
    all_raw_feature_values = _concat_or_none(raw_feature_value_matrices)
    return feature_names, feature_modalities, all_shap, all_feature_values, all_raw_feature_values


def _build_summary_df(feature_names, feature_modalities, all_shap):
    """Implementation notes
    --------------------
    Build feature summary statistics from the aligned SHAP matrix, including signed and mean absolute contributions, and rank the combined feature set.
    
    Parameter notes
    ---------------
    feature_names: Feature identifiers aligned with the columns of the corresponding matrix.
    """
    if feature_modalities is None:
        feature_modalities = ["unknown"] * len(feature_names)

    df = pd.DataFrame({
        "Feature_Index": np.arange(len(feature_names)),
        "Feature": [str(x) for x in feature_names],
        "Feature_Unique": _make_unique_names(feature_names),
        "Modality": [str(x) for x in feature_modalities],
        "SHAP_Value": all_shap.mean(axis=0),
        "SHAP_Value_abs": np.abs(all_shap.mean(axis=0)),
        "Mean_ABS_SHAP": np.abs(all_shap).mean(axis=0),
        "std": all_shap.std(axis=0),
    })
    df = df.sort_values("Mean_ABS_SHAP", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df


def _save_beeswarm_long_csv(
    summary_df,
    all_shap,
    all_feature_values,
    all_raw_feature_values,
    sample_ids,
    save_path,
    top_n=50,
    modality="snp",
):
    """Implementation notes
    --------------------
    Export per-sample signed SHAP values and corresponding feature values for top-ranked features within a modality. Modality-local ranking is distinct from the combined global ranking.
    
    Parameter notes
    ---------------
    sample_ids: Accession identifiers in the same order as the associated data rows or loader.
    """
    if top_n is None or top_n <= 0:
        return

    df_top = summary_df[summary_df["Modality"] == modality].head(top_n).copy().reset_index(drop=True)
    if df_top.empty:
        return
    # summary_df uses a global cross-modality rank; beeswarm export uses modality-local ranks.
    df_top["Modality_Rank"] = np.arange(1, len(df_top) + 1)

    if sample_ids is None:
        sample_ids = np.arange(all_shap.shape[0])
    sample_ids = np.asarray(sample_ids)

    long_frames = []
    for _, row in df_top.iterrows():
        idx = int(row["Feature_Index"])
        cur = pd.DataFrame({
            "Sample": sample_ids,
            "Feature": row["Feature"],
            "Feature_Unique": row["Feature_Unique"],
            "Modality": row["Modality"],
            "Feature_Index": idx,
            "Feature_Rank": int(row["Modality_Rank"]),
            "SHAP_Value": all_shap[:, idx],
        })
        if all_feature_values is not None and all_feature_values.shape[1] > idx:
            cur["Feature_Value"] = all_feature_values[:, idx]
        if all_raw_feature_values is not None and all_raw_feature_values.shape[1] > idx:
            cur["Feature_Value_Raw"] = all_raw_feature_values[:, idx]
        long_frames.append(cur)

    out = pd.concat(long_frames, axis=0, ignore_index=True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    out.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"[SHAP] Saved: {save_path}")


def save_combined_shap_csv(
    feature_names,
    shap_matrices,
    save_path,
    feature_modalities=None,
    sample_ids=None,
    feature_value_matrices=None,
    raw_feature_value_matrices=None,
    snp_beeswarm_top_n=50,
    metab_beeswarm_top_n=30,
):
    """Save KFold SHAP results:
    1. *_shap_values_*.csv: all-feature summary, sorted by Mean_ABS_SHAP
    2. *_modality_summary.csv: modality contribution summary
    3. *_snp_summary.csv: SNP feature summary
    4. *_snp_beeswarm_topN_long.csv: long-format SNP beeswarm data
    5. *_metab_beeswarm_topN_long.csv: long-format metabolite beeswarm data
    6. *_spectral_summary.csv: hyperspectral feature summary
    7. *_metab_summary.csv: metabolomics feature summary
    
    Implementation notes
    --------------------
    Align fold-level results and export combined, modality-specific and optional beeswarm tables. Preserve original feature identities to support traceable interpretation after fold-specific filtering.
    
    Parameter notes
    ---------------
    feature_names: Feature identifiers aligned with the columns of the corresponding matrix.
    sample_ids: Accession identifiers in the same order as the associated data rows or loader.
    """
    if shap_matrices is None or len(shap_matrices) == 0:
        print(f"[SHAP] No SHAP matrix to save: {save_path}")
        return

    feature_names, feature_modalities, all_shap, all_feature_values, all_raw_feature_values = _prepare_shap_inputs_for_saving(
        feature_names=feature_names,
        shap_matrices=shap_matrices,
        feature_modalities=feature_modalities,
        feature_value_matrices=feature_value_matrices,
        raw_feature_value_matrices=raw_feature_value_matrices,
    )

    if all_shap.shape[1] != len(feature_names):
        raise ValueError(
            f"SHAP feature dimension mismatch: all_shap.shape[1]={all_shap.shape[1]}, "
            f"len(feature_names)={len(feature_names)}"
        )

    if len(feature_modalities) != len(feature_names):
        raise ValueError(
            f"feature_modalities length mismatch: len(feature_modalities)={len(feature_modalities)}, "
            f"len(feature_names)={len(feature_names)}"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    base, ext = os.path.splitext(save_path)
    if ext == "":
        ext = ".csv"

    if sample_ids is not None:
        sample_ids = list(sample_ids)
        if len(sample_ids) != all_shap.shape[0]:
            raise ValueError(
                f"sample_ids length mismatch: len(sample_ids)={len(sample_ids)}, "
                f"n_samples={all_shap.shape[0]}"
            )

    summary_df = _build_summary_df(feature_names, feature_modalities, all_shap)

    summary_df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"[SHAP] Saved: {save_path}")

    modality_summary = (
        summary_df.groupby("Modality", as_index=False)
        .agg(
            Feature_Count=("Feature", "count"),
            Total_Mean_ABS_SHAP=("Mean_ABS_SHAP", "sum"),
            Avg_Mean_ABS_SHAP=("Mean_ABS_SHAP", "mean"),
            Max_Mean_ABS_SHAP=("Mean_ABS_SHAP", "max"),
        )
        .sort_values("Total_Mean_ABS_SHAP", ascending=False)
    )
    modality_summary_path = f"{base}_modality_summary{ext}"
    modality_summary.to_csv(modality_summary_path, index=False, encoding="utf-8-sig")
    print(f"[SHAP] Saved: {modality_summary_path}")

    for modality in ["snp", "spectral", "metab"]:
        mod_summary = summary_df[summary_df["Modality"] == modality].copy()
        if mod_summary.empty:
            continue
        mod_summary_path = f"{base}_{modality}_summary{ext}"
        mod_summary.to_csv(mod_summary_path, index=False, encoding="utf-8-sig")
        print(f"[SHAP] Saved: {mod_summary_path}")

        beeswarm_top_n = 0
        if modality == "snp":
            beeswarm_top_n = snp_beeswarm_top_n
        elif modality == "metab":
            beeswarm_top_n = metab_beeswarm_top_n

        if beeswarm_top_n is not None and beeswarm_top_n > 0:
            _save_beeswarm_long_csv(
                summary_df=summary_df,
                all_shap=all_shap,
                all_feature_values=all_feature_values,
                all_raw_feature_values=all_raw_feature_values,
                sample_ids=sample_ids,
                save_path=f"{base}_{modality}_beeswarm_top{beeswarm_top_n}_long{ext}",
                top_n=beeswarm_top_n,
                modality=modality,
            )
