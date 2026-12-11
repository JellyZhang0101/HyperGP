"""Load phenotype, SNP, metabolic and spectral tables into aligned sample-by-feature arrays. Input-table parsing is dataset-aware; sample identifiers and feature names must remain traceable. Fit numerical preprocessing only after fold indices have been defined.
"""

from __future__ import annotations

import os
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from utils.preprocess import MultiModalPreprocessor, DEFAULT_PREPROCESS_CONFIG


def _clean_ids(ids):
    """Convert sample IDs from Excel/CSV to comparable strings.
    
    Implementation notes
    --------------------
    Normalize accession identifiers to stripped strings and remove a trailing .0 introduced by spreadsheet numeric identifiers. The returned index preserves input ordering.
    """
    return pd.Index(ids).astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def _make_unique(names):
    """Make feature names unique while preserving the original text as much as possible.
    
    Implementation notes
    --------------------
    Assign deterministic suffixes to repeated feature labels while retaining their first occurrence unchanged. Uniqueness is required when aligning features across folds or exporting attribution tables.
    """
    seen = {}
    out = []
    for name in names:
        name = str(name).strip()
        if name not in seen:
            seen[name] = 0
            out.append(name)
        else:
            seen[name] += 1
            out.append(f"{name}__{seen[name]}")
    return out


def _normalize_colname(c) -> str:
    """Implementation notes
    --------------------
    Normalize a single column label to a stripped string with embedded line breaks replaced by spaces.
    """
    return str(c).strip().replace("\n", " ").replace("\r", " ")


def _find_first_col(lower_cols, keywords, default=None):
    """Implementation notes
    --------------------
    Search normalized column labels for the first label containing every requested keyword. Return the supplied default when no match is found.
    """
    for i, c in enumerate(lower_cols):
        if all(k in c for k in keywords):
            return i
    return default


# Load target phenotypes.
def load_phenotype(phenos_path, target_trait):
    """Implementation notes
    --------------------
    Read a phenotype CSV, use its second column as the accession identifier, normalize identifiers and select the requested trait column. Raise KeyError when the trait is absent; this loader does not infer arbitrary input schemas.
    """
    df = pd.read_csv(phenos_path)
    sample_id_col = df.columns[1]
    df = df.set_index(sample_id_col)
    df.index = _clean_ids(df.index)
    if target_trait not in df.columns:
        raise KeyError(f"Trait '{target_trait}' is not found in phenotype file: {phenos_path}")
    return df[[target_trait]]


# Load supported rice/maize spectral layouts and preserve feature metadata.
def load_spectral(spectral_path, return_meta=False, sort_features=True):
    """Load hyperspectral features and return sample x feature DataFrame.
    
    Supported examples:
    - rice490: 490_Hyperspectral indices.xlsx
      Expected first columns roughly: Hyperspectral indices | Wavelength(nm) | sample1 | sample2 | ...
    - maize342: Hyper342.xlsx
      Expected first columns roughly: Traits class | wavelength | time/treatment | i-traits | sample1 | ...
    
    Parameters
    ----------
    return_meta:
        If True, return (spectral_df, feature_meta_df). Otherwise return spectral_df for
        backwards compatibility.
    sort_features:
        Sort features by available metadata before transposition. This is recommended for
        spectral smoothing because neighboring columns are more likely to represent related
        wavelengths/indices.
    
    Implementation notes
    --------------------
    Load the supported rice or maize spectral table, parse available feature metadata and transpose measurements into sample-by-feature form. Optional ordering follows parsed metadata rather than assuming every input column is a consecutive wavelength.
    
    Parameter notes
    ---------------
    return_meta: Whether to include parsed feature metadata in the returned result.
    """
    if spectral_path.endswith(".xlsx"):
        df = pd.read_excel(spectral_path, engine="openpyxl", header=0)
    else:
        df = pd.read_csv(spectral_path, header=0)

    df.columns = [_normalize_colname(c) for c in df.columns]
    lower_cols = [c.lower() for c in df.columns]

    # Flexible metadata-column detection. We intentionally do not infer species; the
    # user-selected dataset config decides the file paths. This loader only normalizes
    # different table layouts into a common sample x feature matrix.
    itrait_col = _find_first_col(lower_cols, ["i-traits"])
    wavelength_col = _find_first_col(lower_cols, ["wavelength"])
    trait_class_col = _find_first_col(lower_cols, ["traits", "class"])
    time_col = _find_first_col(lower_cols, ["time"])
    treatment_col = _find_first_col(lower_cols, ["treatment"])

    if itrait_col is not None:
        # maize342-like layout: feature name is usually in i-traits.
        feature_col = itrait_col
        meta_cols = [c for c in [trait_class_col, wavelength_col, time_col, treatment_col, itrait_col] if c is not None]
        sample_start_col = max(meta_cols) + 1
        feature_base = df.iloc[:, feature_col].astype(str).str.strip()
    else:
        # rice490-like layout: first column is hyperspectral index, second is wavelength.
        feature_col = 0
        wavelength_col = 1 if wavelength_col is None and df.shape[1] > 1 else wavelength_col
        meta_cols = [c for c in [feature_col, wavelength_col] if c is not None]
        sample_start_col = max(meta_cols) + 1
        feature_base = df.iloc[:, feature_col].astype(str).str.strip()

    if wavelength_col is not None:
        wavelength = df.iloc[:, wavelength_col].astype(str).str.strip()
    else:
        wavelength = pd.Series([""] * len(df), index=df.index)

    if time_col is not None:
        time_info = df.iloc[:, time_col].astype(str).str.strip()
    else:
        time_info = pd.Series([""] * len(df), index=df.index)

    if treatment_col is not None and treatment_col != time_col:
        treatment_info = df.iloc[:, treatment_col].astype(str).str.strip()
    else:
        treatment_info = pd.Series([""] * len(df), index=df.index)

    if trait_class_col is not None:
        trait_class = df.iloc[:, trait_class_col].astype(str).str.strip()
    else:
        trait_class = pd.Series([""] * len(df), index=df.index)

    # Build informative but not overly long feature names.
    feature_parts = []
    for base, wave, time_v, treat_v in zip(feature_base, wavelength, time_info, treatment_info):
        parts = [str(base)]
        if str(wave).strip() not in {"", "nan", "None"}:
            parts.append(str(wave))
        if str(time_v).strip() not in {"", "nan", "None"}:
            parts.append(str(time_v))
        if str(treat_v).strip() not in {"", "nan", "None"} and str(treat_v) != str(time_v):
            parts.append(str(treat_v))
        feature_parts.append("_".join(parts))

    feature_unique = _make_unique(feature_parts)

    meta = pd.DataFrame({
        "Original_Row_Index": np.arange(len(df)),
        "Feature": feature_base.astype(str).values,
        "Feature_Unique": feature_unique,
        "Trait_Class": trait_class.astype(str).values,
        "Wavelength": wavelength.astype(str).values,
        "Time_or_Treatment": time_info.astype(str).values,
        "Treatment": treatment_info.astype(str).values,
    })

    # Numeric wavelength is useful for sorting and downstream wavelength-region plots.
    meta["Wavelength_Numeric"] = pd.to_numeric(
        meta["Wavelength"].astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce",
    )

    values = df.iloc[:, sample_start_col:].copy()
    values.columns = _clean_ids(values.columns)
    values.index = feature_unique
    values = values.apply(pd.to_numeric, errors="coerce")

    if sort_features:
        # Sort by experimental time/treatment and numeric wavelength while preserving
        # original row order as the final stable tie-breaker. Avoid alphabetical feature
        # sorting (e.g. A1, A10, A100) because it breaks spectral locality.
        sort_cols = []
        for col in ["Time_or_Treatment", "Treatment", "Wavelength_Numeric", "Original_Row_Index"]:
            if col in meta.columns:
                sort_cols.append(col)
        meta = meta.sort_values(sort_cols, kind="mergesort", na_position="last").reset_index(drop=True)
        values = values.loc[meta["Feature_Unique"].tolist()]

    spectral = values.T
    spectral.index.name = "SampleID"
    spectral.index = _clean_ids(spectral.index)
    spectral.attrs["feature_meta"] = meta

    if return_meta:
        return spectral, meta
    return spectral


# Load metabolic Excel/CSV tables, including numeric sample identifiers.
def load_metabol(metab_path, return_meta=False):
    """Implementation notes
    --------------------
    Read the supported Excel/CSV metabolite table and normalize sample identifiers, including identifiers stored as numbers. Optional metadata is returned alongside the sample-by-feature matrix.
    
    Parameter notes
    ---------------
    return_meta: Whether to include parsed feature metadata in the returned result.
    """
    if metab_path.endswith(".xlsx"):
        df = pd.read_excel(metab_path, sheet_name=0, engine="openpyxl")
    else:
        df = pd.read_csv(metab_path)

    df = df.set_index(df.columns[0])
    df.index = _clean_ids(df.index)

    # Remove fully empty artifact columns, e.g. "Unnamed: 549" / "Unnamed: 550" in meta342.
    df = df.dropna(axis=1, how="all")
    df = df.loc[:, ~df.columns.astype(str).str.match(r"^Unnamed", na=False) | df.notna().any(axis=0)]

    df.columns = _make_unique([str(c).strip().replace("\n", " ").replace("\r", " ") for c in df.columns])
    df = df.apply(pd.to_numeric, errors="coerce")

    meta = pd.DataFrame({
        "Feature": df.columns.astype(str),
        "Feature_Unique": df.columns.astype(str),
        "Original_Column_Index": np.arange(len(df.columns)),
    })
    df.attrs["feature_meta"] = meta
    if return_meta:
        return df, meta
    return df


# Load SNP measurements.
def load_snp(snp_path):
    """Implementation notes
    --------------------
    Read the SNP CSV with the first column as its index and prepare the genotype table and feature labels expected by the training pipeline. Preserve marker order for later preprocessing and attribution alignment.
    """
    df = pd.read_csv(snp_path, index_col=0)
    df.index = _clean_ids(df.index)
    df.columns = _make_unique([str(c).strip() for c in df.columns])
    sample_ids = df.index.tolist()
    snp_names = df.columns.tolist()
    print(f"[Info] 加载 SNP CSV: shape = {df.shape}, 样本数 = {len(sample_ids)}, SNP数量 = {len(snp_names)}")
    return df, sample_ids, snp_names


# Align accession identifiers across available modalities.
def align_modalities(snp_df, phenos, metab=None, spectral=None):
    """Implementation notes
    --------------------
    Intersect accession identifiers across phenotype, SNP and available non-genetic inputs, exclude missing target records and return consistently ordered arrays plus sample identifiers. This step matches samples; it does not fit numerical preprocessing.
    
    Parameter notes
    ---------------
    phenos: Target phenotype values in the units/scaling expected by the calling loader.
    metab: Aligned metabolic input matrix, or None when the modality is unavailable.
    spectral: Aligned spectral input matrix, or None when the modality is unavailable.
    """
    snp_df = snp_df.copy()
    phenos = phenos.copy()
    snp_df.index = _clean_ids(snp_df.index)
    phenos.index = _clean_ids(phenos.index)

    all_ids = [set(snp_df.index), set(phenos.index)]

    if metab is not None:
        metab = metab.copy()
        metab.index = _clean_ids(metab.index)
        all_ids.append(set(metab.index))
    if spectral is not None:
        spectral = spectral.copy()
        spectral.index = _clean_ids(spectral.index)
        all_ids.append(set(spectral.index))

    shared_ids = sorted(set.intersection(*all_ids))
    if len(shared_ids) == 0:
        raise ValueError("No shared sample IDs across selected modalities and phenotype file.")

    print(f"各模态样本数: SNP={len(snp_df)}, Phenos={len(phenos)}, "
          f"Metab={len(metab) if metab is not None else 'N/A'}, "
          f"Spectral={len(spectral) if spectral is not None else 'N/A'}")
    print(f"共有样本数: {len(shared_ids)}")

    snp_aligned = snp_df.loc[shared_ids].values.astype(np.float32)
    phenos_aligned = phenos.loc[shared_ids].values.astype(np.float32)
    metab_aligned = metab.loc[shared_ids].values.astype(np.float32) if metab is not None else None
    spectral_aligned = spectral.loc[shared_ids].values.astype(np.float32) if spectral is not None else None

    return snp_aligned, metab_aligned, spectral_aligned, phenos_aligned, shared_ids


# Backwards-compatible simple preprocessing helper.
def _impute_and_scale_by_train(block, train_idx):
    """Implementation notes
    --------------------
    Fit the legacy imputation/scaling path on the supplied training rows and transform the aligned feature block. Validation rows must not contribute fitting statistics.
    
    Parameter notes
    ---------------
    train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
    """
    from sklearn.preprocessing import StandardScaler
    arr = np.asarray(block, dtype=np.float32)
    with np.errstate(all="ignore"):
        train_median = np.nanmedian(arr[train_idx], axis=0)
    train_median = np.where(np.isnan(train_median), 0.0, train_median).astype(np.float32)
    arr_imputed = np.where(np.isnan(arr), train_median, arr).astype(np.float32)
    scaler = StandardScaler()
    scaler.fit(arr_imputed[train_idx])
    return scaler.transform(arr_imputed).astype(np.float32)


# Construct loaders and optionally return the fitted fold preprocessor for SHAP reuse.
def create_dataloaders_by_index(
    snp,
    metab,
    spectral,
    phenos,
    train_idx,
    val_idx,
    device="cuda",
    batch_size=32,
    input_modalities=("snp",),
    preprocess_config: Optional[Mapping[str, Mapping]] = None,
    feature_names_by_modality: Optional[Mapping[str, Sequence[str]]] = None,
    return_preprocessors: bool = False,
):
    """Implementation notes
    --------------------
    Build or delegate construction of training and validation loaders from explicit row indices. Modalities must share sample order before this call. Additional preprocessing options are passed through to the fold-aware loader implementation.
    
    Parameter notes
    ---------------
    snp: Aligned SNP input matrix; marker columns retain their defined order.
    metab: Aligned metabolic input matrix, or None when the modality is unavailable.
    spectral: Aligned spectral input matrix, or None when the modality is unavailable.
    phenos: Target phenotype values in the units/scaling expected by the calling loader.
    train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
    val_idx: Integer row positions held out for validation and attribution in this fold.
    device: PyTorch device used for tensor/model placement.
    batch_size: Maximum number of samples yielded in each data-loader batch.
    input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
    """
    data_by_modality = {
        "snp": snp,
        "metab": metab,
        "spectral": spectral,
    }

    preprocessor = MultiModalPreprocessor(
        input_modalities=input_modalities,
        config=preprocess_config,
        feature_names_by_modality=feature_names_by_modality,
    )
    preprocessor.fit(data_by_modality, train_idx)
    X = preprocessor.transform_concat(data_by_modality).astype(np.float32)
    y = np.asarray(phenos, dtype=np.float32)

    X_train = torch.tensor(X[train_idx], dtype=torch.float32).to(device)
    y_train = torch.tensor(y[train_idx], dtype=torch.float32).to(device)
    X_val = torch.tensor(X[val_idx], dtype=torch.float32).to(device)
    y_val = torch.tensor(y[val_idx], dtype=torch.float32).to(device)

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    val_dataset = torch.utils.data.TensorDataset(X_val, y_val)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    if return_preprocessors:
        preprocess_info = {
            "input_dims": preprocessor.get_input_dims(),
            "feature_names_by_modality": preprocessor.get_feature_names_by_modality(),
        }
        return train_loader, val_loader, preprocessor, preprocess_info

    return train_loader, val_loader
