"""Standalone HyperRice preprocessing, compatible with the original preprocess module.

Feature preprocessing fits on the training fold. The optional Rice490 legacy
label loader reproduces the original pre-CV, per-trait mean filling.
"""

from __future__ import annotations

import os
import copy
import gzip
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA

try:
    from scipy.signal import savgol_filter
except Exception:  # pragma: no cover - scipy is optional at import time
    savgol_filter = None


ArrayLike = np.ndarray | pd.DataFrame
SNP_MISSING_CODES = (-1.0,)


DEFAULT_PREPROCESS_CONFIG: Dict[str, dict] = {
    "snp": {
        "missing_codes": SNP_MISSING_CODES,
        "impute_strategy": "median",
        "scaler": "standard",
        "missing_rate_threshold": 1.0,
        "variance_threshold": 0.0,
    },
    "metab": {
        "missing_rate_threshold": 0.40,
        "variance_threshold": 1e-12,
        "winsorize": True,
        "winsor_limits": (0.01, 0.99),
        "log_transform": True,
        "log_mode": "auto_shift_log1p",  # robust to small negative values after correction
        "impute_strategy": "median",      # options: median, mean, min_half, zero
        "scaler": "robust",              # robust is usually safer for metabolomics
    },
    "spectral": {
        "missing_rate_threshold": 0.30,
        "variance_threshold": 1e-12,
        "impute_strategy": "median",
        "smooth": True,
        "sg_window": 7,
        "sg_polyorder": 2,
        "derivative_order": 0,
        "scaler": "standard",
        "reduction": "none",             # options: none, pca
        "n_components": 128,
    },
}


def merge_preprocess_config(user_config: Optional[Mapping[str, Mapping]]) -> Dict[str, dict]:
    """Merge user config with defaults without mutating either object.
    
    Implementation notes
    --------------------
    Deep-copy the default modality configuration and apply user overrides, leaving both input mappings unchanged.
    """
    cfg = copy.deepcopy(DEFAULT_PREPROCESS_CONFIG)
    if user_config:
        for modality, values in user_config.items():
            if modality not in cfg:
                cfg[modality] = {}
            cfg[modality].update(dict(values))
    return cfg


def _as_array(x: ArrayLike) -> np.ndarray:
    """Implementation notes
    --------------------
    Convert supported table inputs to the numerical array representation used by preprocessing. Handle invalid/non-finite observations consistently before fitting quality-control statistics.
    
    Parameter notes
    ---------------
    x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
    """
    if isinstance(x, pd.DataFrame):
        arr = x.values
    else:
        arr = x
    return np.asarray(arr, dtype=np.float32)


def normalize_snp_missing(x: ArrayLike, missing_codes: Sequence[float] = SNP_MISSING_CODES) -> np.ndarray:
    """Convert genotype missing codes to NaN without changing the input array.
    
    Current implementation
    ----------------------
    Missing codes are converted before missing-rate, variance and imputation statistics are computed. A copy is made before replacing values, so caller-owned arrays are not modified.
    """
    values = _as_array(x)
    if len(missing_codes) == 0:
        return values
    missing = np.isin(values, missing_codes)
    if missing.any():
        values = values.copy()
        values[missing] = np.nan
    return values


def _safe_feature_names(names: Optional[Sequence[str]], prefix: str, n_features: int) -> List[str]:
    """Implementation notes
    --------------------
    Validate the provided feature-name list against matrix width, otherwise generate deterministic names using the modality prefix.
    """
    if names is None or len(names) != n_features:
        return [f"{prefix}_{i}" for i in range(n_features)]
    return [str(v) for v in names]


def _make_scaler(kind: str):
    """Implementation notes
    --------------------
    Construct a standard or robust scaler, or return the configured identity/no-scaling option. Fitting is deliberately performed by the caller using training data.
    """
    kind = (kind or "standard").lower()
    if kind == "standard":
        return StandardScaler()
    if kind == "robust":
        return RobustScaler(quantile_range=(25.0, 75.0))
    if kind in {"none", "identity", "no"}:
        return None
    raise ValueError(f"Unsupported scaler type: {kind}")


def _nan_aware_quantile(x: np.ndarray, q: float) -> np.ndarray:
    """Implementation notes
    --------------------
    Compute column-wise quantiles while ignoring missing values. These statistics are used for training-derived clipping limits.
    
    Parameter notes
    ---------------
    x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
    """
    with np.errstate(all="ignore"):
        out = np.nanquantile(x, q, axis=0)
    return np.asarray(out, dtype=np.float32)


def _fit_keep_mask(
    x_train: np.ndarray,
    feature_names: Sequence[str],
    missing_rate_threshold: float,
    variance_threshold: float,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Implementation notes
    --------------------
    Compute missingness/variance-based feature retention from training data and build a per-feature QC report. The implementation retains a fallback feature if every column would otherwise be removed, so downstream tensors retain an input dimension.
    
    Parameter notes
    ---------------
    x_train: Training-row feature matrix used to estimate preprocessing statistics.
    feature_names: Feature identifiers aligned with the columns of the corresponding matrix.
    """
    with np.errstate(all="ignore"):
        missing_rate = np.isnan(x_train).mean(axis=0)
        variance = np.nanvar(x_train, axis=0)
        mean = np.nanmean(x_train, axis=0)
        std = np.nanstd(x_train, axis=0)
        min_val = np.nanmin(x_train, axis=0)
        max_val = np.nanmax(x_train, axis=0)
        zero_rate = np.nanmean(x_train == 0, axis=0)

    missing_rate = np.nan_to_num(missing_rate, nan=1.0)
    variance = np.nan_to_num(variance, nan=0.0)
    zero_rate = np.nan_to_num(zero_rate, nan=0.0)

    keep = (missing_rate <= missing_rate_threshold) & (variance > variance_threshold)

    # Avoid an unrecoverable empty-modality failure. If all features are filtered,
    # keep the least-missing feature and mark the event in the report.
    rescue_note = np.array(["" for _ in range(len(feature_names))], dtype=object)
    if keep.sum() == 0 and len(keep) > 0:
        best = int(np.argmin(missing_rate))
        keep[best] = True
        rescue_note[best] = "rescued_best_available_feature"

    reason = []
    for i in range(len(feature_names)):
        reasons = []
        if missing_rate[i] > missing_rate_threshold:
            reasons.append("high_missing_rate")
        if variance[i] <= variance_threshold:
            reasons.append("low_variance")
        if rescue_note[i]:
            reasons.append(str(rescue_note[i]))
        reason.append(";".join(reasons))

    report = pd.DataFrame({
        "Feature": list(feature_names),
        "Missing_Rate_Train": missing_rate,
        "Zero_Rate_Train": zero_rate,
        "Mean_Train": mean,
        "Std_Train": std,
        "Min_Train": min_val,
        "Max_Train": max_val,
        "Variance_Train": variance,
        "Keep": keep,
        "Drop_Reason": reason,
    })
    return keep.astype(bool), report


def _median_impute_values(x_train: np.ndarray) -> np.ndarray:
    """Implementation notes
    --------------------
    Estimate one median fill value per feature from training rows and handle unusable all-missing statistics according to the implemented fallback.
    
    Parameter notes
    ---------------
    x_train: Training-row feature matrix used to estimate preprocessing statistics.
    """
    with np.errstate(all="ignore"):
        values = np.nanmedian(x_train, axis=0)
    return np.where(np.isnan(values), 0.0, values).astype(np.float32)


def _mean_impute_values(x_train: np.ndarray) -> np.ndarray:
    """Implementation notes
    --------------------
    Estimate one mean fill value per feature from training rows, keeping the vector aligned with retained feature columns.
    
    Parameter notes
    ---------------
    x_train: Training-row feature matrix used to estimate preprocessing statistics.
    """
    with np.errstate(all="ignore"):
        values = np.nanmean(x_train, axis=0)
    return np.where(np.isnan(values), 0.0, values).astype(np.float32)


def _min_half_impute_values(x_train: np.ndarray) -> np.ndarray:
    """Implementation notes
    --------------------
    Estimate feature-wise half-minimum-positive fill values for the optional metabolomics imputation strategy. Use the implementation fallback for columns without usable positive observations.
    
    Parameter notes
    ---------------
    x_train: Training-row feature matrix used to estimate preprocessing statistics.
    """
    values = []
    for j in range(x_train.shape[1]):
        col = x_train[:, j]
        finite = col[np.isfinite(col)]
        finite = finite[finite > 0]
        if len(finite) == 0:
            values.append(0.0)
        else:
            values.append(float(np.min(finite) * 0.5))
    return np.asarray(values, dtype=np.float32)


def _fit_impute_values(x_train: np.ndarray, strategy: str) -> np.ndarray:
    """Implementation notes
    --------------------
    Select the configured column-wise missing-value strategy and fit its fill vector on training observations only.
    
    Parameter notes
    ---------------
    x_train: Training-row feature matrix used to estimate preprocessing statistics.
    """
    strategy = (strategy or "median").lower()
    if strategy == "median":
        return _median_impute_values(x_train)
    if strategy == "mean":
        return _mean_impute_values(x_train)
    if strategy == "min_half":
        return _min_half_impute_values(x_train)
    if strategy == "zero":
        return np.zeros(x_train.shape[1], dtype=np.float32)
    raise ValueError(f"Unsupported imputation strategy: {strategy}")


def _apply_impute(x: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Implementation notes
    --------------------
    Replace missing observations using the fitted feature-wise fill vector. Broadcasting requires the vector order to match the matrix columns.
    
    Parameter notes
    ---------------
    x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
    """
    values = np.asarray(values, dtype=np.float32)
    return np.where(np.isnan(x), values, x).astype(np.float32)


def _valid_savgol_window(n_features: int, requested: int, polyorder: int) -> Optional[int]:
    """Implementation notes
    --------------------
    Choose an admissible odd Savitzky-Golay window given feature count and polynomial order, or indicate that smoothing cannot be applied.
    """
    if savgol_filter is None:
        return None
    if n_features <= polyorder + 1:
        return None
    w = int(requested)
    if w % 2 == 0:
        w += 1
    w = min(w, n_features if n_features % 2 == 1 else n_features - 1)
    if w <= polyorder:
        w = polyorder + 2
        if w % 2 == 0:
            w += 1
    if w > n_features:
        return None
    return max(w, 3)


@dataclass
class BasePreprocessor:
    """Define the fitted preprocessing interface and shared feature/QC metadata.
        
    """
    modality: str
    feature_names: Optional[Sequence[str]] = None
    config: Mapping = field(default_factory=dict)

    fitted: bool = False
    n_original_features: int = 0
    keep_mask: Optional[np.ndarray] = None
    kept_feature_names: Optional[List[str]] = None
    output_feature_names: Optional[List[str]] = None
    qc_report_: Optional[pd.DataFrame] = None

    def fit(self, x: ArrayLike, train_idx: Sequence[int]):
        """Implementation notes
        --------------------
        Fit BasePreprocessor state using only the supplied training row indices. Store retained-feature names and data-dependent transformation parameters for reuse by transform(). The base-class method is an interface and raises NotImplementedError.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
        """
        raise NotImplementedError

    def transform(self, x: ArrayLike) -> np.ndarray:
        """Implementation notes
        --------------------
        Apply the fitted BasePreprocessor state without estimating new statistics. Preserve sample order and return features in the fitted output order. The base-class interface raises NotImplementedError.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        raise NotImplementedError

    def fit_transform(self, x: ArrayLike, train_idx: Sequence[int]) -> np.ndarray:
        """Implementation notes
        --------------------
        Fit transformation state using train_idx, then apply that state to the entire supplied matrix. Transforming all rows is safe only because fitting statistics are restricted to training rows.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
        """
        self.fit(x, train_idx)
        return self.transform(x)

    def get_feature_names(self) -> List[str]:
        """Implementation notes
        --------------------
        Return the fitted output feature names in transformation order. Raise when the names are unavailable because fitting has not completed.
        """
        if self.output_feature_names is None:
            raise RuntimeError(f"{self.modality} preprocessor is not fitted.")
        return list(self.output_feature_names)

    def get_qc_report(self) -> pd.DataFrame:
        """Implementation notes
        --------------------
        Return a copy of the stored feature QC table, or an empty table when no report exists, preventing callers from mutating internal report state.
        """
        if self.qc_report_ is None:
            return pd.DataFrame()
        return self.qc_report_.copy()


@dataclass
class SNPPreprocessor(BasePreprocessor):
    """Fit SNP retention, missing-value imputation and optional scaling using training rows.
        
    """
    impute_values_: Optional[np.ndarray] = None
    scaler_: Optional[object] = None
    # Checkpoints created before sentinel handling have no fitted missing codes.
    missing_codes_: Tuple[float, ...] = field(default=(), init=False, repr=False)

    def fit(self, x: ArrayLike, train_idx: Sequence[int]):
        """
        
        Current implementation
        ----------------------
        Normalize configured missing genotype codes on training rows before fitting QC, imputation and scaling. Save missing_codes_ so transform() applies the same interpretation to validation and external samples.
        """
        arr = _as_array(x)
        self.n_original_features = arr.shape[1]
        names = _safe_feature_names(self.feature_names, self.modality, arr.shape[1])
        train_idx = np.asarray(train_idx)
        cfg = dict(self.config)
        default_codes = SNP_MISSING_CODES if self.modality == "snp" else ()
        missing_codes = tuple(cfg.get("missing_codes", default_codes))
        train = normalize_snp_missing(arr[train_idx], missing_codes)

        keep, report = _fit_keep_mask(
            train, names,
            missing_rate_threshold=float(cfg.get("missing_rate_threshold", 1.0)),
            variance_threshold=float(cfg.get("variance_threshold", 0.0)),
        )
        self.keep_mask = keep
        self.kept_feature_names = [n for n, k in zip(names, keep) if k]

        kept_train = train[:, keep]
        self.impute_values_ = _fit_impute_values(kept_train, cfg.get("impute_strategy", "median"))
        train_imputed = _apply_impute(kept_train, self.impute_values_)

        self.scaler_ = _make_scaler(cfg.get("scaler", "standard"))
        if self.scaler_ is not None:
            self.scaler_.fit(train_imputed)

        self.output_feature_names = list(self.kept_feature_names)
        report["Modality"] = self.modality
        report["Transform"] = f"impute={cfg.get('impute_strategy', 'median')};scaler={cfg.get('scaler', 'standard')}"
        self.qc_report_ = report
        self.missing_codes_ = missing_codes
        self.fitted = True
        return self

    def transform(self, x: ArrayLike) -> np.ndarray:
        """
        
        Current implementation
        ----------------------
        Convert the stored missing codes on retained columns, then reuse fitted imputation values and scaling. Do not estimate replacement values from the validation rows.
        """
        if not self.fitted:
            raise RuntimeError("SNPPreprocessor must be fitted before transform.")
        arr = normalize_snp_missing(_as_array(x)[:, self.keep_mask], self.missing_codes_)
        out = _apply_impute(arr, self.impute_values_)
        if self.scaler_ is not None:
            out = self.scaler_.transform(out)
        return np.asarray(out, dtype=np.float32)


@dataclass
class MetabolomicsPreprocessor(BasePreprocessor):
    """Fit feature QC, clipping, log shifts, imputation and scaling for metabolic measurements.
        
    """
    lower_clip_: Optional[np.ndarray] = None
    upper_clip_: Optional[np.ndarray] = None
    log_shift_: Optional[np.ndarray] = None
    impute_values_: Optional[np.ndarray] = None
    scaler_: Optional[object] = None

    def _winsorize(self, arr: np.ndarray) -> np.ndarray:
        """Implementation notes
        --------------------
        Apply stored lower and upper training-fold clipping limits without recomputing quantiles on evaluation observations.
        
        Parameter notes
        ---------------
        arr: Numerical feature array with rows representing samples and columns representing features.
        """
        if self.lower_clip_ is None or self.upper_clip_ is None:
            return arr.astype(np.float32)
        return np.clip(arr, self.lower_clip_, self.upper_clip_).astype(np.float32)

    def _log_transform(self, arr: np.ndarray) -> np.ndarray:
        """Implementation notes
        --------------------
        Apply the selected metabolic log transform, including a training-fitted shift for auto_shift_log1p. Non-negative clipping protects log1p; the signed-log option follows a separate branch.
        
        Parameter notes
        ---------------
        arr: Numerical feature array with rows representing samples and columns representing features.
        """
        cfg = dict(self.config)
        if not bool(cfg.get("log_transform", True)):
            return arr.astype(np.float32)
        mode = str(cfg.get("log_mode", "auto_shift_log1p")).lower()
        if mode == "log1p":
            return np.log1p(np.maximum(arr, 0.0)).astype(np.float32)
        if mode == "auto_shift_log1p":
            shift = self.log_shift_
            return np.log1p(np.maximum(arr + shift, 0.0)).astype(np.float32)
        if mode == "signed_log1p":
            return (np.sign(arr) * np.log1p(np.abs(arr))).astype(np.float32)
        raise ValueError(f"Unsupported metabolomics log_mode: {mode}")

    def fit(self, x: ArrayLike, train_idx: Sequence[int]):
        """Implementation notes
        --------------------
        Fit MetabolomicsPreprocessor using training-row observations only. Store filtering, imputation and any configured scaling/transformation state. Validation rows are transformed later using this fitted state.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
        """
        arr = _as_array(x)
        self.n_original_features = arr.shape[1]
        names = _safe_feature_names(self.feature_names, self.modality, arr.shape[1])
        train_idx = np.asarray(train_idx)
        cfg = dict(self.config)

        keep, report = _fit_keep_mask(
            arr[train_idx], names,
            missing_rate_threshold=float(cfg.get("missing_rate_threshold", 0.40)),
            variance_threshold=float(cfg.get("variance_threshold", 1e-12)),
        )
        self.keep_mask = keep
        self.kept_feature_names = [n for n, k in zip(names, keep) if k]
        kept_train_raw = arr[train_idx][:, keep]

        if bool(cfg.get("winsorize", True)):
            low_q, high_q = cfg.get("winsor_limits", (0.01, 0.99))
            self.lower_clip_ = _nan_aware_quantile(kept_train_raw, float(low_q))
            self.upper_clip_ = _nan_aware_quantile(kept_train_raw, float(high_q))
            self.lower_clip_ = np.where(np.isfinite(self.lower_clip_), self.lower_clip_, -np.inf).astype(np.float32)
            self.upper_clip_ = np.where(np.isfinite(self.upper_clip_), self.upper_clip_, np.inf).astype(np.float32)
        else:
            self.lower_clip_ = None
            self.upper_clip_ = None

        clipped_train = self._winsorize(kept_train_raw)
        if bool(cfg.get("log_transform", True)) and str(cfg.get("log_mode", "auto_shift_log1p")).lower() == "auto_shift_log1p":
            with np.errstate(all="ignore"):
                min_train = np.nanmin(clipped_train, axis=0)
            min_train = np.where(np.isfinite(min_train), min_train, 0.0)
            self.log_shift_ = np.where(min_train <= 0, -min_train + 1e-6, 0.0).astype(np.float32)
        else:
            self.log_shift_ = np.zeros(clipped_train.shape[1], dtype=np.float32)

        train_transformed = self._log_transform(clipped_train)
        self.impute_values_ = _fit_impute_values(train_transformed, cfg.get("impute_strategy", "median"))
        train_imputed = _apply_impute(train_transformed, self.impute_values_)

        self.scaler_ = _make_scaler(cfg.get("scaler", "robust"))
        if self.scaler_ is not None:
            self.scaler_.fit(train_imputed)

        self.output_feature_names = list(self.kept_feature_names)
        report["Modality"] = self.modality
        report["Transform"] = (
            f"winsorize={cfg.get('winsorize', True)};"
            f"log={cfg.get('log_transform', True)}:{cfg.get('log_mode', 'auto_shift_log1p')};"
            f"impute={cfg.get('impute_strategy', 'median')};"
            f"scaler={cfg.get('scaler', 'robust')}"
        )
        self.qc_report_ = report
        self.fitted = True
        return self

    def transform(self, x: ArrayLike) -> np.ndarray:
        """Implementation notes
        --------------------
        Apply the stored MetabolomicsPreprocessor transformation without refitting. Input columns must match the original fitting layout; output columns follow the retained names and optional reduction.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        if not self.fitted:
            raise RuntimeError("MetabolomicsPreprocessor must be fitted before transform.")
        arr = _as_array(x)[:, self.keep_mask]
        out = self._winsorize(arr)
        out = self._log_transform(out)
        out = _apply_impute(out, self.impute_values_)
        if self.scaler_ is not None:
            out = self.scaler_.transform(out)
        return np.asarray(out, dtype=np.float32)


@dataclass
class SpectralPreprocessor(BasePreprocessor):
    """Fit spectral QC, optional smoothing/derivative processing, scaling and optional PCA.
        
    """
    impute_values_: Optional[np.ndarray] = None
    scaler_: Optional[object] = None
    pca_: Optional[PCA] = None
    pca_report_: Optional[pd.DataFrame] = None
    actual_sg_window_: Optional[int] = None

    def _smooth_or_derivative(self, arr: np.ndarray) -> np.ndarray:
        """Implementation notes
        --------------------
        Apply configured spectral smoothing or derivative processing along the feature axis. The supplied feature ordering determines which columns are treated as neighbors.
        
        Parameter notes
        ---------------
        arr: Numerical feature array with rows representing samples and columns representing features.
        """
        cfg = dict(self.config)
        smooth = bool(cfg.get("smooth", True))
        derivative_order = int(cfg.get("derivative_order", 0))
        if (not smooth and derivative_order <= 0) or savgol_filter is None:
            if derivative_order > 0:
                # Fallback if SciPy is unavailable: use numpy gradient.
                out = arr.astype(np.float32)
                for _ in range(derivative_order):
                    out = np.gradient(out, axis=1).astype(np.float32)
                return out
            return arr.astype(np.float32)

        polyorder = int(cfg.get("sg_polyorder", 2))
        window = self.actual_sg_window_
        if window is None:
            return arr.astype(np.float32)
        deriv = derivative_order if derivative_order > 0 else 0
        return savgol_filter(arr, window_length=window, polyorder=polyorder, deriv=deriv, axis=1).astype(np.float32)

    def fit(self, x: ArrayLike, train_idx: Sequence[int]):
        """Implementation notes
        --------------------
        Fit SpectralPreprocessor using training-row observations only. Store filtering, imputation and any configured scaling/transformation state. Validation rows are transformed later using this fitted state.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
        """
        arr = _as_array(x)
        self.n_original_features = arr.shape[1]
        names = _safe_feature_names(self.feature_names, self.modality, arr.shape[1])
        train_idx = np.asarray(train_idx)
        cfg = dict(self.config)

        keep, report = _fit_keep_mask(
            arr[train_idx], names,
            missing_rate_threshold=float(cfg.get("missing_rate_threshold", 0.30)),
            variance_threshold=float(cfg.get("variance_threshold", 1e-12)),
        )
        self.keep_mask = keep
        self.kept_feature_names = [n for n, k in zip(names, keep) if k]
        kept_train = arr[train_idx][:, keep]

        self.impute_values_ = _fit_impute_values(kept_train, cfg.get("impute_strategy", "median"))
        train_imputed = _apply_impute(kept_train, self.impute_values_)

        self.actual_sg_window_ = _valid_savgol_window(
            n_features=train_imputed.shape[1],
            requested=int(cfg.get("sg_window", 7)),
            polyorder=int(cfg.get("sg_polyorder", 2)),
        )
        train_signal = self._smooth_or_derivative(train_imputed)

        self.scaler_ = _make_scaler(cfg.get("scaler", "standard"))
        if self.scaler_ is not None:
            self.scaler_.fit(train_signal)
            train_scaled = self.scaler_.transform(train_signal).astype(np.float32)
        else:
            train_scaled = train_signal.astype(np.float32)

        reduction = str(cfg.get("reduction", "none")).lower()
        if reduction == "pca":
            n_components = min(int(cfg.get("n_components", 128)), train_scaled.shape[0], train_scaled.shape[1])
            if n_components < 1:
                n_components = 1
            self.pca_ = PCA(n_components=n_components, random_state=int(cfg.get("random_state", 42)))
            self.pca_.fit(train_scaled)
            self.output_feature_names = [f"spectral_pc{i+1}" for i in range(n_components)]
            self.pca_report_ = pd.DataFrame({
                "Component": self.output_feature_names,
                "Explained_Variance_Ratio": self.pca_.explained_variance_ratio_,
                "Cumulative_Explained_Variance_Ratio": np.cumsum(self.pca_.explained_variance_ratio_),
            })
        elif reduction in {"none", "no", "identity"}:
            self.pca_ = None
            self.output_feature_names = list(self.kept_feature_names)
            self.pca_report_ = None
        else:
            raise ValueError(f"Unsupported spectral reduction: {reduction}. Use 'none' or 'pca'.")

        report["Modality"] = self.modality
        report["Transform"] = (
            f"impute={cfg.get('impute_strategy', 'median')};"
            f"smooth={cfg.get('smooth', True)};"
            f"sg_window={self.actual_sg_window_};"
            f"sg_polyorder={cfg.get('sg_polyorder', 2)};"
            f"derivative={cfg.get('derivative_order', 0)};"
            f"scaler={cfg.get('scaler', 'standard')};"
            f"reduction={reduction}"
        )
        self.qc_report_ = report
        self.fitted = True
        return self

    def transform(self, x: ArrayLike) -> np.ndarray:
        """Implementation notes
        --------------------
        Apply the stored SpectralPreprocessor transformation without refitting. Input columns must match the original fitting layout; output columns follow the retained names and optional reduction.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        if not self.fitted:
            raise RuntimeError("SpectralPreprocessor must be fitted before transform.")
        arr = _as_array(x)[:, self.keep_mask]
        out = _apply_impute(arr, self.impute_values_)
        out = self._smooth_or_derivative(out)
        if self.scaler_ is not None:
            out = self.scaler_.transform(out)
        if self.pca_ is not None:
            out = self.pca_.transform(out)
        return np.asarray(out, dtype=np.float32)

    def get_pca_report(self) -> pd.DataFrame:
        """Implementation notes
        --------------------
        Return a copy of PCA explained-variance diagnostics when reduction was fitted, otherwise return an empty table.
        """
        if self.pca_report_ is None:
            return pd.DataFrame()
        return self.pca_report_.copy()


class MultiModalPreprocessor:
    """Fold-fitted preprocessing container for all selected modalities.
    
    Coordinate fitted modality preprocessors and preserve feature concatenation order across training, inference and attribution.
    """

    def __init__(
        self,
        input_modalities: Sequence[str],
        config: Optional[Mapping[str, Mapping]] = None,
        feature_names_by_modality: Optional[Mapping[str, Sequence[str]]] = None,
    ):
        """Implementation notes
        --------------------
        Initialize MultiModalPreprocessor, validate the supplied configuration and create its persistent state/layers. Construction does not perform model training or fit data-dependent statistics.
        
        Parameter notes
        ---------------
        input_modalities: Ordered modality names to include; this order also defines concatenated feature blocks.
        config: Configuration mapping; read its modality-specific options before fitting.
        """
        self.input_modalities = list(input_modalities)
        self.config = merge_preprocess_config(config)
        self.feature_names_by_modality = dict(feature_names_by_modality or {})
        self.preprocessors: Dict[str, BasePreprocessor] = {}
        self.fitted = False

    def _make_preprocessor(self, modality: str, x: ArrayLike) -> BasePreprocessor:
        """Implementation notes
        --------------------
        Dispatch to SNP, metabolomics or spectral preprocessing using the corresponding feature names and configuration. Unknown table-like modalities use the SNP-style fallback.
        
        Parameter notes
        ---------------
        x: Input feature tensor/array; preserve sample order and the feature layout required by this method.
        """
        names = self.feature_names_by_modality.get(modality)
        cfg = self.config.get(modality, {})
        if modality == "snp":
            return SNPPreprocessor(modality="snp", feature_names=names, config=cfg)
        if modality == "metab":
            return MetabolomicsPreprocessor(modality="metab", feature_names=names, config=cfg)
        if modality == "spectral":
            return SpectralPreprocessor(modality="spectral", feature_names=names, config=cfg)
        # Fallback: table-like modality.
        return SNPPreprocessor(modality=modality, feature_names=names, config=cfg)

    def fit(self, data_by_modality: Mapping[str, Optional[ArrayLike]], train_idx: Sequence[int]):
        """Implementation notes
        --------------------
        Fit MultiModalPreprocessor using training-row observations only. Store filtering, imputation and any configured scaling/transformation state. Validation rows are transformed later using this fitted state.
        
        Parameter notes
        ---------------
        train_idx: Integer row positions used for fitting; validation rows must not enter these statistics.
        """
        self.preprocessors = {}
        for modality in self.input_modalities:
            x = data_by_modality.get(modality)
            if x is None:
                continue
            proc = self._make_preprocessor(modality, x)
            proc.fit(x, train_idx)
            self.preprocessors[modality] = proc
        if len(self.preprocessors) == 0:
            raise ValueError("No valid modality was fitted. Check input_modalities and provided data.")
        self.fitted = True
        return self

    def transform_blocks(self, data_by_modality: Mapping[str, Optional[ArrayLike]]) -> Dict[str, np.ndarray]:
        """Implementation notes
        --------------------
        Transform each selected modality using its stored preprocessor and return an ordered modality-to-array mapping. This preserves block boundaries needed for model dimensions and SHAP metadata.
        """
        if not self.fitted:
            raise RuntimeError("MultiModalPreprocessor must be fitted before transform.")
        blocks = {}
        for modality in self.input_modalities:
            if modality not in self.preprocessors:
                continue
            x = data_by_modality.get(modality)
            if x is None:
                continue
            blocks[modality] = self.preprocessors[modality].transform(x)
        return blocks

    def transform_concat(self, data_by_modality: Mapping[str, Optional[ArrayLike]]) -> np.ndarray:
        """Implementation notes
        --------------------
        Concatenate transformed modality blocks along the feature axis in input_modalities order. The model slices this same order; changing it silently changes the interpretation of encoder inputs.
        """
        blocks = self.transform_blocks(data_by_modality)
        ordered = [blocks[m] for m in self.input_modalities if m in blocks]
        if len(ordered) == 0:
            raise ValueError("No transformed blocks available.")
        return np.concatenate(ordered, axis=1).astype(np.float32)

    def get_input_dims(self) -> Dict[str, int]:
        """Implementation notes
        --------------------
        Return the retained output width of each selected modality for constructing model encoders and slicing concatenated input tensors.
        """
        return {m: len(self.preprocessors[m].get_feature_names()) for m in self.input_modalities if m in self.preprocessors}

    def get_feature_names_by_modality(self) -> Dict[str, List[str]]:
        """Implementation notes
        --------------------
        Return a modality-keyed mapping of fitted output names, preserving the column order expected by the encoders.
        """
        return {m: self.preprocessors[m].get_feature_names() for m in self.input_modalities if m in self.preprocessors}

    def get_flat_feature_names_and_modalities(self) -> Tuple[List[str], List[str]]:
        """Implementation notes
        --------------------
        Flatten fitted feature identifiers and their modality labels in concatenation order. The parallel lists map each input/SHAP column back to its original measurement type.
        """
        feature_names: List[str] = []
        feature_modalities: List[str] = []
        for modality in self.input_modalities:
            if modality not in self.preprocessors:
                continue
            names = self.preprocessors[modality].get_feature_names()
            feature_names.extend(names)
            feature_modalities.extend([modality] * len(names))
        return feature_names, feature_modalities

    def get_qc_reports(self) -> Dict[str, pd.DataFrame]:
        """Implementation notes
        --------------------
        Collect the QC reports from fitted modality preprocessors into a modality-keyed mapping for inspection and export.
        """
        return {m: proc.get_qc_report() for m, proc in self.preprocessors.items()}

    def save_reports(self, out_dir: str, fold: Optional[int] = None) -> List[str]:
        """Implementation notes
        --------------------
        Write available modality QC tables and optional spectral PCA reports to the requested directory. Include the fold suffix when supplied and return generated file paths.
        
        Parameter notes
        ---------------
        fold: Fold identifier used in diagnostic records and output filenames.
        """
        os.makedirs(out_dir, exist_ok=True)
        suffix = f"_fold{fold}" if fold is not None else ""
        paths = []
        for modality, proc in self.preprocessors.items():
            qc = proc.get_qc_report()
            if not qc.empty:
                path = os.path.join(out_dir, f"{modality}_qc_report{suffix}.csv")
                qc.to_csv(path, index=False, encoding="utf-8-sig")
                paths.append(path)
            if isinstance(proc, SpectralPreprocessor):
                pca = proc.get_pca_report()
                if not pca.empty:
                    path = os.path.join(out_dir, f"spectral_pca_report{suffix}.csv")
                    pca.to_csv(path, index=False, encoding="utf-8-sig")
                    paths.append(path)
        return paths


def load_observed_phenotype(
    phenos_path: str | Path,
    target_trait: str,
    *,
    missing_values: Sequence[float] = (),
) -> pd.DataFrame:
    """Read one trait and exclude missing outcomes before sample alignment.
    
    Current implementation
    ----------------------
    This helper expects an id_name column, validates unique nonempty identifiers and numeric targets, and removes missing outcomes. It is optional: the existing training entry point still calls utils.load_data.load_phenotype.
    """
    return _load_phenotype_values(phenos_path, target_trait, missing_values).dropna().to_frame()


def load_mean_imputed_phenotype(
    phenos_path: str | Path,
    target_trait: str,
    *,
    missing_values: Sequence[float] = (-9,),
) -> pd.DataFrame:
    """Reproduce Rice490 mean filling across the whole cohort before CV.
    
    Current implementation
    ----------------------
    Compatibility helper only: mean filling uses the complete cohort before cross-validation and is not fold-fitted label imputation. It is not enabled automatically by replacing this module.
    """
    values = _load_phenotype_values(phenos_path, target_trait, missing_values)
    if values.hasnans:
        values = values.fillna(round(float(values.mean()), 4))
    return values.to_frame()


def _load_phenotype_values(
    phenos_path: str | Path,
    target_trait: str,
    missing_values: Sequence[float],
) -> pd.Series:
    """
    
    Current implementation
    ----------------------
    Preserve identifiers as strings, reject duplicates, invalid numeric values and infinite targets, and map only the supplied missing-value sentinels to NaN. Require at least one observed target.
    """
    table = pd.read_csv(phenos_path, dtype={"id_name": "string"})
    if "id_name" not in table or target_trait not in table:
        raise KeyError(f"Expected 'id_name' and {target_trait!r} in {phenos_path}.")

    ids = table["id_name"].str.strip().str.replace(r"\.0$", "", regex=True)
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Missing or duplicate sample IDs in {phenos_path}.")

    raw = table[target_trait]
    values = pd.to_numeric(raw, errors="coerce")
    if (raw.notna() & values.isna()).any():
        raise ValueError(f"Unexpected non-numeric values in trait {target_trait!r}.")

    values = values.mask(values.isin(missing_values))
    if np.isinf(values).any():
        raise ValueError(f"Infinite values in trait {target_trait!r}.")
    if not values.notna().any():
        raise ValueError(f"Trait {target_trait!r} contains no observed values.")
    return values.set_axis(pd.Index(ids, name="id_name"))


def recode_rice_vcf(vcf_path: str | Path, marker_ids: Sequence[str]) -> pd.DataFrame:
    """Export one diploid dosage column per ALT from a conventional VCF.
    
    Columns use ``marker_id:ALTn`` with 1-based ALT indices. Marker order comes
    from the caller and sample order comes from the VCF. Partial and complete
    missing genotypes are represented by NaN. The historical Rice490 input
    uses the project's recoded dosage convention and must retain that encoding.
    
    Current implementation
    ----------------------
    Parse conventional VCF genotypes into separate diploid dosage columns for each ALT allele. This is an optional conversion utility and is not a replacement for the historical Rice490 project encoding.
    """
    wanted = set(marker_ids)
    if not wanted or len(wanted) != len(marker_ids):
        raise ValueError("Provide a non-empty list of unique marker IDs.")

    path = Path(vcf_path)
    opener = gzip.open if path.suffix == ".gz" else open
    sample_ids = None
    found: Dict[str, Tuple[np.ndarray, List[str]]] = {}
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            if line.startswith("#CHROM\t"):
                sample_ids = line.rstrip("\r\n").split("\t")[9:]
                if not sample_ids or len(set(sample_ids)) != len(sample_ids):
                    raise ValueError("The VCF must contain samples with unique IDs.")
            if line.startswith("#"):
                continue

            chrom, pos, identifier, remainder = line.split("\t", 3)
            marker = f"{chrom}:{pos}" if identifier == "." else identifier
            if marker not in wanted:
                continue
            if sample_ids is None or marker in found:
                raise ValueError(f"Missing VCF header or duplicate record for {marker!r}.")

            fields = remainder.rstrip("\r\n").split("\t")
            alternate = fields[1].split(",")
            if "DEL" in alternate:
                raise ValueError(f"Record {marker!r} uses literal ALT=DEL. Use the project's recoded dosage convention.")
            format_names = fields[5].split(":")
            sample_values = fields[6:]
            if alternate == ["."] or "GT" not in format_names or len(sample_values) != len(sample_ids):
                raise ValueError(f"Incomplete ALT, GT, or sample fields for {marker!r}.")

            dosage = _diploid_alt_dosages(sample_values, format_names.index("GT"), len(alternate), marker)
            names = [f"{marker}:ALT{i}" for i in range(1, len(alternate) + 1)]
            found[marker] = dosage, names

    if sample_ids is None:
        raise ValueError("The VCF has no sample header.")
    missing = wanted - found.keys()
    if missing:
        raise ValueError(f"{len(missing)} requested loci are absent from the VCF: {sorted(missing)[:5]}.")

    blocks, names = zip(*(found[marker] for marker in marker_ids))
    return pd.DataFrame(
        np.concatenate(blocks, axis=1),
        index=pd.Index(sample_ids, name="id_name"),
        columns=[name for group in names for name in group],
    )


def _diploid_alt_dosages(samples: Sequence[str], gt_idx: int, n_alt: int, marker: str) -> np.ndarray:
    """
    
    Current implementation
    ----------------------
    Return a samples-by-ALT dosage matrix. Count each non-reference allele in complete diploid calls; partial or complete missing calls remain NaN. Reject malformed ploidy and ALT indices beyond the record allele count.
    """
    dosage = np.full((len(samples), n_alt), np.nan, dtype=np.float32)
    for index, sample in enumerate(samples):
        fields = sample.split(":")
        if fields == ["."]:
            continue
        if len(fields) <= gt_idx:
            raise ValueError(f"GT field missing for a sample at {marker!r}.")

        alleles = fields[gt_idx].replace("|", "/").split("/")
        if "." in alleles:
            continue
        if len(alleles) != 2 or not all(allele.isdecimal() for allele in alleles):
            raise ValueError(f"Expected a diploid GT at {marker!r}, found {fields[gt_idx]!r}.")
        indices = [int(allele) for allele in alleles]
        if max(indices) > n_alt:
            raise ValueError(f"GT allele index exceeds ALT count at {marker!r}.")
        dosage[index] = 0
        for allele in indices:
            if allele:
                dosage[index, allele - 1] += 1
    return dosage
