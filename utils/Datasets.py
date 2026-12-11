"""Compatibility interfaces for explicit train/validation row indices and fold generation. Numerical preprocessing and tensor construction are delegated to utils.load_data; callers must align sample order before splitting.
"""

from sklearn.model_selection import KFold
import numpy as np
from utils.load_data import create_dataloaders_by_index as dataloader


def create_dataloaders_by_index(
    snp,
    metab,
    spectral,
    phenos,
    train_idx,
    val_idx,
    device='cuda',
    batch_size=32,
    input_modalities=("snp",),
    **kwargs,
):
    """Thin wrapper kept for backwards compatibility.
    
    Implementation notes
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
    **kwargs: Additional keyword options forwarded to the underlying implementation.
    """
    return dataloader(
        snp, metab, spectral, phenos, train_idx, val_idx,
        device=device,
        batch_size=batch_size,
        input_modalities=input_modalities,
        **kwargs,
    )


def generate_kfold_indices(n_samples, n_splits=10, seed=42):
    """Implementation notes
    --------------------
    Return the iterator of shuffled K-fold training/validation index pairs. The local random_state makes the partition reproducible for the same sample count and order.
    
    Parameter notes
    ---------------
    seed: Random seed controlling the random-number generator used here.
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return kf.split(range(n_samples))


def split_indices_fixed(sample_num, val_per_fold=50):
    """Implementation notes
    --------------------
    Randomly permute sample indices and create successive validation blocks of at most val_per_fold rows, using all remaining indices for training. The final block can be smaller; this is not necessarily an equal-size K-fold split. Randomness follows the global NumPy generator.
    """
    indices = np.random.permutation(sample_num)
    folds = []
    start = 0
    while start < sample_num:
        end = min(start + val_per_fold, sample_num)
        val_idx = indices[start:end]
        train_idx = np.setdiff1d(indices, val_idx)
        folds.append((train_idx, val_idx))
        start = end
    return folds
