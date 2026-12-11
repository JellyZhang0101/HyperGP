# HyperRice / HyperGP

Core source code for multimodal crop phenotype prediction using SNP, metabolomic
and hyperspectral measurements. The main model is implemented in
`models/Transformer.py` and `models/Trans_modules.py`.

## Included files

- `train.py`: dataset configuration, preprocessing, tenfold cross-validation,
  training, evaluation, checkpoint export and optional SHAP analysis.
- `utils/load_data.py`: data loading, sample alignment and data loaders.
- `utils/Datasets.py`: cross-validation data-loader interface.
- `utils/preprocess.py`: preprocessing fitted within each training fold.
- `utils/EarlyStopping.py`: early-stopping implementation.
- `utils/shap.py`: feature attribution and result export.
- `models/Transformer.py`: the HyperGP model used by the training entry point.
- `models/Trans_modules.py`: modality encoders and fusion components used by HyperGP.
- `models/__init__.py`: model package initialization.

Only the HyperGP model is included in this release.

## Installation

Create a Python environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Dependency versions are not pinned in this initial source package. Select a
PyTorch installation compatible with your hardware and record the environment
used for reproduction.

## Data and configuration

Raw datasets, trained weights, logs and manuscript materials are not included.
Provide the input files locally and edit `DATASET_NAME` and the paths in
`DATASET_CONFIGS` in `train.py`. The current default dataset is `maize342`.

The rice configuration expects a phenotype CSV, a selected-SNP CSV, a metabolic
table and a hyperspectral table. The maize configuration expects the analogous
four inputs. Their expected filenames are given in `DATASET_CONFIGS`.
The phenotype loader currently reads sample identifiers from the second CSV
column. The SNP loader reads identifiers from the first CSV column. Metabolic
and hyperspectral loading follows the formats handled in `utils/load_data.py`;
arbitrary tables may require adaptation. Align accession identifiers across
inputs before training.

Review `MODALITY_COMBINATIONS`, the training settings and the optional output
flags before running. SHAP is imported by the training entry point and is
included as a dependency even if attribution is disabled.

## Run

Run from the repository root so that relative input paths resolve correctly:

```bash
python train.py
```

Results are written under the `logs/` directory created by the training script.
This release package has been checked for Python syntax and completeness of its
project-local imports. A complete training run was not performed as part of
packaging.

## Preprocessing update (2026-12-10)

`utils/preprocess.py` now incorporates the supplied `preprocess_optimized.py`.
SNP missing codes (default: -1) are converted to NaN before fitting QC,
imputation and scaling on training rows. The stored missing-code interpretation
is reused during transformation. Existing imports and callable interfaces are
retained; detailed English documentation is preserved.

The module also provides optional phenotype readers and a conventional VCF
dosage converter. These are not automatically activated in `train.py`.
In particular, `load_mean_imputed_phenotype` reproduces legacy cohort-wide
pre-CV mean filling and must not be described as training-fold target imputation.
The existing phenotype loader and dataset paths are unchanged.

Preprocessing changes can alter retained SNPs and fitted model inputs. Retrain
models with this version when evaluating the fix; do not treat old saved
preprocessors or weights as results produced by the updated workflow.
