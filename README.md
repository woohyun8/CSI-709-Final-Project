# Does a Cell-Type Classifier Know When It's Wrong? Calibration and Abstention Across Three Studies

CSI 709 / CSS 717 Final Project, Woohyun Song

A logistic regression classifier labels blood cells from single-cell RNA sequencing as one of four types: T cell, B cell, NK cell or monocyte.
Temperature scaling adjusts its confidence, and an abstention rule skips a cell when confidence is below a threshold.
Everything is fit on one study (NYGC, 8 donors) and then applied unchanged to two other studies (Tabula Sapiens and OneK1K).

**Research questions**

1. Calibration: does temperature scaling fit on one held-out donor still work on other studies?
2. Abstention: does the threshold set on that donor (at most 0.05% wrong among labeled cells) still hold on other studies?

---

## Project structure

```
README.md
config.py                    all settings in one place (run mode, paths, model and V&V settings)
environment.yml              analysis environment (csi709)
environment-census.yml       download-only environment for OneK1K (census)
src/
  model.py                   model code: data loading, label mapping, preprocessing, classifier,
                             temperature scaling, abstention, metrics
  vv.py                      V&V code: leakage test, marker-gene label check, donor-split experiment, model swap
notebooks/
  00_download_data.ipynb     downloads the three datasets (census kernel)
  01_model.ipynb             the model on the baseline donor split, and a worked example
  02_vv.ipynb                all verification and validation analyses
scripts/make_figures.py      pipeline and worked-example figures used in the slides and paper
results/                     tables (CSV) and figures (PNG) written by the notebooks
figures/                     figures written by scripts/make_figures.py
data/                        not in the repository (see "Data")
```

## 1. Setup

Requires conda (Anaconda or Miniconda).

```bash
conda env create -f environment.yml          # analysis environment
conda activate csi709
python -m ipykernel install --user --name csi709 --display-name "csi709"

conda env create -f environment-census.yml   # only for downloading the data
conda activate census
python -m ipykernel install --user --name census --display-name "census (download only)"
```

The download uses its own environment so that `cellxgene-census` does not change package versions in the analysis environment.

## 2. Data

All three datasets come from CZ CELLxGENE. They are public, and no account or login is needed. Open `notebooks/00_download_data.ipynb` with the **census** kernel and run all cells. It saves:

| Dataset | Role | Source | File |
|---|---|---|---|
| NYGC PBMC (Hao et al. 2021) | training, calibration, test | [collection](https://cellxgene.cziscience.com/collections/b0cf0afa-ec40-4d65-b570-ed4ceacc6813) | `data/raw/nygc_multimodal_pbmc.h5ad` |
| Tabula Sapiens, Blood (TS Consortium 2022) | external test | [collection](https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5) | `data/raw/tabula_sapiens_blood.h5ad` |
| OneK1K (Yazar et al. 2022) | external test | CELLxGENE Census `2025-11-08`, dataset `3faad104-2ab8-4434-816d-474d8d2641db` | `data/onek1k_50donors.h5ad` |

**Copy of the data.** The three files are also on [OneDrive](https://gmuedu-my.sharepoint.com/:f:/r/personal/wsong8_gmu_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Fwsong8%5Fgmu%5Fedu%2FDocuments%2Fdata&share=cgrfs5kAGFIoRIIbtTEKH2mjEgUDOnbT0QD659X3%5FQymqtRIiA). Anyone with the link can download them. Download the `data` folder and put it in the project root, so that the files are at the paths in the table above. You can then skip `00_download_data.ipynb`.

OneK1K is too large to download in full (about 980 donors), so 50 donors are picked at random and pulled with the CELLxGENE Census API (Census release 2025-11-08, seed 709), giving 61,434 cells. The download runs in chunks of 5 donors and picks up where it stopped if the connection drops. OneK1K labels in CELLxGENE were assigned by Azimuth, whose PBMC reference is the NYGC dataset, so OneK1K follows the same labeling rules as NYGC.

## 3. Run

Open the notebooks with the **csi709** kernel. The run mode is set at the top of `config.py`:

| Setting | Meaning |
|---|---|
| `SMOKE = True` | Smoke test: a small random subsample (600 NYGC cells per donor, 6,000 TS cells, 6,000 OneK1K cells) and 2 donor splits per training size. Writes to `results_smoke/`. It only checks that the code runs from start to finish, so the numbers should not be read as results.
| `SMOKE = False` | Full run on all cells and all 119 donor splits. Writes to `results/`. |
| `RERUN = False` | Load the saved CSVs of the two long experiments (`02_vv.ipynb` Sections 5 and 6) instead of rerunning them. |

**Smoke test** (about 4 minutes)

1. In `config.py`, set `SMOKE = True` and `RERUN = True`.
2. Run All in `01_model.ipynb`, then Run All in `02_vv.ipynb`. Every cell should finish without errors. Section 1 of `02_vv.ipynb` prints `all checks passed` and Section 2 prints `leakage test passed`.

**Full workflow** (reproduces the reported results)

1. In `config.py`, set `SMOKE = False` and `RERUN = True`.
2. Run All in `01_model.ipynb` (about 3 minutes), then in `02_vv.ipynb` (about 30 minutes on an Apple Silicon Mac).
3. Optional: `python scripts/make_figures.py` from the project root recreates the files in `figures/`.

Total run time, settings and package versions are saved to `results/run_info.txt`.

## 4. Model (`src/model.py`, `01_model.ipynb`)

| Step | What it does | Fit on |
|---|---|---|
| Labels | Cell Ontology IDs mapped to 4 classes, same map for all datasets | |
| Normalize | each cell scaled to 10,000 counts, then log(1 + x) | nothing (applied to each cell separately) |
| Select + scale | 20,253 genes shared by all three datasets; 2,000 most variable genes; each gene divided by its SD | training donors |
| Classifier | logistic regression (random forest and MLP in the model swap) | training donors |
| Calibrate | scores divided by one temperature T, chosen to minimize the negative log-likelihood | calibration donor P1 |
| Abstain | skip a cell if its top calibrated probability is below the threshold; the threshold is the lowest cutoff at which at most 0.05% of P1's labeled cells are wrong | calibration donor P1 |

Baseline donor split: train P3-P7, calibration P1, test P2 and P8.
**Assumptions:** cell types look similar across people; the labels that come with each dataset are correct; one donor is enough to set T and the threshold. Each is tested in `02_vv.ipynb`.

## 5. Verification and validation (`src/vv.py`, `02_vv.ipynb`)

| Section | Technique | Type | Why |
|---|---|---|---|
| 1 | Assertions: cell and gene counts, the four labels, probabilities add up to 1, the threshold meets 0.05% on P1 | Verification | stops the run if a count or value is off, even when the code runs without errors |
| 2 | Leakage test: remove the test donors, or shuffle their labels, then refit | Verification | if the fit had used the test donors, removing or shuffling them would change the genes, T or threshold |
| 3 | Label check with marker genes (no model input) | Validation | tests whether the dataset labels are accurate |
| 4 | Two external studies, no refitting | Validation | tests whether T and the threshold still work on new studies. OneK1K shares NYGC's labeling rules and TS does not |
| 5 | All 119 ways to pick 5 to 1 training donors from P2-P8 (P1 fixed for calibration) | Validation | tests whether results depend on which donors were chosen for training |
| 6 | Model swap: logistic regression, random forest, MLP (no tuning) | Validation | checks whether errors come from the model or from the data |

Donor-level splits (never cell-level) are used throughout, because cells from the same person look alike.

**Label-suspect rule:** a cell labeled T cell is flagged when it has no CD3D and no CD3G counts but has KLRF1 or FCGR3A counts.
"Clean" sets are the external datasets with flagged cells removed. The same rule is applied to both external studies.

## 6. Outputs (`results/`)

| File | Notebook | Content |
|---|---|---|
| `reliability_nygc.png`, `risk_coverage_nygc.png` | 01 | baseline calibration and abstention on the NYGC test donors |
| `worked_examples_three_models.csv` | 01 | three example cells through LR, RF and MLP |
| `ts_label_check.png` | 02, Section 3 | marker genes in passed, flagged and NK cells (Tabula Sapiens) |
| `baseline_metrics_all_sets.csv`, `baseline_abstention_all_sets.csv` | 02, Section 4 | accuracy, calibration and abstention on all evaluation sets |
| `reliability_all_sets.png`, `risk_coverage_all_sets.png` | 02, Section 4 | the same results as figures, for all five evaluation sets |
| `reliability_simple.png`, `risk_coverage_simple.png` | 02, Section 4 | simplified figures used in the slides and paper |
| `train_size_experiment.csv`, `train_size_summary.csv`, `train_size_target_met.csv`, `train_size_nygc.png` | 02, Section 5 | 119 donor splits: one row per split, summaries, share of splits meeting the target |
| `model_comparison.csv`, `model_comparison_summary.csv`, `model_comparison_k5.csv`, `model_comparison.png` | 02, Section 6 | model swap on the same splits; table for 5 training donors |
| `final_summary_k5.csv`, `run_info.txt` | 02, Section 7 | summary for 5 training donors; run time and package versions |

## 7. References

- Hao, Y. et al. (2021). Integrated analysis of multimodal single-cell data. *Cell* 184, 3573-3587. https://doi.org/10.1016/j.cell.2021.04.048
- The Tabula Sapiens Consortium (2022). The Tabula Sapiens: a multiple-organ, single-cell transcriptomic atlas of humans. *Science* 376, eabl4896. https://doi.org/10.1126/science.abl4896
- Yazar, S. et al. (2022). Single-cell eQTL mapping identifies cell type-specific genetic control of autoimmune disease. *Science* 376, eabf3041. https://doi.org/10.1126/science.abf3041
- CZ CELLxGENE Discover and Census (version 2025-11-08). https://cellxgene.cziscience.com
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. ICML, PMLR 70, 1321-1330. https://proceedings.mlr.press/v70/guo17a.html
- Wolf, F. A., Angerer, P. and Theis, F. J. (2018). SCANPY: large-scale single-cell gene expression data analysis. *Genome Biology* 19, 15. https://doi.org/10.1186/s13059-017-1382-0
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12, 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html
