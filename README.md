# Calibrated Cell-Type Annotation with Abstention: Verification and Validation Across Studies

CSI 709 / CSS 717 Final Project, Woohyun Song

A logistic regression classifier labels single cells from blood (scRNA-seq) as one of four types: T cell, B cell, NK cell or monocyte.
Temperature scaling calibrates its confidence, and an abstention rule withholds a label when confidence is low.
Everything is fit on one study (NYGC, 8 donors) and then applied unchanged to two independent studies (Tabula Sapiens and OneK1K) to test whether the calibration and the abstention guarantee still hold.

**Research questions**

1. Does calibration fit on held-out NYGC donors still hold on an external study?
2. Does abstention keep the error rate among labeled cells at or below a target (0.05%) on an external study?

**Main findings** (details in the paper)

- Within NYGC the model is almost perfect, even when trained on one donor, and the abstention rule meets its target in most splits.
- On both external studies the abstention target is missed, for all three classifiers (LR, RF, MLP) and all 119 donor splits.
- On OneK1K the confidence signal still works (abstention removes about 90% of errors) but the threshold set on NYGC is too lenient. On Tabula Sapiens most errors are made with near-full confidence, so abstention cannot catch them.
- 28% of Tabula Sapiens "T cells" look like NK cells by marker genes, so the external reference labels also had to be checked.

---

## Repository structure

```
README.md
environment.yml               analysis environment (csi709)
environment-census.yml        download-only environment for OneK1K (census)
data/                         not in the repository; see "Data" below
  raw/nygc_multimodal_pbmc.h5ad
  raw/tabula_sapiens_blood.h5ad
  onek1k_50donors.h5ad
notebooks/
  00_download_third_dataset.ipynb   downloads 50 OneK1K donors from CELLxGENE Census
  01_dataset_audit.ipynb            initial data audit used for the proposal
  02_full_pipeline.ipynb            the model and all V&V analyses (run this)
  archive/                          earlier working notebook, not needed to reproduce results
results/                      tables (CSV) and figures (PNG) written by 02_full_pipeline.ipynb
figures/                      pipeline and worked-example figures used in the paper and slides
scripts/make_figures.py       recreates the files in figures/
docs/                         proposal and intermediate report
```

---

## 1. Setup

Requires conda (Anaconda or Miniconda).

```bash
conda env create -f environment.yml          # analysis environment
conda activate csi709
python -m ipykernel install --user --name csi709 --display-name "csi709"
```

Only needed if you download OneK1K yourself (step 2c):

```bash
conda env create -f environment-census.yml   # download-only environment
conda activate census
python -m ipykernel install --user --name census --display-name "census (download only)"
```

The download uses a separate environment so that `cellxgene-census` does not change package versions in the analysis environment.

## 2. Data

All three datasets come from CZ CELLxGENE Discover. Data files are not stored in this repository because of their size.

**a. NYGC PBMC (training)** - Hao et al. 2021, *Cell*

- Collection: https://cellxgene.cziscience.com/collections/b0cf0afa-ec40-4d65-b570-ed4ceacc6813
- File: https://datasets.cellxgene.cziscience.com/4078abd1-063d-4b35-aa04-324dddf8244e.h5ad

**b. Tabula Sapiens - Blood (external)** - Tabula Sapiens Consortium 2022, *Science*

- Collection: https://cellxgene.cziscience.com/collections/e5f58829-1a66-40b5-a624-9046778e74f5
- File: https://datasets.cellxgene.cziscience.com/1bf55482-ad49-446a-87c6-f3442bebcef1.h5ad

Download both and save them under the names the notebook expects (run from the project root):

```bash
mkdir -p data/raw
curl -L -o data/raw/nygc_multimodal_pbmc.h5ad  https://datasets.cellxgene.cziscience.com/4078abd1-063d-4b35-aa04-324dddf8244e.h5ad
curl -L -o data/raw/tabula_sapiens_blood.h5ad  https://datasets.cellxgene.cziscience.com/1bf55482-ad49-446a-87c6-f3442bebcef1.h5ad
```

**c. OneK1K (external)** - Yazar et al. 2022, *Science*

Open `notebooks/00_download_third_dataset.ipynb` with the **census** kernel and run all cells.
It downloads 50 randomly chosen donors (seed 709, 61,434 cells, raw counts) from CELLxGENE Census version `2025-11-08`
(dataset `3faad104-2ab8-4434-816d-474d8d2641db`) and saves `data/onek1k_50donors.h5ad`.
The download is split into chunks of 5 donors and can be resumed if the connection drops.

Note: OneK1K cell types in CELLxGENE were assigned by Azimuth reference mapping (`predicted.celltype.l2`), whose PBMC reference is the NYGC dataset.
OneK1K therefore has independent expression data but NYGC-consistent label definitions, and its "accuracy" measures agreement with another NYGC-trained classifier rather than ground truth.

## 3. Run

Open `notebooks/02_full_pipeline.ipynb` with the **csi709** kernel. Two settings at the top (Section 0) control the run:

| Setting | Meaning |
|---|---|
| `SMOKE = True` | Quick check on a small random subsample (600 NYGC cells per donor, 6,000 TS cells, 6,000 OneK1K cells) and 2 splits per training size. Writes to `results_smoke/` and are not meaningful, since the subsample is too small. They used only to confirm the code runs. Takes about 4 minutes (3.6 min). |
| `SMOKE = False` | Full run on all cells and all 119 splits. Writes to `results/`. Takes about 30 minutes (28.3 min on an Apple Silicon Mac). |
| `RERUN = False` | Load the saved CSVs for the two long experiments (Sections 6-7) instead of rerunning them; everything else is recomputed. |

**Smoke test** (checks that the whole workflow runs):

1. Set `SMOKE = True` and `RERUN = True`.
2. Run All. Every cell should finish without errors, including the checks and the leakage test in Section 3.
   The total run time is printed at the end and saved to `results_smoke/run_info.txt`.

**Full workflow** (reproduces the reported results):

1. Set `SMOKE = False` and `RERUN = True`.
2. Run All (about 1 hour; Section 6 about 12 min, Section 7 about 40 min).

Figures for the paper: `python scripts/make_figures.py` (run from the project root).

## 4. What the notebook does

| Section | Content | V&V method |
|---|---|---|
| 0 | Paths and fixed settings (target risk 0.05%, 2,000 HVGs, training cells per split) | |
| 1 | Load the three datasets, map Cell Ontology IDs to 4 classes (same map for all) | |
| 2 | Shared genes (20,253), per-cell normalization, NYGC donor split (train P3-P7, calibration P1, test P2, P8) | |
| 3 | Baseline model: logistic regression, temperature scaling, abstention with 3 confidence scores; checks and leakage test | Method 1 (verification) |
| 4 | Baseline model on all evaluation sets: accuracy, macro F1, balanced accuracy, per-class recall, ECE, NLL, Brier, reliability diagrams, risk-coverage curves; marker-gene label check; ambiguous T/NK cells | Methods 2-4 (validation) |
| 5 | `run_split`: refits the whole pipeline on any donor split and evaluates it on every dataset | |
| 6 | Experiment 1: training donors 5 to 1, all 119 combinations | Methods 2-4 across splits |
| 7 | Experiment 2: LR vs random forest vs MLP on the same 119 splits | Model comparison |
| 8 | Worked examples: one cell through every step | |
| 9 | Final summary table | |
| 10 | Total run time, settings and package versions (saved to `run_info.txt`) | |

**Verification checks (Section 3):** label counts match the audit (147,578 NYGC and 33,195 TS cells), every donor is in exactly one split,
genes are chosen from training donors only, probabilities are valid, and the risk-coverage curve ends at the no-abstention error rate.
The **leakage test** refits the pipeline after removing the test donors and after shuffling their labels, and confirms that the selected genes, temperature and threshold do not change.

**Label-suspect rule (Section 4):** a cell labeled T cell is flagged when it has no CD3D and no CD3G counts but has KLRF1 or FCGR3A counts.
The rule uses marker genes only, not model predictions, and is applied the same way to Tabula Sapiens and OneK1K. Results are reported with original labels and with flagged cells removed.

## 5. Outputs (`results/`)

| File | Content |
|---|---|
| `reliability_nygc.png`, `risk_coverage_nygc.png` | Baseline calibration and abstention on NYGC test donors |
| `baseline_metrics_all_sets.csv`, `baseline_recall_all_sets.csv` | Accuracy and calibration metrics, per-class recall, all evaluation sets |
| `baseline_abstention_all_sets.csv`, `baseline_abstention_by_class.csv` | Abstention results for 3 confidence scores; abstention rate by class |
| `reliability_all_sets.png`, `risk_coverage_all_sets.png` | Reliability diagrams and risk-coverage curves, all evaluation sets |
| `train_size_experiment.csv`, `train_size_summary.csv` | Experiment 1, one row per split and summary by training size |
| `train_size_nygc.png`, `train_size_all_sets.png` | Experiment 1 figures |
| `model_comparison.csv`, `model_comparison_summary.csv`, `model_comparison.png` | Experiment 2 |
| `final_summary_k5.csv` | Summary for 5 training donors |
| `run_info.txt` | Run mode, total run time, Python and package versions |

## 6. References

- Hao, Y. et al. (2021). Integrated analysis of multimodal single-cell data. *Cell* 184(13), 3573-3587. https://doi.org/10.1016/j.cell.2021.04.048
- The Tabula Sapiens Consortium (2022). The Tabula Sapiens: a multiple-organ, single-cell transcriptomic atlas of humans. *Science* 376, eabl4896. https://doi.org/10.1126/science.abl4896
- Yazar, S. et al. (2022). Single-cell eQTL mapping identifies cell type-specific genetic control of autoimmune disease. *Science* 376(6589), eabf3041. https://doi.org/10.1126/science.abf3041
- CZ CELLxGENE Discover and Census. https://cellxgene.cziscience.com/
- Wolf, F. A., Angerer, P. and Theis, F. J. (2018). SCANPY. *Genome Biology* 19, 15. https://doi.org/10.1186/s13059-017-1382-0
- Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR* 12, 2825-2830.
