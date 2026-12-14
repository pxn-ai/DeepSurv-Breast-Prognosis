<div align="center">

<img src="assets/readme/banner.svg" alt="DeepSurv Breast Prognosis: survival analysis on METABRIC by Team ByteRunners for BioFusion Hackathon 2026" width="100%"/>

<br/>

<img src="https://img.shields.io/badge/Python-3.10%2B-D98A3D?style=for-the-badge&labelColor=0F1F33&logo=python&logoColor=white" alt="Python 3.10+"/>
<img src="https://img.shields.io/badge/PyTorch-DeepSurv-D98A3D?style=for-the-badge&labelColor=0F1F33&logo=pytorch&logoColor=white" alt="PyTorch"/>
<img src="https://img.shields.io/badge/XGBoost-survival%3Acox-D98A3D?style=for-the-badge&labelColor=0F1F33" alt="XGBoost survival:cox"/>
<img src="https://img.shields.io/badge/scikit--survival-C--index-D98A3D?style=for-the-badge&labelColor=0F1F33" alt="scikit-survival"/>
<img src="https://img.shields.io/badge/License-MIT-A9B7C9?style=for-the-badge&labelColor=0F1F33" alt="MIT licence"/>

**[Team](#-team-byterunners) · [Results](#-results) · [Pipeline](#-pipeline) · [Dataset](#-dataset) · [Run it](#-run-it) · [Earlier models](#-earlier-models)**

</div>

---

## ◆ Overview

**DeepSurv-Breast-Prognosis** ranks breast cancer patients by risk of death from the disease, using the **METABRIC** cohort. Instead of a yes/no label it models *time to event* with right-censored data, and scores models with the **concordance index (C-index)**, where 0.5 is random ranking and 1.0 is perfect.

The final notebook, [`ByteRunners_Notebook.ipynb`](ByteRunners_Notebook.ipynb), compares three approaches on a held-out test set:

- **DeepSurv**, a neural Cox proportional-hazards model in PyTorch
- **XGBoost** with the `survival:cox` objective, tuned by grid search
- **An ensemble** of the two (60 % XGBoost, 40 % DeepSurv, on z-scored risk)

It ends with feature importance and SHAP explanations for both models.

## 🏆 Team ByteRunners

**Official submission for BioFusion Hackathon 2026**

| Member | Role |
| :--- | :--- |
| **Pasan** | AI Research & Model Architecture |
| **Nimsara** | Data Engineering & Visualization |
| **Theniya** | Biomedical Domain Analysis |

## 📊 Results

Test set C-index from the final notebook (80/20 split, 1,187 training patients):

| Model | C-index (test) | Notes |
| :-- | :--: | :-- |
| **XGBoost** (`survival:cox`) | **0.7218** | Best of 162 settings by 5-fold CV (CV C-index 0.7213) |
| Ensemble (0.6 XGBoost + 0.4 DeepSurv) | 0.6846 | Z-scored risk scores combined |
| DeepSurv ("Deep" architecture) | 0.6383 | Best architecture in 5-fold CV (CV C-index 0.7013) |

XGBoost ranked patients best on the held-out data. DeepSurv did well in cross-validation but dropped on the test set, which pulled the ensemble below XGBoost alone.

<details>
<summary><b>DeepSurv architecture search (5-fold CV)</b></summary>

| Architecture | Mean CV C-index |
| :-- | :--: |
| Shallow | 0.6716 |
| **Deep** | **0.7013** |
| Robust | 0.7007 |
| Wide | 0.6921 |

</details>

<details>
<summary><b>Best XGBoost settings</b></summary>

`max_depth 3` · `learning_rate 0.01` · `n_estimators 300` · `min_child_weight 5` · `subsample 0.8` · `tree_method hist` on CUDA

</details>

<p align="center">
  <img src="model_comparison_gpu.png" alt="Six-panel comparison of XGBoost, DeepSurv and the ensemble: risk distributions, agreement, C-index bars, risk by survival status and by quartile" width="100%"/>
</p>

## ⚙ Pipeline

```mermaid
flowchart LR
    A["data/choosen_data.csv<br/>METABRIC clinical +<br/>selected gene expression"] --> B["Clean<br/>drop deaths from other causes<br/>1,484 patients"]
    B --> C["Preprocess<br/>median impute · one-hot<br/>55 features"]
    C --> D["Degree-2 interaction<br/>features"]
    D --> E["DeepSurv<br/>4 architectures · 5-fold CV"]
    D --> F["XGBoost survival:cox<br/>162-setting grid · 5-fold CV"]
    E --> G["Ensemble<br/>0.6 XGB + 0.4 DeepSurv"]
    F --> G
    G --> H["Test C-index<br/>importance · SHAP"]
```

<details>
<summary><b>Model details</b></summary>

- **DeepSurv**: an MLP with SELU activations, batch normalisation and dropout, trained on the Cox partial-likelihood loss with mixed precision (`torch.cuda.amp`).
- **XGBoost**: `survival:cox` objective with `cox-nloglik`, GPU `hist` trees, grid search with 5-fold CV.
- **Explainability**: gradient-based importance for DeepSurv, `TreeExplainer` SHAP for XGBoost and `GradientExplainer` SHAP for DeepSurv.
- The notebook was run on an NVIDIA RTX 3050 Laptop GPU. It falls back to CPU if CUDA is not available.

</details>

## 🔍 What drives the risk

<table>
<tr>
<td width="50%"><img src="feature_importance_gpu.png" alt="Feature importance for XGBoost and DeepSurv"/></td>
<td width="50%"><img src="SHAP%20Analysis.png" alt="SHAP summary plot"/></td>
</tr>
<tr>
<td align="center"><sub>Feature importance, XGBoost and DeepSurv</sub></td>
<td align="center"><sub>SHAP summary</sub></td>
</tr>
</table>

<details>
<summary><b>More plots</b></summary>

| | |
| :-- | :-- |
| [`shap_analysis_gpu.png`](shap_analysis_gpu.png) | SHAP for both models from the final notebook |
| [`SHAP Dependance.png`](SHAP%20Dependance.png) | SHAP dependence plot |
| [`Correlation Matrix.png`](Correlation%20Matrix.png) | Feature correlation matrix |
| [`deepSurv Training Loss.png`](deepSurv%20Training%20Loss.png) | DeepSurv training loss |
| [`model_comparison.png`](model_comparison.png) | Earlier model comparison figure |

</details>

## 🧬 Dataset

**METABRIC** (Molecular Taxonomy of Breast Cancer International Consortium), from [cBioPortal](https://www.cbioportal.org/study/summary?id=brca_metabric).

| File | Contents |
| :-- | :-- |
| `data/brca_metabric_clinical_data.tsv` | Clinical data export from cBioPortal |
| `data/choosen_data.csv` | Selected clinical attributes (age, treatments, receptor status, tumour size, stage, grade, Nottingham index, PAM50 subtype and more) plus expression of selected genes such as ESR1, PGR, ERBB2, MKI67 and TP53 |
| `data/clinical_data_columns.csv` | Column list |

Target: **Overall Survival (Months)** with event = deceased. Patients who died of other causes are removed so the event reflects the disease.

## ▶ Run it

```bash
git clone https://github.com/pxn-ai/DeepSurv-Breast-Prognosis.git
cd DeepSurv-Breast-Prognosis

pip install torch xgboost scikit-survival scikit-learn scipy pandas numpy matplotlib seaborn shap jupyter
jupyter notebook ByteRunners_Notebook.ipynb
```

A rendered copy with all outputs is in [`ByteRunners_Notebook.html`](ByteRunners_Notebook.html).

## 🗂 Earlier models

The `bin/` folder keeps the earlier iterations:

| Notebook | Approach | Reported C-index |
| :-- | :-- | :--: |
| `bin/model_1.ipynb` | Random Survival Forest | 0.6641 |
| `bin/model_2.ipynb` | DeepSurv (MLP) | 0.6521 |
| `bin/model_3.html` | Survival ensemble (exported HTML only) | |
| `bin/model_4.ipynb` | 5-fold ensemble | 0.6631 (mean) |

## 🤝 Acknowledgements

- **BioFusion Hackathon 2026** organizers.
- **cBioPortal** for open-access cancer genomics data.
- The open-source community behind `scikit-survival` and `pytorch`.

## License

MIT, see [LICENSE](LICENSE).

<div align="center">
<br/>
<a href="https://github.com/pxn-ai"><img src="assets/readme/footer.svg" alt="More projects by Pasan at pxn-ai.github.io and github.com/pxn-ai" width="100%"/></a>
</div>
