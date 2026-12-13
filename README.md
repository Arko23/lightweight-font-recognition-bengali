# Lightweight Font Recognition (Bengali)

### Compact Deep Metric Learning in PyTorch (0.59M Parameters · 95.68% Accuracy)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Parameters](https://img.shields.io/badge/Parameters-590.8K%20(0.59M)-2EA44F)](#model-architecture)
[![Top-1 Accuracy](https://img.shields.io/badge/Test%20Top--1-95.68%25-0969DA)](#benchmark-results)
[![Top-5 Accuracy](https://img.shields.io/badge/Test%20Top--5-99.99%25-0969DA)](#benchmark-results)
[![Classes](https://img.shields.io/badge/Bengali%20Fonts-27%20Classes-8250DF)](#dataset)
[![Status](https://img.shields.io/badge/Journal%20Manuscript-Under%20Peer%20Review-F59E0B)](#research-paper--citation)

An end-to-end **PyTorch computer vision and deep metric learning** project for fine-grained recognition of **27 Unicode and legacy ANSI Bengali fonts** across **82,832 glyph and word images**. Built around a custom stroke-aware lightweight CNN (**GlyphLiteNet**) trained with two-stage **Cross-Entropy → ArcFace** metric learning, the model packs only **590,844 trainable parameters (~0.59M)** while achieving **95.68% Top-1 accuracy**, **99.99% Top-5 accuracy**, and **0.9565 Macro-F1** on the 8,289-image held-out test set.

> **Author & Role:** Built by **Md Shakib Al Islam** ([`@Arko23`](https://github.com/Arko23)) as **Co-First Author & Model Architect** for the peer-reviewed journal manuscript *GlyphLiteNet-ArcFace: Compact Metric Learning for Fine-Grained Bengali Font Recognition* (currently under review).

---

## Key Highlights

- **Ultra-Compact Footprint (~0.59M Parameters):** Custom CNN backbone (`583,932` parameters) paired with an ArcFace angular-margin head (`6,912` parameters) — achieving >95.6% accuracy without heavy off-the-shelf ImageNet backbones.
- **Stroke-Aware 7-Channel Input (`FixedSobel`):** Extracts luminance grayscale, horizontal/vertical Sobel derivatives ($dx, dy$), and edge magnitude ($\sqrt{dx^2 + dy^2 + \epsilon}$) in-network and fuses them with RGB to highlight subtle Bengali *matra*, terminal, and conjunct stroke geometry.
- **Multi-Scale `GlyphBlock` + Channel Attention:** Parallel standard (`dilation=1`) and dilated (`dilation=2`) 3×3 depthwise convolutions capture both micro-stroke thickness and broader glyph topology, fused with pointwise convolutions and Efficient Channel Attention (`ECA`).
- **Dual Global + GeM Pooling:** Concatenates `AdaptiveAvgPool2d` with learnable Generalized Mean (`GeM`, initialized at $p=3.0$) pooling before projecting to an L2-normalized **256-D font embedding**.
- **Two-Stage Metric Learning (CE → ArcFace):** Stage 1 Cross-Entropy warm-up establishes stable feature geometry (`0.9479` val Macro-F1), and Stage 2 ArcFace fine-tuning ($s=30.0$, $m=0.15$) sharpens angular decision boundaries between look-alike fonts (`0.9540` val Macro-F1, **+0.0061** Macro-F1 gain).
- **Font-Safe Preprocessing & Training Rigor:** Aspect-ratio-preserving `ResizePad(256)` avoids distorting glyph proportions; trained with inverse-frequency `WeightedRandomSampler`, label smoothing (`0.04`), backbone EMA (`decay=0.999`), AMP mixed precision, and deterministic seeding.

---

## Benchmark Results

Recorded from the saved experiment run in [`glyph_litenet_two_stage_arcface.ipynb`](glyph_litenet_two_stage_arcface.ipynb) (PyTorch `2.10.0+cu128`, NVIDIA Tesla T4 GPU, peak GPU allocation `6.31 GB`):

| Stage / Evaluation | Selected Checkpoint | Top-1 Accuracy | Top-5 Accuracy | Macro-F1 | Balanced Accuracy |
| --- | --- | :---: | :---: | :---: | :---: |
| **Stage 1 Validation (CE Warm-Up)** | Epoch 10 | 94.79% | — | 0.9479 | — |
| **Stage 2 Validation (ArcFace)** | Epoch 8 | 95.46% | — | **0.9540** | — |
| **Test — Standard (EMA, Margin-Free)** | Stage 2 Epoch 8 | **95.68%** | **99.99%** | **0.9565** | **95.68%** |
| **Test — 3-View TTA** | Stage 2 Epoch 8 | 95.61% | 99.99% | 0.9560 | 95.61% |

> **Takeaway on TTA:** Standard single-view EMA evaluation (`0.0704` test loss) outperformed 3-view Test-Time Augmentation on both Top-1 accuracy and Macro-F1, confirming that clean aspect-preserving inference is both faster and slightly more accurate.

### Training Progression (Stage 1 CE vs. Stage 2 ArcFace)

![Validation Macro-F1 by Stage](assets/val_macro_f1_curve.png)

### Per-Class Confusion Matrix & Error Analysis

![GlyphLiteNet Two-Stage ArcFace 27-Class Confusion Matrix](assets/test_tta_confusion_matrix.png)

- **High Per-Class Precision Across Diverse Fonts:** Out of 27 Bengali font classes (307 test images each), **13 classes achieve a perfect 1.0000 F1 (zero errors)**, **22 classes reach ≥ 0.99 F1**, and **25 of 27 classes reach ≥ 0.95 F1** (including popular everyday fonts such as `Kalpurush` at `0.974`, `SutonnyMJ` at `0.969`, and `SolaimanLipi` at `0.951`).
- **Concentrated Fine-Grained Ambiguity:** Out of `364` total misclassifications across `8,289` test samples in the TTA report, **314 errors (86.3%)** occur mutually between two visually near-identical typefaces: `Bornomala` (`177` predicted as `Bornopata`) and `Bornopata` (`137` predicted as `Bornomala`).

---

## Model Architecture

```mermaid
flowchart TD
    A["RGB Input (3 × 256 × 256)"] --> B["FixedSobel: RGB + Gray + dx + dy + Edge (7 × 256 × 256)"]
    B --> C["Conv Stem: 2× Conv3x3-BN-SiLU (32 × 256 × 256)"]
    C --> D["Stage 1: 2× GlyphBlock (32 × 256 × 256)"]
    D --> E["Downsample 1 + Stage 2: 2× GlyphBlock (64 × 128 × 128)"]
    E --> F["Downsample 2 + Stage 3: 3× GlyphBlock (128 × 64 × 64)"]
    F --> G["Downsample 3 + Stage 4: 2× GlyphBlock (192 × 32 × 32)"]
    G --> H["Dual Pooling: AvgPool + GeM p=3.0 (384-D)"]
    H --> I["Embedding Neck + L2-Norm (256-D)"]
    I --> J["Stage 1: Linear CE | Stage 2: ArcFace s=30, m=0.15 (27 Classes)"]
```

### Architecture & Parameter Summary

| Component | Structure | Output Shape |
| --- | --- | --- |
| **Input** | Aspect-preserving `ResizePad` on white canvas | `3 × 256 × 256` |
| **`FixedSobel`** | Non-trainable RGB → luminance, Sobel $dx$, $dy$, gradient magnitude | `7 × 256 × 256` |
| **Stem** | `ConvBNAct(7→32, k=3)` × 1 + `ConvBNAct(32→32, k=3)` × 1 | `32 × 256 × 256` |
| **Stage 1** | `2 × GlyphBlock(32)` — dual DWConv (`d=1`, `d=2`) + 1×1 fuse + `ECA` + `Dropout2d(0.04)` | `32 × 256 × 256` |
| **Down 1 + Stage 2** | `AvgPool2d(2) + Conv1x1(32→64)` → `2 × GlyphBlock(64)` | `64 × 128 × 128` |
| **Down 2 + Stage 3** | `AvgPool2d(2) + Conv1x1(64→128)` → `3 × GlyphBlock(128)` | `128 × 64 × 64` |
| **Down 3 + Stage 4** | `AvgPool2d(2) + Conv1x1(128→192)` → `2 × GlyphBlock(192)` | `192 × 32 × 32` |
| **Dual Pooling** | `Concat(AdaptiveAvgPool2d(1), GeM(p=3.0))` | `384` |
| **Embedding Neck** | `Linear(384→384) → BN → SiLU → Dropout(0.20) → Linear(384→256) → BN → L2-Norm` | `256` |
| **Classification Head** | Stage 1: `LinearClassifier(256→27)` / Stage 2: `ArcMarginProduct(256→27, s=30, m=0.15)` | `27` |

- **Backbone (`GlyphLiteNet`):** `583,932` trainable parameters
- **Stage 1 Total (Backbone + Linear Head):** `590,871` trainable parameters
- **Stage 2 Final Model (Backbone + ArcFace Head):** **`590,844` trainable parameters**

---

## Two-Stage Training Strategy

Training an angular-margin head from scratch on fine-grained typography can destabilize early convergence. This pipeline addresses that with a decoupled two-stage curriculum:

1. **Stage 1 — Cross-Entropy Warm-Up:** Optimizes `GlyphLiteNet` + `LinearClassifier` with label smoothing (`0.04`), differential learning rates (backbone `3e-4`, head `8e-4`), cosine annealing, and gradient clipping (`max_norm=5.0`) for up to 10 epochs (early stopping patience `2` on validation Macro-F1).
2. **Stage 2 — ArcFace Metric Fine-Tuning:** Restores the best Stage 1 backbone and EMA weights, swaps in `ArcMarginProduct(s=30.0, m=0.15)`, and fine-tunes at reduced learning rates (backbone `8e-5`, head `3e-4`). The moderate angular margin (`m=0.15` vs. standard `0.25–0.50`) prevents over-penalizing closely related Bengali typefaces. At test time, margins are disabled (`labels=None`) to evaluate pure cosine similarity logits.

### Hyperparameter Configuration

| Setting | Value |
| --- | --- |
| Random seed | `42` (Python, NumPy, PyTorch, deterministic cuDNN) |
| Input resolution | `256 × 256` (`ResizePad`, white canvas fill) |
| Batch size | `32` |
| Embedding dimension | `256` (L2-normalized) |
| Training augmentation | `RandomAffine` (±1°, ±1% shift, 0.99–1.01 scale, no shear), `ColorJitter` (brightness `0.04`, contrast `0.08`) |
| Class balancing | Inverse-frequency `WeightedRandomSampler` |
| Optimizer | `AdamW` (`weight_decay=1e-4`), grad clip `5.0`, AMP mixed precision |
| Schedule & early stopping | Cosine annealing (`eta_min=1e-6`), max `10` epochs/stage, patience `2` on val Macro-F1 |
| Stage 1 (CE) learning rates | Backbone `3e-4`, Head `8e-4` |
| Stage 2 (ArcFace) learning rates | Backbone `8e-5`, Head `3e-4` |
| Label smoothing | `0.04` (both stages) |
| ArcFace hyperparameters | Scale `s = 30.0`, Margin `m = 0.15` |
| Backbone EMA | Enabled (`decay = 0.999`) |
| Data loader workers | `0` |
| Optional TTA | Enabled (`3` views: clean, mild jitter, mild affine) |

---

## Dataset

The benchmark dataset comprises **82,832 synthetic Bengali text images** spanning **27 font classes** (rendered across Bengali characters, conjuncts, and words using separate text corpora tailored to Unicode and legacy ANSI encodings). Dataset rendering is performed outside this notebook.

| Split | Images | Distribution |
| --- | :---: | --- |
| **Train** | `66,255` | 2,454 / class (2,451 for `Tripura_Sundori`) |
| **Validation** | `8,288` | ~307 / class |
| **Test** | `8,289` | Exactly 307 / class |
| **Total** | **`82,832`** | **27 Bengali font classes** |

<details>
<summary><strong>View all 27 Bengali font classes</strong></summary>

1. `Aborton`
2. `Abu_Sayed`
3. `AdorshoLipi`
4. `Akkhor`
5. `Bokrorekha`
6. `Bornomala`
7. `Bornopata`
8. `Ekush`
9. `Hadi_Rounded`
10. `JugantorMJ`
11. `Kalpurush`
12. `KarnaphuliMJ`
13. `Kingbadanti_S_A`
14. `Kornofuli`
15. `Mahin_Dhaka_Nagari_PM`
16. `Mahin_Rafid`
17. `NikoshBAN`
18. `Nirmala_UI`
19. `Noto_Sans_Bengali`
20. `RobiUnicode`
21. `SamakalMJ`
22. `Shonar_Bangla`
23. `Sohid_Osman_Hadi`
24. `SolaimanLipi`
25. `SutonnyMJ`
26. `Todbhobo_Sans`
27. `Tripura_Sundori`

</details>

### Expected Directory Structure

Place your dataset in an `ImageFolder`-compatible hierarchy where `train/`, `val/`, and `test/` share identical class folder names:

```text
data/final_splits/
├── train/
│   ├── Aborton/
│   │   └── image_001.png
│   └── ...
├── val/
│   ├── Aborton/
│   │   └── image_001.png
│   └── ...
└── test/
    ├── Aborton/
    │   └── image_001.png
    └── ...
```

`ImageFolder` derives class indices alphabetically from folder names; the notebook persists this mapping to `class_names.json` and inside every `.pt` checkpoint.

> **Scope & Dataset Access:** Splits are at the image level on synthetically rendered text and do not establish performance on an unseen vocabulary or real-world scanned documents. Dataset images, rendering scripts, and trained `.pt` weights are not bundled in this repository. For dataset and checkpoint access requests tied to the manuscript, please contact the corresponding author, **Muhammad Nomani Kabir** ([nomani@cse.uiu.ac.bd](mailto:nomani@cse.uiu.ac.bd)).

---

## Getting Started

### 1. Clone & Set Up the Environment

The recorded run used PyTorch `2.10.0+cu128` on an NVIDIA Tesla T4 GPU. Install PyTorch with its paired `torchvision==0.25.0` first, then install the remaining packages from [`requirements.txt`](requirements.txt).

**Linux / macOS:**

```bash
git clone https://github.com/Arko23/lightweight-font-recognition-bengali.git
cd lightweight-font-recognition-bengali

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CUDA 12.8 GPU build:
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
# Or CPU-only build:
# pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
git clone https://github.com/Arko23/lightweight-font-recognition-bengali.git
cd lightweight-font-recognition-bengali

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# CUDA 12.8 GPU build (replace cu128 with cpu for CPU-only):
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements.txt
```

Launch JupyterLab (run as a notebook because reporting cells use Jupyter's `display`):

```bash
jupyter lab glyph_litenet_two_stage_arcface.ipynb
```

### 2. Train from Scratch

> **Note on saved outputs:** [`glyph_litenet_two_stage_arcface.ipynb`](glyph_litenet_two_stage_arcface.ipynb) preserves the execution outputs of the recorded experiment as reference evidence, while `DATA_ROOT` and `OUT_DIR` in **Cell 2** are intentionally blank for user configuration. (Comment labels in the notebook skip Cell 4; cell references below follow those comment labels.)

1. In **Cell 2: Config**, set both paths (do not leave either as `Path("")`):

   ```python
   DATA_ROOT = Path("data/final_splits")
   OUT_DIR = Path("outputs/glyph_litenet_two_stage_arcface_run1")
   ```

2. Use a fresh `OUT_DIR` for each experiment (reusing a directory overwrites checkpoints, reports, and the sibling `<OUT_DIR>.zip` archive).
3. Restart the kernel and **Run All Cells** in order. Stage 1 trains with Cross-Entropy, reloads the best Stage 1 checkpoint, fine-tunes Stage 2 with ArcFace, evaluates on `test`, and exports all metrics and figures.
4. Inspect `test_summary.json` for standard EMA test results and `test_tta_summary.json` for optional 3-view TTA results.

### 3. Evaluate an Existing Checkpoint

To evaluate a saved `stage2_best_arcface.pt` checkpoint without retraining:

1. Start a fresh kernel, set `DATA_ROOT` and a new `OUT_DIR` in **Cell 2**, and keep the recorded configuration.
2. Run **Cell 1** through **Cell 10: Train/evaluate loops**, skipping **Cell 11** and **Cell 12**.
3. Insert and run the following setup cell before **Cell 13** (update the checkpoint path accordingly):

   ```python
   arc_best_path = Path("checkpoints/stage2_best_arcface.pt")
   checkpoint = torch.load(arc_best_path, map_location=DEVICE)
   assert checkpoint["class_names"] == class_names, "Class order differs"
   assert checkpoint["config"]["img_size"] == IMG_SIZE, "Image size differs"
   assert checkpoint["config"]["embed_dim"] == EMBED_DIM, "Embedding size differs"
   del checkpoint

   model = GlyphLiteNet(EMBED_DIM).to(DEVICE)
   arc_head = ArcMarginProduct(
       EMBED_DIM, num_classes, s=ARCFACE_SCALE, m=ARCFACE_MARGIN
   ).to(DEVICE)
   ema_model = create_ema_model(model) if USE_EMA else None
   ```

4. Run **Cell 13** (standard test evaluation), **Cell 14** (optional TTA — must run even when `USE_TTA=False` to initialize report state), and **Cell 15** (confusion matrix, classification report, and misclassified sample export). Skip **Cell 16**, which depends on training-loop variables.

---

## Generated Output Artifacts

| File(s) | Description |
| --- | --- |
| `class_names.json`, `dataset_summary.json`, `class_distribution.csv` | Alphabetical class mapping and split counts |
| `stage1_best_ce.pt`, `stage1_last_ce.pt` | Best & final Stage 1 Cross-Entropy checkpoints |
| `stage2_best_arcface.pt`, `stage2_last_arcface.pt` | Best & final Stage 2 ArcFace checkpoints (with EMA weights) |
| `stage1_ce_history.csv`, `stage2_arcface_history.csv`, `combined_history.csv`, `training_log.csv` | Per-epoch training/validation metrics and memory snapshots |
| `test_summary.json`, `test_tta_summary.json` | Standard and 3-view TTA test evaluation summaries |
| `test_*` / `test_tta_*` report files | Classification reports (`.txt`/`.json`), confusion matrix (`.npy`/`.png`), sorted per-class metrics, and misclassified sample copies |
| `val_macro_f1_curve.png`, `final_experiment_summary.json`, `<OUT_DIR>.zip` | Validation curve plot, consolidated summary JSON, and packaged archive |

---

## Repository Structure

```text
lightweight-font-recognition-bengali/
├── assets/
│   ├── test_tta_confusion_matrix.png   # 27-class test confusion matrix
│   └── val_macro_f1_curve.png          # Stage 1 (CE) vs. Stage 2 (ArcFace) validation curve
├── glyph_litenet_two_stage_arcface.ipynb  # Complete end-to-end training & evaluation notebook
├── requirements.txt                    # Python package dependencies (install PyTorch first)
├── .gitignore                          # Excludes datasets, checkpoints, and local environments
└── README.md                           # Project documentation & results summary
```

---

## Reproducibility Notes

- The notebook seeds Python, NumPy, and PyTorch (`SEED = 42`) and enables deterministic cuDNN behavior (`cudnn.deterministic = True`, `cudnn.benchmark = False`).
- Recorded scores correspond to a single seed on PyTorch `2.10.0+cu128` (Tesla T4); exact bit-for-bit numerical identity across different GPU architectures or PyTorch versions is not guaranteed.
- Because the 3-view TTA pipeline includes stochastic affine/jitter transforms, evaluation-only runs may show slight variance in TTA predictions depending on RNG state, whereas standard evaluation (`test_summary.json`) is deterministic.

---

## Research Paper & Citation

This repository hosts the standalone project implementation maintained by **Md Shakib Al Islam** (**Co-First Author & Model Architect**) for the following research manuscript, currently **under peer review**:

> Mark Protik Mondol\*, **Md Shakib Al Islam\***, Jiyasmin Akter Sinthiya, and Muhammad Nomani Kabir. *GlyphLiteNet-ArcFace: Compact Metric Learning for Fine-Grained Bengali Font Recognition*. Manuscript under peer review. (*\*Equal contribution / Co-first authors*)

Publication details and DOI will be updated here once published.

```bibtex
@unpublished{mondol_islam_glyphlitenet_arcface,
  title  = {GlyphLiteNet-ArcFace: Compact Metric Learning for Fine-Grained Bengali Font Recognition},
  author = {Mondol, Mark Protik and Islam, Md Shakib Al and Sinthiya, Jiyasmin Akter and Kabir, Muhammad Nomani},
  note   = {Manuscript under peer review}
}
```

### Contact

- **Model & Code Inquiries:** Md Shakib Al Islam — [mshakib22123@gmail.com](mailto:mshakib22123@gmail.com) | GitHub: [@Arko23](https://github.com/Arko23)
- **Dataset & Pretrained Checkpoint Requests:** Muhammad Nomani Kabir (Corresponding Author) — [nomani@cse.uiu.ac.bd](mailto:nomani@cse.uiu.ac.bd)
