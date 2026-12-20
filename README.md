<p align="center">
  <a href="https://huggingface.co/spaces/iamabhayaditya/InceptionResNetV2-UNet-MBRSC-demo">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Live%20Spaces%20Demo-yellow?style=for-the-badge" alt="Hugging Face Spaces"/>
  </a>
  <a href="https://huggingface.co/iamabhayaditya/InceptionResNetV2-UNet-MBRSC">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model%20Hub%20Checkpoints-blue?style=for-the-badge" alt="Hugging Face Models"/>
  </a>
  <a href="https://www.gnu.org/licenses/gpl-3.0">
    <img src="https://img.shields.io/badge/License-GPL%20v3.0-green.svg?style=for-the-badge" alt="License: GPL-3.0"/>
  </a>
</p>

# 🛰️ Drishti: Dubai Satellite Imagery Semantic Segmentation & Edge Optimization

An end-to-end deep learning and edge-AI pipeline for multi-class land-cover semantic segmentation from high-resolution satellite imagery (MBRSC Dubai Earth Observation Dataset).

This project implements a **639-layer deep InceptionResNetV2-UNet** convolutional network, modernizes legacy training routines to **TensorFlow 2.x / Keras 3**, and systematically benchmarks **Post-Training Quantization (Dynamic & Static/Logits-Only PTQ)** alongside **Quantization-Aware Training (QAT)** to solve integer activation collapse and optimize the accuracy–latency–footprint Pareto frontier for edge, drone, and on-orbit remote sensing payloads.

---

https://github.com/user-attachments/assets/833d857b-fb2a-40eb-924a-546809fefb05

---

## Key Highlights & Engineering Contributions

- **Deep Architecture:** U-Net encoder-decoder featuring an `InceptionResNetV2` feature extraction backbone with custom zero-padding spatial alignments (**639 base layers**, **36.79M parameters**; **640 QAT-wrapped layers**, **36.89M parameters**).
- **Strong Baseline Convergence:** Stabilized training via exponential decay learning rate scheduling, achieving **86.33% validation accuracy**, an **81.10% Dice coefficient**, a **70.34% 5-class terrain mIoU**, and a minimum validation loss of **0.4367** at the best saved checkpoint (**Epoch 21** of 33).
- **Edge Compression (11.8× Footprint Reduction via PTQ):** Dynamic 8-bit integer quantization (`_int8.tflite`) shrinks storage from **423.14 MB down to 35.89 MB (-91.5%)** while retaining **60.28%** 5-class terrain mIoU — at the cost of slower CPU inference (**15,911.85 ms**) due to runtime dequantization.
- **Static & Logits-Only PTQ Collapse Diagnosis:** Demonstrated that naive Static INT8 PTQ (`9.19%` terrain mIoU, predicting 100% `land`) cannot be fixed solely by **excluding `Softmax` (logits-only conversion)** or **24-tile balanced calibration (`t1`–`t8`)**, isolating activation underflow inside the 200+ residual and skip-connection layers.
- **QAT Speed & Accuracy Breakthrough:** Engineered selective **Quantization-Aware Training (`tfmot 0.8.1` + `tf_keras`)** and eliminated a TFLite PTQ override bug on `CustomScaleLayer`, restoring **5-class terrain mIoU from `9.19%` $\rightarrow$ `58.10%`** (**+48.91 pts**) while achieving **`4,226.31 ms` CPU latency (`0.24 FPS`)** — **3.76× faster** than Dynamic PTQ at **36.57 MB**.
- **Production Deployment:** Deployed an interactive 3-model demo (**Dynamic PTQ**, **FP32**, and **QAT INT8**) on **Hugging Face Spaces (Gradio)** with live latency profiling and published public checkpoints on **Hugging Face Model Hub**.

---

## Live Interactive Demo & Hosted Models

| Resource | Link | Description |
| :--- | :--- | :--- |
| **Interactive Web App** | [**Hugging Face Space Demo**](https://huggingface.co/spaces/iamabhayaditya/InceptionResNetV2-UNet-MBRSC-demo) | Test satellite tiles with live opacity blending across Dynamic PTQ, FP32, and QAT INT8 |
| **Model Hub Repository** | [**Hugging Face Model Hub**](https://huggingface.co/iamabhayaditya/InceptionResNetV2-UNet-MBRSC) | Production weights (`.keras`, `.h5`, `fp32.tflite`, `int8.tflite`, `qat_clean.tflite`) + Model Card |
| **Core Training Notebook** | [`main.ipynb`](./main.ipynb) | End-to-end data pipeline, model training, evaluation, and diagnostic heatmaps |
| **PTQ Benchmarking** | [`PTQ_testing_dynamic_&_static.ipynb`](./PTQ_testing_dynamic_&_static.ipynb) | TFLite FP32 vs. Dynamic & Static INT8 conversion, CPU/GPU latency profiling, and collapse logs |
| **Logits-Only PTQ & QAT** | [`QAT.ipynb`](./QAT.ipynb) | Balanced calibration logits-only PTQ v2 ablation, Legacy Keras 2 QAT fine-tuning, and clean export |
| **Deployment Automation** | [`Deployment_2_HFSpaces.ipynb`](./Deployment_2_HFSpaces.ipynb) | Automated Gradio app packaging and Hugging Face Spaces deployment scripts |

---

## Tech Stack & Frameworks

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/TensorFlow%202.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras%203%20%2F%20tf__keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/TFMOT%20(QAT)-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TFMOT"/>
  <img src="https://img.shields.io/badge/TensorFlow%20Lite-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TFLite"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/Albumentations-4A90E2?style=flat-square" alt="Albumentations"/>
  <img src="https://img.shields.io/badge/Gradio-FF7C00?style=flat-square&logo=gradio&logoColor=white" alt="Gradio"/>
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Hugging Face"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas"/>
</p>

---

## Dataset & Semantic Ontology

The dataset is derived from the **Dubai Satellite Imagery Dataset**, collected by the **Mohammed Bin Rashid Space Centre (MBRSC)** and published via [Humans in the Loop](https://humansintheloop.org/resources/datasets/semantic-segmentation-dataset/). It features high-resolution Earth Observation aerial imagery spanning urban, coastal, and arid desert landscapes.

<p align="center">
  <img src="./readme_images/MBRSC-Logo.png" width="220" alt="MBRSC Logo"/>
</p>

### Target Land-Cover Categories

| Class | R | G | B | Color Preview | Description |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Water** | 226 | 169 | 41 | <img width="30" height="20" src="./readme_images/label_water.png" /> | Coastline, Persian Gulf maritime waters, canals, and open basins |
| **Land (unpaved)** | 132 | 41 | 246 | <img width="30" height="20" src="./readme_images/label_land.png" /> | Desert terrain, unpaved sand, bare soil, and undeveloped plots |
| **Road** | 110 | 193 | 228 | <img width="30" height="20" src="./readme_images/label_road.png" /> | Highways, urban streets, bridges, and asphalt infrastructure |
| **Building** | 60 | 16 | 152 | <img width="30" height="20" src="./readme_images/label_building.png" /> | Commercial skyscrapers, residential blocks, and built structures |
| **Vegetation** | 254 | 221 | 58 | <img width="30" height="20" src="./readme_images/label_vegetation.png" /> | Trees, parks, landscaped greenery, and agricultural plots |
| **Unlabeled** | 155 | 155 | 155 | <img width="30" height="20" src="./readme_images/label_unlabeled.png" /> | Boundary margins, shadows, and unclassified artifacts |

### Sample Aerial Tiles & Ground Truth Masks

<p align="center">
  <img width="95%" src="./readme_images/sample_image_t8_004.jpg" alt="Sample Tile 1" /><br><br>
  <img width="95%" src="./readme_images/sample_image_t8_003.jpg" alt="Sample Tile 2" /><br><br>
  <img width="95%" src="./readme_images/sample_image_t4_001.jpg" alt="Sample Tile 3" />
</p>

---

## Data Preprocessing & Augmentation Pipeline

The original dataset comprises **72 high-resolution image-mask pairs** across 8 satellite tiles (`t1` through `t8`). To prevent spatial data leakage across splits, pairs are partitioned geographically within each tile:

* **Training Set:** 56 original pairs (7 pairs/tile) $\rightarrow$ expanded via offline albumentations to **504 augmented tiles** ($512 \times 512$).
* **Validation Set:** **16 unaugmented pairs** (2 pairs/tile) preserved strictly in their raw spatial distribution ($512 \times 512$).

Augmentations include random crops, horizontal/vertical reflections, affine rotations, CLAHE contrast adjustments, brightness jitter, and optical/grid distortions:

<p align="center">
  <img width="85%" src="./readme_images/aug_image_image_t5_004.jpg" alt="Augmentation Sample 1" /><br><br>
  <img width="85%" src="./readme_images/aug_image_image_t3_002.jpg" alt="Augmentation Sample 2" />
</p>

---

## Neural Network Architecture

The architecture is a **639-layer deep U-Net** leveraging a pre-trained **`InceptionResNetV2`** encoder to extract multi-scale spatial representations.

### Parameter & Layer Breakdown
* **Total Parameters (Baseline):** `36,793,414` (140.36 MB raw FP32 weights)
* **Trainable Parameters:** `36,752,390` (140.20 MB)
* **Non-trainable Parameters:** `41,024` (160.25 KB — Batch Normalization moving statistics)
* **Total Graph Layers (Baseline):** **`639 Layers`** (197 Conv2D, 196 Activations, 166 BatchNorm, 36 Concatenate, 30 CustomScaleLayers, 4 Conv2DTranspose, 4 ZeroPadding2D alignment layers, 3 MaxPooling2D, 1 AvgPooling2D, 1 Dropout, 1 InputLayer).
* **QAT-Wrapped Graph (`tfmot`):** **`640 Layers`** / **`36,885,353` parameters** (including fake-quantization min/max observer variables; `CustomScaleLayer` and `Conv2DTranspose` selectively un-wrapped).

### Spatial Dimension Alignment
InceptionResNetV2 outputs intermediate feature maps with non-power-of-two spatial dimensions ($255\times255$, $126\times126$, $61\times61$, $30\times30$). Four dedicated `ZeroPadding2D` alignment stages pad these tensors to clean powers of two ($256\times256$, $128\times128$, $64\times64$, $32\times32$) to enable pixel-perfect skip concatenations in the decoder.

---

## Training Specifications & Convergence

### Stage 1: Baseline FP32 Training (`main.ipynb`)
* **Input Resolution:** `512 × 512 × 3` (RGB normalized to `[0, 1]`)
* **Batch Size:** `4` (optimized for GPU memory stability on large $512\times512$ feature volumes)
* **Steps per Epoch:** `126` ($\lceil 504 \div 4 \rceil$) | **Validation Steps:** `16` ($\lceil 4 \times 16 \div 4 \rceil$)
* **Epochs Trained:** `33` / `50` (converged via EarlyStopping & ModelCheckpoint)
* **Optimizer & Loss:** `Adam` with exponential decay ($\text{LR}_0 = 10^{-4}$), `categorical_crossentropy`
* **Evaluation Metrics:** `dice_coef`, `categorical_accuracy`

| Training Milestone | Train Accuracy | Train Dice Coeff | Train Loss | Val Accuracy | Val Dice Coeff | Val Loss (monitor) | Learning Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Best Checkpoint (Epoch 21)** | **0.8369** (83.69%) | **0.7801** (78.01%) | **0.2298** | **0.8633** (86.33%) | **0.8110** (81.10%) | **0.4367** (Minimum) | 4.64e-5 |
| ⏹️ **Final Epoch (Epoch 33 — Early Stop)** | **0.8464** (84.64%) | **0.8037** (80.37%) | **0.1908** | **0.8624** (86.24%) | **0.8172** (81.72%) | **0.4594** | 2.93e-5 |

> **Checkpoint Note:** ModelCheckpoint strictly preserved weights from **Epoch 21** (`val_loss = 0.43671`). *Detailed epoch-by-epoch logs are recorded in [`model_training_33.csv`](./model_training_33.csv).*

### Stage 2: Quantization-Aware Training (QAT Fine-Tuning in `QAT.ipynb`)
* **Compatibility & Weight Transfer:** Rebuilt the identical U-Net topology in Legacy Keras 2 (`tf_keras 2.21.0`, `TF_USE_LEGACY_KERAS=1`) under TensorFlow `2.21.0`, verified 367/367 weighted layer 1-to-1 transfer (`81.24%` 4-image sanity accuracy), and applied `tensorflow-model-optimization 0.8.1`.
* **Selective Annotation:** Fake-quantization nodes wrapped standard Conv2D/BN/Activation/Concat layers (`640` total layers, `36,885,353` params) while keeping `CustomScaleLayer` (30 residual scaling ops) and `Conv2DTranspose` un-wrapped.
* **Fine-Tuning Schedule:** `Adam` (`LR = 1e-5`, `ReduceLROnPlateau` factor `0.5`, patience `2`), `batch_size = 4`, `8` max epochs (`EarlyStopping` patience `4`).

| QAT Milestone | Train Accuracy | Train Dice Coeff | Train Loss | Val Accuracy | Val Dice Coeff | Val Loss (monitor) | Learning Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Best QAT Checkpoint (Epoch 4)** | **0.7915** (79.15%) | **0.6877** (68.77%) | **0.4537** | **0.8634** (86.34%) | **0.7977** (79.77%) | **0.4260** (Minimum) | 1.00e-5 |
| ⏹️ **Early Stop (Epoch 8 — Restored Epoch 4)** | **0.7837** (78.37%) | **0.7086** (70.86%) | **0.3908** | **0.8433** (84.33%) | **0.7721** (77.21%) | **0.4812** | 2.50e-6 |

---

## Quantitative Benchmark Results

### 1. Per-Class Segmentation Performance (Baseline FP32)

Evaluated on the 16 independent validation tiles across all classes ([`baseline_metrics_table.csv`](./baseline_metrics_table.csv)):

| Class | IoU | Dice / F1-Score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| 🌊 **Water** | **0.9015** | **0.9482** | **0.9429** | **0.9536** |
| 🏜️ **Land (unpaved)** | **0.8083** | **0.8940** | **0.8733** | **0.9157** |
| 🏢 **Building** | **0.6806** | **0.8099** | **0.7799** | **0.8423** |
| 🌿 **Vegetation** | **0.6163** | **0.7626** | **0.8441** | **0.6954** |
| 🛣️ **Road** | **0.5105** | **0.6759** | **0.6999** | **0.6535** |
| ❓ **Unlabeled** | **0.0282** | **0.0548** | **0.3341** | **0.0298** |
| **5-Class Terrain mIoU** *(Primary)* | **0.7034** | **0.8181** | **0.8280** | **0.8121** |
| **6-Class Overall Mean** *(incl. unlabeled)* | **0.5909** | **0.6909** | **0.7457** | **0.6817** |

---

### 2. Complete Edge Quantization & Compression Trade-Offs (PTQ vs. Logits-Only PTQ vs. QAT)

All TFLite CPU benchmarks were profiled across 5 warmup + 20 timed runs (`512 × 512 × 3`, `num_threads=4`). Following standard remote-sensing practice, **5-Class Terrain mIoU** excludes the noisy `unlabeled` void class (while **6-Class Overall mIoU** is included alongside it for full reproducibility):

| Model Checkpoint | Method / Precision | Disk Size | Size Reduction | 5-Class Terrain mIoU | 6-Class Overall mIoU | CPU Latency (4-thread) | GPU Latency | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Keras (`.keras`)** | FP32 Baseline | 423.14 MB | 1.0× | **70.34%** | **59.09%** | 4,693.27 ms | **638.39 ms** | 1.57 FPS (GPU) |
| **TFLite (`_fp32.tflite`)** | FP32 TFLite | 140.36 MB | ~3.0× smaller | **70.34%** | **59.09%** | ~4,200 ms | — | 0.24 FPS (CPU) |
| **TFLite Dynamic INT8 (`_int8.tflite`)** | Dynamic PTQ (INT8 weights, FP32 acts) | **35.89 MB** | 🚀 **11.8× (-91.5%)** | **60.28%** | **51.08%** | 15,911.85 ms | — | 0.06 FPS (CPU) |
| **TFLite Static INT8 v1 (`_static_int8`)** | Naive Static PTQ (80-img calib) | 36.43 MB | 11.6× (-91.4%) | 9.19% *(Collapsed)* | 7.66% | **4,176.83 ms** | — | 0.24 FPS (CPU) |
| **TFLite Static INT8 v2 (`_static_int8_v2`)** | Logits-Only PTQ (Softmax excluded, 24-tile balanced calib) | 36.41 MB | 11.6× (-91.4%) | 9.19% *(Collapsed)* | 7.66% | — | — | — |
| **TFLite QAT v1 (`_qat_int8`)** *(Bugged export)* | QAT + Static PTQ override on `CustomScaleLayer` | 36.43 MB | 11.6× (-91.4%) | 18.34% | 15.31% | 4,555.62 ms | — | 0.22 FPS (CPU) |
| **TFLite QAT Clean (`_qat_clean.tflite`)** | **Pure QAT (`Optimize.DEFAULT`, no PTQ override)** | **36.57 MB** | 🚀 **11.6× (-91.4%)** | **58.10%** | **48.53%** | **4,226.31 ms** | — | **0.24 FPS (CPU)** |

---

### 3. Static PTQ Collapse & QAT Export Ablation Analysis

1. **Why Dynamic PTQ was slow (`15,911.85 ms`):**  
   Dynamic PTQ stores weights in INT8 (`35.89 MB`) while keeping live activations in FP32, preserving **60.28%** terrain mIoU — but constant runtime dequantization makes CPU inference **3.4× slower** than the uncompressed FP32 model (`4,693 ms`).
2. **Why Naive Static PTQ v1 & Logits-Only Static PTQ v2 collapsed (`9.19%` Terrain mIoU):**  
   - **Static v1** quantized both weights and activations to 8-bit integers (`4,176.83 ms`), but predicted `100%` `land` (`land` IoU `0.4597`, `Recall = 1.0000`, all other classes `0.0000`).  
   - **Static v2 (`QAT.ipynb`)** tested two hypotheses simultaneously: **(a)** building a geographically balanced **24-image calibration set** (3 images per tile across `t1`–`t8`), and **(b)** **stripping the final `Softmax` activation** to output raw linear logits so small probability margins wouldn't collapse inside $[-128, 127]$.  
   - *Result:* `building` IoU ticked up slightly (`0.0000` $\rightarrow$ `0.0286`), `road` (`0.0000` $\rightarrow$ `0.0007`), `water` (`0.0000` $\rightarrow$ `0.0002`), and `land` recall dropped from `1.0000` $\rightarrow$ `0.9253`, but **5-class terrain mIoU stayed at `9.19%`** (`0.0919`). This proved the collapse originates deep inside the **200+ residual `Add` blocks** and **U-Net skip `Concatenate` dynamic-range mismatches**, not just at `Softmax`.
3. **Fixing QAT Export (`18.34%` $\rightarrow$ `58.10%` Terrain mIoU):**  
   - Evaluating the QAT Keras model directly before conversion achieved **`58.26%`** 5-class terrain mIoU (`48.65%` overall).  
   - However, passing `representative_dataset` + `TFLITE_BUILTINS_INT8` during initial TFLite export (`_qat_int8.tflite`) forced naive Static PTQ onto the 30 un-wrapped `CustomScaleLayer` residual ops, collapsing accuracy to **`18.34%`**.  
   - Exporting purely with `tf.lite.Optimize.DEFAULT` (`_qat_clean.tflite`, **36.57 MB**) preserved Keras QAT accuracy almost identically (**`58.10%`** 5-class terrain mIoU, only `-0.16%` export drop) while unlocking **`4,226.31 ms` CPU latency (`0.24 FPS`)** — **3.76× faster** than Dynamic PTQ!

---

### 4. Class-Wise Quantization Comparison Across Working & Ablation Models

| Class | Baseline FP32 IoU | Dynamic PTQ IoU | Static v2 *(Logits-Only)* IoU | QAT Clean IoU | QAT Clean Dice / F1 | QAT Precision | QAT Recall | Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🌊 **Water** | **0.9015** | 0.8849 | 0.0002 | **0.8823** | 0.9375 | 0.9111 | 0.9655 | 🟢 Preserved almost identically (-2.1% vs FP32) |
| 🏜️ **Land** | **0.8083** | 0.7761 | 0.4301 | **0.7534** | 0.8594 | 0.7890 | 0.9435 | 🟢 Dominant terrain stays highly stable |
| 🌿 **Vegetation** | 0.6163 | **0.6190** | 0.0000 | **0.5915** | 0.7433 | 0.7064 | 0.7843 | 🟢 Strongly preserved (-4.0% vs FP32) |
| 🏢 **Building** | **0.6806** | 0.4012 | 0.0286 | **0.3698** | 0.5400 | 0.8893 | 0.3877 | 🟡 Rescued from collapse; fine roof corners soften |
| 🛣️ **Road** | **0.5105** | 0.3327 | 0.0007 | **0.3082** | 0.4711 | 0.3648 | 0.6651 | 🟡 Rescued from collapse; narrow corridors erode |
| ❓ **Unlabeled** | 0.0282 | **0.0509** | 0.0000 | 0.0063 | 0.0126 | 0.2519 | 0.0064 | — Void border class |
| **5-Class Terrain mIoU** | **70.34%** | **60.28%** | 9.19% | **58.10%** | **71.03%** | **73.21%** | **74.92%** | 🚀 **+48.91 pts over Static PTQ @ 3.76× CPU speedup** |
| **6-Class Overall mIoU** | **59.09%** | **51.08%** | 7.66% | **48.53%** | **59.40%** | **65.21%** | **62.54%** | |

---

## Qualitative Segmentation Visualizations

Below are sample 3-panel segmentations generated on the held-out validation set (`Input Satellite Patch` | `Ground Truth Annotation` | `Model Prediction`):

<p align="center">
  <img width="95%" src="./predictions/predictions/prediction_1.png" alt="Validation Prediction 1" /><br><br>
  <img width="95%" src="./predictions/predictions/prediction_3.png" alt="Validation Prediction 3" /><br><br>
  <img width="95%" src="./predictions/predictions/prediction_6.png" alt="Validation Prediction 6" /><br><br>
  <img width="95%" src="./predictions/predictions/prediction_12.png" alt="Validation Prediction 12" />
</p>

*All 16 full-resolution validation evaluations are available in the [`predictions/predictions/`](./predictions/predictions/) directory.*

---

## Feature Activation Visualizations

Intermediate feature activations demonstrate hierarchical feature extraction from early low-level edges to high-level semantic maps:

| Layer: `conv2d` (Stem) | Layer: `conv2d_8` (Inception-A) | Layer: `conv2d_34` (Inception-B) | Layer: `conv2d_70` (Inception-C) |
| :---: | :---: | :---: | :---: |
| <img src="./activations_abhay/compressed/1_conv2d.png" width="180"/> | <img src="./activations_abhay/compressed/18_conv2d_8.png" width="180"/> | <img src="./activations_abhay/compressed/111_conv2d_34.png" width="180"/> | <img src="./activations_abhay/compressed/243_conv2d_70.png" width="180"/> |

*Full layer-by-layer activation dumps are available in the [`activations_abhay/`](./activations_abhay/) directory.*

---

## Quickstart: How to Use the Models

### 1. Load Full-Precision Keras Model
```python
import tensorflow as tf
from huggingface_hub import hf_hub_download

# Download weights from Hugging Face Hub
model_path = hf_hub_download(
    repo_id="iamabhayaditya/InceptionResNetV2-UNet-MBRSC",
    filename="InceptionResNetV2-UNet.keras"
)

model = tf.keras.models.load_model(model_path, compile=False)
```

### 2. Run Fast Edge Inference with QAT TFLite (or Swap to Dynamic PTQ / FP32)
```python
import numpy as np
import tensorflow as tf
from huggingface_hub import hf_hub_download

# Use '_qat_clean.tflite' (36.57 MB) for 3.76x faster CPU inference (~4.2s),
# or swap to 'InceptionResNetV2-UNet_int8.tflite' (Dynamic PTQ) / '_fp32.tflite' (FP32)
tflite_path = hf_hub_download(
    repo_id="iamabhayaditya/InceptionResNetV2-UNet-MBRSC",
    filename="InceptionResNetV2-UNet_qat_clean.tflite"
)

interpreter = tf.lite.Interpreter(model_path=tflite_path, num_threads=4)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Input normalized float32 image: (1, 512, 512, 3)
interpreter.set_tensor(input_details[0]['index'], input_tensor)
interpreter.invoke()

# Output probability volume: (1, 512, 512, 6)
predictions = interpreter.get_tensor(output_details[0]['index'])
pred_mask = np.argmax(predictions[0], axis=-1)
```

---

## Lineage & Attribution

This project builds upon the foundational open-source baseline by [Ayush Dabra](https://github.com/ayushdabra/dubai-satellite-imagery-segmentation) licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

### Substantial Modernization & Engineering Additions:
1. **Framework & API Modernization:** Upgraded deprecated TensorFlow 1.x / early 2.x routines to **modern TensorFlow 2.x and Keras 3**, plus a reproducible **Legacy Keras 2 (`tf_keras 2.21.0`)** weight-transfer bridge (`367/367` layers) for `tensorflow-model-optimization 0.8.1`.
2. **Training Stabilization:** Implemented dynamic exponential learning rate decay with automated checkpointing and early stopping, lifting validation accuracy to **86.33%** and Dice to **81.10%** at the best saved checkpoint (Epoch 21, `val_loss: 0.4367`).
3. **Post-Training Quantization & Failure Isolation (PTQ):** Engineered Dynamic INT8 quantization reducing disk size by **91.5% (423.14 MB $\rightarrow$ 35.89 MB)**, and performed Static/Logits-Only PTQ ablations (`t1`–`t8` balanced calibration + Softmax removal) proving residual/skip-connection activation underflow.
4. **Quantization-Aware Training (QAT):** Wrapped `640` layers with fake-quantization simulation (`Epoch 4` `val_loss: 0.4260`, `val_acc: 86.34%`) and resolved TFLite's `CustomScaleLayer` PTQ override bug — restoring **58.10%** 5-class terrain mIoU at **`4,226.31 ms` CPU latency** (**3.76× faster** than Dynamic PTQ).
5. **Interactive Deployment & Hub Release:** Shipped an interactive 3-model Gradio application on **Hugging Face Spaces** and structured **Hugging Face Model Hub** checkpoints.

---

## 📄 License

This repository is licensed under the [GNU General Public License v3.0 (GPL-3.0)](./LICENSE).
