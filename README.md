# Agricultural Parcel Segmentation: Comparing Segmentation Paradigms for Rural UAV-Captured Ultra-High-Resolution Imagery

This repository contains the implementation and experimental results for **Segment Anything but Farms**, a comprehensive comparative study of segmentation paradigms for agricultural parcel delineation from ultra-high-resolution drone imagery (4.31 cm/pixel) captured over rural Nepal.

---

## Research Overview

This research evaluates semantic and instance segmentation models for agricultural field segmentation. The models implemented in this codebase include:

| Paradigm | Models Implemented |
|----------|-------------------|
| **Semantic Segmentation (7-class)** | UNet MIT-B4 (with Gated Attention), SegFormer MIT-B2 |
| **Semantic Segmentation (4-class)** | DeepLabV3+ ResNet-50, UNet++ EfficientNet-B4, UNet ResNet-34 |
| **Instance Segmentation** | Mask2Former (Swin-Tiny) |

---

## Dataset

The dataset consists of ultra-high-resolution UAV orthomosaics from rural Nepal:

| Split | 7-Class Models | 4-Class Models |
|-------|----------------|----------------|
| **Training** | 400 tiles | 702 tiles |
| **Validation** | 100 tiles | 101 tiles |
| **Test** | - | 55 tiles |
| **Total** | 500 tiles | 858 tiles |
| **Resolution** | 4.31 cm/pixel | 4.31 cm/pixel |
| **Tile Size** | 512 x 512 pixels | 512 x 512 pixels |

**7-Class Taxonomy:** BACKGROUND, FIELD, HOUSE, ROAD, WATER, SAND, VEGETATION

**4-Class Taxonomy:** BACKGROUND, VEGETATION (merged), FARMLAND, SAND

---

## Model Implementations

### UNet with MIT-B4 Encoder and Gated Attention

**Location:** `models_notebooks/unet-b4-best/`

**Architecture:** A U-Net architecture utilizing the Mix Transformer (MiT-B4) encoder from the SegFormer family as the backbone, enhanced with **Gated Attention mechanisms** in the decoder. The attention gates help the model focus on relevant features by learning to suppress irrelevant regions, improving segmentation accuracy especially for fine-grained agricultural boundaries.

**Key Implementation Details:**
- **Encoder:** MIT-B4 pretrained on ImageNet
- **Decoder:** U-Net decoder with Gated Attention blocks
- **Input Size:** 512 x 512 pixels
- **Number of Classes:** 7
- **Loss Function:** CrossEntropyLoss + TverskyLoss (alpha=0.3, beta=0.7)
- **Optimizer:** Adam
- **Epochs:** 50
- **Dataset:** 500 tiles (400 train, 100 validation)

**Model Weights:** `unet-mit-b4-gate-best-71.pth`

**Results:**

| Class | IoU | Dice | Precision | Recall |
|-------|-----|------|-----------|--------|
| BACKGROUND | 57.88% | 73.32% | 68.52% | 78.86% |
| FIELD | **95.37%** | 97.63% | 97.36% | 97.90% |
| HOUSE | 70.82% | 82.92% | 72.50% | 96.83% |
| ROAD | 77.86% | 87.55% | 83.34% | 92.22% |
| WATER | 94.14% | 96.98% | 95.53% | 98.48% |
| SAND | 96.85% | 98.40% | 98.91% | 97.90% |
| VEGETATION | 94.97% | 97.42% | 99.01% | 95.88% |
| **MEAN** | **83.98%** | **90.60%** | - | - |

**Prediction Sample:**

![UNet MIT-B4 Prediction](./Predictions/unet-mit-b4.png)


![UNet MIT-B4 Prediction](./Predictions/unet-mit-b4-1.png)

<!-- **Confusion Matrix:**

![UNet MIT-B4 Confusion Matrix](PLACEHOLDER: Add confusion matrix image path) -->

---

### SegFormer with MIT-B2 Encoder

**Location:** `models_notebooks/segformer/`

**Architecture:** SegFormer is a semantic segmentation transformer that combines a hierarchical transformer encoder (MiT-B2) with a lightweight All-MLP decoder. The model uses overlapping patch embeddings and efficient self-attention without positional encodings.

**Key Implementation Details:**
- **Encoder:** MIT-B2 pretrained on ImageNet
- **Decoder:** MLP-based decoder aggregating multi-scale features
- **Input Size:** 512 x 512 pixels
- **Number of Classes:** 7
- **Loss Function:** TverskyLoss (alpha=0.4, beta=0.6) + FocalLoss (gamma=3.0)
- **Optimizer:** AdamW
- **Epochs:** 50
- **Dataset:** 500 tiles (400 train, 100 validation)

**Model Weights:** `best_model_b2_robust.pth`

**Results:**

| Class | IoU | Dice | Precision | Recall |
|-------|-----|------|-----------|--------|
| BACKGROUND | **67.95%** | 80.91% | 87.70% | 75.11% |
| FIELD | 93.47% | 96.62% | 94.89% | 98.43% |
| HOUSE | 57.27% | 72.83% | 86.31% | 62.99% |
| ROAD | **92.04%** | 95.85% | 93.32% | 98.53% |
| WATER | 91.72% | 95.68% | 92.41% | 99.20% |
| SAND | **96.99%** | 98.47% | 97.73% | 99.22% |
| VEGETATION | 93.94% | 96.88% | 97.98% | 95.80% |
| **MEAN** | **84.77%** | **91.04%** | 92.90% | 89.90% |

**Prediction Sample:**

![SegFormer Prediction](./Predictions/seg-b2.png)


<!-- **Confusion Matrix:**

![SegFormer Confusion Matrix](PLACEHOLDER: Add confusion matrix image path) -->

---

### DeepLabV3+ with ResNet-50 Encoder

**Location:** `models_notebooks/old(hackathon)/`

**Architecture:** DeepLabV3+ combines atrous (dilated) convolutions with Atrous Spatial Pyramid Pooling (ASPP) to capture multi-scale context, paired with a decoder module that refines segmentation boundaries using low-level features from the encoder.

**Key Implementation Details:**
- **Encoder:** ResNet-50
- **Input Size:** 512 x 512 pixels
- **Number of Classes:** 4 (Background, Vegetation, Farmland, Sand)
- **Loss Function:** Dice Loss + CrossEntropyLoss
- **Epochs:** 35
- **Dataset:** 858 tiles (702 train, 101 validation, 55 test)

**Model Weights:** `deeplabv3plus_best.pth`

**Results:**

| Class | IoU | Dice (F1) | Precision | Recall |
|-------|-----|-----------|-----------|--------|
| Background | 56.03% | 71.82% | 69.49% | 74.32% |
| Vegetation | 81.48% | 89.80% | 84.97% | 95.20% |
| Farmland | **86.38%** | 92.69% | 97.64% | 88.22% |
| Sand | 78.69% | 88.08% | 88.58% | 87.58% |
| **MEAN** | **75.65%** | **85.60%** | 85.17% | 86.33% |

**Prediction Sample:**

![DeepLabV3+ Prediction](./Predictions/deeplabv3+-1.png)

![DeepLabV3+ Prediction](./Predictions/deeplabv3+.png)

<!-- **Confusion Matrix:**

![DeepLabV3+ Confusion Matrix](PLACEHOLDER: Add confusion matrix image path) -->

---

### UNet++ with EfficientNet-B4 Encoder

**Location:** `models_notebooks/old(hackathon)/`

**Architecture:** UNet++ extends the original U-Net with dense skip connections forming nested, dense pathways between encoder and decoder. This design allows the decoder to aggregate features from varying semantic scales, improving feature propagation.

**Key Implementation Details:**
- **Encoder:** EfficientNet-B4
- **Input Size:** 512 x 512 pixels
- **Number of Classes:** 4 (Background, Vegetation, Farmland, Sand)
- **Loss Function:** Dice Loss + Focal Loss
- **Epochs:** 35
- **Dataset:** 858 tiles (702 train, 101 validation, 55 test)

**Model Weights:** `unetplusplus_b4_best.pth`

**Results:**

| Class | IoU | Dice (F1) | Precision | Recall |
|-------|-----|-----------|-----------|--------|
| Background | **59.67%** | 74.75% | 74.70% | 74.79% |
| Vegetation | 78.29% | 87.82% | 84.52% | 91.39% |
| Farmland | 83.45% | 90.98% | 93.64% | 88.45% |
| Sand | **79.31%** | 88.46% | 89.18% | 87.76% |
| **MEAN** | **75.18%** | **85.50%** | 85.51% | 85.60% |

**Prediction Sample:**

![UNet++ Prediction](./Predictions/unet++.png)

<!-- **Confusion Matrix:**

![UNet++ Confusion Matrix](PLACEHOLDER: Add confusion matrix image path) -->

---

### UNet with ResNet-34 Encoder

**Location:** `models_notebooks/old(hackathon)/`

**Architecture:** Classic U-Net architecture with ResNet-34 as the encoder backbone. The symmetric encoder-decoder structure with skip connections enables precise localization while the deep residual network captures rich semantic features.

**Key Implementation Details:**
- **Encoder:** ResNet-34
- **Input Size:** 512 x 512 pixels
- **Number of Classes:** 4 (Background, Vegetation, Farmland, Sand)
- **Loss Function:** CrossEntropyLoss + Dice Loss
- **Epochs:** 20
- **Dataset:** 858 tiles (702 train, 101 validation, 55 test)

**Model Weights:** `resnet34_unet_best_4classes.pth`

**Results:**

| Class | IoU | Dice (F1) | Precision | Recall |
|-------|-----|-----------|-----------|--------|
| Background | 32.39% | 48.93% | 56.45% | 43.19% |
| Vegetation | 76.95% | 86.97% | 86.39% | 87.56% |
| Farmland | 83.46% | 90.98% | 91.31% | 90.66% |
| Sand | 59.00% | 74.22% | 68.70% | 80.69% |
| **MEAN** | **62.95%** | **75.28%** | - | - |

**Prediction Sample:**

![UNet ResNet-34 Prediction](./Predictions/unet_resnet.png)

<!-- **Confusion Matrix:**

![UNet ResNet-34 Confusion Matrix](PLACEHOLDER: Add confusion matrix image path) -->

---

### Mask2Former with Swin-Tiny Backbone

**Location:** `models_notebooks/mask2former/`

**Architecture:** Mask2Former is a universal image segmentation architecture using masked attention in the transformer decoder. It processes object queries through a series of transformer decoder layers that cross-attend to high-resolution features via predicted mask regions.

**Key Implementation Details:**
- **Backbone:** Swin Transformer Tiny
- **Pretrained Weights:** mask2former-swin-tiny-coco-instance
- **Input Size:** 512 x 512 pixels
- **Number of Classes:** 7
- **Loss Function:** Cross Entropy Loss + Binary Cross Entropy Loss + Dice Loss
- **Epochs:** 30
- **Dataset:** 500 tiles (400 train, 100 validation)

**Model Weights:** `mask2former.pth`

**Results:**

| Class | IoU | Dice (F1) | Precision | Recall |
|-------|-----|-----------|-----------|--------|
| BACKGROUND | 0.38%* | 0.76% | 86.55% | 0.38% |
| FIELD | 85.61% | 92.25% | 88.93% | 95.82% |
| HOUSE | **95.32%** | 97.60% | 96.83% | 98.39% |
| ROAD | 77.45% | 87.29% | 96.90% | 79.42% |
| WATER | 92.58% | 96.15% | 93.88% | 98.53% |
| SAND | 96.45% | 98.19% | 98.52% | 97.87% |
| VEGETATION | 82.91% | 90.66% | 90.04% | 91.28% |
| **MEAN** | **75.81%** | **80.41%** | - | - |

*Background IoU is catastrophically low due to class imbalance inherent in instance segmentation treating background differently.

**Prediction Sample:**

![Mask2Former Prediction](./Predictions/mask2former.png)

![Mask2Former Prediction](./Predictions/mask2former-1.png)

<!-- **Confusion Matrix:**

![Mask2Former Confusion Matrix](PLACEHOLDER: Add confusion matrix image path) -->

---

## Experimental Results Summary

### Comprehensive Model Comparison

| Model | Type | Encoder | Classes | Epochs | Loss | Field IoU | mIoU | Dice |
|-------|------|---------|---------|--------|------|-----------|------|------|
| **UNet MIT-B4** | Semantic | MIT-B4 + Gated Attention | 7 | 50 | CE + Tversky | **95.37%** | 83.98% | 90.60% |
| **SegFormer** | Semantic | MIT-B2 | 7 | 50 | Tversky + Focal | 93.47% | **84.77%** | **91.04%** |
| **Mask2Former** | Instance | Swin-Tiny | 7 | 30 | CE + BCE + Dice | 85.61% | 75.81% | 80.41% |
| **DeepLabV3+** | Semantic | ResNet-50 | 4 | 35 | Dice + CE | 86.38% | 75.65% | 85.60% |
| **UNet++** | Semantic | EfficientNet-B4 | 4 | 35 | Dice + Focal | 83.45% | 75.18% | 85.50% |
| **UNet** | Semantic | ResNet-34 | 4 | 20 | CE + Dice | 83.46% | 62.95% | 75.28% |

---

### Per-Class IoU Performance Matrix (7-Class Models)

| Model | Background | Field | House | Road | Water | Sand | Vegetation | Mean IoU |
|-------|------------|-------|-------|------|-------|------|------------|----------|
| **SegFormer MIT-B2** | **67.95%** | 93.47% | 57.27% | **92.04%** | 91.72% | **96.99%** | 93.94% | **84.77%** |
| **UNet MIT-B4** | 57.88% | **95.37%** | 70.82% | 77.86% | **94.14%** | 96.85% | **94.97%** | 83.98% |
| **Mask2Former** | 0.38% | 85.61% | **95.32%** | 77.45% | 92.58% | 96.45% | 82.91% | 75.81% |

---

### Per-Class IoU Performance Matrix (4-Class Models)

| Model | Background | Vegetation | Farmland | Sand | Mean IoU |
|-------|------------|------------|----------|------|----------|
| **DeepLabV3+ ResNet-50** | 56.03% | **81.48%** | **86.38%** | 78.69% | **75.65%** |
| **UNet++ EfficientNet-B4** | **59.67%** | 78.29% | 83.45% | **79.31%** | 75.18% |
| **UNet ResNet-34** | 32.39% | 76.95% | 83.46% | 59.00% | 62.95% |

---

### Precision, Recall, and F1 Scores

| Model | Class | Precision | Recall | F1-Score (Dice) |
|-------|-------|-----------|--------|-----------------|
| **UNet MIT-B4** | Field | 97.36% | 97.90% | 97.63% |
| | House | 72.50% | 96.83% | 82.92% |
| | Road | 83.34% | 92.22% | 87.55% |
| | Water | 95.53% | 98.48% | 96.98% |
| | Sand | 98.91% | 97.90% | 98.40% |
| | Vegetation | 99.01% | 95.88% | 97.42% |
| **SegFormer MIT-B2** | Field | 94.89% | 98.43% | 96.62% |
| | House | 86.31% | 62.99% | 72.83% |
| | Road | 93.32% | 98.53% | 95.85% |
| | Water | 92.41% | 99.20% | 95.68% |
| | Sand | 97.73% | 99.22% | 98.47% |
| | Vegetation | 97.98% | 95.80% | 96.88% |
| **Mask2Former** | Field | 88.93% | 95.82% | 92.25% |
| | House | 96.83% | 98.39% | 97.60% |
| | Road | 96.90% | 79.42% | 87.29% |
| | Water | 93.88% | 98.53% | 96.15% |
| | Sand | 98.52% | 97.87% | 98.19% |
| | Vegetation | 90.04% | 91.28% | 90.66% |

---

## Ablation Study

An ablation study was conducted to analyze the impact of training dataset size on model performance. Three models were trained with subsets of 100, 200, and 300 training samples.

### Ablation Study Location

All ablation study materials are located in: `ablation_study/`

| Model | Notebook | Results |
|-------|----------|---------|
| SegFormer MIT-B2 | `segformer_ablation_study.ipynb` | `segformer/content/ablation_results/` |
| Mask2Former | `mask2former_ablation_study.ipynb` | `mask2former1/content/ablation_mask2former2/` |
| UNet MIT-B4 | `unetmit_b4_ablation_study.ipynb` | `unetm4/content/ablation_research_model/` |

---

### SegFormer Ablation Results

**Training Configuration:** MIT-B2 backbone, 30 epochs per subset, same hyperparameters as full training.

| Dataset Size | mIoU | Background | Field | House | Road | Water | Sand | Vegetation |
|--------------|------|------------|-------|-------|------|-------|------|------------|
| 100 samples | 57.18% | 42.51% | 77.22% | 0.00% | 50.51% | 67.50% | 86.66% | 75.84% |
| 200 samples | **65.27%** | 45.49% | 86.18% | 2.65% | 79.21% | 68.16% | 89.42% | 85.81% |
| 300 samples | 63.39% | 44.72% | 84.92% | 0.00% | 68.56% | 69.77% | 90.34% | 85.43% |

**SegFormer Ablation Curve:**

![SegFormer ablation summary](ablation_study/segformer/content/ablation_results/ablation_summary_plot.png)

**SegFormer Ablation Visual Results:**

*100 Samples:*
![SegFormer 100 samples results](ablation_study/segformer/content/ablation_results/subset_100/visual_results.png)

*200 Samples:*
![SegFormer 200 samples results](ablation_study/segformer/content/ablation_results/subset_200/visual_results.png)

*300 Samples:*
![SegFormer 300 samples results](ablation_study/segformer/content/ablation_results/subset_300/visual_results.png)

**SegFormer Confusion Matrices:**

*100 Samples:*
![SegFormer 100 confusion matrix](ablation_study/segformer/content/ablation_results/subset_100/confusion_matrix.png)

*200 Samples:*
![SegFormer 200 confusion matrix](ablation_study/segformer/content/ablation_results/subset_200/confusion_matrix.png)

*300 Samples:*
![SegFormer 300 confusion matrix](ablation_study/segformer/content/ablation_results/subset_300/confusion_matrix.png)

---

### Mask2Former Ablation Results

**Training Configuration:** Swin-Tiny backbone, instance segmentation mode, 30 epochs per subset.

| Dataset Size | mIoU | mAP | mAP@50 | Background | Field | House | Road | Water | Sand | Vegetation |
|--------------|------|-----|--------|------------|-------|-------|------|-------|------|------------|
| 100 samples | 60.60% | 38.10% | 47.51% | 23.97% | 86.52% | 31.16% | 26.96% | 85.91% | 84.54% | 85.12% |
| 200 samples | 75.11% | 44.86% | 57.00% | 39.60% | 88.39% | 61.44% | 80.83% | 88.28% | 82.46% | 84.74% |
| 300 samples | **77.75%** | 43.42% | 57.53% | 39.08% | 73.81% | 75.70% | **93.79%** | **94.00%** | **91.55%** | 76.30% |

**Mask2Former Ablation Summary:**

![Mask2Former ablation summary](ablation_study/mask2former1/content/ablation_mask2former2/ablation_summary.png)

**Mask2Former Visual Comparisons:**

*100 Samples:*
![Mask2Former 100 samples comparison 1](ablation_study/mask2former1/content/ablation_mask2former2/subset_100/visual_comparison_0.png)

![Mask2Former 100 samples comparison 2](ablation_study/mask2former1/content/ablation_mask2former2/subset_100/visual_comparison_1.png)

*200 Samples:*
![Mask2Former 200 samples comparison 1](ablation_study/mask2former1/content/ablation_mask2former2/subset_200/visual_comparison_0.png)

*300 Samples:*
![Mask2Former 300 samples comparison 1](ablation_study/mask2former1/content/ablation_mask2former2/subset_300/visual_comparison_0.png)

---

### UNet MIT-B4 Ablation Results

**Training Configuration:** MIT-B4 encoder with Gated Attention, 30 epochs per subset, same loss and optimizer as main training.

| Dataset Size | mIoU | Background | Field | House | Road | Water | Sand | Vegetation |
|--------------|------|------------|-------|-------|------|-------|------|------------|
| 100 samples | 37.23% | 36.26% | 73.91% | 0.00% | 2.70% | 17.40% | 82.80% | 47.58% |
| 200 samples | 51.61% | 34.55% | 87.63% | 0.00% | 8.85% | 65.56% | 82.88% | 81.81% |
| 300 samples | **61.79%** | 39.65% | 83.59% | 0.53% | 70.63% | 66.59% | **89.19%** | 82.33% |

**UNet MIT-B4 Ablation Curve:**

![UNet ablation curve](ablation_study/unetm4/content/ablation_research_model/ablation_curve.png)

**UNet MIT-B4 Confusion Matrices:**

*100 Samples:*
![UNet 100 confusion matrix](ablation_study/unetm4/content/ablation_research_model/subset_100/confusion_matrix.png)

*200 Samples:*
![UNet 200 confusion matrix](ablation_study/unetm4/content/ablation_research_model/subset_200/confusion_matrix.png)

*300 Samples:*
![UNet 300 confusion matrix](ablation_study/unetm4/content/ablation_research_model/subset_300/confusion_matrix.png)

**UNet MIT-B4 Visual Results:**

*100 Samples:*
![UNet 100 result 1](ablation_study/unetm4/content/ablation_research_model/subset_100/result_0.png)
![UNet 100 result 2](ablation_study/unetm4/content/ablation_research_model/subset_100/result_1.png)

*200 Samples:*
![UNet 200 result 1](ablation_study/unetm4/content/ablation_research_model/subset_200/result_0.png)
![UNet 200 result 2](ablation_study/unetm4/content/ablation_research_model/subset_200/result_1.png)

*300 Samples:*
![UNet 300 result 1](ablation_study/unetm4/content/ablation_research_model/subset_300/result_0.png)
![UNet 300 result 2](ablation_study/unetm4/content/ablation_research_model/subset_300/result_1.png)

---

### Ablation Study Summary

**mIoU Comparison Across Dataset Sizes:**

| Model | 100 Samples | 200 Samples | 300 Samples | Full Dataset | Improvement (100 to Full) |
|-------|-------------|-------------|-------------|--------------|---------------------------|
| SegFormer MIT-B2 | 57.18% | 65.27% | 63.39% | 84.77% | +27.59pp |
| Mask2Former | 60.60% | 75.11% | 77.75% | 75.81%* | +15.21pp |
| UNet MIT-B4 | 37.23% | 51.61% | 61.79% | 83.98% | +46.75pp |

*Mask2Former full dataset result differs due to different training configuration

**Key Findings:**

1. **UNet MIT-B4** shows the steepest improvement with more data (+46.75pp from 100 to full), indicating high data dependency
2. **Mask2Former** demonstrates consistent improvement across all subset sizes, reaching 77.75% mIoU with just 300 samples
3. **SegFormer** achieves competitive performance even with limited data (57.18% mIoU with only 100 samples)
4. **House class** remains challenging for all models with limited data (often 0% IoU at 100 samples)
5. **Field and Sand classes** are learned fastest across all models, achieving greater than 70% IoU even with 100 samples

---

## Key Research Findings

### Best Model by Task

| Task | Recommended Model | Key Metric | Reasoning |
|------|-------------------|------------|-----------|
| **Highest Field IoU** | UNet MIT-B4 | 95.37% Field IoU | Best agricultural field boundary detection |
| **Balanced Multi-class** | SegFormer MIT-B2 | 84.77% mIoU | Best overall balanced performance |
| **Building Detection** | Mask2Former | 95.32% House IoU | Best structure segmentation |
| **Road Detection** | SegFormer MIT-B2 | 92.04% Road IoU | Superior road segmentation |
| **Data Efficiency** | SegFormer MIT-B2 | 57.18% at 100 samples | Best with limited training data |

### Class Granularity Impact

The 7-class taxonomy achieves **+7.09 percentage points** higher Field IoU (93.47%) compared to the over-collapsed 4-class system (86.38%), demonstrating that balanced class granularity preserves critical agricultural distinctions.

---

## Model Weights

Pre-trained model weights are provided for each architecture:

| Model | Weights File | Location |
|-------|-------------|----------|
| UNet MIT-B4 (Gated Attention) | `unet-mit-b4-gate-best-71.pth` | `models_notebooks/unet-b4-best/` |
| SegFormer MIT-B2 | `best_model_b2_robust.pth` | `models_notebooks/segformer/` |
| DeepLabV3+ ResNet-50 | `deeplabv3plus_best.pth` | `models_notebooks/old(hackathon)/` |
| UNet++ EfficientNet-B4 | `unetplusplus_b4_best.pth` | `models_notebooks/old(hackathon)/` |
| UNet ResNet-34 | `resnet34_unet_best_4classes.pth` | `models_notebooks/old(hackathon)/` |
| Mask2Former | `mask2former.pth` | `models_notebooks/mask2former/` |

---

## Color Legend for Segmentation Masks

All prediction visualizations use the following color scheme:

| Class | Color |
|-------|-------|
| Background | Black |
| Field | Yellow |
| House | Red |
| Road | Gray |
| Water | Blue |
| Sand | Beige |
| Vegetation | Green |

---

## References

1. **U-Net**: Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI.

2. **SegFormer**: Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. NeurIPS.

3. **DeepLabV3+**: Chen, L. C., Zhu, Y., Papandreou, G., Schroff, F., & Adam, H. (2018). Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation. ECCV.

4. **Mask2Former**: Cheng, B., Misra, I., Schwing, A. G., Kirillov, A., & Girdhar, R. (2022). Masked-attention Mask Transformer for Universal Image Segmentation. CVPR.

5. **Attention U-Net**: Oktay, O., et al. (2018). Attention U-Net: Learning Where to Look for the Pancreas. MIDL.

---

*Document Version: 2.0*
*Last Updated: February 2026*
