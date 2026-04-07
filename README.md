# CV3

## 1. Data Insights
* **Dataset Overview:** 17,125 total images; **2,913** contain pixel-level segmentation masks (1,464 training / 1,449 validation) across 21 classes.
* **Spatial Properties:** Mean dimensions are 472x385px (capped at 500px). Mean aspect ratio is 1.3, requiring uniform resizing for batching.
* **Class Imbalance:** Severe imbalance exists. The `person` class heavily dominates (~12M pixels), while `bicycle`, `boat`, and `bottle` are underrepresented (<2M pixels each).
* **Scale Variance & Context:** High scale variance (e.g., `bus` median area is 15-30%, while `bottle` is <5%). Strong co-occurrences exist (e.g., `person` with `bicycle` or `car`), indicating context is a critical feature.

## 2. Feature Engineering
* **Resizing:** Standardized to `256x256` for CNNs and `252x252` for the DINOv2 model to satisfy its strict $14 \times 14$ patch size requirement.
* **Normalization:** Applied standard ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
* **Mask Handling:** Ambiguous and boundary pixels were excluded by setting the Cross-Entropy loss to ignore the PASCAL VOC `255` index.
* **Interactive Prompt Generation:** For the semi-supervised pipeline, ground-truth masks of a training subset were algorithmically converted into bounding-box coordinates to prompt the Segment Anything Model (SAM).

## 3. Tried Algorithms and Models
1. **FCN-ResNet50:** Fully supervised baseline Convolutional Neural Network.
2. **U-Net (Custom):** Standard encoder-decoder architecture built from scratch to test non-pretrained convergence.
3. **DeepLabV3-ResNet50:** Supervised model utilizing Atrous Spatial Pyramid Pooling (ASPP) for multi-scale context.
4. **SAM (Segment Anything Model - ViT-Base):** Evaluated purely zero-shot via bounding-box prompting.
5. **DeepLabV3 (Semi-Supervised):** Fine-tuned using pseudo-labels generated interactively by SAM on a simulated unlabelled subset.
6. **DINOv2 (ViT-Small):** Self-supervised approach utilizing a frozen pre-trained Vision Transformer backbone and a trainable lightweight linear decoder head.

## 4. Chosen Hyperparameters
* **Optimizer:** SGD with momentum (0.9) and weight decay (1e-4) for CNNs; Adam (1e-3) for the DINOv2 decoder.
* **Learning Rates:** 0.001 for pre-trained CNNs and DINOv2; 0.01 for U-Net. Scheduled via `MultiStepLR` (gamma=0.1).
* **Loss Function:** Cross-Entropy Loss (`ignore_index=255`).
* **Batch Size:** 16 (SAM evaluated dynamically with batch size 1).
* **Epochs:** 10 epochs for supervised baselines; 5 epochs for semi-supervised fine-tuning.

## 5. Metrics
Evaluation based on Mean Intersection over Union (mIoU) on the validation split:

| Model Architecture | Learning Approach | Backbone | Val mIoU |
| :--- | :--- | :--- | :--- |
| **DINOv2 + Linear Head** | Self-Supervised | ViT-Small | **0.7939** |
| **FCN** | Fully Supervised | ResNet-50 | 0.7164 |
| **DeepLabV3 (Semi-Supervised)**| Pseudo-Label Fine-Tuning | ResNet-50 | 0.6750 |
| **SAM** | Zero-Shot Promptable | ViT-Base | 0.6702 |
| **DeepLabV3** | Fully Supervised | ResNet-50 | 0.6641 |
| **U-Net** | Fully Supervised (From Scratch)| Custom CNN | 0.0541 |

## 6. Insights and Conclusions
* **Self-Supervision is Optimal:** **DINOv2** dominated the ablation study (0.7939 mIoU). Its robust, self-supervised pre-training proved vastly superior to fine-tuning massive CNN architectures, requiring only a tiny decoder to achieve peak performance.
* **Zero-Shot Power:** **SAM** achieved 0.6702 mIoU entirely zero-shot, bypassing dataset-specific training while rivaling specialized models purely through its foundation-level understanding of object boundaries.
* **Semi-Supervised Viability:** Bootstrapping **DeepLabV3** with SAM-generated pseudo-labels successfully boosted its performance (0.6641 to 0.6750 mIoU), proving interactive unlabelled data leveraging is a highly adequate scaling strategy.
* **Initialization Dependency:** The custom **U-Net** completely failed to converge (0.0541 mIoU). The combination of a small dataset size, severe class imbalance, and lack of pre-trained ImageNet weights made training from scratch unfeasible within standard compute constraints.
