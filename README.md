### Research Manuscript

**Dead Nuclei Classification in HoVer-Net: Failure Analysis and Performance Improvement**

This manuscript was prepared to investigate the causes of dead nuclei classification failure observed during the experiments and explore ways to improve classification performance.

[Read the manuscript (PDF)](/writing_sample.pdf)

### Project Goal
Develop a **HoVer-Net-based model** for **nuclei instance segmentation and classification** on the PanNuke dataset. The model aims to detect individual nuclei, separate touching nuclei, and classify each nucleus into its corresponding cell type.

- Background
  - There are 3 types of Segmentation
  - segmentation is kind of prediction at the pixel level.  

  <img src="outputs/figures/3_types_seg.png" />

  </Br>

```mermaid
flowchart TD
    A["Original PanNuke Annotation"]

    A --> NP["NP Map<br/>(Nuclear Pixel)"]
    A --> HV["HV Maps<br/>(Horizontal & Vertical)"]
    A --> TP["TP Map<br/>(Nuclear Type Classification)"]

    NP --> NPQ["Where are nuclei?"]
    HV --> HVQ["Assign each nuclear pixel<br/>to an individual nucleus (instance)"]
    TP --> TPQ["What type is each nucleus?"]

    NPQ --> MODEL["HoVer-Net"]
    HVQ --> MODEL
    TPQ --> MODEL

    MODEL --> PRED["NP + HV + TP Predictions"]
    PRED --> POST["Post-processing"]

    POST --> INST["Separate individual nuclei"]
    POST --> CLASS["Assign nucleus type"]

    INST --> FINAL["Final Prediction"]
    CLASS --> FINAL

    FINAL --> RESULT["Nuclei Instance Segmentation<br/>+ Classification"]
```
<p align="center">
  <b>Figure 1. Overview of the HoVer-Net Pipeline for Nuclei Instance Segmentation and Classification</b>
</p>

</br>

```mermaid
flowchart TD
    A["Input Image"] --> B["Shared Encoder"]

    B --> NP["NP Head"]
    B --> HV["HV Head"]
    B --> TP["TP Head"]

    NP --> NPP["NP Prediction"]
    HV --> HVP["HV Prediction"]
    TP --> TPP["TP Prediction"]

    NPP --> NPL["NP Loss"]
    HVP --> HVL["HV Loss"]
    TPP --> TPL["TP Loss"]

    NPL --> TOTAL["Total Loss"]
    HVL --> TOTAL
    TPL --> TOTAL

    TOTAL --> BP["Backpropagation"]

    BP -. "Update model parameters" .-> B
```

<p align="center">
  <b>Figure 2. Multi-Task Training Architecture of HoVer-Net</b>
</p>

</br>

### Dataset
PanNuke
- The PanNuke masks represent **cell nuclei**, not whole cells.
  <img src="outputs/figures/fold3_tissue_originals_random48.png">

- `masks.npy` an array of 6 channel instance-wise masks 

  ```text
  Channel 0 → Neoplastic
  Channel 1 → Inflammatory
  Channel 2 → Connective / Soft tissue
  Channel 3 → Dead
  Channel 4 → Epithelial
  Channel 5 → Background
  ```

#### H&E Staining
- **Hematoxylin** primarily stains nucleic acids in cell nuclei, producing blue to purple colors.
- **Eosin** primarily stains cytoplasm and extracellular components, producing pink colors.


#### Instance Labels in 1st 256×256 Mask Patch
- instance 0 means that no instance of that class is present at the pixel.
```text
- Channel 0 — Neoplastic nuclei: [0, 3, 31, 38, 40]  
- Channel 1 — Inflammatory nuclei: [0, 19, 28]  
- Channel 2 — Connective/Soft tissue nuclei: [0, 18, 41]  
- Channel 3 — Dead cell nuclei: [0]    
  └ No dead cell nuclei are present in this patch.  
- Channel 4 — Epithelial nuclei: [0]    
  └ No epithelial nuclei are present in this patch.  
- Channel 5 — Background: [0, 1]    
  └ instance 1 indicates background
  └ instance 0 indicates a pixel belonging to an annotated nucleus in Channel 5.
```

<img src="outputs/figures/sample_mask_6ch.png" />

e.g. mask1 - Channel1  
```text
0   0   0   0   31  31   0

0   0   0   0   31  31   0

0  19  19   0    0  31   0

0  19  19   0    0   0   0
```


### Dataset PreProcessing
1. **Read the original PanNuke mask -- `(256, 256, 6)`**
The mask contains 5 nucleus-type channels with instance IDs and 1 background channel.

2. **Build the instance map -- `(256, 256)`**
Combine nuclei from the 5 type channels into one map, assigning each nucleus a unique ID. Background pixels remain 0.

3. **Build the type(TP) map -- `(256, 256)`**
Use the original mask's channel information to assign class labels 1-5, with 0 for background. Instance and type maps are constructed together, perserving previously assigned pixels where labels overlap.

4. **Generate NP `(256, 256)` and HV targets `(256, 256, 2)`**
Pass the full instance map  `(256, 256)` to the official HoVer-Net `gen_targets()` function with `crop_shape=(164, 164)`. NP identifies nucleus/background pixels. HV represents horizontal and vertical offsets relative to each nucleus's center.

5. **Return targets for the central 164 x 164 region**
The custom `build_hovernet_targets(mask)` function returns aligned maps matching HoVer-Net fast-mode outputs.

   | Map | Shape |
   |---|---|
   | NP | `(164, 164)` |
   | HV | `(164, 164, 2)` |
   | TP | `(164, 164)` |
   | Instance | `(164, 164)` |

### HoVer-Net Baseline Experiment
### Training Setup
This experiment uses the official HoVer-Net **fast** architecture with an
**ImageNet-pretrained PreAct-ResNet-50 encoder**. The decoder branches are
initialized from scratch, and the full network is trained.

The encoder weights are loaded from
`ImageNet-ResNet50-Preact_pytorch.tar`.

| Setting | Value |
|---|---|
| Dataset | PanNuke |
| Training / validation / test split | Fold 1 / Fold 2 / Fold 3 |
| Architecture | HoVer-Net, fast mode |
| Encoder | PreAct-ResNet-50 |
| Encoder pretraining | ImageNet |
| Input size | 256 × 256 |
| Output size | 164 × 164, central region |
| Output branches | NP, HV, and TP |
| TP classes | Background + 5 nucleus types |
| Epochs | 50 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 1e-4, constant |
| Weight decay | 0 |
| Data augmentation | None |
| Mixed precision | Enabled |
| DataLoader workers | 2 |
| GPU | NVIDIA GeForce RTX 3090 |

The training objective is the equally weighted sum of six loss terms:

- **NP:** cross-entropy loss + Dice loss
- **TP:** cross-entropy loss + Dice loss
- **HV:** mean squared error loss + mean squared gradient error loss

The best checkpoint is selected using the **lowest total validation loss**.
This experiment uses a custom training pipeline rather than reproducing
the complete official training schedule.

### Experiment Comparison
- All experiments use the common training setup above unless otherwise noted.
- Checkpoints are selected by the lowest total validation loss.  

- The metrics below are evaluated on Fold 2 before instance post-processing.
- NP Dice measures foreground overlap. TP macro F1 is calculated over the five nucleus types, excluding background.

### Exp 1
**Run name:** `01_hovernet_baseline_50ep_lr1e-4_bs8_seed42`

**Settings** 
- Common training setup
- seed 42.

### Validation Results
- checkpoint : epoch 49

<div>
  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_training_curves.png" width="49%" />
  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_branch_loss_curves.png" width="49%" />
</div>

  </br>

  | Class ID | GT pixels | Predicted pixels | Precision | Recall | F1 |
  |---|---:|---:|---:|---:|---:|
  | 0 — Background | 56,824,226 | 57,186,704 | 0.9648 | 0.9709 | 0.9679 |
  | 1 | 5,383,153 | 5,855,370 | 0.7054 | 0.7673 | 0.7351 |
  | 2 | 1,255,017 | 1,011,342 | 0.6873 | 0.5538 | 0.6134 |
  | 3 | 2,627,317 | 2,397,328 | 0.5871 | 0.5357 | 0.5602 |
  | 4 | 42,248 | **0** | 0.0000 | 0.0000 | 0.0000 |
  | 5 | 1,726,647 | 1,407,864 | 0.6375 | 0.5198 | 0.5727 |

### Observations
- **Signs of overfitting:** Training losses continued to decrease, while validation NP Dice plateaued around 0.84 and NP/TP cross-entropy losses increased afteran initial decline.
- **Loss and classification performance diverged:** TP macro peaked at 0.572 at epoch 35, compared with 0.496 at the selected epoch 49.
The late drop in total validation was mainly driven by TP Dice loss, without improved TP macro F1.
- **Class 4 was never selected by argmax at the selected checkpoint,** despite 42,248 ground-truth pixels(class 4). Class-imbalance (class 1 5,383,153, class 4 42,248 : ~1/127 of the class 1) is a possible factor, but training-class counts and the confusion matrix must be checked before drawing conclusions.
- **Instance separation remains unverified:** HV losses decreased, but post-processsing and instance-level evalution are still needed to assess the seperation of touching nuclei.

### Further Investigation
#### 1. Why does the Model Fail to Predict Class 4

**Possible factor 1: Random seed**

Random initialization and training-data order may affect class 4 predictions. To check this, the experiment was repeated with seed 43(**Exp 2**), keeping all other training settings unchanged.

| Metric at the selected checkpoint | Seed 42 | Seed 43 |
|---|---:|---:|
| Selected epoch | 49 | 49 |
| Validation loss | 3.672753 | 3.761292 |
| NP Dice | 0.842469 | 0.843679 |
| TP macro F1 | 0.496273 | 0.491818 |
| Class 4 predicted pixels | 0 | 0 |

**Finding:** Both checkpoints predicted zero class 4 pixels despite 
42,248 ground-truth pixels. The issue is not specific to seed 42, although this comparison does not establish its cause.

---

**Possible factor 2: Class imbalance**

Class 4 has only 42,248 validation pixels (~1/127 of the class 1 pixel count). This suggests that class imbalance
may contribute to the missing predictions, but the training distribution
has not yet been checked.

**Next checks:**
- [x] Count pixels per class in the central 164 × 164 training targets.
- [x] Count training patches containing each class.
- [x] Inspect the class 4 row of the validation confusion matrix to identify which classes its pixels were assigned to.

**Results**

**Training target distribution - Fold 1**

Counts are based on the central 164 x 164 TP targets from 2,656 patches.

| Class ID | GT pixels | % of all pixels | Patches containing class | % of patches |
|---|---:|---:|---:|---:|
| 0 — Background | 59,044,077 | 82.6534 | 2,656 | 100.00 |
| 1 | 6,525,831 | 9.1352 | 1,327 | 49.96 |
| 2 | 1,327,223 | 1.8579 | 983 | 37.01 |
| 3 | 2,716,986 | 3.8034 | 1,699 | 63.97 |
| 4 | 49,693 | 0.0696 | 47 | 1.77 |
| 5 | 1,771,966 | 2.4805 | 449 | 16.91 |

Patches can contain multiple classess, so patch percentages do not sum to 100%. 

**Class 4 prediction breakdown - Fold 2**

The table shows how the selected checkpoint's TP branch classified the 42,248 validation pixels belonging to class 4.

| Predicted class | Pixels | % of class 4 GT pixels |
|---|---:|---:|
| 0 — Background | 26,782 | 63.39 |
| 1 | 8,275 | 19.59 |
| 2 | 2,487 | 5.89 |
| 3 | 4,367 | 10.34 |
| 4 | 0 | 0.00 |
| 5 | 337 | 0.80 |

<br/>

<img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_best_fold2_tp_confusion_matrix_row_percent.png"/>

<br/>

**interpretation**

- Class 4 is severely underrepersented in training: 49,693 pixels (0.0696% of all pixels), approximately 1/131 of the class 1 count, distributed across only 47 patches
- The TP branch assigned most validation class 4 pixels to background (63.39%), folloewed by class 1 (19.59%). None were classified correctly.
- These findings support class imbalance as a possible contributor to the missing class 4 predictions, but do not establish it is the cause of overall overfitting.
- TP background predictions do not establish that the NP branch also missed these nuclei.

**Next checks:**
- [x] Compare NP and TP predictions on patches containing class 4

**Results**

<div>
  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_best_fold2_class4_np_tp_patch0155.png" width="32%"/>
  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_best_fold2_class4_np_tp_patch0693.png" width="32%"/>
  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_best_fold2_class4_np_tp_patch0707.png" width="32%"/>
</div>

</br>

**[Table] GT class 4: 42,248 pixels across 47 patches**

| Prediction outcome | Percentage |
|---|---:|
| NP correctly predicts foreground (NP true positive on GT class 4 pixels) | 66.92% |
| NP incorrectly predicts background (NP false negative on GT class 4 pixels) | 33.08% |
| TP correctly predicts class 4 (class 4 true positive) | 0.00% |
| TP predicts background (class 4 false negative: background prediction) | 63.39% |
| NP predicts foreground, but TP predicts background (NP true positive + class 4 false negative) | 30.86% |

**Interpretation**
- NP identified 66.92% of ground-truth class 4 pixels as nuclei and missed 33.08%. However, TP assigned none to  class 4: even among pixels recognized as nuclei by NP, all were classified as background or another nucleus type. The failure therefore involves both missed nucleus pixels(as shown in the NP predictions) and incorrect nucleus-type classification.xw

**Next checks: Class-Imbalance Interventions**

- [x] **Oversample** training patches containing class 4 while retaining
      patches from other classes.
- [x] **Add augmentation** in a separate experiment to assess its
      additional effect. Keep image and target transformations aligned,
      including HV directions.

### Exp 3 - Class 4 Oversampling

**Run name:** `03_hovernet_oversample_class4_w5_50ep_lr1e-4_bs8_seed42`

**Settings**
- Common training setup
- seed 42
- Patch oversampling: weight 5 for patches containing class 4, 1 otherwise
- Sampling with replacement; 2,656 draws per epoch
- Expected share of draws containing class 4: **1.77% -> 8.26%**

#### Objective
Test whether increasing exposure to training patches containing class 4 improves its prediction.

#### Validation Results
- checkpoint : epoch 49

| Metric | Exp 1 — Baseline | Exp 3 — Oversampling |
|---|---:|---:|
| Validation loss | 3.672753 | 3.659393 |
| NP Dice | 0.842469 | 0.844412 |
| TP macro F1 | 0.496273 | 0.493691 |
| Class 4 predicted pixels | 0 | 0 |

#### Observations
- NP Dice improved slightly, while TP macro F1 decreased slightly.
- Class 4 remained unpredicted at both epoch 49 and the final epoch 50.
- Patch oversampling (cls 4 containing patches) alone did not resolve the class 4 prediction failure in this experiment.

#### Further Investigation
The selected checkpoint was also evaluated on the original training set (Fold 1), without oversampling, to determine whether the failure to predict class 4 occured only on the validation set or on both the training set and validation sets.

| Metric | Training — Fold 1 | Validation — Fold 2 |
|---|---:|---:|
| NP Dice | 0.923035 | 0.844412 |
| TP macro F1 | 0.696932 | 0.493691 |
| Class 4 GT pixels | 49,693 | 42,248 |
| Class 4 predicted pixels | **0** | **0** | 

<br/>
Class 4 had zero predicted pixels on both the training and validation sets, suggesting that the failure was not limited to generalization. 

On the 49,693 training pixels labels as class 4, the predicted class 4 probability averaged **3.16e-11**, with a maximum of  **3.67e-08**. All values were below the CE threshold of **1e-7**. 

These probabilities were therefore to `1e-7` during CE loss calculation. Below this threshold, the clamp's output is constant, so its gradient with respect to the input probability is zero, blocking the CE learning signal through the target-class probebility. 

This motivated switching to logits-based CE to avoid this gradient blockage.

### Exp 4 - Logits-Based Cross Entropy

**Run name:** `04_hovernet_oversample_class4_w5_logitsce_50ep_lr1e-4_bs8_seed42`

**Settings**
- Same as Exp 3, including seed 42 and class 4 patch oversampling (weight 5)
- Replace probability-clamped CE with logics-based CE for NP and TP
- Keep Dice and HV losses unchanged

#### Objective
Test whether removing probability clamping from CE calculation improves class 4 learning by preserving the CE gradient at very low probabilities.

#### Validation Results
- Selected checkpoint: epoch 37 (lowest total validation loss)
- Final checkpoint: epoch 50

| Metric | Exp 3 — Selected (49) | Exp 4 — Selected (37) | Exp 4 — Final (50) |
|---|---:|---:|---:|
| Validation loss | 3.659393 | 3.681137 | 3.790538 |
| NP Dice | 0.844412 | 0.843995 | 0.843040 |
| TP macro F1 | 0.493691 | 0.496162 | 0.535707 |
| Class 4 predicted pixels | 0 | 0 | 17,101 |
| Class 4 precision | 0.0000 | 0.0000 | 0.4503 |
| Class 4 recall | 0.0000 | 0.0000 | 0.1823 |
| Class 4 F1 | 0.0000 | 0.0000 | 0.2595 |

#### Observations
- Class 4 remained unpredicted at the selected epoch 37 checkpoint, but was predicted at the final epoch 50 checkpoint.
- At epoch 50, class 4 achieved an F1 of **0.2595**, and TP macro F1
  increased to **0.535707**.
- The lowest-loss checkpoint did not provide the highest TP macro F1 of the two evaluated checkpoints.

#### Further Investigation
The final checkpoint from Exp 3 was also evaluated to compare compare both experiments at the same training duration.

| Metric at epoch 50 | Exp 3 — Probability-Clamped CE | Exp 4 — Logits-Based CE |
|---|---:|---:|
| NP Dice | 0.846204 | 0.843040 |
| TP macro F1 | 0.487819 | 0.535707 |
| Class 4 predicted pixels | 0 | 17,101 |
| Class 4 F1 | 0.0000 | 0.2595 |

This comparison supports logits-based CE as a useful change for class 4
learning in this run. However, class 4 recall remained low, and NP Dice
decreased slightly. The change improved type prediction but did not
fully resolve the class 4 prediction problem.

### Exp 5 (vs Exp 4) - Geometric and H&E Stain Augmentation

**Run name:** `05_hovernet_oversample_class4_w5_logitsce_heaug_50ep_lr1e-4_bs8_seed42`

**Settings**
- Same as Exp 4
- Add random 90° rotations and horizontal/vertical flips
- Add H&E stain augmentation: probability 0.5, stain scaling range 0.9–1.1
- Apply augmentation only to training data
- Recompute targets after geometric transformations to preserve HV directions

#### Objective
Test whether variations in image orientation and H&E staining improve generalization and nucleus-type prediction.

#### Validation Results
- Selected checkpoint: epoch 47 (lowest total validation loss)
- Final checkpoint: epoch 50

| Class F1 | Exp 4 — Final (50) | Exp 5 — Selected (47) | Exp 5 — Final (50) |
|---|---:|---:|---:|
| 1 | 0.7272 | 0.7721 | 0.7682 |
| 2 | 0.5780 | 0.6505 | 0.6515 |
| 3 | 0.5258 | 0.6003 | 0.5918 |
| 4 | 0.2595 | 0.3028 | 0.3328 |
| 5 | 0.5881 | 0.6812 | 0.6517 |

| Class 4 metric | Exp 4 — Final (50) | Exp 5 — Selected (47) | Exp 5 — Final (50) |
|---|---:|---:|---:|
| Predicted pixels | 17,101 | 46,287 | 54,709 |
| Precision | 0.4503 | 0.2895 | 0.2949 |
| Recall | 0.1823 | 0.3172 | 0.3819 |
| F1 | 0.2595 | 0.3028 | 0.3328 |

#### Observations
- At epoch 50, F1 improved for all five nucleus types compared with Exp 4.
- Class 4 recall increased from **0.1823 to 0.3819**, while precision
  decreased from **0.4503 to 0.2949**. The model recovered more class 4
  pixels but also produced more false positives.
- Training and validation cross-entropy curves were closer than in
  Exp 4, although a substantial TP Dice loss gap remained.
- These results support the combined augmentation setup in this run;
  the individual effects of geometry and stain augmentation were
  not tested separately.

#### Further Investigation
The final checkpoint achieved a higher class 4 F1 than the selected
checkpoint, but lower F1 for classes 1, 3, and 5.

Exp 6 extended the same augmentation setup to **100 epochs** to test
whether additional training could improve validation performance.

### Exp 6 (vs Exp 5) - Extended Training with H&E Augmentation

**Run name:** `06_hovernet_oversample_class4_w5_logitsce_heaug_100ep_lr1e-4_bs8_seed42`

**Settings**
- Same as Exp 5
- Increase training duration from 50 to 100 epochs
- Keep the the learning rate constant at 1e-4

#### Objective
Test whether longer training with the same augmentation setup improves validation performance.

#### Validation Results
- Selected checkpoint: epoch 87 (lowest total validation loss)
- Final checkpoint: epoch 100

| Metric | Exp 6 — Selected (87) | Exp 6 — Final (100) |
|---|---:|---:|
| Validation loss | 3.226728 | 3.415781 |
| NP Dice | 0.860607 | 0.858380 |
| TP macro F1 | 0.591717 | 0.589949 |
| Class 4 predicted pixels | 12,010 | 49,110 |
| Class 4 precision | 0.4960 | 0.2765 |
| Class 4 recall | 0.1410 | 0.3214 |
| Class 4 F1 | 0.2196 | 0.2973 |

| Class F1 | Exp 5 — Selected (47) | Exp 6 — Selected (87) | Exp 6 — Final (100) |
|---|---:|---:|---:|
| 1 | 0.7721 | 0.7740 | 0.7568 |
| 2 | 0.6505 | 0.6633 | 0.6465 |
| 3 | 0.6003 | 0.6001 | 0.5979 |
| 4 | 0.3028 | 0.2196 | 0.2973 |
| 5 | 0.6812 | 0.7015 | 0.6512 |

#### Observations
- Comparing selected checkpoints, F1 improved for classes 1, 2, and 5,
  remained nearly unchanged for class 3, and decreased for class 4.
- The final checkpoint recovered more class 4 pixels than the selected
  checkpoint, but with lower precision.
- Longer training did not consistently improve nucleus-type prediction.
  Neither evaluated Exp 6 checkpoint exceeded Exp 5’s selected
  checkpoint in class 4 F1.
- The selected checkpoint had slightly higher NP Dice and TP macro F1
  than the final checkpoint, despite its lower class 4 F1.

#### Further Investigation
The results highlight a trade-off between overall performance and class 4 performance. **Total validation loss alone does not describe these class-level differences.**

Exp 7 returned to **50 epochs** and extended the augmentation setup with mild brightness/contrast changes and low-probability blur or noise.

### Exp 7 (vs Exp 5) - Extended Augmentation

**Run name:** `07_hovernet_oversample_class4_w5_logitsce_extendedaug_50ep_lr1e-4_bs8_seed42`

- Same as Exp 5
- Retain geometric and H&E stain augmentation
- Add mild brightness/contrast changes and low-probability blur or noise

| Added augmentation | Probability | Range |
|---|---:|---|
| Brightness / contrast | 0.3 | Factors: 0.9–1.1 |
| Gaussian blur | 0.1 | Sigma: 0.4–0.8 |
| Gaussian noise | 0.1 | Standard deviation: 1–3 on the 0–255 image scale |

Blur and noise are mutually exclusive within one application.

<img src="outputs/figures/07_hovernet_oversample_class4_w5_logitsce_extendedaug_fold1_patch0178_augmentation_preview_seed42.png" />

#### Objective
Test whether additional variation in brightness, contrast, sharpness, and image noise improves generalization beyond the geometric and H&E augmentation used in Exp 5

#### Validation Results
- Selected checkpoint: epoch 49 (lowest total validation loss)
- Final checkpoint: epoch 50

| Metric | Exp 5 — Final (50) | Exp 7 — Selected (49) | Exp 7 — Final (50) |
|---|---:|---:|---:|
| Validation loss | 4.241202 | 4.216053 | 4.216442 |
| NP Dice | 0.857188 | 0.858534 | *0.860726* |
| TP macro F1 | 0.599220 | 0.608989 | **0.610304** |
| Class 4 precision | 0.2949 | **0.3652** | 0.3003 |
| Class 4 recall | 0.3819 | 0.3351 | **0.4275** |
| Class 4 F1 | 0.3328 | 0.3495 | **0.3528** |

#### Observations
- Comparing final checkpoints at epoch 50, extended augmentation
  modestly improved NP Dice, TP macro F1, and class 4 F1.
- Class 4 recall increased from **0.3819 to 0.4275**, with a small
  precision improvement from **0.2949 to 0.3003**.
- Within Exp 7, the final checkpoint had slightly higher NP Dice and
  TP macro F1 than the lowest-loss checkpoint, but lower class 4 precision.

#### Further Investigation

Exp 8 retained extended augmentation and added cosine learning-rate
decay over 50 epochs to test for further improvement.

### Exp 8 (vs Exp 7) - Cosine Learning-Rate Decay

**Run name:** `08_hovernet_oversample_class4_w5_logitsce_extendedaug_cosine_50ep_lr1e-4_bs8_seed42`

**Settings**
- Same as Exp 7
- Add cosine learning-rate decay: 1e-4 → 1e-6 over 50 epochs

#### Objective
Test whether gradually reducing the learning rate improves validation performance compared with the constant learning rate used in Exp 7.

#### Validation Results
- Selected checkpoint: epoch 41 (lowest total validation loss)
- Final checkpoint: epoch 50

| Metric | Exp 7 — Final (50) | Exp 8 — Selected (41) | Exp 8 — Final (50) |
|---|---:|---:|---:|
| Validation loss | 4.216442 | 4.150826 | 4.153816 |
| NP Dice | **0.860726** | 0.859347 | 0.860425 |
| TP macro F1 | 0.610304 | **0.619180** | 0.618213 |
| Class 4 precision | 0.3003 | 0.3494 | 0.3606 |
| Class 4 recall | 0.4275 | 0.3498 | 0.3125 |
| Class 4 F1 | **0.3528** | 0.3496 | 0.3349 |

#### Observations
- Comparing final checkpoints at epoch 50, TP macro F1 improved
  from **0.610304 to 0.618213**, while NP Dice remained nearly unchanged.
- Class 4 precision increased, but recall decreased, lowering its
  F1 from **0.3528 to 0.3349**.
- F1 improved for classes 1, 2, 3, and 5. Cosine decay improved
  overall type classification in this run, but not class 4 F1.

#### Further Investigation
Exp 9 extended training to **100 epochs**, with cosine decay over
the full 100-epoch schedule, to test whether longer training could
provide further improvements.

### Exp 9 — Cosine Learning-Rate Decay over 100 Epochs

**Run name:** `09_hovernet_oversample_class4_w5_logitsce_extendedaug_cosine_100ep_lr1e-4_bs8_seed42

**Settings**
- Same as Exp 8
- Increase training duration from 50 to 100 epochs
- Extend cosine learning-rate decay: 1e-4 → 1e-6 over 100 epochs

#### Objective
Test whether longer training with a longer cosine schedule improves validation performance.


#### Validation Results
- Selected checkpoint: epoch 71 (lowest total validation loss)
- Final checkpoint: epoch 100

| Metric | Exp 8 — Final (50) | Exp 9 — Selected (71) | Exp 9 — Final (100) |
|---|---:|---:|---:|
| Validation loss | 4.153816 | 3.255107 | **3.285748** |
| NP Dice | **0.860425** | 0.858298 | 0.858869 |
| TP macro F1 | 0.618213 | 0.614774 | **0.624339** |
| Class 4 precision | 0.3606 | **0.4237** | 0.4000 |
| Class 4 recall | **0.3125** | 0.2379 | 0.2973 |
| Class 4 F1 | 0.3349 | 0.3047 | **0.3411** |

#### Further Investigation
The final checkpoint(100) was also evaluated on the original training set,
using each patch once without augmentation or oversampling.

| Metric | Training — Fold 1 | Validation — Fold 2 |
|---|---:|---:|
| NP Dice | 0.905443 | 0.858869 |
| TP macro F1 | 0.861684 | 0.624339 |
| Class 4 precision | 0.8908 | 0.4000 |
| Class 4 recall | 0.9146 | 0.2973 |
| Class 4 F1 | 0.9025 | 0.3411 |

| Class | Training F1 — Fold 1 | Validation F1 — Fold 2 | Gap (Train − Val) |
|---|---:|---:|---:|
| 0 — Background | 0.9787 | 0.9709 | 0.0078 |
| 1 | 0.8947 | 0.7809 | 0.1138 |
| 2 | 0.8239 | 0.6623 | 0.1616 |
| 3 | 0.8185 | 0.6143 | 0.2042 |
| 4 | 0.9025 | 0.3411 | **0.5614** |
| 5 | 0.8688 | 0.7231 | 0.1457 |

Class 4 was learned on the training set, but its much lower validation F1 indicated a substantial generalization gap.

So far, Exp 9's final checkpoint (epoch 100) has been selected for instance post-processing because it achieved the highest validation TP macro F1 (**0.624339**) among the evaluated checkpoints, prioritizing overall nucleus-type classification performance.

Exp 10 reduced the class 4 patch sampling weight from **5 to 2** to test whether less repetition of the limited class 4 patches could improve generalization.
s
### Exp 10 — Reduced Class 4 Oversampling

**Run name:** `10_hovernet_oversample_class4_w2_logitsce_extendedaug_cosine_100ep_lr1e-4_bs8_seed42`

**Settings**
- Same as Exp 9
- Reduce the sampling weight for patches containing class 4 from 5 to 2
- Expected share of draws containing class 4: **8.26% → 3.48%**

#### Objective
Test whether reducing repeated exposure to the limited class 4 patches improves generalization.

#### Validation Results
- Selected checkpoint: epoch 92 (lowest total validation loss)
- Final checkpoint: epoch 100

| Metric | Exp 9 — Final (100) | Exp 10 — Selected (92) | Exp 10 — Final (100) |
|---|---:|---:|---:|
| Validation loss | 3.285748 | 3.279486 | 3.312944 |
| NP Dice | 0.858869 | 0.859475 | 0.859167 |
| TP macro F1 | **0.624339** | 0.621871 | 0.620493 |
| Class 4 F1 | 0.3411 | 0.3365 | 0.3280 |

#### Observations
- Comparing final checkpoint, NP Dice remained nearly unchanged, while TP macro F1 and class 4 F1 decreased slighly.
- Reducing the sampling weight did not improce validation performance consistently in this run.

#### Further Investigation
The final checkpoint was also evaluated on the original training set.

| Class 4 F1 | Exp 9 — Final (100) | Exp 10 — Final (100) |
|---|---:|---:|
| Training — Fold 1 | 0.9025 | 0.7516 |
| Validation — Fold 2 | 0.3411 | 0.3280 |
| Gap (Train − Val) | 0.5614 | 0.4236 |

The gap narrowed mainly because training performance decreased, not because validation performance improved.

**Exp 9's final checkpoint** remained the preferred candidate for instance post-processing. Exp 11 returned to sampling weight **5** and added a class 4 weight of **2** to TP cross-entropy to test a loss-based intervention.

### Exp 11 — TP Cross-Entropy with Class 4 Weight 2

**Run name:** `11_hovernet_oversample_class4_w5_logitsce_extendedaug_cosine_tpce_cls4_w2_100ep_lr1e-4_bs8_seed42`

**Settings**
- Same as Exp 9
- Retain class 4 patch oversampling with weight 5
- Apply TP CE class weights: **[1, 1, 1, 1, 2, 1]**

#### Objective
Test whether increasing the contribution of class 4 pixels to TP cross-entropy improves classification beyond patch oversampling alone.

#### Validation Results

- Selected checkpoint: epoch 75 (lowest total validation loss)
- Final checkpoint: epoch 100

| Metric | Exp 9 — Final (100) | Exp 11 — Selected (75) | Exp 11 — Final (100) |
|---|---:|---:|---:|
| Validation loss* | 3.285748 | 3.269641 | 3.296275 |
| NP Dice | 0.858869 | **0.860821** | 0.858938 |
| TP macro F1 | **0.624339** | 0.623919 | 0.619691 |
| Class 4 precision | 0.4000 | 0.4359 | 0.4421 |
| Class 4 recall | 0.2973 | 0.2792 | 0.2556 |
| Class 4 F1 | **0.3411** | 0.3404 | 0.3239 |

* Validation losses use different TP CE weights and are not directly comparable across experiments.

#### Observations

- Comparing final checkpoints, NP Dice remained nearly unchanged,
  while TP macro F1 decreased from **0.624339 to 0.619691**.
- Exp 11’s epoch 65 checkpoint achieved a slightly higher TP macro F1
  than Exp 9’s final checkpoint: **0.626291 vs. 0.624339**.
- This does not establish a consistent benefit from weighted CE:
  the improvement was small, and the checkpoints were selected
  using different criteria.

### Training Experiment Summary

- Patch oversampling alone did not resolve the missing class 4 predictions.
- Logits-based CE removed the probability-clamp gradient blockage,
  and class 4 predictions appeared in the evaluated final checkpoint.
- Geometric and H&E augmentation improved F1 across all five nucleus types.
- Extended augmentation and cosine decay provided modest improvements
  in overall TP macro F1.
- Longer training, reduced oversampling, and class-weighted TP CE produced
  mixed results. Class 4 generalization remained a limitation.

### Checkpoint Selection

For training-stage comparisons, **validation TP macro F1** is the primary
criterion. NP Dice and per-class precision, recall, and F1 are supporting
metrics; total loss is retained for training diagnostics.

Earlier experiments mainly saved minimum-loss and final checkpoints.
Their maximum TP macro F1 values can be compared from the training logs,
but the corresponding model weights may not be available.

**Exp 11’s epoch 65 checkpoint** is the initial candidate for
post-processing. This is a provisional choice, not a claim that it is
the best checkpoint across every epoch of all experiments.

### Next Stage — Instance Post-processing

Further training changes are paused while the complete prediction pipeline is evaluated.

1. Use NP predictions to identify nucleus regions.
2. Use HV predictions to separate touching nuclei into instances.
3. Aggregate TP predictions within each instance to assign a nucleus type.
4. Evaluate Exp 11 epoch 65 (and Exp 9 final) using the same post-processing
   settings and validation protocol.
5. Select the final model primarily by validation **multi-class Panoptic
   Quality (mPQ)**, supported by class-level PQ and instance-level
   classification metrics.
6. After model and post-processing settings are fixed, evaluate on the
   held-out test set (Fold 3).

* PQ = DQ(Detection Quality) x SQ(Segmentation Quality)
  * bPQ: How well individual nuclei are detected and segmented, regardless of type.
  * mPQ: How well individual nuclei are detected, segmented, and classified by type.

Pixel-level metrics guide training-stage selection. Instance-level
metrics determine how well the final pipeline separates and classifies
individual nuclei.

### Instance Post-processing and Evaluation

HoVer-Net produces three outputs **NP and HV predictions are used to seperate individual nuclei, whild TP predictions assign a type to each nucleus.**

| Output | Role |
|---|---|
| **NP — Nuclear Pixel** | Predicts the probability that each pixel belong to a nucleus |
| **HV — Horizontal/Vertical** | Predicts horizontal and vertical positional information within nuclei, helping seperate touching nuclei |
| **TP — Nuclear Type** | Predicts pixel-level probabilities for background and five nucleus types |

</Br>

```mermaid
flowchart TD
    A["HoVer-Net predictions"] --> B["NP: nucleus probability"]
    A --> C["HV: horizontal/vertical maps"]
    A --> D["TP: type probabilities"]
    B --> E["Identify nucleus regions"]
    E --> F["Official HoVer-Net post-processing"]
    C --> F
    F --> G["Separate nucleus instances"]
    G --> H["Average TP probabilities within each instance"]
    D --> H
    H --> I["Assign one type from classes 1–5"]
```

#### 1. Seperate Nucleus Instances Using NP and HV

NP probabilities are thresholded at **≥ 0.5** to identify nucleus regions.  
HV gradients provide information about boundaries between touching nuclei.  
Combined with the NP foreground mask, they are used to generate interior marker regions representing candidate individual nuclei. **Marker-controlled waterahed** then expands these markers within the nuclear foreground region to produce seperate nucleus instance.

| Function | Role | Source |
|---|---|---|
| `models.hovernet.post_proc.process()` | Entry point for instance post-processing; internally calls `__proc_np_hv()` | Official HoVer-Net |
| `__proc_np_hv()` | Processes NP and HV predictions to generate markers and separate nucleus instances | Official HoVer-Net |
| `skimage.segmentation.watershed()` | Performs marker-controlled watershed to separate touching nuclei | scikit-image, called within `__proc_np_hv()` |

The resulting instances depends on **both NP and HV predictions**, including the official `__proc_np_hv()` function cleans nucleus regions and seperate touching nuclei using marker-controlled watershed.

#### 2. Assign a Type to Each Instance

For each predicted instance, TP probabilities are averaged across all pixels inside that instance. The class with the highest mean probability among **class 1-5** is selected.  

This step uses the custom **`assign_instance_types()`** function rather than the official type-assignment implementation.  

Background is excluded from the final type selection, so every predicted nucleus receives a foreground type.

<img src="outputs/instance_evaluation/exp11_epoch65_readme_preview101/patch0100_instances.png" width="100%"/>

| Step | Function | Implementation |
|---|---|---|
| NP/HV-based instance separation | `process()` → `__proc_np_hv()` | Official HoVer-Net |
| Instance type assignment | `assign_instance_types()` | Custom |
| GT–prediction instance matching | `match_instances()` | Custom |
| DQ, SQ, and PQ calculation | `pq_statistics()` | Custom |
| Type-error counting and result aggregation | `evaluate_patch()`, `summarize()` | Custom |

#### 3. Match Predicted Instances to Ground Truth
**Intersection over Union (IoU)** measures the overlab between a predicted nucleus and a ground-truth nucleus:

$$
IoU = \frac{|GT \cap Prediction|}{|GT \cup Prediction|}
$$

For example, an intersection of 70 pixels and a union of 100 pixels produce an IoU of **0.70**.

| Criterion | Stage | Purpose |
|---|---|---|
| NP probability **≥ 0.5** | **Binary nucleus mask generation** | Converts the NP probability map into a binary nucleus mask |
| Instance IoU **> 0.5** | **Instance matching / evaluation** | Determines whether a predicted nucleus matches a GT nucleus |

For **instance type F1**, instances are first matched by IoU **without
considering their types**. The types of matched instances are then compared.

```mermaid
flowchart LR
    A["GT: class 4<br/>Prediction: class 3"] --> B["IoU = 0.70"]
    B --> C["Instance match accepted"]
    C --> D["Detection: correct"]
    C --> E["Type: incorrect<br/>FN for class 4<br/>FP for class 3"]
```

Unmatched GT instances count as missed nuclei(FN), while unmatched predictions count as additional detections(FP). For class-level PQ, matching is performed seperately within each class. 

#### 4. evaluation Metrics

| Metric | Meaning |
|---|---|
| **IoU — Intersection over Union** | Overlap between a GT and predicted nucleus: `intersection / union` |
| **DQ — Detection Quality** | Measures correct detections, missed nuclei, and additional detections: `2TP / (2TP + FP + FN)` |
| **SQ — Segmentation Quality** | Mean IoU of matched nuclei, measuring how well their shapes and boundaries agree |
| **PQ — Panoptic Quality** | Combines detection and segmentation quality: `DQ × SQ` |
| **bPQ — Binary PQ** | Evaluates nucleus detection and segmentation without considering types |
| **mPQ — Multi-class PQ** | Aggregates class-specific PQ to evaluate detection, segmentation, and nucleus typing |
| **Instance type macro F1** | Mean F1 across classes 1–5, accounting for missed nuclei, additional detections, and incorrect types |

For this project, mPQ is aggregated in three stages:

1. Average class-specific PQ over GT-present classes within each patch.
2. Average patch scores within each tissue.
3. Average tissue scores, giving each tissue equal weight.

Additional detections are still counted in instance type F1 and the
confusion matrix.

#### 5. Evaluation Protocol

- Evaluate the **central 164 * 164 region**.
- Retain instances truncated by the crop boundary.
- Select the final model using validation **mPQ**, supported by class-level PQ and instance type F1.
- Evaluate the selected model on the held-out test set, without using test results for model selection.

#### Validation Comparison and Model Selection

Exp 11 epoch 65 and Exp 9 epoch 100 were evaluated on all **2,523 validation patched from Fold 2**.

| Metric | Exp 9 — Epoch 100 | Exp 11 — Epoch 65 |
|---|---:|---:|
| bPQ | **0.638621** | 0.636131 |
| mPQ | 0.469039 | **0.469903** |
| Instance type macro F1 | **0.568883** | 0.566741 |

**Exp 11 epoch 65 was selected** because it achieved the higher validation mPQ, the predefined primary selection metric.

The mPQ difference was small (**0.000864**), while Exp 9 performed slightly better on bPQ and instance type macro F1. This supports the selection under the chosen criterion, but does not establish meaningful overall superiority of Exp 11.

### Final Held-out Test Results
- **2,722 test patches from Fold 3**
- **Exp 11 epoch 65** checkpoint

| Metric | Validation — Fold 2 | Test — Fold 3 |
|---|---:|---:|
| bPQ | 0.636131 | 0.650501 |
| mPQ | 0.469903 | 0.476063 |
| Instance type macro F1 | 0.566741 | 0.558198 |

#### Test Results

| Class | Class PQ | Instance precision | Instance recall | Instance F1 |
|---|---:|---:|---:|---:|
| 1 | 0.5499 | 0.7112 | 0.6560 | 0.6825 |
| 2 | 0.4157 | 0.7026 | 0.5779 | 0.6342 |
| 3 | 0.4009 | 0.5867 | 0.5067 | 0.5438 |
| 4 | 0.0869 | 0.4645 | 0.1889 | 0.2686 |
| 5 | 0.5059 | 0.7050 | 0.6239 | 0.6620 |


| Tissue | Test mPQ |
|---|---:|
| Adrenal gland | 0.5045 |
| Bile-duct | 0.4454 |
| Bladder | 0.5519 |
| Breast | 0.5044 |
| Cervix | 0.4742 |
| Colon | 0.4481 |
| Esophagus | 0.5432 |
| HeadNeck | 0.4653 |
| Kidney | 0.4253 |
| Liver | 0.4793 |
| Lung | 0.4084 |
| Ovarian | 0.5411 |
| Pancreatic | 0.4687 |
| Prostate | **0.5711 — Highest** |
| Skin | **0.3853 — Lowest** |
| Stomach | 0.4563 |
| Testis | 0.4791 |
| Thyroid | 0.4178 |
| Uterus | 0.4757 |

<img src="outputs/instance_evaluation/exp11_epoch65_test_tissue_gallery_neon/tissue_top3_instance_overlays_5x4.png" width="100%"/>

#### Quantitative HV Prediction Performance

Exp 11 epoch 65 was evaluated on all 2,722 Fold 3 test patches using the central 164 × 164 region.

| Metric | Test result |
|---|---:|
| HV MSE — all pixels | 0.018069 |
| HV MSE — GT nucleus pixels | 0.055920 |
| HV MSGE — GT-present patch mean | 0.222217 |
| H MAE — GT nucleus pixels | 0.157354 |
| V MAE — GT nucleus pixels | 0.157313 |

Lower is better. MSE/MAE are pixel-weighted; MSGE is averaged over 2,548 GT-foreground-present patches.  

H and V had similar overall MAE within nucleus regions: 0.157354 for H and 0.157313 for V. Colon had the highest foreground HV MSE (0.0729) and MSGE (0.2888). Bladder had the lowest foreground HV MSE (0.0366),
while Adrenal gland had the lowest MSGE (0.1708).

<img src="outputs/hv_evaluation/exp11_epoch65_fold3_bladder_figure/Bladder_p0852_hv_median_2x3.png" />

<img src="outputs/instance_evaluation/exp11_epoch65_test_np_hv_gt_2x3/Adrenal_gland_p1434_np_hv.png"/>

#### Observations and Limitations

- Overall test bPQ and mPQ were close to validation results, with slightly lower instance type macro F1.
- **Class 4 remained the main weakness**, particularly in recall. Of 450 GT class 4 instances, 85 (18.9%) were correctly detected and typed.
  - Limited training diversity may have contributed to this result: only 47 of 2,656 training patches contained class 4.

    <img src="outputs/figures/exp11_epoch65_fold3_instance_confusion_no_highlight.png" />

- **Unmatched instances occured across all classes.**
  The unmatched rated were 25.8%, 22.9%, 31.8%, **55.3%**, and 24.1% for classes 1-5, respectively. In total, 8,555 of 31,604 GT instances (27.1%) were unmatched: either no predicted instance overlapped the GT nucleus (No Detection), or the overlap was insufficient to satisfy the IoU > 0.5 matching criterion.

  - Diagnostics and visual inspection suggested several contributing factors:
    - **Missing NP foreground:** 1,713 unmatched instance (20.0%) had no overlap with the raw NP foreground mask. (No pixels within the GT nucleus - NP ≥ 0.5 were predicted as foreground)
    - **Insufficient overlap for matching:** 951 unmatched instances(11.1%) had a maximum IoU between 0.4 and 0.5, falling short of the strict matching criterion.
    - **Low-overlap predictions:** The remaining 2,456 unmatched instances
    (28.7%) overlapped with final predictions
    - **Loss of predicted regions during post-processing and instance-seperation errors:** 
      - 3,435 unmatched instances (40.2%) overlapped with the NP foreground mask (NP ≥ 0.5) before post-processing, but none of the pixels within their GT regions belonged to a final predicted instance after post-processing (maximum instance IoU = 0)
      - Visual inspection also identified failures to seperate touching nuclei and difficulties with nuclei truncated at crop boundaries. The exact contributions of HV predictions and individual post-processing steps 

      </br>

      <div>
        <img src="outputs/instance_evaluation/exp11_epoch65_test_class_previews15/class5/2026-10-03 194138.png" height="120" />
        <img src="outputs/instance_evaluation/exp11_epoch65_test_class_previews15/class4/Stomach_p2431.png" height="140" />
      </div>

- **Confusion between nucleus types:** Excluding unmatched instances,
  the largest bidirectional misclassification counts occurred between
  classes 1 and 3 (1,317 instances), followed by classes 2 and 3
  (1,093 instances). Class 4 was most frequently misclassified as
  class 1 (50 instances) or class 3 (42 instances). These counts
  should be interpreted alongside class frequencies.

  <img src="outputs/instance_evaluation/exp11_epoch65_test_class_previews15/class1/Colon_p0811.png" >
  <img src="outputs/instance_evaluation/exp11_epoch65_test_class_previews15/class4/Lung_p0932.png" />

- Performance varied across tissues: test mPQ ranged from **0.3853 for Skin** to **0.5711 for Prostate**.
  - **Tissue-specific limitations:** Skin had the lowest test mPQ
  (0.3853), despite having no GT class 4 instances. Within Skin,
  class 3 had the lowest class-specific mean PQ (0.2192) and was
  present in 19 patches. This suggests that the pipeline’s
  limitations extend beyond class 4 and vary across tissues
  and nucleus types.

    <img src="outputs/instance_evaluation/exp11_epoch65_test_nonempty_previews/Skin/Skin_p1019.png">
- Some additional detections appeared visually consistent with nuclei, but possible annotation omissions were not indepently verified. Quantitive evaluation therefore remained based on the supplied GT.

  <img src="outputs/instance_evaluation/exp11_epoch65_test_overlays_314/fold3_p0314_overlays.png" width="100%"/>
  <img src="outputs/instance_evaluation/exp11_epoch65_test_overlays_100_2380_1012/fold3_p1012_overlays.png" width="100%"/>


### Project Outcome

The project completed an end-to-end pipeline from PanNuke target preparation and HoVer-Net training to nucleus instance seperation, type assignment, and held-out evaluation.

The final model achieved **bPQ 0.6505, mPQ 0.4761, and instance type maacro F1 0.5582** on Fold 3 under the fixed central-crop evaluation protocol.

### Future Work
- **Compare encoder and decoder architectures:** Evaluate alternative encoder-decoder designs to improve feature extracion, nucleus segmentation, and type classification. 

- **Improve rare-class representation:** Collect more diverse examples of underrepresented classes, particularly class 4, and evaluate strategies for addressing class imblance, including class-aware smapling, class-weighted losses, and copy-paste augmentation of underrepersented-class instance.

- **Exploring pretrained decoder weights:** Compare training decoders from scratch with fine-tuning compatible pretrained HoVer-Net checkpoints.

- **Expand augmentation:** Evaluate additional stain and appearance veriations.

- **Investigate and improve post-processing:** Examine where predicted regions disappear during marker generation and watershed processing. Improve handling of touching nuclei, small instances, and nuclei truncated at crop boundaries.

- **Evaluate robustness:** Access performance across additional data splits, random seeds, and external datasets with different staining and scanning conditions.

## Third-party code modifications
### HoVer-Net: scikit-image compatibility

- **Repository:** https://github.com/vqdang/hover_net
- **Base commit:** `67e2ce5e3f1a64a2ece77ad1c24233653a9e0901`
- **Modified file:** `third_party/hover_net/models/hovernet/targets.py`
- **Change:** Replaced `min_size=30` with `max_size=29` in `remove_small_objects`.
- **Reason:** scikit-image deprecated `min_size` in version 0.26. The replacement parameter, `max_size`, includes the threshold value.
- **Intended behavior:** Preserve the original threshold by excluding instances with fewer than 30 pixels from HV target generation.

### Set Up the Official HoVer-Net Code

```bash
git clone https://github.com/vqdang/hover_net.git third_party/hover_net
git -C third_party/hover_net checkout "$(cat third_party/hover_net_revision.txt)"
git -C third_party/hover_net apply ../hover_net_compatibility.patch
```

The upstream revision and local compatibility changes are recorded in
`third_party/hover_net_revision.txt` and
`third_party/hover_net_compatibility.patch`.

### References
[panNuke dataset](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/)  
[HoVer-net GitHub](https://github.com/vqdang/hover_net)  
[Official HoVer-Net implementation](https://github.com/vqdang/hover_net/blob/67e2ce5e3f1a64a2ece77ad1c24233653a9e0901/models/hovernet/post_proc.py)
#### Model Papers
[Hover-Net: Simultaneous segmentation and classification of nuclei in multi-tissue histology images](https://www.sciencedirect.com/science/article/abs/pii/S1361841519301045?via%3Dihub)
