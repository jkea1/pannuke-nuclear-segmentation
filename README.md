### Project Goal
Develop a **HoVer-Net-based model** for **nuclei instance segmentation and classification** on the PanNuke dataset. The model aims to detect individual nuclei, separate touching nuclei, and classify each nucleus into its corresponding cell type.

- Background
  - There are 3 types of Segmentation
  - segmentation is kind of prediction at the pixel level.  

  <img src="outputs/figures/3_types_seg.png" />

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
PanNuke dataset -> change dataset to fit for Hovernet's 3 decoder branches 

NP and HV maps 은 official HoVer-Net function 사용하고,
instance and type map은 내가 만들고 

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

  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_training_curves.png" />
  <img src="outputs/figures/01_hovernet_baseline_50ep_lr1e-4_bs8_seed42_branch_loss_curves.png" />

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
- NP identified 66.92% of ground-truth class 4 pixels as nuclei and missed 33.08%. However, TP assigned none to  class 4: even among pixels recognized as nuclei by NP, all were classified as background or another nucleus type. The failure therefore involves both missed nucleus pixels(as shown in the NP predictions) and incorrect nucleus-type classification.

**[ ] Future Experiment Idea: NP-Guided Type Prediction**

Explore whether providing NP foreground probabilities or features to
the TP branch improves nucleus-type classification and reduces
NP–TP disagreement.

This idea is deferred until class-imbalance interventions and the
existing instance post-processing pipeline have been evaluated.

**Next checks: Class-Imbalance Interventions**

- [ ] **Oversample** training patches containing class 4 while retaining
      patches from other classes.
- [ ] **Add augmentation** in a separate experiment to assess its
      additional effect. Keep image and target transformations aligned,
      including HV directions.

### Exp 3 - oversampling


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
[HoVer-net](https://github.com/vqdang/hover_net)  

#### Model Papers
[Hover-net](https://www.sciencedirect.com/science/article/abs/pii/S1361841519301045?via%3Dihub)