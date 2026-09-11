### Project Goal
Develop a **HoVer-Net-based model** for **nuclei instance segmentation and classification** on the PanNuke dataset. The model aims to detect individual nuclei, separate touching nuclei, and classify each nucleus into its corresponding cell type.

```mermaid
flowchart TD
    A["Original PanNuke Annotation"]

    A --> NP["NP Map<br/>(Nuclear Pixel)"]
    A --> HV["HV Maps<br/>(Horizontal & Vertical)"]
    A --> NC["NC Map<br/>(Nuclear Classification)"]

    NP --> NPQ["Where are nuclei?"]
    HV --> HVQ["Assign each nuclear pixel<br/>to an individual nucleus (instance)"]
    NC --> NCQ["What type is each nucleus?"]

    NPQ --> MODEL["HoVer-Net"]
    HVQ --> MODEL
    NCQ --> MODEL

    MODEL --> PRED["NP + HV + NC Predictions"]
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
    B --> NC["NC Head"]

    NP --> NPP["NP Prediction"]
    HV --> HVP["HV Prediction"]
    NC --> NCP["NC Prediction"]

    NPP --> NPL["NP Loss"]
    HVP --> HVL["HV Loss"]
    NCP --> NCL["NC Loss"]

    NPL --> TOTAL["Total Loss"]
    HVL --> TOTAL
    NCL --> TOTAL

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


#### Instance Labels in the First 256×256 Mask Patch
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

e.g. mask1 - Channel1  
```text
0   0   0   0   31  31   0

0   0   0   0   31  31   0

0  19  19   0    0  31   0

0  19  19   0    0   0   0
```

<img src="outputs/figures/sample_mask_6ch.png" />

### Background
#### 3 types of Segmentation
* segmentation is kind of prediction at the pixel level.  

<img src="outputs/figures/3_types_seg.png" />