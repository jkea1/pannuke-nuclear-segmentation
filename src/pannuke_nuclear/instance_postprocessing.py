"""Official NP/HV watershed, followed by explicit foreground-only typing."""
from pathlib import Path
import sys
import warnings

import numpy as np

TYPE_POLICY = "mean_probability_foreground_1_to_5"


def assign_instance_types(instances, probabilities):
    """Pool original six-class probabilities; select the best foreground class.

    No per-pixel foreground renormalization. Even if all pixel argmax labels
    are background, the NP/HV instance is retained and assigned a type 1..5.
    Record such cases rather than interpreting them as certain detections.
    """
    if probabilities.shape != (*instances.shape, 6):
        raise ValueError("Expected HxWx6 TP probabilities aligned with instances")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("Invalid TP probabilities")
    if not np.allclose(probabilities.sum(-1), 1, atol=1e-4):
        raise ValueError("TP probabilities must sum to one")
    type_map = np.zeros(instances.shape, dtype=np.int32)
    rows = []
    pixel_types = probabilities.argmax(-1)
    for identity in np.unique(instances):
        if identity == 0:
            continue
        region = instances == identity
        mean = probabilities[region].mean(0)
        label = int(mean[1:].argmax()) + 1
        type_map[region] = label
        y, x = np.nonzero(region)
        rows.append({"instance_id": int(identity), "type_id": label,
                     "area": int(region.sum()), "centroid_x": float(x.mean()),
                     "centroid_y": float(y.mean()),
                     "touches_border": bool(region[0].any() or region[-1].any() or
                                            region[:, 0].any() or region[:, -1].any()),
                     "all_pixel_types_background": bool((pixel_types[region] == 0).all()),
                     "mean_background_probability": float(mean[0]),
                     "mean_assigned_type_probability": float(mean[label])})
    return type_map, rows


def load_official_processor():
    root = Path(__file__).resolve().parents[2] / "third_party" / "hover_net"
    if not root.is_dir():
        raise FileNotFoundError(f"Official HoVer-Net checkout missing: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    # This upstream module overwrites warnings.warn on import; restore it.
    original_warn = warnings.warn
    try:
        from models.hovernet.post_proc import process
    finally:
        warnings.warn = original_warn
    return process


def postprocess(np_probability, hv, tp_probabilities, processor=None):
    if np_probability.ndim != 2 or hv.shape != (*np_probability.shape, 2):
        raise ValueError("Expected NP HxW and HV HxWx2")
    if not np.isfinite(np_probability).all() or not np.isfinite(hv).all():
        raise ValueError("Non-finite NP/HV predictions")
    if ((np_probability < 0) | (np_probability > 1)).any():
        raise ValueError("NP input must be a probability, not logits")
    processor = processor or load_official_processor()
    packed = np.concatenate([np_probability[..., None], hv], axis=-1).astype(np.float32)
    # No TP input here: separation depends exclusively on NP and HV.
    instances, _ = processor(packed, nr_types=None, return_centroids=False)
    instances = np.asarray(instances, dtype=np.int32)
    if instances.shape != np_probability.shape or (instances < 0).any():
        raise ValueError("Invalid official instance output")
    type_map, rows = assign_instance_types(instances, tp_probabilities)
    return instances, type_map, rows
