import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOVERNET_ROOT = PROJECT_ROOT / "third_party" / "hover_net"

if not HOVERNET_ROOT.is_dir():
    raise FileNotFoundError(
        f"Official HoVer-Net repository not found: {HOVERNET_ROOT}"
    )

if str(HOVERNET_ROOT) not in sys.path:
    sys.path.insert(0, str(HOVERNET_ROOT))

from models.hovernet.targets import gen_targets

def build_hovernet_targets(mask):
    """Build targets for official HoVer-Net fast mode.

    Input:
        PanNuke mask with shape (256, 256, 6).

    Returns:
        np_map:       (164, 164), uint8
        hv_map:       (164, 164, 2), float32
        tp_map:       (164, 164), int32
        instance_map: (164, 164), int32
    """

    if mask.shape != (256, 256, 6):
        raise ValueError(
            f"Expected mask shape (256, 256, 6), got {mask.shape}."
        )

    # Assign unique instance IDs and class labels without overwriting pixels.
    instance_map = np.zeros(mask.shape[:2], dtype=np.int32)
    tp_map = np.zeros(mask.shape[:2], dtype=np.int32)

    next_instance_id = 1

    for channel in range(5):
        channel_mask = mask[..., channel]
        instance_ids = np.unique(channel_mask)
        instance_ids = instance_ids[instance_ids > 0]

        for instance_id in instance_ids:
            nucleus_pixels = channel_mask == instance_id
            available_pixels = nucleus_pixels & (instance_map == 0)

            if np.any(available_pixels):
                instance_map[available_pixels] = next_instance_id
                tp_map[available_pixels] = channel + 1
                next_instance_id += 1

    # Generate NP and HV maps using the official HoVer-Net function.
    # Compute HV before cropping both maps to the central 164×164 region.
    output_shape = (164, 164)
    official_targets = gen_targets(
        instance_map,
        crop_shape=output_shape,
    )

    # HV: normalized offsets from each retained instance's center.
    
    np_map = official_targets["np_map"].astype(np.uint8)
    hv_map = official_targets["hv_map"].astype(np.float32)

    # Crop NC and instance maps to the same central region.
    start_y = (mask.shape[0] - output_shape[0]) // 2
    start_x = (mask.shape[1] - output_shape[1]) // 2

    end_y = start_y + output_shape[0]
    end_x = start_x + output_shape[1]

    tp_map = tp_map[start_y:end_y, start_x:end_x].copy()
    instance_map = instance_map[start_y:end_y, start_x:end_x].copy()

    return np_map, hv_map, tp_map, instance_map