import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOVERNET_ROOT = PROJECT_ROOT / "third_party" / "hover_net"

if not HOVERNET_ROOT.is_dir():
    raise FileNotFoundError(
        f"Official HoVer-Net repository not found: {HOVERNET_ROOT}"
    )

if str(HOVERNET_ROOT) not in sys.path:
    sys.path.insert(0, str(HOVERNET_ROOT))

from models.hovernet.net_desc import HoVerNet

def build_hovernet(pretrained_path=None):
    """Build HoVer-Net fast with optional pretrained encoder weights."""
    # Five nucleus types plus background.
    model = HoVerNet(nr_types=6, mode="fast", freeze=False)

    if pretrained_path is None:
        return model

    checkpoint = torch.load(
        Path(pretrained_path),
        map_location="cpu",
        weights_only=True,
    )
    pretrained = checkpoint["desc"]
    model_state = model.state_dict()

    encoder_prefixes = ("conv0.", "d0.", "d1.", "d2.", "d3.")

    weights_to_load = {}
    missing = []
    mismatched = []

    for key, value in model_state.items():
        if not key.startswith(encoder_prefixes):
            continue

        # Older checkpoints may not contain this BatchNorm counter.
        if key.endswith("num_batches_tracked"):
            continue

        if key not in pretrained:
            missing.append(key)
        elif pretrained[key].shape != value.shape:
            mismatched.append(key)
        else:
            weights_to_load[key] = pretrained[key]

    if missing or mismatched:
        raise RuntimeError(
            "Pretrained encoder mismatch.\n"
            f"Missing entries: {missing}\n"
            f"Shape mismatches: {mismatched}"
        )

    # Load encoder weights; leave other layers newly initialized.
    model.load_state_dict(weights_to_load, strict=False)

    # print(f"Loaded {len(weights_to_load)} pretrained encoder entries.")

    return model