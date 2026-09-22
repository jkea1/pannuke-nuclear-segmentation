
import sys
from pathlib import Path

import torch.nn.functional as F

# HoVer-Net losses:
# NP: Cross-entropy + Dice — nucleus/background classification and region overlap.
# TP: Cross-entropy + Dice — nucleus-type classification and per-class region overlap.
# HV: MSE + MSGE — errors in H/V offsets and their spatial gradients.

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOVERNET_ROOT = PROJECT_ROOT / "third_party" / "hover_net"

if not HOVERNET_ROOT.is_dir():
    raise FileNotFoundError(
        f"Official HoVer-Net repository not found: {HOVERNET_ROOT}"
    )

if str(HOVERNET_ROOT) not in sys.path:
    sys.path.insert(0, str(HOVERNET_ROOT))

from models.hovernet.utils import (
    dice_loss,
    mse_loss,
    msge_loss,
    xentropy_loss,
)

def compute_hovernet_loss(predictions, targets):
    """Compute official HoVer-Net losses for a CUDA batch.

    predictions:
        np: (B, 2, H, W), logits
        tp: (B, 6, H, W), logits
        hv: (B, 2, H, W), predicted offsets

    targets:
        np: (B, H, W), class IDs
        tp : (B, H, W), class IDs
        hv: (B, 2, H, W), target offsets

    Returns:
        total_loss: scalar tensor for backpropagation
        loss_terms: dictionary of individual loss tensors
    """
    # Official loss functions expect channels last: B, H, W, C.
    pred_np = predictions["np"].float().permute(0, 2, 3, 1).contiguous()
    pred_tp = predictions["tp"].float().permute(0, 2, 3, 1).contiguous()
    pred_hv = predictions["hv"].float().permute(0, 2, 3, 1).contiguous()

    # Convert classification scores into probabilities.
    pred_np = F.softmax(pred_np, dim=-1)
    pred_tp = F.softmax(pred_tp, dim=-1)

    # Convert class IDs into one-hot targets.
    true_np = F.one_hot(targets["np"].long(), num_classes=2).float()
    true_tp = F.one_hot(targets["tp"].long(), num_classes=6).float()

    true_hv = targets["hv"].float().permute(0, 2, 3, 1).contiguous()

    # The foreground channel identifies nucleus pixels.
    nucleus_pixels = true_np[..., 1]

    loss_terms = {
        "np_ce_loss": xentropy_loss(true_np, pred_np),
        "np_dice_loss": dice_loss(true_np, pred_np),
        "tp_ce_loss": xentropy_loss(true_tp, pred_tp),
        "tp_dice_loss": dice_loss(true_tp, pred_tp),
        "hv_mse_loss": mse_loss(true_hv, pred_hv),
        "hv_msge_loss": msge_loss(true_hv, pred_hv, nucleus_pixels),
    }

    # All six terms have weight 1 in the official default configuration.
    total_loss = sum(loss_terms.values())

    return total_loss, loss_terms