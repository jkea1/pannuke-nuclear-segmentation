"""
HoVer-Net losses:
NP: Cross-entropy + Dice — nucleus/background classification and overlap.
TP: Cross-entropy + Dice — nucleus-type classification and per-class overlap.
HV: MSE + MSGE — H/V offset errors and spatial gradient errors.

Cross-entropy implementation is selected through the config:
- official_probability: original probability-based CE with clamping.
- logits: PyTorch cross-entropy applied directly to logits.
Dice uses softmax probabilities in both modes.
All six loss terms have equal weight.
"""
import sys
import math
from pathlib import Path

import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[2]
HOVERNET_ROOT = PROJECT_ROOT / "third_party" / "hover_net"
if not HOVERNET_ROOT.is_dir():
    raise FileNotFoundError(f"Official HoVer-Net repository not found: {HOVERNET_ROOT}")
if str(HOVERNET_ROOT) not in sys.path:
    sys.path.insert(0, str(HOVERNET_ROOT))

from models.hovernet.utils import dice_loss, mse_loss, msge_loss, xentropy_loss


# Set once in the training/evaluation entry point. Legacy scripts keep
# their original behavior unless they explicitly select logits CE.
_CE_IMPLEMENTATION = "official_probability"
_TP_CLASS_WEIGHTS = None


def configure_loss(ce_implementation="official_probability", tp_class_weights=None):
    """Select CE for this process; Dice and HV losses remain unchanged."""
    if ce_implementation not in ("official_probability", "logits"):
        raise ValueError(f"Unsupported CE implementation: {ce_implementation}")
    weights = None
    if tp_class_weights is not None:
        weights = tuple(float(w) for w in tp_class_weights)
        if len(weights) != 6 or any(not math.isfinite(w) or w <= 0 for w in weights):
            raise ValueError("tp_class_weights must contain 6 positive finite values.")
        if ce_implementation != "logits":
            raise ValueError("TP class weights require logits CE.")
    global _CE_IMPLEMENTATION, _TP_CLASS_WEIGHTS
    _CE_IMPLEMENTATION = ce_implementation
    _TP_CLASS_WEIGHTS = weights


def compute_hovernet_loss(predictions, targets):
    """Return the equally weighted sum and six named loss components."""
    logits_np = predictions["np"].float()
    logits_tp = predictions["tp"].float()
    labels_np = targets["np"].long()
    labels_tp = targets["tp"].long()

    # Official Dice functions expect NHWC probabilities and one-hot GT.
    pred_np = F.softmax(logits_np.permute(0, 2, 3, 1).contiguous(), dim=-1)
    pred_tp = F.softmax(logits_tp.permute(0, 2, 3, 1).contiguous(), dim=-1)
    true_np = F.one_hot(labels_np, num_classes=2).float()
    true_tp = F.one_hot(labels_tp, num_classes=6).float()

    if _CE_IMPLEMENTATION == "logits":
        # Equivalent unweighted mean CE, without CUDA NLLLoss2d's
        # unsupported deterministic reduction. No probability clamp.
        np_ce = logits_cross_entropy(logits_np, labels_np)
        tp_ce = logits_cross_entropy(logits_tp, labels_tp, _TP_CLASS_WEIGHTS)
    else:
        np_ce = xentropy_loss(true_np, pred_np)
        tp_ce = xentropy_loss(true_tp, pred_tp)

    pred_hv = predictions["hv"].float().permute(0, 2, 3, 1).contiguous()
    true_hv = targets["hv"].float().permute(0, 2, 3, 1).contiguous()
    loss_terms = {
        "np_ce_loss": np_ce,
        "np_dice_loss": dice_loss(true_np, pred_np),
        "tp_ce_loss": tp_ce,
        "tp_dice_loss": dice_loss(true_tp, pred_tp),
        "hv_mse_loss": mse_loss(true_hv, pred_hv),
        "hv_msge_loss": msge_loss(true_hv, pred_hv, true_np[..., 1]),
    }
    return sum(loss_terms.values()), loss_terms


def logits_cross_entropy(logits, labels, class_weights=None):
    """Mean logits CE; weighted mean divides by sum of GT pixel weights."""
    log_probabilities = F.log_softmax(logits.float(), dim=1)
    true_log_probabilities = log_probabilities.gather(
        dim=1, index=labels.long().unsqueeze(1)
    )
    pixel_loss = -true_log_probabilities.squeeze(1)
    if class_weights is None:
        return pixel_loss.mean()
    weights = logits.new_tensor(class_weights, dtype=log_probabilities.dtype)
    pixel_weights = weights[labels.long()]
    return (pixel_loss * pixel_weights).sum() / pixel_weights.sum()
