"""IoU>0.5 instance matching and explicit PanNuke-style aggregation.

Metrics apply to the evaluated crop, including truncated border instances.
Official reference: TissueImageAnalytics/PanNuke-metrics run.py and utils.py.
The equations are implemented independently, including robust empty handling.
"""
import numpy as np


def match_instances(true, pred):
    if true.shape != pred.shape or true.ndim != 2:
        raise ValueError("Expected aligned 2D instance maps")
    for a in (true, pred):
        if not np.issubdtype(a.dtype, np.integer) or (a < 0).any():
            raise ValueError("Instance maps must contain nonnegative integer IDs")
    true_ids, ti = np.unique(true, return_inverse=True)
    pred_ids, pi = np.unique(pred, return_inverse=True)
    intersections = np.bincount(ti.ravel() * len(pred_ids) + pi.ravel(),
                                minlength=len(true_ids) * len(pred_ids)).reshape(len(true_ids), len(pred_ids))
    union = intersections.sum(1)[:, None] + intersections.sum(0)[None, :] - intersections
    iou = np.divide(intersections, union, out=np.zeros(union.shape, dtype=float), where=union > 0)
    valid = (true_ids[:, None] > 0) & (pred_ids[None, :] > 0)
    a, b = np.nonzero((iou > 0.5) & valid)
    # For disjoint instance maps and strict IoU > 0.5 matches are unique.
    if len(set(a)) != len(a) or len(set(b)) != len(b):
        raise ValueError("Instance matching was not one-to-one")
    pairs = [(int(true_ids[x]), int(pred_ids[y]), float(iou[x, y])) for x, y in zip(a, b)]
    return pairs, [int(x) for x in true_ids if x > 0], [int(x) for x in pred_ids if x > 0]


def pq_statistics(true, pred):
    pairs, tids, pids = match_instances(true, pred)
    tp, fp, fn = len(pairs), len(pids) - len(pairs), len(tids) - len(pairs)
    denominator = tp + 0.5 * fp + 0.5 * fn
    dq = tp / denominator if denominator else 0.0
    # Epsilon matches the reference implementation's SQ convention.
    sq = sum(p[2] for p in pairs) / (tp + 1e-6)
    return {"gt_instances": len(tids), "pred_instances": len(pids),
            "tp": tp, "fp": fp, "fn": fn, "dq": dq, "sq": sq,
            "pq": dq * sq if tids else None}


def instance_labels(instances, types):
    if types.shape != instances.shape or not np.issubdtype(types.dtype, np.integer):
        raise ValueError("Invalid instance/type target shapes or dtype")
    if ((types < 0) | (types > 5)).any() or (types[instances == 0] != 0).any():
        raise ValueError("Type labels must be 0..5, with background outside instances")
    mapping = {}
    for identity in np.unique(instances):
        if identity == 0:
            continue
        labels = np.unique(types[instances == identity])
        if len(labels) != 1 or labels[0] == 0:
            raise ValueError(f"Instance {identity} must have exactly one foreground type")
        mapping[int(identity)] = int(labels[0])
    return mapping


def evaluate_patch(true_inst, true_type, pred_inst, pred_type):
    gt = instance_labels(true_inst, true_type)
    pr = instance_labels(pred_inst, pred_type)
    binary = pq_statistics(true_inst, pred_inst)
    classes = []
    for label in range(1, 6):
        a = np.where(true_type == label, true_inst, 0)
        b = np.where(pred_type == label, pred_inst, 0)
        classes.append({"class_id": label, **pq_statistics(a, b)})
    # Class-agnostic IoU matching, then type confusion. Index 0 is unmatched,
    # NOT an instance background class. No true-negative instances exist.
    pairs, tids, pids = match_instances(true_inst, pred_inst)
    confusion = np.zeros((6, 6), dtype=np.int64)
    matched_t, matched_p = set(), set()
    for t, p, _ in pairs:
        confusion[gt[t], pr[p]] += 1
        matched_t.add(t)
        matched_p.add(p)
    for t in set(tids) - matched_t:
        confusion[gt[t], 0] += 1
    for p in set(pids) - matched_p:
        confusion[0, pr[p]] += 1
    return binary, classes, confusion


def mean_present(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def summarize(patch_rows, class_rows, confusion):
    tissues = []
    for tissue in sorted({r["tissue"] for r in patch_rows}):
        subset = [r for r in patch_rows if r["tissue"] == tissue]
        tissues.append({"tissue": tissue, "patches": len(subset),
                        "bPQ": mean_present([r["pq"] for r in subset]),
                        "mPQ": mean_present([r["mPQ"] for r in subset])})
    classes = []
    for label in range(1, 6):
        support = int(confusion[label].sum())
        predicted = int(confusion[:, label].sum())
        correct = int(confusion[label, label])
        classes.append({"class_id": label,
                        "PQ_present_GT_patch_mean": mean_present([r["pq"] for r in class_rows if r["class_id"] == label]),
                        "gt_instances": support, "pred_instances": predicted,
                        "correctly_detected_and_typed": correct,
                        "precision": correct / predicted if predicted else 0.0,
                        "recall": correct / support if support else 0.0,
                        "f1": 2 * correct / (support + predicted) if support + predicted else 0.0})
    return {"bPQ": mean_present([r["bPQ"] for r in tissues]),
            "mPQ": mean_present([r["mPQ"] for r in tissues]),
            "instance_type_macro_f1": float(np.mean([r["f1"] for r in classes]))}, tissues, classes
