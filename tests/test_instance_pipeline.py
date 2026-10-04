import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pannuke_nuclear.instance_metrics import evaluate_patch, pq_statistics, summarize
from pannuke_nuclear.instance_postprocessing import assign_instance_types, postprocess
compare = runpy.run_path(str(ROOT / "scripts/compare_instance_evaluations.py"))["comparison_rows"]


class InstanceMetricsTests(unittest.TestCase):
    def test_perfect_noncontiguous_ids_without_background(self):
        a = np.array([[7, 7], [42, 42]])
        b = np.array([[3, 3], [9, 9]])
        r = pq_statistics(a, b)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 0))
        self.assertAlmostEqual(r["pq"], 1, places=6)

    def test_exact_half_iou_and_merged_instances_do_not_match(self):
        a = np.array([[1, 1], [2, 2]])
        b = np.ones((2, 2), dtype=int)
        r = pq_statistics(a, b)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (0, 1, 2))
        self.assertEqual(r["pq"], 0)

    def test_empty_and_missed(self):
        z = np.zeros((3, 3), dtype=int)
        a = z.copy()
        a[1, 1] = 8
        self.assertIsNone(pq_statistics(z, a)["pq"])
        self.assertEqual(pq_statistics(z, a)["fp"], 1)
        self.assertEqual(pq_statistics(a, z)["pq"], 0)
        self.assertEqual(pq_statistics(z, z)["tp"], 0)

    def test_wrong_type_keeps_binary_match_but_penalizes_class(self):
        inst = np.array([[0, 1], [0, 1]])
        binary, classes, cm = evaluate_patch(inst, inst * 4, inst, inst)
        self.assertEqual(binary["tp"], 1)
        self.assertEqual(cm[4, 1], 1)
        self.assertEqual(classes[3]["pq"], 0)
        self.assertIsNone(classes[0]["pq"])
        self.assertEqual(classes[0]["fp"], 1)

    def test_unmatched_instances_enter_confusion(self):
        a = np.array([[1, 0, 0]])
        b = np.array([[0, 0, 3]])
        _, _, cm = evaluate_patch(a, a * 4, b, (b > 0).astype(int) * 2)
        self.assertEqual(cm[4, 0], 1)
        self.assertEqual(cm[0, 2], 1)

    def test_inconsistent_type_per_instance_is_rejected(self):
        a = np.ones((1, 2), dtype=int)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            evaluate_patch(a, np.array([[1, 4]]), a, a)

    def test_tissue_equal_weight_and_absent_gt_false_positives(self):
        rows = [{"tissue": "A", "pq": 1., "mPQ": 1.},
                {"tissue": "A", "pq": 1., "mPQ": 1.},
                {"tissue": "B", "pq": 0., "mPQ": 0.}]
        cm = np.zeros((6, 6), dtype=int)
        cm[4, 4] = 1
        cm[0, 4] = 1
        totals, _, per_class = summarize(rows, [{"class_id": 4, "pq": 1.}, {"class_id": 4, "pq": None}], cm)
        self.assertEqual(totals["mPQ"], .5)  # not patch average 2/3
        self.assertEqual(per_class[3]["precision"], .5)
        self.assertEqual(per_class[3]["PQ_present_GT_patch_mean"], 1.)


class TypeAssignmentTests(unittest.TestCase):
    def test_np_instance_survives_all_background_tp(self):
        inst = np.array([[0, 3], [0, 3]])
        probs = np.zeros((2, 2, 6), dtype=float)
        probs[..., 0], probs[..., 4] = .9, .1
        types, rows = assign_instance_types(inst, probs)
        np.testing.assert_array_equal(types, (inst > 0) * 4)
        self.assertTrue(rows[0]["all_pixel_types_background"])

    def test_probability_mean_is_not_pixel_majority(self):
        inst = np.ones((1, 3), dtype=int)
        probs = np.zeros((1, 3, 6))
        probs[0, :2, 1], probs[0, :2, 4] = .51, .49
        probs[0, 2, 4] = 1.
        types, _ = assign_instance_types(inst, probs)
        self.assertTrue((types == 4).all())

    def test_official_processor_receives_np_hv_only(self):
        prob = np.full((2, 2), .8)
        hv = np.zeros((2, 2, 2))
        types = np.zeros((2, 2, 6))
        types[..., 2] = 1
        def fake(packed, nr_types, return_centroids):
            self.assertEqual(packed.shape, (2, 2, 3))
            self.assertIsNone(nr_types)
            np.testing.assert_allclose(packed[..., 0], prob)
            return np.array([[0, 1], [0, 1]]), None
        _, typed, _ = postprocess(prob, hv, types, fake)
        self.assertEqual(typed[0, 1], 2)

    def test_empty_prediction(self):
        p = np.zeros((2, 2, 6))
        p[..., 0] = 1
        result, objects = assign_instance_types(np.zeros((2, 2), dtype=int), p)
        self.assertEqual(objects, [])
        self.assertFalse(result.any())

    def test_comparison_rejects_partial_or_different_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.json" for i in range(2)]
            doc = {"status": "complete", "partial": False, "protocol": {"precision": "fp32"},
                   "patches": 2, "tissues": ["A"], "torch_version": "test", "checkpoint": "x.pt",
                   "epoch": 1, "metrics": {"mPQ": .3, "bPQ": .5, "instance_type_macro_f1": .4}}
            for path in paths:
                path.write_text(json.dumps(doc))
            self.assertEqual(len(compare(paths)), 2)
            doc["partial"] = True
            paths[1].write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "FULL"):
                compare(paths)
            doc["partial"] = False
            doc["protocol"] = {"precision": "amp"}
            paths[1].write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, "settings"):
                compare(paths)


if __name__ == "__main__":
    unittest.main()
