"""
AlgoPlay - Unit Tests for Decision Tree Step Engine, Animated Plots & Topic Quiz Bank
"""

import unittest
import numpy as np
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from algorithms.tree_step_engine import (
    compute_root_candidates,
    extract_tree_steps,
    predict_partial_tree,
    diagnose_tree_fit,
)
from visualization.tree_plots import (
    plot_root_candidate_splits,
    plot_animated_tree_and_partition,
    plot_tree_snapshot_at_step,
    plot_fit_diagnosis_curve,
)
from utils.quiz_bank import get_topic_names, get_topic_quiz


class TestTreeStepEngineAndPlots(unittest.TestCase):
    def setUp(self):
        self.X_cls, y_idx = make_moons(n_samples=80, noise=0.25, random_state=42)
        self.y_cls = np.array(["Class A" if v == 0 else "Class B" for v in y_idx])

        rng = np.random.default_rng(42)
        self.X_reg = np.linspace(-3, 3, 60).reshape(-1, 1)
        self.y_reg = (self.X_reg[:, 0] ** 2) + rng.normal(0, 0.3, size=60)

    def test_root_candidates_classification_and_regression(self):
        rc_cls = compute_root_candidates(self.X_cls, self.y_cls, ["F1", "F2"], mode="Classification", criterion="gini")
        self.assertIsNotNone(rc_cls["best_candidate"])
        self.assertGreater(rc_cls["best_candidate"]["Gain (Improvement)"], 0.0)

        rc_reg = compute_root_candidates(self.X_reg, self.y_reg, ["X"], mode="Regression", criterion="squared_error")
        self.assertIsNotNone(rc_reg["best_candidate"])
        self.assertGreater(rc_reg["best_candidate"]["Gain (Improvement)"], 0.0)

    def test_partial_tree_matches_full_model_at_final_step(self):
        clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(self.X_cls, self.y_cls)
        steps = extract_tree_steps(clf, self.X_cls, ["F1", "F2"], mode="Classification")
        all_splits = set(steps["split_order"])

        partial_indices = predict_partial_tree(clf, all_splits, self.X_cls, mode="Classification").astype(int)
        partial_labels = clf.classes_[partial_indices]
        np.testing.assert_array_equal(partial_labels, clf.predict(self.X_cls))

        reg = DecisionTreeRegressor(max_depth=3, random_state=42).fit(self.X_reg, self.y_reg)
        r_steps = extract_tree_steps(reg, self.X_reg, ["X"], mode="Regression")
        r_preds = predict_partial_tree(reg, set(r_steps["split_order"]), self.X_reg, mode="Regression")
        np.testing.assert_allclose(r_preds, reg.predict(self.X_reg), rtol=1e-5)

    def test_overfitting_and_underfitting_diagnostics(self):
        # Underfitting on complex moons at depth 1
        diag_under = diagnose_tree_fit(
            self.X_cls, self.y_cls, mode="Classification", criterion="gini",
            max_depth=1, min_samples_leaf=1, ccp_alpha=0.0,
        )
        self.assertEqual(diag_under["status"], "underfitting")

        # Noisy dataset with depth 7 + 1 sample leaf should trigger overfitting or high tiny_leaves
        rng = np.random.default_rng(7)
        X_noisy, y_noisy = make_moons(n_samples=60, noise=0.45, random_state=7)
        diag_over = diagnose_tree_fit(
            X_noisy, y_noisy, mode="Classification", criterion="gini",
            max_depth=7, min_samples_leaf=1, ccp_alpha=0.0,
        )
        self.assertEqual(diag_over["status"], "overfitting")
        self.assertLess(diag_over["recommended_params"]["max_depth"], 7)

    def test_animated_plots_build_cleanly(self):
        clf = DecisionTreeClassifier(max_depth=3, random_state=42).fit(self.X_cls, self.y_cls)
        steps = extract_tree_steps(clf, self.X_cls, ["F1", "F2"], mode="Classification")
        fig_anim = plot_animated_tree_and_partition(self.X_cls, self.y_cls, clf, steps, ["F1", "F2"], mode="Classification")
        self.assertEqual(len(fig_anim.frames), len(steps["split_order"]) + 1)

        fig_snap = plot_tree_snapshot_at_step(self.X_cls, self.y_cls, clf, steps, ["F1", "F2"], mode="Classification", step_idx=1)
        self.assertGreaterEqual(len(fig_snap.data), 6)

        reg = DecisionTreeRegressor(max_depth=2, random_state=42).fit(self.X_reg, self.y_reg)
        r_steps = extract_tree_steps(reg, self.X_reg, ["X"], mode="Regression")
        fig_reg_anim = plot_animated_tree_and_partition(self.X_reg, self.y_reg, reg, r_steps, ["X"], mode="Regression")
        self.assertEqual(len(fig_reg_anim.frames), len(r_steps["split_order"]) + 1)

        rc = compute_root_candidates(self.X_cls, self.y_cls, ["F1", "F2"])
        fig_bar = plot_root_candidate_splits(rc["candidates_df"], rc["metric_label"])
        self.assertEqual(len(fig_bar.data), 1)

        diag = diagnose_tree_fit(self.X_cls, self.y_cls, mode="Classification", max_depth=3)
        fig_curve = plot_fit_diagnosis_curve(diag["sweep_df"], 3, diag["metric_name"])
        self.assertGreaterEqual(len(fig_curve.data), 2)


class TestQuizBankIntegrity(unittest.TestCase):
    def test_all_topics_have_ten_valid_questions(self):
        topics = get_topic_names()
        self.assertGreaterEqual(len(topics), 6)

        seen_ids = set()
        for topic in topics:
            qdata = get_topic_quiz(topic)
            questions = qdata["questions"]
            self.assertEqual(len(questions), 10, f"Topic '{topic}' should have 10 questions")
            for q in questions:
                self.assertNotIn(q["id"], seen_ids, f"Duplicate question id: {q['id']}")
                seen_ids.add(q["id"])
                self.assertEqual(len(q["options"]), 4)
                self.assertEqual(len(q["wrong_reasons"]), 4)
                self.assertIn(q["correct_idx"], [0, 1, 2, 3])
                self.assertTrue(len(q["concept_lesson"].strip()) > 15)


if __name__ == "__main__":
    unittest.main()
