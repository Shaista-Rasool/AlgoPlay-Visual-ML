"""
Integration tests for the high-speed Flask REST API and SPA routes.
"""

import os
import tempfile
import unittest
from urllib.parse import quote
import utils.db as db_mod
from server import app


class TestFlaskAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_db = db_mod.DB_FILE
        cls._tmp_dir = tempfile.TemporaryDirectory()
        db_mod.DB_FILE = os.path.join(cls._tmp_dir.name, "test_records.db")
        db_mod.init_db()

    @classmethod
    def tearDownClass(cls):
        db_mod.DB_FILE = cls._orig_db
        cls._tmp_dir.cleanup()

    def setUp(self):
        app.testing = True
        self.client = app.test_client()

    def test_index_and_plotly_vendor(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn("AlgoPlay", html)
        self.assertNotIn("3B1B", html)
        self.assertNotIn("3Blue1Brown", html)

        js_res = self.client.get("/vendor/plotly.min.js")
        self.assertEqual(js_res.status_code, 200)
        self.assertGreater(len(js_res.data), 100000)

    def test_health(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.get_json()["app"], "AlgoPlay")

    def test_regression_endpoint(self):
        res = self.client.post(
            "/api/regression",
            json={"source": "sandbox", "model_type": "Linear Regression"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("fig_fit", data)
        self.assertIn("fig_valley", data)
        self.assertIn("R2", data["test_metrics"])

        # CSV upload regression
        csv_reg = "hours,score\n1.0,2.1\n2.0,3.9\n3.0,6.1\n4.0,8.0\n5.0,9.9\n6.0,12.2\n"
        res_csv = self.client.post("/api/regression", json={"source": "csv", "csv_text": csv_reg})
        self.assertEqual(res_csv.status_code, 200)
        self.assertIn("optimal_slope", res_csv.get_json())

    def test_classification_endpoints(self):
        for algo in ["knn", "logistic", "svm", "naive_bayes"]:
            res = self.client.post(
                "/api/classification",
                json={"algo": algo, "source": "preset", "dataset": "Synthetic Moons"},
            )
            self.assertEqual(res.status_code, 200, f"Failed for {algo}")
            data = res.get_json()
            self.assertIn("fig_main", data)
            self.assertGreaterEqual(data["test_accuracy"], 0.0)

        # CSV upload classification
        csv_clf = "x1,x2,category\n1.2,3.4,ClassA\n1.5,3.1,ClassA\n1.8,3.9,ClassA\n8.1,7.5,ClassB\n8.4,7.9,ClassB\n8.9,7.1,ClassB\n"
        res_csv = self.client.post("/api/classification", json={"algo": "knn", "source": "csv", "csv_text": csv_clf})
        self.assertEqual(res_csv.status_code, 200)
        self.assertIn("fig_main", res_csv.get_json())

    def test_decision_tree_preset_and_csv_string_target(self):
        res = self.client.post(
            "/api/decision-tree",
            json={"source": "preset", "mode": "Classification", "max_depth": 3},
        )
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertGreater(len(data["step_figures"]), 0)
        self.assertIn("diagnosis", data)
        self.assertIn("fig_root", data)

        csv_payload = "age,income,label\n22,30,No\n25,35,No\n45,80,Yes\n50,90,Yes\n23,28,No\n48,85,Yes\n52,95,Yes\n21,25,No\n"
        csv_res = self.client.post(
            "/api/decision-tree",
            json={"source": "csv", "csv_text": csv_payload, "max_depth": 2},
        )
        self.assertEqual(csv_res.status_code, 200)
        self.assertEqual(csv_res.get_json()["mode"], "Classification")

    def test_clustering_endpoints(self):
        km_res = self.client.post(
            "/api/clustering",
            json={"algo": "kmeans", "dataset": "Synthetic Blobs", "n_clusters": 3},
        )
        self.assertEqual(km_res.status_code, 200)
        self.assertGreaterEqual(len(km_res.get_json()["step_figures"]), 1)

        db_res = self.client.post(
            "/api/clustering",
            json={"algo": "dbscan", "dataset": "Synthetic Interleaved Moons", "eps": 0.35},
        )
        self.assertEqual(db_res.status_code, 200)
        self.assertIn("fig_main", db_res.get_json())

        # CSV upload clustering (unlabeled numeric only)
        csv_cl = "f1,f2\n1.0,1.2\n1.4,1.5\n1.1,0.9\n7.2,7.5\n7.8,7.9\n7.1,7.0\n"
        cl_csv_res = self.client.post("/api/clustering", json={"algo": "kmeans", "source": "csv", "csv_text": csv_cl, "n_clusters": 2})
        self.assertEqual(cl_csv_res.status_code, 200)
        self.assertGreaterEqual(len(cl_csv_res.get_json()["step_figures"]), 1)

        # Reject labeled CSVs and labeled presets for unsupervised algorithms
        labeled_csv = "x1,x2,label\n1,2,0\n1.5,2.2,0\n5,6,1\n5.5,6.1,1\n2,3,0\n6,7,1\n"
        rej_csv = self.client.post("/api/clustering", json={"algo": "kmeans", "source": "csv", "csv_text": labeled_csv})
        self.assertEqual(rej_csv.status_code, 400)
        self.assertIn("Labeled dataset detected", rej_csv.get_json()["error"])

        rej_preset = self.client.post("/api/clustering", json={"algo": "kmeans", "source": "preset", "dataset": "Iris"})
        self.assertEqual(rej_preset.status_code, 400)

        rej_up = self.client.post("/api/upload-csv", json={"csv_text": "x1,x2,species\n1,2,setosa\n2,3,setosa\n3,4,versicolor\n4,5,versicolor\n5,6,setosa\n6,7,versicolor\n", "scope": "unsupervised"})
        self.assertEqual(rej_up.status_code, 400)

    def test_battle_arena_and_xray(self):
        for task in ["Classification", "Regression"]:
            res = self.client.post("/api/battle-arena", json={"task": task})
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertTrue(data["champion"]["Algorithm"])
            self.assertTrue(data["authentic"])
            self.assertGreaterEqual(len(data["leaderboard"]), 4)

        # Compare specific subset & count of models
        sub_res = self.client.post(
            "/api/battle-arena",
            json={
                "task": "Classification",
                "dataset": "Iris",
                "num_models": 2,
                "selected_models": ["Logistic Regression", "Decision Tree"],
            },
        )
        self.assertEqual(sub_res.status_code, 200)
        self.assertEqual(len(sub_res.get_json()["leaderboard"]), 2)

        # Reject mismatched model count
        mismatch_res = self.client.post(
            "/api/battle-arena",
            json={
                "task": "Classification",
                "num_models": 3,
                "selected_models": ["Logistic Regression", "Decision Tree"],
            },
        )
        self.assertEqual(mismatch_res.status_code, 400)

        # Reject unauthentic dataset (too few rows / zero variance / wrong task)
        bad_csv = "f1,f2,target\n1,1,0\n1,1,1\n1,1,0\n1,1,1\n1,1,0\n1,1,1\n1,1,0\n1,1,1\n1,1,0\n1,1,1\n1,1,0\n1,1,1\n"
        unauth_res = self.client.post(
            "/api/battle-arena",
            json={"task": "Classification", "source": "csv", "csv_text": bad_csv},
        )
        self.assertEqual(unauth_res.status_code, 400)
        self.assertFalse(unauth_res.get_json()["authentic"])

        # Reject unlabeled continuous floats sent to Classification Arena
        unlabeled_cont = "\n".join(
            ["x1,x2"] + [f"{i * 0.5},{i * 1.13}" for i in range(1, 16)]
        )
        cont_res = self.client.post(
            "/api/battle-arena",
            json={"task": "Classification", "source": "csv", "csv_text": unlabeled_cont},
        )
        self.assertEqual(cont_res.status_code, 400)
        self.assertFalse(cont_res.get_json()["authentic"])

        wrong_task_res = self.client.post(
            "/api/battle-arena",
            json={"task": "Classification", "source": "preset", "dataset": "Diabetes"},
        )
        self.assertEqual(wrong_task_res.status_code, 400)

        xr = self.client.post("/api/xray", json={"algo": "knn", "k": 3})
        self.assertEqual(xr.status_code, 200)
        self.assertIn("step_table", xr.get_json())

    def test_quiz_topics_and_submit(self):
        t_res = self.client.get("/api/quiz/topics")
        self.assertEqual(t_res.status_code, 200)
        topics = t_res.get_json()["topics"]
        self.assertEqual(len(topics), 6)

        first_topic = topics[0]["name"]
        q_res = self.client.get(f"/api/quiz/questions?topic={quote(first_topic)}")
        self.assertEqual(q_res.status_code, 200)
        qs = q_res.get_json()["questions"]
        self.assertEqual(len(qs), 10)

        # Pick first option for every question to verify remediation payload
        answers = {str(q["index"]): q["options"][0] for q in qs}
        s_res = self.client.post("/api/quiz/submit", json={"topic": first_topic, "answers": answers})
        self.assertEqual(s_res.status_code, 200)
        s_data = s_res.get_json()
        self.assertEqual(s_data["total"], 10)
        self.assertEqual(len(s_data["review"]), 10)

        # Multi-topic & multi-algorithm quiz
        m_res = self.client.post(
            "/api/quiz/multi-questions",
            json={"topics": [topics[0]["name"]], "algorithms": ["🌲 Decision Tree", "🔍 DBSCAN"], "limit": 12},
        )
        self.assertEqual(m_res.status_code, 200)
        m_data = m_res.get_json()
        self.assertGreater(len(m_data["questions"]), 1)
        m_qids = [q["qid"] for q in m_data["questions"]]
        m_ans = {str(q["index"]): q["options"][0] for q in m_data["questions"]}
        ms_res = self.client.post(
            "/api/quiz/submit",
            json={"topic": m_data["topic"], "qids": m_qids, "answers": m_ans},
        )
        self.assertEqual(ms_res.status_code, 200)
        self.assertEqual(ms_res.get_json()["total"], len(m_qids))


if __name__ == "__main__":
    unittest.main()
