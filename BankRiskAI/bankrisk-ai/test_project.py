import json, unittest, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from data import load, features, INPUT
from decision import compare
from monitor import drift


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(os.getenv("RUN", "run"))
        cls.a = load()
        cls.x, cls.h = features(cls.a)
        cls.ev = pd.read_csv(cls.root / "evaluation.csv")

    def test_data(self):
        self.assertEqual(self.h.shape, (30000, 6, 3))
        np.testing.assert_allclose(self.h[:, 0, 0], self.a.PAY_6 / 3)
        np.testing.assert_allclose(self.h[:, -1, 0], self.a.PAY_0 / 3)
        self.assertFalse(
            set(["ID", "SEX", "AGE", "TARGET", "EDUCATION", "MARRIAGE"]) & set(self.x)
        )

    def test_partition(self):
        s = pd.read_csv(self.root / "splits.csv")
        self.assertTrue(s.ID.is_unique)
        self.assertEqual(sorted(s.partition.value_counts()), [3000, 4500, 4500, 18000])
        self.assertEqual(len(self.ev), 4500)
        self.assertEqual(self.ev.target.sum(), 995)

    def test_scores(self):
        scores = pd.read_csv(self.root / "scores.csv")
        results = (
            pd.read_csv(self.root / "metrics.csv")
            .query("stage=='calibrated'")
            .set_index("model")
        )
        for key in scores:
            self.assertAlmostEqual(
                results.loc[key, "auc"],
                roc_auc_score(self.ev.target, scores[key]),
                places=5,
            )
            self.assertAlmostEqual(
                results.loc[key, "average_precision"],
                average_precision_score(self.ev.target, scores[key]),
                places=5,
            )

    def test_policy(self):
        rows, masks = compare(self.ev)
        self.assertTrue((rows.reviews == 450).all())
        for policy, mask in masks.items():
            self.assertEqual(mask.sum(), 450)
            self.assertEqual(
                self.ev.target[mask].sum(),
                rows.set_index("policy").loc[policy, "events"],
            )
        self.assertEqual(
            self.ev.nlargest(450, "tree").target.sum(),
            rows.set_index("policy").loc["LightGBM risk", "events"],
        )

    def test_api(self):
        from api import app
        from fastapi.testclient import TestClient

        client = TestClient(app)
        payload = json.loads(Path("example.json").read_text())
        self.assertEqual(client.get("/health").status_code, 200)
        self.assertTrue(
            0 <= client.post("/score", json=payload).json()["hybrid_probability"] <= 1
        )
        payload["status"].pop()
        self.assertEqual(client.post("/score", json=payload).status_code, 422)

    def test_dashboard(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file("dashboard.py").run(timeout=35)
        self.assertFalse(app.exception)
        app.slider[0].set_value(20).run()
        self.assertEqual(app.metric[1].value, "900")
        app.button[0].click().run()
        self.assertFalse(app.error)
        self.assertEqual(len(app.json), 1)
        self.assertFalse(app.exception)

    def test_selection(self):
        ranking = pd.read_csv(self.root / "validation.csv")
        name = json.loads((self.root / "config.json").read_text())["winner"]
        self.assertEqual(name, ranking.loc[ranking.average_precision.idxmax(), "model"])
        np.testing.assert_allclose(
            self.ev.chosen, pd.read_csv(self.root / "scores.csv")[name]
        )
        self.assertEqual(len(ranking), 9)
        self.assertEqual(pd.read_csv(self.root / "oof.csv").shape, (18000, 3))
        self.assertEqual(len(pd.read_csv(self.root / "folds.csv")), 31)

    def test_serving_parity(self):
        from api import score, Account
        from data import BILLS, STATUS, PAID

        ids = pd.read_csv(self.root / "test_order.csv").ID
        a = self.a.set_index("ID").loc[ids]
        np.testing.assert_array_equal(a.TARGET, self.ev.target)
        for i in [0, 13, 101, 2100]:
            row = a.iloc[i]
            r = score(
                Account(
                    limit=row.LIMIT_BAL,
                    status=list(row[STATUS]),
                    bills=list(row[BILLS]),
                    payments=list(row[PAID]),
                )
            )
            self.assertAlmostEqual(
                r["lightgbm_probability"], self.ev.tree.iloc[i], places=5
            )
            if r["selected_model"] != "Hybrid":
                self.assertAlmostEqual(
                    r["selected_probability"], self.ev.chosen.iloc[i], places=5
                )

    def test_schema(self):
        self.assertEqual(self.x.shape, (30000, 39))
        modified = self.a.copy()
        modified["TARGET"] = 1 - modified.TARGET
        modified["SEX"] = 0
        modified["AGE"] = 99
        x, h = features(modified)
        np.testing.assert_array_equal(h, self.h)
        pd.testing.assert_frame_equal(x, self.x)

    def test_group_probabilities_and_queue(self):
        groups = pd.read_csv(self.root / "groups.csv")
        chosen = self.ev.chosen
        selected = chosen.rank(method="first", ascending=False) <= 450
        for row in groups.itertuples():
            mask = self.ev[row.attribute].astype(str) == str(row.group)
            self.assertEqual(int(mask.sum()), row.n)
            self.assertAlmostEqual(chosen[mask].mean(), row.predicted)
            self.assertAlmostEqual(selected[mask].mean(), row.review_rate)

    def test_capacity_and_confusion_counts(self):
        rows = pd.read_csv(self.root / "policies.csv").set_index("policy")
        ids = self.ev.chosen.nlargest(450).index
        hits = int(self.ev.loc[ids, "target"].sum())
        row = rows.loc["Selected risk"]
        self.assertEqual(row.events, hits)
        self.assertAlmostEqual(row.precision, hits / 450)
        self.assertAlmostEqual(row.recall, hits / self.ev.target.sum())

    def test_drift(self):
        x = self.x.copy()
        x["LIMIT_BAL"] *= 5
        self.assertTrue(drift(self.root, x).loc["LIMIT_BAL", "check"])


if __name__ == "__main__":
    unittest.main()
