from pathlib import Path
import tempfile
import unittest

import pandas as pd

from evaluate import evaluate


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "train.csv"
        self.rows = pd.DataFrame({
            "Id": range(40), "SalePrice": [100000 + i * 2000 for i in range(40)],
            "GrLivArea": [800 + i * 30 for i in range(40)], "YearBuilt": [1920 + i for i in range(40)],
            "BedroomAbvGr": [3] * 40, "FullBath": [2] * 40, "LotArea": [3000 + i * 20 for i in range(40)],
        })

    def test_deterministic_holdout(self):
        self.rows.loc[0, "GrLivArea"] = float("nan")
        self.rows.to_csv(self.path, index=False)
        first = evaluate(self.path)
        self.assertEqual(first, evaluate(self.path))
        self.assertEqual(first["split"]["train"], 30)
        self.assertEqual(first["split"]["validation"], 10)
        self.assertEqual(set(first["metrics"]), {"median", "decision_tree", "random_forest"})
        self.assertTrue(all(v["mae_usd"] >= 0 for v in first["metrics"].values()))

    def test_missing_target(self):
        self.rows.drop(columns=["SalePrice"]).to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "SalePrice"):
            evaluate(self.path)

    def test_duplicate_required_headers(self):
        for name in ("Id", "SalePrice", "GrLivArea"):
            with self.subTest(name=name):
                ambiguous = self.rows.copy()
                ambiguous.insert(len(ambiguous.columns), name, self.rows[name] + 1, allow_duplicates=True)
                ambiguous.to_csv(self.path, index=False)
                with self.assertRaisesRegex(ValueError, f"Duplicate required columns: {name}"):
                    evaluate(self.path)

    def test_duplicate_ids(self):
        self.rows.loc[1, "Id"] = 0
        self.rows.to_csv(self.path, index=False)
        with self.assertRaisesRegex(ValueError, "unique"):
            evaluate(self.path)


if __name__ == "__main__":
    unittest.main()
