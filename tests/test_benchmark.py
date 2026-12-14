import unittest

import pandas as pd

from src.clean_data import clean_price
from src.model import host_split, median_predictions


class BenchmarkTests(unittest.TestCase):
    def test_rio_price_is_already_brl(self):
        raw = pd.DataFrame({"price": ["$250.00", "$800.00", "$1,234.56", None, "bad"]})
        values = clean_price(raw)["preco_brl"].tolist()
        self.assertEqual(values, [250, 800, 1234.56])
        self.assertEqual(list(raw.columns), ["price"])

    def test_host_is_never_shared_across_split(self):
        frame = pd.DataFrame({"host_id": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]})
        train, test = host_split(frame)
        self.assertTrue(set(train.host_id).isdisjoint(test.host_id))
        self.assertEqual(len(train) + len(test), len(frame))

    def test_baseline_falls_back_to_training_median(self):
        train = pd.DataFrame({"neighbourhood": ["A", "A", "B"], "preco_brl": [100, 200, 999]})
        test = pd.DataFrame({"neighbourhood": ["A", "C"], "preco_brl": [9999, 9999]})
        self.assertEqual(median_predictions(train, test).tolist(), [150, 200])


if __name__ == "__main__":
    unittest.main()
