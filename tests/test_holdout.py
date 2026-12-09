import unittest

import numpy as np

from black_main_holdout import (
    SUPPORTED_HOLDOUT_SPLITS,
    build_holdout_split,
)


class HoldoutSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.RandomState(7)
        cls.embeddings = rng.normal(
            size=(1000, 16)
        ).astype(np.float32)

    def assert_valid_split(
        self,
        generation,
        test,
        generation_size,
        test_size,
    ):
        self.assertEqual(len(generation), generation_size)
        self.assertEqual(len(test), test_size)
        self.assertEqual(len(generation), len(set(generation)))
        self.assertEqual(len(test), len(set(test)))
        self.assertTrue(set(generation).isdisjoint(test))

    def test_random_split_all_ratios_are_reproducible(self):
        for generation_size, test_size in (
            SUPPORTED_HOLDOUT_SPLITS.values()
        ):
            first = build_holdout_split(
                total_queries=len(self.embeddings),
                generation_size=generation_size,
                test_size=test_size,
                seed=12,
                method="random",
            )
            second = build_holdout_split(
                total_queries=len(self.embeddings),
                generation_size=generation_size,
                test_size=test_size,
                seed=12,
                method="random",
            )
            self.assertEqual(first, second)
            self.assert_valid_split(
                first[0],
                first[1],
                generation_size,
                test_size,
            )

    def test_nearest_split_all_ratios_are_reproducible(self):
        for generation_size, test_size in (
            SUPPORTED_HOLDOUT_SPLITS.values()
        ):
            kwargs = {
                "total_queries": len(self.embeddings),
                "generation_size": generation_size,
                "test_size": test_size,
                "seed": 12,
                "method": "nearest",
                "embeddings": self.embeddings,
                "neighbor_top_x": 10,
                "score_function": "dot",
            }
            first = build_holdout_split(**kwargs)
            second = build_holdout_split(**kwargs)
            self.assertEqual(first, second)
            self.assert_valid_split(
                first[0],
                first[1],
                generation_size,
                test_size,
            )

            matches = first[2]["neighbor_matches"]
            for a_idx in first[0]:
                match = matches[str(a_idx)]
                candidate_ids = {
                    item["query_index"]
                    for item in match["candidate_indices"]
                }
                selected_ids = {
                    item["query_index"]
                    for item in match["selected"]
                }
                self.assertEqual(
                    len(selected_ids),
                    match["quota"],
                )
                self.assertTrue(
                    selected_ids.issubset(candidate_ids)
                )

    def test_nearest_requires_top_x_to_cover_largest_quota(self):
        with self.assertRaises(ValueError):
            build_holdout_split(
                total_queries=len(self.embeddings),
                generation_size=100,
                test_size=400,
                seed=12,
                method="nearest",
                embeddings=self.embeddings,
                neighbor_top_x=3,
            )


if __name__ == "__main__":
    unittest.main()
