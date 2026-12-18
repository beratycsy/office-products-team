"""Negative checks use small in-memory examples and leave project files unchanged."""
import unittest

from verify_selection import check_counts, check_candidates


class SelectionTests(unittest.TestCase):
    def test_wrong_split(self):
        counts = dict(interactions=10, users=2, products=5)
        run = dict(counts, train_interactions=8, test_interactions=1)
        with self.assertRaisesRegex(ValueError, "Split total"):
            check_counts(counts, run)

    def test_positive_lower_bound(self):
        rows = [dict(config=str(i), stage="1", vs_incumbent_low="-0.01",
                     passed="False", selected="False") for i in range(9)]
        rows[3]["vs_incumbent_low"] = "0.001"
        with self.assertRaisesRegex(ValueError, "selection decision"):
            check_candidates(rows, "h180_profile_b0")


if __name__ == "__main__":
    unittest.main()
