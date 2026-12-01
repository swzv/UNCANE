import itertools
import unittest
from uncane import Choice, allocate, tensor_recipe

class AllocationTests(unittest.TestCase):
    def test_budget_and_exact_tensor_names(self):
        groups = {"blk.1.weight": [Choice("q4_k", 4, 7), Choice("q6_k", 6, 1)],
                  "blk.10.weight": [Choice("q4_k", 4, 3), Choice("q6_k", 6, 1)]}
        for budget in range(8, 13):
            result = allocate(groups, budget)
            optimum = min(sum(x.distortion for x in p) for p in itertools.product(*groups.values())
                          if sum(x.aligned_bytes for x in p) <= budget)
            self.assertEqual(sum(x.distortion for x in result.values()), optimum)
        self.assertEqual(tensor_recipe(allocate(groups, 10)).splitlines(),
                         [r"^blk\.1\.weight$=q6_k", r"^blk\.10\.weight$=q4_k"])
        with self.assertRaises(ValueError):
            allocate(groups, 7)
