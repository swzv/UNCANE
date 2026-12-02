import unittest
from uncane.allocation import Choice, tensor_recipe
from uncane.dynamic import complete_recipe


class LayoutTest(unittest.TestCase):
    def test_override_preserves_later_mixed_baseline_types(self):
        names = [f"blk.{i}.ffn_down.weight" for i in range(3)]
        normal = {"tensors": [dict(name=n, type=t) for n,t in zip(names, [12, 14, 12])]}
        plan = complete_recipe(normal, {names[0]: Choice("q3_k", 110, 0)})
        self.assertEqual([plan[n].encoding for n in names], ["q3_k", "q6_k", "q4_k"])
        self.assertEqual(len(tensor_recipe(plan).splitlines()), 3)
