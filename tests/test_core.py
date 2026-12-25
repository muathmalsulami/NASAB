import unittest

from nasab import Problem, audit, brute, solve


class CoreTests(unittest.TestCase):
    def test_solver_matches_enumeration(self):
        p = Problem(["a", "b", "c"], [12],
                    [[(0, 0, 0, 6), (1, 0, 4, 9), (2, 0, 8, 12)]], 1)
        expected, mask = brute(p)
        result = solve(p)
        self.assertEqual(result["status"], "OPTIMAL")
        self.assertEqual(result["mask"], mask)
        self.assertEqual(result["worst"], expected[0])
        self.assertEqual(audit(p, mask), result["ticks"])

    def test_invalid_interval_rejected(self):
        with self.assertRaises(ValueError):
            Problem(["a"], [10], [[(0, 0, 3, 11)]], 0)


if __name__ == "__main__":
    unittest.main()
