import random
import unittest
from itertools import combinations

from nasab import Problem, audit, brute, solve
from nasab.budget import budget
from nasab.equal import equal
from nasab.frontier import frontier
from nasab.ordered import ordered


def constrained_brute(p, cap=None, max_cost=None, exact_cost=None):
    best = None
    for choice in combinations(range(p.n), p.k):
        mask = sum(1 << i for i in choice)
        ticks = audit(p, mask)
        cost = sum(p.costs[i] for i in choice)
        if ticks is None or (cap is not None and ticks[0] > cap):
            continue
        if max_cost is not None and cost > max_cost:
            continue
        if exact_cost is not None and cost != exact_cost:
            continue
        candidate = (p.key(mask, ticks), mask)
        if best is None or candidate < best:
            best = candidate
    return best


class DifferentialTests(unittest.TestCase):
    def check_result(self, result, expected, label):
        if expected is None:
            self.assertEqual(result["status"], "INFEASIBLE", label)
        else:
            self.assertEqual(result["status"], "OPTIMAL", label)
            self.assertEqual(result["mask"], expected[1], label)
            self.assertEqual(result["worst"], expected[0][0], label)

    def test_branch_and_bound_against_enumeration(self):
        rng = random.Random(1701)
        for case in range(250):
            n = rng.randint(1, 8)
            durations = [rng.randint(2, 14) for _ in range(rng.randint(1, 3))]
            worlds = []
            for _ in range(rng.randint(1, 3)):
                rows = []
                for i in range(n):
                    for _ in range(rng.randint(0, 3)):
                        e = rng.randrange(len(durations))
                        a = rng.randrange(durations[e])
                        rows.append((i, e, a, rng.randint(a + 1, durations[e])))
                worlds.append(rows)
            ids = [f"i{i}" for i in range(n)]
            lo = rng.randrange(n + 1)
            p = Problem(
                ids, durations, worlds, rng.randrange(n + 1),
                costs=[rng.randrange(5) for _ in ids],
                classes=[rng.choice("ab") for _ in ids],
                quotas={"a": (lo, rng.randint(lo, n))} if rng.random() < .4 else None,
                groups=[rng.choice("xyz") for _ in ids],
                min_groups=rng.randrange(4) if rng.random() < .3 else 0,
                keep=[i for i in range(n) if rng.random() < .08],
                exclude=[i for i in range(n) if rng.random() < .08],
            )
            cap = rng.randrange(sum(durations) + 1) if rng.random() < .25 else None
            expected = brute(p, nominal_cap=cap)
            for mode in ("basic", "credit"):
                with self.subTest(case=case, mode=mode):
                    self.check_result(solve(p, mode=mode, nominal_cap=cap), expected, case)

    def test_specialized_backends_against_enumeration(self):
        rng = random.Random(829)
        for case in range(150):
            n = rng.randint(2, 8)
            rows = []
            for t in range(rng.randint(1, 12)):
                left = rng.randrange(n)
                right = rng.randrange(left, n)
                rows.extend((i, 0, t, t + 1) for i in range(left, right + 1))
            # Consecutive classes satisfy the ordered and frontier restrictions.
            classes = ["a" if i < n // 2 else "b" for i in range(n)]
            k = rng.randrange(n + 1)
            p = Problem(
                [f"i{n-i}" for i in range(n)], [12], [rows], k,
                costs=[rng.randrange(5) for _ in range(n)], classes=classes,
                keep=[i for i in range(n) if rng.random() < .06],
                exclude=[i for i in range(n) if rng.random() < .06],
            )
            expected = brute(p)
            for algorithm in (ordered, frontier):
                with self.subTest(case=case, backend=algorithm.__name__):
                    self.check_result(algorithm(p), expected, case)
            retained = {c: sum(x == c for x in classes) for c in set(classes)}
            a = rng.randint(max(0, n - k - retained["b"]), min(retained["a"], n - k))
            quotas = {"a": (a, a), "b": (n - k - a, n - k - a)}
            q = Problem(p.ids, p.durations, p.worlds, k, costs=p.costs,
                        classes=classes, quotas=quotas, keep=list(i for i in range(n) if p.keep >> i & 1),
                        exclude=list(i for i in range(n) if p.exclude >> i & 1))
            cost = rng.randrange(sum(p.costs) + 1)
            with self.subTest(case=case, backend="budget"):
                self.check_result(budget(q, max_cost=cost),
                                  constrained_brute(q, max_cost=cost), case)
            with self.subTest(case=case, backend="equal"):
                self.check_result(equal(q, exact_cost=cost),
                                  constrained_brute(q, exact_cost=cost), case)


if __name__ == "__main__":
    unittest.main()
