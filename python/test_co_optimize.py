import unittest

from co_optimize import PRESET, WORKSPACE, Referee, card_pools, check_deck, get_preset, holdouts, opponents, swaps


class CoOptimizeTests(unittest.TestCase):
    def test_v11_field_and_swap_legality(self):
        p = get_preset(PRESET)
        self.assertIn("Control Ankhena", p.decks)
        colors = {spec["color"] for spec in p.decks.values()}
        pools = card_pools(p, colors, WORKSPACE / "card_game.tex")
        self.assertNotIn("Chained Dragon", pools["Legion"])
        self.assertNotIn("Galactic Collapse", pools["Arcadia"])
        for spec in p.decks.values():
            stock = spec["cards"]
            before = stock.copy()
            pool = pools[spec["color"]]
            for cut, add, trial in swaps(stock, pool):
                check_deck(trial, pool)
                self.assertEqual(list(trial), sorted(trial))
                delta = {k: trial.get(k, 0) - stock.get(k, 0) for k in trial.keys() | stock.keys()}
                self.assertEqual({k: v for k, v in delta.items() if v}, {cut: -1, add: 1})
            self.assertEqual(stock, before)

    def test_archive_deduplicates_per_archetype(self):
        shipped = {"a": {"old a": 40}, "b": {"old b": 40}, "c": {"old c": 40}}
        new = {**shipped, "b": {"new b": 40}}
        self.assertEqual(opponents([new, shipped, shipped], "a"), {
            "b": [{"new b": 40}, {"old b": 40}], "c": [{"old c": 40}],
        })

    def test_matchup_seats_do_not_depend_on_candidate_side(self):
        calls = []

        def batch(a, da, b, db, agent, seeds):
            calls.append((a, b, tuple(seeds)))
            return len(seeds) if da == {"winning": 40} else 0

        ref = Referee(["a", "b"], batch)
        win, lose = {"winning": 40}, {"losing": 40}
        self.assertEqual(ref.wins("a", win, "b", lose, 1, 6, 0), 6)
        canonical_calls = calls.copy()
        calls.clear()
        self.assertEqual(ref.wins("b", lose, "a", win, 1, 6, 0), 0)
        self.assertEqual(calls, canonical_calls)
        self.assertEqual([c[:2] for c in calls], [("a", "b"), ("b", "a")])
        self.assertEqual(tuple(range(calls[0][2][0], calls[0][2][0] + 6)), calls[0][2] + calls[1][2])

        stock = {"a": win, "b": lose}
        final = {"a": win, "b": win}
        result = holdouts(ref, stock, final, 1, 6, 0)
        self.assertEqual(result["shipped_vs_shipped"], {"a": {"b": 6}, "b": {"a": 0}})
        self.assertEqual(result["optimized_vs_shipped"], {"a": {"b": 6}, "b": {"a": 3}})
        self.assertEqual(result["optimized_vs_optimized"], {"a": {"b": 3}, "b": {"a": 3}})


if __name__ == "__main__":
    unittest.main()
