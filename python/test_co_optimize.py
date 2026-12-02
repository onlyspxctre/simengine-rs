from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import sim_presets
from co_optimize import (FASTFLATMC_LIN, JUDGES, Referee, added_card_ablations,
                         all_card_ablations, card_pools, check_deck, fast_holdout,
                         fast_holdout_budget, holdouts, neutral_insertion_sweep,
                         opponents, swaps, undertuned_summary)
from sim_presets import CURRENT_VERSION, RULES_PATH, get_preset, list_presets, overrides_for, printed_card_names


class CoOptimizeTests(unittest.TestCase):
    def test_current_field_and_swap_legality(self):
        p = get_preset(CURRENT_VERSION)
        self.assertIn("Control Ankhena", p.decks)
        colors = {spec["color"] for spec in p.decks.values()}
        pools = card_pools(p, colors)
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

    def test_edge_uses_printed_pool_without_changing_archived_v11(self):
        archived = get_preset("v11")
        current = get_preset("edge")
        self.assertIn("edge", list_presets())
        retired = {"Ogre of the Acre", "Rockfaced Troll"}
        printed = printed_card_names()
        self.assertTrue(retired <= archived.cards.keys())
        self.assertTrue(retired.isdisjoint(printed))
        self.assertTrue(retired.isdisjoint(current.cards))
        self.assertTrue({name for name, card in current.cards.items() if not card.is_token} <= printed)
        self.assertIn("Mana Shield Token", current.cards)
        self.assertTrue(retired <= card_pools(archived, {"Ankhena"})["Ankhena"])

    def test_snapshot_roundtrip_without_tex_or_legacy_catalog(self):
        edge = get_preset("edge")
        edge_overrides = overrides_for("edge")
        with TemporaryDirectory() as directory, patch.object(sim_presets, "SNAPSHOT_DIR", Path(directory)):
            self.assertNotIn("v12", list_presets())
            path = sim_presets.save_snapshot("v12", "Official release")
            self.assertIn("v12", list_presets())
            snapshot = json.loads(path.read_text())
            self.assertEqual(snapshot["source"]["tex_sha256"], hashlib.sha256(RULES_PATH.read_bytes()).hexdigest())
            for name in ("edge", "v11", "v012", "../v12"):
                with self.assertRaises(ValueError):
                    sim_presets.save_snapshot(name)
            with self.assertRaises(FileExistsError):
                sim_presets.save_snapshot("v12", "Do not overwrite")
            with patch.object(sim_presets, "RULES_PATH", Path(directory) / "absent.tex"), \
                    patch.object(sim_presets, "_legacy_presets", side_effect=AssertionError("legacy catalog used")):
                saved = get_preset("v12")
                self.assertEqual(saved.summary, "Official release")
                self.assertEqual(saved.decks, edge.decks)
                self.assertEqual(saved.names, edge.names)
                self.assertEqual(saved.rule_flags, edge.rule_flags)
                self.assertEqual({name: vars(card) for name, card in saved.cards.items()},
                                 {name: vars(card) for name, card in edge.cards.items()})
                self.assertEqual(card_pools(saved, {"Arcadia"}), card_pools(edge, {"Arcadia"}))
                self.assertEqual(overrides_for("v12"), edge_overrides)
                # A later registry edit must not change the archived card.
                catalog = sim_presets._rust_catalog()
                goblin = catalog["Greedy Goblin"]
                goblin["attack"] += 1
                goblin["keywords"] ^= 1 << sim_presets.RUST_KEYWORDS.index("Haste")
                with patch.object(sim_presets, "_rust_catalog", return_value=catalog):
                    self.assertEqual(overrides_for("v12")["Greedy Goblin"], {
                        "attack": saved.cards["Greedy Goblin"].attack,
                        "kw_remove": ["Haste"],
                    })

    def test_v11_archived_overrides_and_canonical_edge(self):
        self.assertEqual(overrides_for("edge"), {})
        self.assertEqual(overrides_for("v11"), {
            "Mana Shield Token": {"vitality": 3},
            "Repress": {"gray_cost": 0},
            "Meteor Shower": {"colored_cost": 7},
            "Null Golem": {"attack": 3, "vitality": 3},
        })
        self.assertEqual(overrides_for("v2")["Slumbering Dragon"]["colored_cost"], 12)

    def test_archive_deduplicates_per_archetype(self):
        shipped = {"a": {"old a": 40}, "b": {"old b": 40}, "c": {"old c": 40}}
        new = {**shipped, "b": {"new b": 40}}
        self.assertEqual(opponents([new, shipped, shipped], "a"), {
            "b": [{"new b": 40}, {"old b": 40}], "c": [{"old c": 40}],
        })

    def test_fast_holdout_honors_total_cap_and_reuses_baseline_seeds(self):
        calls = []

        def batch(a, da, b, db, agent, seeds):
            calls.append((a, b, agent, tuple(seeds)))
            return 0

        shipped = {name: {name: 40} for name in "abcde"}
        optimized = {name: {f"optimized {name}": 40} for name in shipped}
        ref = Referee(shipped, batch)
        result = fast_holdout(ref, shipped, optimized, 500, 123)
        self.assertEqual(result["game_cap"], 500)
        self.assertEqual(result["total_games"], 480)
        self.assertEqual(result["games_per_pair"], 16)
        self.assertNotIn("optimized_vs_optimized", result)
        self.assertNotIn(FASTFLATMC_LIN, JUDGES)
        self.assertEqual(sum(len(seeds) for *_, seeds in calls), 480)
        self.assertTrue(all(agent == FASTFLATMC_LIN and len(seeds) == 8
                            for _, _, agent, seeds in calls))
        # Each direction/seed block is run once for the shared baseline and
        # once for each archetype's upgrade. No duplicate baseline matrix.
        self.assertEqual(len(set(calls)), 20)
        self.assertEqual(set(Counter(calls).values()), {3})
        self.assertEqual(fast_holdout_budget(5, 60), (2, 60))
        for invalid in (-1, 59, 501):
            with self.assertRaises(ValueError):
                fast_holdout_budget(5, invalid)
        with self.assertRaises(ValueError):
            fast_holdout_budget(1, 500)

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

    def test_card_audit_detects_added_and_neutral_outliers(self):
        def batch(a, da, b, db, agent, seeds):
            da_broken = da.get("Broken Golem", 0)
            db_broken = db.get("Broken Golem", 0)
            if da_broken > db_broken:
                return len(seeds)
            if da_broken < db_broken:
                return 0
            return len(seeds) // 2

        ref = Referee(["a", "b"], batch)
        shipped = {"a": {"Greedy Goblin": 3, "Alpha": 37}, "b": {"Greedy Goblin": 3, "Beta": 37}}
        optimized = {"a": {"Greedy Goblin": 3, "Broken Golem": 2, "Alpha": 35}, "b": {"Greedy Goblin": 3, "Beta": 37}}

        ablations = added_card_ablations(ref, shipped, optimized, 1, 10, 0)
        self.assertEqual(len(ablations), 1)
        self.assertEqual(ablations[0]["card"], "Broken Golem")
        self.assertEqual(ablations[0]["edge_pp"], 50.0)
        self.assertTrue(ablations[0]["outlier"])

        full_ablations = all_card_ablations(ref, shipped, optimized, 1, 10, 0)
        by_deck_card = {(row["deck"], row["card"]): row for row in full_ablations}
        self.assertTrue(by_deck_card[("a", "Broken Golem")]["outlier"])
        self.assertEqual(by_deck_card[("a", "Broken Golem")]["edge_pp"], 50.0)

        summary = undertuned_summary(
            [{"round": 1, "changes": {"a": {"cut": "Weak Card", "add": "Broken Golem"}}}],
            {"Red": frozenset({"Weak Card", "Unused Card", "Alpha"})},
            {"a": "Red", "b": "Red"},
            optimized,
        )
        self.assertEqual(summary["most_cut"], [{"card": "Weak Card", "cuts": 1, "decks": ["a"]}])
        self.assertEqual(summary["unused_in_pool"], ["Unused Card", "Weak Card"])
        self.assertEqual(summary["same_faction_overlap"], [{"decks": ["a", "b"], "shared": 3}])

        locked = list(swaps({"Core": 2, "Flex": 38}, frozenset({"Core", "Flex", "New"}), min_counts={"Core": 2}))
        self.assertTrue(all(cut != "Core" for cut, _, _ in locked))
        capped = list(swaps(
            {"A": 20, "B": 20},
            frozenset({"A", "B", "C"}),
            siblings=[({"A": 19, "B": 20, "C": 1}, 39)],
        ))
        self.assertTrue(all((cut, add) != ("A", "C") for cut, add, _ in capped))

        sweep = neutral_insertion_sweep(ref, ["Broken Golem", "Greedy Goblin"], optimized, 1, 10, 0)
        by_card = {row["card"]: row for row in sweep}
        self.assertTrue(by_card["Broken Golem"]["outlier"])
        self.assertEqual(by_card["Broken Golem"]["deltas_pp"], {"a": 50.0, "b": 50.0})
        self.assertNotIn("Greedy Goblin", by_card)  # already 3 copies in both decks


if __name__ == "__main__":
    unittest.main()
