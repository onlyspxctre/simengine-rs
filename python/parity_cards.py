"""Parity harness: Rust sim_core card registry vs Python cards.py CardDef data.

Stage 1 checks only the STATIC card data (costs, stats, keywords, flags). Later
stages add rule-test parity and win-rate-matrix parity. Run from this dir with
the maturin venv active and the Python engine importable.
"""

import sys
import os

# Make the Python engine importable.
PY_ENGINE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "card-game-simengine"))
sys.path.insert(0, PY_ENGINE)

import sim_core  # noqa: E402
from cards import CARDS  # noqa: E402

# Keyword name -> bitflag, mirroring types.rs Keywords constants.
KW_BITS = {
    "Haste": 1 << 0,
    "First Strike": 1 << 1,
    "Cleaving": 1 << 2,
    "Menacing": 1 << 3,
    "Vindicator": 1 << 4,
    "Can't Block": 1 << 5,
    "Feeble": 1 << 6,
    "Spellguard": 1 << 7,
    "Evanescent": 1 << 8,
    "Enrage": 1 << 9,
    "Wither": 1 << 10,
}


def py_keyword_bits(kws):
    b = 0
    for k in kws:
        if k not in KW_BITS:
            raise AssertionError(f"unmapped keyword {k!r}")
        b |= KW_BITS[k]
    return b


def main():
    rust = {r["name"]: r for r in sim_core.dump_cards()}
    py = CARDS

    assert set(rust) == set(py), (
        f"card set mismatch\n  only in rust: {set(rust)-set(py)}\n  only in py: {set(py)-set(rust)}"
    )

    mismatches = []
    for name, c in py.items():
        r = rust[name]
        checks = {
            "faction": (c.faction, r["faction"]),
            "kind": (c.kind, r["kind"]),
            "colored_cost": (c.colored_cost, r["colored_cost"]),
            "gray_cost": (c.gray_cost, r["gray_cost"]),
            "speed": (c.speed, r["speed"]),
            "attack": (c.attack, r["attack"]),
            "vitality": (c.vitality, r["vitality"]),
            "durability": (c.durability, r["durability"]),
            "spell_subtype": (c.spell_subtype, r["spell_subtype"]),
            "node_duration": (c.node_duration, r["node_duration"]),
            "slumber_on_bloom": (c.slumber_on_bloom, r["slumber_on_bloom"]),
            "is_slumber_card": (c.is_slumber_card, r["is_slumber_card"]),
            "immune_exile_obliterate": (c.immune_exile_obliterate, r["immune_exile_obliterate"]),
            "is_token": (c.is_token, r["is_token"]),
            "keywords": (py_keyword_bits(c.keywords), r["keywords"]),
        }
        for field, (pv, rv) in checks.items():
            if pv != rv:
                mismatches.append(f"{name}.{field}: py={pv!r} rust={rv!r}")

    if mismatches:
        print("CARD DATA PARITY FAILED:")
        for m in mismatches:
            print("  " + m)
        sys.exit(1)
    print(f"CARD DATA PARITY OK: {len(py)} cards match exactly.")


if __name__ == "__main__":
    main()
