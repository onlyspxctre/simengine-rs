"""Load shared version presets and translate printed cards for the Rust API."""

import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORKSPACE / "card-game-simengine"))

from cards import CARDS as CANON  # noqa: E402
from presets import CURRENT_VERSION, get_preset, list_presets  # noqa: E402


def overrides_for(version):
    """Difference between a preset and the canonical cards in the Rust registry."""
    overrides = {}
    for name, card in get_preset(version).cards.items():
        base = CANON.get(name)
        if base is None:
            continue
        change = {key: getattr(card, key)
                  for key in ("colored_cost", "gray_cost", "attack", "vitality", "durability", "speed")
                  if getattr(card, key) != getattr(base, key)}
        add = set(card.keywords) - set(base.keywords)
        remove = set(base.keywords) - set(card.keywords)
        if add:
            change["kw_add"] = sorted(add)
        if remove:
            change["kw_remove"] = sorted(remove)
        if change:
            overrides[name] = change
    return overrides
