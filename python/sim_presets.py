"""Load live and archived simulator presets; save edge as a standalone release.

    python python/sim_presets.py snapshot v12
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
sys.path.insert(0, str(WORKSPACE / "card-game-simengine"))

CURRENT_VERSION = "edge"
RULES_PATH = WORKSPACE / "card_game.tex"
SNAPSHOT_DIR = REPO / "preset_snapshots"
LEGACY_VERSIONS = tuple(f"v{i}" for i in range(1, 12))
SNAPSHOT_SCHEMA = 1
RUST_KEYWORDS = (
    "Haste", "First Strike", "Cleaving", "Menacing", "Vindicator", "Can't Block",
    "Feeble", "Spellguard", "Evanescent", "Enrage", "Wither",
)
OVERRIDE_FIELDS = ("colored_cost", "gray_cost", "attack", "vitality", "durability", "speed")


class SnapshotCard(SimpleNamespace):
    @property
    def total_cost(self):
        return self.colored_cost + self.gray_cost


def _printed_names(source):
    return set(re.findall(r"^[ \t]*\\item\s+\\textbf\{([^{}]+)\}", source.decode("utf-8"), re.M))


def printed_card_names():
    """Read active card entries, not commented entries, from the printed rules."""
    return _printed_names(RULES_PATH.read_bytes())


def _legacy_presets():
    # Loading a standalone snapshot does not import the legacy catalog.
    import presets

    return presets


def _rust_catalog():
    import sim_core

    return {row["name"]: row for row in sim_core.dump_cards()}


def _keywords(mask):
    return tuple(keyword for bit, keyword in enumerate(RUST_KEYWORDS) if mask & (1 << bit))


def _edge_preset(printed):
    presets = _legacy_presets()
    base = presets.get_preset("v12" if "v12" in presets.list_presets() else "v11")
    cards = {}
    for name, row in _rust_catalog().items():
        # The TeX supplies legality. Save the stats and keywords actually used
        # by the current Rust engine, not whatever the Python checkout last had.
        if row["is_token"] or name in printed:
            fields = {**row, "keywords": _keywords(row["keywords"])}
            if name in base.cards:
                fields.setdefault("card_type", base.cards[name].card_type)
            else:
                fields.setdefault("card_type", "")
            cards[name] = SnapshotCard(**fields)
    decks = {name: deck for name, deck in base.decks.items() if name != "Enrage Legion"}
    for name, deck in decks.items():
        if missing := deck["cards"].keys() - cards.keys():
            raise ValueError(f"Edge deck {name} contains unavailable cards: {', '.join(sorted(missing))}")
    return replace(base, version=CURRENT_VERSION, summary="Live printed card pool",
                   cards=cards, decks=decks, names=list(decks))


def _release_number(version):
    if re.fullmatch(r"v[1-9][0-9]*", version):
        return int(version[1:])
    return 0


def list_presets():
    saved = [path.stem for path in SNAPSHOT_DIR.glob("v*.json") if _release_number(path.stem) >= 12]
    return [CURRENT_VERSION, *LEGACY_VERSIONS, *sorted(saved, key=_release_number)]


def get_preset(version):
    if version == CURRENT_VERSION:
        return _edge_preset(printed_card_names())
    if version in LEGACY_VERSIONS:
        return _legacy_presets().get_preset(version)
    if _release_number(version) >= 12:
        path = SNAPSHOT_DIR / f"{version}.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data["schema"] != SNAPSHOT_SCHEMA or data["version"] != version:
                raise ValueError(f"Unsupported or mismatched snapshot: {path}")
            return SimpleNamespace(
                version=version, summary=data["summary"],
                cards={name: SnapshotCard(**{**card, "keywords": tuple(card["keywords"])})
                       for name, card in data["cards"].items()},
                decks=data["decks"], names=data["names"], rule_flags=data["rule_flags"],
            )
    raise KeyError(f"Unknown preset {version!r}. Available: {', '.join(list_presets())}")


def save_snapshot(version, summary=None):
    """Save fully resolved edge data without overwriting any existing version."""
    if _release_number(version) < 12:
        raise ValueError("Snapshot name must be v12 or higher (for example, v12)")
    path = SNAPSHOT_DIR / f"{version}.json"
    if path.exists():
        raise FileExistsError(f"Snapshot already exists: {path}")
    source = RULES_PATH.read_bytes()
    edge = _edge_preset(_printed_names(source))
    data = {
        "schema": SNAPSHOT_SCHEMA,
        "version": version,
        "summary": summary or f"{version} snapshot of edge",
        "source": {"preset": CURRENT_VERSION, "tex_sha256": hashlib.sha256(source).hexdigest()},
        "cards": {name: vars(card) for name, card in edge.cards.items()},
        "decks": edge.decks,
        "names": edge.names,
        "rule_flags": edge.rule_flags,
    }
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(payload)
    return path


def overrides_for(version):
    """Compute supported per-card overrides against the running Rust registry."""
    if version == CURRENT_VERSION:
        return {}  # Edge uses the running registry directly.
    defaults = _rust_catalog()
    overrides = {}
    for name, card in get_preset(version).cards.items():
        base = defaults.get(name)
        if base is None:
            continue
        change = {key: getattr(card, key) for key in OVERRIDE_FIELDS if getattr(card, key) != base[key]}
        base_keywords = set(_keywords(base["keywords"]))
        add = set(card.keywords) - base_keywords
        remove = base_keywords - set(card.keywords)
        if add:
            change["kw_add"] = sorted(add)
        if remove:
            change["kw_remove"] = sorted(remove)
        if change:
            overrides[name] = change
    return overrides


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot = commands.add_parser("snapshot", help="save the current edge data as a numbered release")
    snapshot.add_argument("version", help="new release name, e.g. v12")
    snapshot.add_argument("--summary", help="optional release description")
    args = parser.parse_args()
    try:
        path = save_snapshot(args.version, args.summary)
    except (OSError, ValueError, ImportError) as error:
        parser.error(str(error))
    print(f"Saved {args.version}: {path}")


if __name__ == "__main__":
    main()
