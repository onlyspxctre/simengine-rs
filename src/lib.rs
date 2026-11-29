use pyo3::prelude::*;

pub mod types;
pub mod registry;
pub mod registry_data;
pub mod state;

use crate::registry::card_def;
use crate::registry_data::REGISTRY;
use crate::types::*;

/// Smoke-test entrypoint: confirms the module builds and imports from Python.
#[pyfunction]
fn ping() -> PyResult<String> {
    Ok(format!("sim_core alive, {} cards", registry::card_count()))
}

fn faction_str(f: Faction) -> &'static str {
    match f {
        Faction::Neutral => "Neutral",
        Faction::Legion => "Legion",
        Faction::Ankhena => "Ankhena",
        Faction::Arcadia => "Arcadia",
    }
}
fn kind_str(k: Kind) -> &'static str {
    match k {
        Kind::Patron => "Patron",
        Kind::Spell => "Spell",
        Kind::Weapon => "Weapon",
    }
}
fn speed_str(s: Speed) -> &'static str {
    match s {
        Speed::Slow => "Slow",
        Speed::Fast => "Fast",
        Speed::Instant => "Instant",
    }
}
fn subtype_str(s: SpellSubtype) -> &'static str {
    match s {
        SpellSubtype::None => "",
        SpellSubtype::Node => "Node",
        SpellSubtype::Rune => "Rune",
        SpellSubtype::Arena => "Arena",
    }
}

/// Parity harness: dump every card's static fields for diffing against cards.py.
#[pyfunction]
fn dump_cards(py: Python<'_>) -> PyResult<Py<pyo3::types::PyList>> {
    use pyo3::types::{PyDict, PyList};
    let list = PyList::empty(py);
    for i in 0..registry::card_count() {
        let d = card_def(i as CardId);
        let row = PyDict::new(py);
        row.set_item("name", d.name)?;
        row.set_item("faction", faction_str(d.faction))?;
        row.set_item("kind", kind_str(d.kind))?;
        row.set_item("colored_cost", d.colored_cost)?;
        row.set_item("gray_cost", d.gray_cost)?;
        row.set_item("speed", speed_str(d.speed))?;
        row.set_item("attack", d.attack)?;
        row.set_item("vitality", d.vitality)?;
        row.set_item("durability", d.durability)?;
        row.set_item("spell_subtype", subtype_str(d.spell_subtype))?;
        row.set_item("node_duration", d.node_duration)?;
        row.set_item("slumber_on_bloom", d.slumber_on_bloom)?;
        row.set_item("is_slumber_card", d.is_slumber_card)?;
        row.set_item("immune_exile_obliterate", d.immune_exile_obliterate)?;
        row.set_item("is_token", d.is_token)?;
        row.set_item("keywords", d.keywords.0)?;
        list.append(row)?;
    }
    let _ = REGISTRY; // keep import meaningful
    Ok(list.into())
}

#[pymodule]
fn sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_function(wrap_pyfunction!(dump_cards, m)?)?;
    Ok(())
}
