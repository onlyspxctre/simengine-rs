//! Trait-based card architecture.
//!
//! Each card's behavior is a `CardHooks` implementation with default no-op
//! methods; a card overrides only the hooks it uses. The engine calls hooks by
//! `CardId` through the registry and never matches on card names to resolve
//! effects. Adding a card = add a `CardDef` row + a hooks impl + a registry
//! entry, with no edits to the engine's control flow.
//!
//! Static data (`CardDef`) and behavior (`dyn CardHooks`) are kept separate so
//! the data stays `Copy` and cache-friendly while behavior is polymorphic.

use crate::action::Policy;
use crate::state::GameState;
use crate::types::*;

/// Behavioral hooks a card may implement. All default to no-op so a card only
/// writes the hooks relevant to it.
pub trait CardHooks: Sync {
    /// Spell resolution (for Kind::Spell). `pidx` is the caster; `target` is an
    /// optional target uid chosen by the agent.
    fn on_resolve(
        &self,
        _gs: &mut GameState,
        _pidx: usize,
        _self_uid: u32,
        _target: TargetInfo,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
    }

    /// Bloom trigger, fired as part of summoning a patron.
    fn on_bloom(&self, _gs: &mut GameState, _pidx: usize, _self_uid: u32, _policy: &dyn Policy) {}

    /// Enrage trigger (patron took or had-prevented damage).
    fn on_enrage(
        &self,
        _gs: &mut GameState,
        _pidx: usize,
        _self_uid: u32,
        _dmg: i32,
        _a0: &dyn Policy,
        _a1: &dyn Policy,
    ) {
    }

    /// Static cost modifier (e.g. Vengeful Dragon, Mana Shield, Slumbering Dragon).
    /// `printed` is the cost from the game preset, before dynamic modifiers.
    /// Returns the payable cost, or None to use `printed` unchanged.
    fn cost_override(&self, _gs: &GameState, _pidx: usize, _printed: (i32, i32)) -> Option<(i32, i32)> {
        None
    }
}

/// Default no-op hooks for plain vanilla cards.
pub struct Vanilla;
impl CardHooks for Vanilla {}

/// Target passed to a resolving spell. uid==0 means "no target".
#[derive(Clone, Copy, Default)]
pub struct TargetInfo {
    pub uid: u32,
    pub pidx: i32,   // -1 if unused
    pub kind: u8,    // 0 none, 1 patron, 2 hero, 3 weapon, 4 node, 5 arena, 6 rune, 7 gy_spell, 8 stack_spell, 9 stack_permanent
    pub mode: u8,    // card-specific sub-mode (e.g. Time Passage damage vs heal)
    pub extra: [u32; 2],
}

/// A registry row: static data + behavior.
pub struct CardEntry {
    pub def: CardDef,
    pub hooks: &'static dyn CardHooks,
}

// The registry is built in registry_data.rs (generated-style table). We expose
// lookups here.
use crate::registry_data::REGISTRY;

pub fn card_def(id: CardId) -> &'static CardDef {
    &REGISTRY[id as usize].def
}

pub fn card_def_at(idx: usize) -> &'static CardDef {
    &REGISTRY[idx].def
}

pub fn card_hooks(id: CardId) -> &'static dyn CardHooks {
    REGISTRY[id as usize].hooks
}

pub fn card_count() -> usize {
    REGISTRY.len()
}

/// Look up a card id by name (used when building decks from Python specs).
pub fn id_by_name(name: &str) -> Option<CardId> {
    REGISTRY.iter().find(|e| e.def.name == name).map(|e| e.def.id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_indices_match_card_enum() {
        assert_eq!(REGISTRY.len(), 68);
        for (i, entry) in REGISTRY.iter().enumerate() {
            assert_eq!(entry.def.id as usize, i, "mismatch for {}", entry.def.name);
        }
    }
}
