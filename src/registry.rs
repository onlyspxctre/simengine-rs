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
    pub kind: u8,    // 0 none, 1 patron, 2 hero, 3 weapon, 4 node, 5 arena, 6 rune, 7 gy_spell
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

pub fn card_hooks(id: CardId) -> &'static dyn CardHooks {
    REGISTRY[id as usize].hooks
}

pub fn card_count() -> usize {
    REGISTRY.len()
}

/// Look up a card id by name (used when building decks from Python specs).
pub fn id_by_name(name: &str) -> Option<CardId> {
    REGISTRY
        .iter()
        .position(|e| e.def.name == name)
        .map(|i| i as CardId)
}

/// Cached integer IDs for hot-path card identity checks (avoids runtime string comparisons).
pub(crate) struct KnownCards {
    pub omega_defender: Option<CardId>,
    pub wartorn_barbarian: Option<CardId>,
    pub godrays: Option<CardId>,
    pub timeline_remnant: Option<CardId>,
    pub shifting_entropy: Option<CardId>,
    pub sand_monster: Option<CardId>,
    pub dispell: Option<CardId>,
    pub counterspell: Option<CardId>,
    pub flash_of_knowledge: Option<CardId>,
    pub alpha_defender: Option<CardId>,
    pub displaced_warrior: Option<CardId>,
    pub greedy_goblin: Option<CardId>,
    pub kingslayer: Option<CardId>,
    pub scarlet_defect: Option<CardId>,
    pub farmer_of_the_prairie: Option<CardId>,
    pub chromatic_golem: Option<CardId>,
    pub fruit_of_eternality: Option<CardId>,
    pub sand_spear: Option<CardId>,
    pub manaborn_centipede: Option<CardId>,
    pub eclipse_the_sun: Option<CardId>,
    pub prismatic_crystal: Option<CardId>,
}

static KNOWN_CARDS: std::sync::OnceLock<KnownCards> = std::sync::OnceLock::new();

#[inline]
pub(crate) fn known_cards() -> &'static KnownCards {
    KNOWN_CARDS.get_or_init(|| KnownCards {
        omega_defender: id_by_name("Omega Defender"),
        wartorn_barbarian: id_by_name("Wartorn Barbarian"),
        godrays: id_by_name("The Godrays"),
        timeline_remnant: id_by_name("Timeline Remnant"),
        shifting_entropy: id_by_name("Shifting Entropy"),
        sand_monster: id_by_name("Sand Monster"),
        dispell: id_by_name("Dispell"),
        counterspell: id_by_name("Counterspell"),
        flash_of_knowledge: id_by_name("Flash of Knowledge"),
        alpha_defender: id_by_name("Alpha Defender"),
        displaced_warrior: id_by_name("Displaced Warrior"),
        greedy_goblin: id_by_name("Greedy Goblin"),
        kingslayer: id_by_name("Kingslayer"),
        scarlet_defect: id_by_name("Scarlet Defect"),
        farmer_of_the_prairie: id_by_name("Farmer of the Prairie"),
        chromatic_golem: id_by_name("Chromatic Golem"),
        fruit_of_eternality: id_by_name("Fruit of Eternality"),
        sand_spear: id_by_name("Sand Spear"),
        manaborn_centipede: id_by_name("Manaborn Centipede"),
        eclipse_the_sun: id_by_name("Eclipse the Sun"),
        prismatic_crystal: id_by_name("Prismatic Crystal"),
    })
}
