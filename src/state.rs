//! Mutable game state: players, board entities, stack, and the turn machine.
//!
//! Faithful port of the Python engine's runtime structures. Card *behavior*
//! lives behind the `Card` trait (see `card.rs`); this module is the state the
//! hooks operate over and the turn/combat/stack driver.

use crate::registry::card_def;
use crate::types::*;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Copy-on-write vector backed by `Arc<Vec<T>>`.
/// Cloning is O(1); mutations copy only when another clone shares the buffer.
#[derive(Clone)]
pub struct CowVec<T>(pub Arc<Vec<T>>);

impl<T> Default for CowVec<T> {
    fn default() -> Self {
        Self(Arc::new(Vec::new()))
    }
}

impl<T> FromIterator<T> for CowVec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self(Arc::new(Vec::from_iter(iter)))
    }
}

impl<T> CowVec<T> {
    pub fn new() -> Self {
        Self(Arc::new(Vec::new()))
    }
    pub fn from_vec(v: Vec<T>) -> Self {
        Self(Arc::new(v))
    }
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        if !Arc::ptr_eq(&self.0, &src.0) {
            self.0 = Arc::clone(&src.0);
        }
    }
}

impl<T: Clone> CowVec<T> {
    // Shadow `Vec::push`/`Vec::remove` (inherent methods win over Deref). When
    // the buffer is shared, `Arc::make_mut` would clone at exact capacity and
    // then the mutation would realloc or shift; build the unshared copy once.
    #[inline]
    pub fn push(&mut self, value: T) {
        if let Some(v) = Arc::get_mut(&mut self.0) {
            v.push(value);
            return;
        }
        let mut v = Vec::with_capacity(self.0.len() + 4);
        v.extend_from_slice(&self.0);
        v.push(value);
        self.0 = Arc::new(v);
    }
    #[inline]
    pub fn remove(&mut self, index: usize) -> T {
        if let Some(v) = Arc::get_mut(&mut self.0) {
            return v.remove(index);
        }
        let src = &self.0;
        let item = src[index].clone();
        let mut v = Vec::with_capacity(src.len());
        v.extend_from_slice(&src[..index]);
        v.extend_from_slice(&src[index + 1..]);
        self.0 = Arc::new(v);
        item
    }
}

impl<T> From<Vec<T>> for CowVec<T> {
    fn from(v: Vec<T>) -> Self {
        Self(Arc::new(v))
    }
}

impl<T> Deref for CowVec<T> {
    type Target = Vec<T>;
    #[inline]
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}

impl<T: Clone> DerefMut for CowVec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Vec<T> {
        Arc::make_mut(&mut self.0)
    }
}

impl<'a, T> IntoIterator for &'a CowVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

/// A card instance in a hand / deck / graveyard / exile zone.
#[derive(Clone)]
pub struct CardInst {
    pub uid: u32,
    pub id: CardId,
    pub owner: usize,
    pub wither_penalty: i32,
}

impl CardInst {
    pub fn def(&self) -> &'static CardDef {
        card_def(self.id)
    }
    pub fn name(&self) -> &'static str {
        self.def().name
    }
}

/// A patron on the board.
#[derive(Clone)]
pub struct Patron {
    pub uid: u32,
    pub id: CardId,
    pub owner: usize,
    pub controller: usize,
    pub base_attack: i32,
    pub max_vitality: i32,
    pub vitality: i32,
    pub plus_counters: i32,
    pub shackle_counters: i32,
    pub slumber_counters: i32,
    pub summoning_sick: bool,
    pub tapped: bool,
    pub attacked_this_turn: i32,
    pub temp_keywords: u16,
    /// Permanent keyword overrides baked at summon from per-game card overrides.
    pub kw_add: u16,
    pub kw_remove: u16,
    pub exile_on_destroy: bool,
}

impl Patron {
    pub fn def(&self) -> &'static CardDef {
        card_def(self.id)
    }
    pub fn name(&self) -> &'static str {
        self.def().name
    }
    pub fn is_asleep(&self) -> bool {
        self.slumber_counters > 0
    }

    pub fn current_attack(&self, gs: &GameState) -> i32 {
        // Omega Defender: attack = spells in controller's graveyard + counters.
        if self.id == Card::OmegaDefender {
            let spells = gs.players[self.controller]
                .graveyard
                .iter()
                .filter(|c| card_def(c.id).kind == Kind::Spell)
                .count() as i32;
            return (spells + self.plus_counters).max(0);
        }
        (self.base_attack + self.plus_counters).max(0)
    }

    #[inline]
    pub fn keyword_mask(&self) -> u16 {
        if self.is_asleep() {
            return 0;
        }
        let mut mask = self.def().keywords.0 | self.temp_keywords | self.kw_add;
        if self.id == Card::WartornBarbarian {
            if self.plus_counters >= 1 {
                mask |= Keywords::HASTE;
            }
            if self.plus_counters >= 2 {
                mask |= Keywords::CLEAVING;
            }
            if self.plus_counters >= 3 {
                mask |= Keywords::VINDICATOR;
            }
        }
        mask & !self.kw_remove
    }

    pub fn has_keyword(&self, flag: u16) -> bool {
        self.keyword_mask() & flag != 0
    }

    pub fn is_damaged(&self) -> bool {
        !self.is_asleep() && self.vitality < self.max_vitality
    }

    pub fn can_attack(&self) -> bool {
        if self.is_asleep() || self.tapped {
            return false;
        }
        if self.summoning_sick && !self.has_keyword(Keywords::HASTE) {
            return false;
        }
        self.attacked_this_turn < 1
    }

    pub fn can_block(&self) -> bool {
        if self.is_asleep() {
            return false;
        }
        !self.has_keyword(Keywords::CANT_BLOCK)
    }

    pub fn can_be_forced_to_block(&self) -> bool {
        !self.is_asleep()
    }

    pub fn can_be_targeted_by_spell(&self, allow_sleeping: bool) -> bool {
        if self.is_asleep() && !allow_sleeping {
            return false;
        }
        !self.has_keyword(Keywords::SPELLGUARD)
    }
}

#[derive(Clone)]
pub struct Weapon {
    pub uid: u32,
    pub id: CardId,
    pub owner: usize,
    pub attack: i32,
    pub durability: i32,
    pub wither_penalty: i32,
    pub kw_add: u16,
    pub kw_remove: u16,
}
impl Weapon {
    pub fn def(&self) -> &'static CardDef {
        card_def(self.id)
    }
    pub fn name(&self) -> &'static str {
        self.def().name
    }
    pub fn has_keyword(&self, flag: u16) -> bool {
        if self.kw_remove & flag != 0 {
            return false;
        }
        self.def().keywords.has(flag) || (self.kw_add & flag != 0)
    }
}

#[derive(Clone)]
pub struct Permanent {
    pub uid: u32,
    pub id: CardId,
    pub owner: usize,
    pub duration: i32, // -1 = no duration
}
impl Permanent {
    pub fn name(&self) -> &'static str {
        card_def(self.id).name
    }
}

#[derive(Clone, Default)]
pub struct Player {
    pub idx: usize,
    pub color: Faction,
    pub vitality: i32,
    pub main_deck: CowVec<CardInst>,
    pub source_deck_remaining: i32,
    pub sources_total: i32,
    pub sources_tapped: i32,
    pub floating_colored: i32,
    pub floating_neutral: i32,
    pub hand: Vec<CardInst>,
    pub graveyard: CowVec<CardInst>,
    pub exile: CowVec<CardInst>,
    pub playable_exile: Vec<(CardInst, i32)>,
    pub board: Vec<Patron>,
    pub weapon: Option<Weapon>,
    pub hero_tapped: bool,
    pub hero_attacks_this_turn: i32,
    pub nodes: Vec<Permanent>,
    pub runes: Vec<Permanent>,
    pub skip_next_draw: bool,
}

impl Default for Faction {
    fn default() -> Self {
        Faction::Neutral
    }
}

impl Player {
    pub fn untapped_sources(&self) -> i32 {
        (self.sources_total - self.sources_tapped).max(0)
    }
    pub fn available_colored_mana(&self) -> i32 {
        self.untapped_sources() + self.floating_colored
    }
    pub fn available_total_mana(&self) -> i32 {
        self.untapped_sources() + self.floating_colored + self.floating_neutral
    }

    pub fn copy_from(&mut self, src: &Self) {
        let Player {
            idx,
            color,
            vitality,
            main_deck,
            source_deck_remaining,
            sources_total,
            sources_tapped,
            floating_colored,
            floating_neutral,
            hand,
            graveyard,
            exile,
            playable_exile,
            board,
            weapon,
            hero_tapped,
            hero_attacks_this_turn,
            nodes,
            runes,
            skip_next_draw,
        } = src;
        self.idx = *idx;
        self.color = *color;
        self.vitality = *vitality;
        self.main_deck.copy_from(main_deck);
        self.source_deck_remaining = *source_deck_remaining;
        self.sources_total = *sources_total;
        self.sources_tapped = *sources_tapped;
        self.floating_colored = *floating_colored;
        self.floating_neutral = *floating_neutral;
        self.hand.clone_from(hand);
        self.graveyard.copy_from(graveyard);
        self.exile.copy_from(exile);
        self.playable_exile.clone_from(playable_exile);
        self.board.clone_from(board);
        self.weapon.clone_from(weapon);
        self.hero_tapped = *hero_tapped;
        self.hero_attacks_this_turn = *hero_attacks_this_turn;
        self.nodes.clone_from(nodes);
        self.runes.clone_from(runes);
        self.skip_next_draw = *skip_next_draw;
    }
}

/// Versioned rules; v12 keeps the v11 rule flags and changes printed cards.
#[derive(Clone, Copy)]
pub struct Flags {
    pub godrays_hardened: i32,
    pub time_passage_dmg: i32,
    pub meteor_shower_dmg: i32,
    pub axe_self_dmg: i32,
    pub junk_golem_gy_cost: i32,
    pub hero_heal_cap: i32,
    pub outrider_cost_is_drawn: bool,
    pub time_passage_min_deck: i32,
    pub destroyer_mills_10: bool,
    pub eclipse_grants_haste: bool,
    pub entropic_reversal_exiles: bool,
    pub p2_prismatic_crystal: bool,
    pub counterspell_enabled: bool,
    pub sentinel_targets_sleeping: bool,
    pub vanguard_enrage_vindicator: bool,
    pub outrider_bonus_cleaving: bool,
    // sand_monster_return_mode / eternal_slumber_mode / flash_of_knowledge_mode
    // are string enums in Python; encode as small ints.
    pub sand_monster_return_mode: u8, // 0 hand_slow_0, 1 deck_top_0, 2 deck_top_normal
    pub eternal_slumber_mode: u8,     // 0 opp_only, 1 all
    pub flash_of_knowledge_mode: u8,  // 0 interrupt_1, 1 opp_turn_2
}

impl Default for Flags {
    fn default() -> Self {
        Flags {
            godrays_hardened: 2,
            time_passage_dmg: 3,
            meteor_shower_dmg: 5,
            axe_self_dmg: 2,
            junk_golem_gy_cost: 5,
            hero_heal_cap: 30,
            outrider_cost_is_drawn: true,
            time_passage_min_deck: 2,
            destroyer_mills_10: true,
            eclipse_grants_haste: true,
            entropic_reversal_exiles: true,
            p2_prismatic_crystal: true,
            counterspell_enabled: false,
            sentinel_targets_sleeping: false,
            vanguard_enrage_vindicator: false,
            outrider_bonus_cleaving: false,
            sand_monster_return_mode: 2,
            eternal_slumber_mode: 0,
            flash_of_knowledge_mode: 0,
        }
    }
}

/// Simple deterministic RNG matching usage pattern (shuffle, choices).
/// NOTE: Python uses random.Random(seed); exact sequence parity requires the
/// same algorithm. We do NOT try to match Python's Mersenne Twister bit-for-bit;
/// parity is established statistically over many seeds, not per-seed. See
/// PARITY.md. This is a SplitMix64-based PRNG, fast and good enough for sim.
#[derive(Clone)]
pub struct Rng {
    state: u64,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng {
            state: seed.wrapping_add(0x9E3779B97F4A7C15),
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58476D1CE4E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        // Fisher-Yates.
        let n = v.len();
        for i in (1..n).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

#[derive(Clone)]
pub struct GameState {
    pub players: [Player; 2],
    pub flags: Flags,
    pub rng: Rng,
    pub next_uid: u32,
    pub active_player: usize,
    pub turn_number: i32,
    pub in_attack_step: bool,
    pub winner: Option<usize>,
    pub arena: Option<Permanent>,
    pub grim_reaper_bonus: i32,
    pub skip_opponent_turn_owner: Option<usize>,
    pub stack: Vec<StackItem>,
    /// Cast speed (0=Slow, 1=Fast, 2=Instant) of the stack item currently resolving.
    pub resolving_cast_speed: u8,
    /// Per-game card stat/keyword/speed overrides (for historical presets like
    /// v1 that change card power). Keyed by CardId. Empty = use registry defaults.
    pub overrides: Arc<OverrideMap>,
}

/// Override lookups sit on the legal-move and cost paths, so the default
/// SipHash showed up at ~12% of FastFlatMC-lin time for archived presets.
/// Keys are trusted `Card` discriminants; a multiplicative hash is enough.
#[derive(Default, Clone, Copy)]
pub struct CardIdHasher(u64);
impl std::hash::Hasher for CardIdHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    #[inline]
    fn write_u16(&mut self, n: u16) {
        self.0 = (self.0 ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    #[inline]
    fn write_isize(&mut self, n: isize) {
        self.0 = (self.0 ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
pub type OverrideMap =
    std::collections::HashMap<CardId, CardOverride, std::hash::BuildHasherDefault<CardIdHasher>>;

/// Per-game printed card overrides. None fields keep the registry default.
#[derive(Clone, Copy, Default)]
pub struct CardOverride {
    pub colored_cost: Option<i32>,
    pub gray_cost: Option<i32>,
    pub attack: Option<i32>,
    pub vitality: Option<i32>,
    pub durability: Option<i32>,
    pub kw_add: u16,
    pub kw_remove: u16,
    pub speed: Option<u8>, // 0 slow, 1 fast, 2 instant
}

/// An item on the stack: a spell/permanent being cast, or an activated ability.
#[derive(Clone)]
pub struct StackItem {
    pub uid: u32,
    pub controller: usize,
    pub is_spell: bool,
    pub negated: bool,
    pub kind: StackKind,
    pub card: Option<CardInst>,
    pub patron_uid: u32,       // for Ability items
    pub target_uid: u32,
    pub target_pidx: i32,
    pub target_kind: u8,
    pub mode: u8,
    pub alt_mode: u8,
    pub cast_speed: u8,
    pub extra_targets: [u32; 2],
}

#[derive(Clone, Copy, PartialEq)]
pub enum StackKind {
    PlayCard,
    Ability,
}

impl GameState {
    pub fn new_uid(&mut self) -> u32 {
        let u = self.next_uid;
        self.next_uid += 1;
        u
    }

    pub fn hardened_amount(&self) -> i32 {
        if self.players[0].nodes.is_empty() && self.players[1].nodes.is_empty() {
            return 0;
        }
        // Godrays node (either player) grants Hardened(X) to everything.
        let gr = self.players[0]
            .nodes
            .iter()
            .chain(self.players[1].nodes.iter())
            .any(|n| n.id == Card::TheGodrays);
        if gr {
            self.flags.godrays_hardened
        } else {
            0
        }
    }

    pub fn has_timeline_remnant(&self, pidx: usize) -> bool {
        self.players[pidx]
            .board
            .iter()
            .any(|p| p.id == Card::TimelineRemnant && !p.is_asleep())
    }

    pub fn count_shifting_entropy(&self, pidx: usize) -> i32 {
        let nodes = &self.players[pidx].nodes;
        if nodes.is_empty() {
            return 0;
        }
        nodes.iter().filter(|n| n.id == Card::ShiftingEntropy).count() as i32
    }

    /// Effective speed of a spell cast by `pidx` with the given base speed,
    /// accounting for Timeline Remnant (opponent -> everything Slow) and
    /// Shifting Entropy (your Slow->Fast; opp Instant->Fast, Fast->Slow).
    /// Returns 0=Slow, 1=Fast, 2=Instant.
    pub fn effective_speed(&self, pidx: usize, base: u8) -> u8 {
        let opp = 1 - pidx;
        if self.has_timeline_remnant(opp) {
            return 0; // Slow
        }
        let mut spd = base;
        if self.count_shifting_entropy(opp) > 0 {
            if spd == 2 {
                spd = 1;
            } else if spd == 1 {
                spd = 0;
            }
        }
        if self.count_shifting_entropy(pidx) > 0 && spd == 0 {
            spd = 1;
        }
        spd
    }

    pub fn find_patron(&self, uid: u32) -> Option<(usize, usize)> {
        for pidx in 0..2 {
            if let Some(i) = self.players[pidx].board.iter().position(|p| p.uid == uid) {
                return Some((pidx, i));
            }
        }
        None
    }

    pub fn copy_from(&mut self, src: &Self) {
        let GameState {
            players,
            flags,
            rng,
            next_uid,
            active_player,
            turn_number,
            in_attack_step,
            winner,
            arena,
            grim_reaper_bonus,
            skip_opponent_turn_owner,
            stack,
            resolving_cast_speed,
            overrides,
        } = src;
        self.players[0].copy_from(&players[0]);
        self.players[1].copy_from(&players[1]);
        self.flags = *flags;
        self.rng = rng.clone();
        self.next_uid = *next_uid;
        self.active_player = *active_player;
        self.turn_number = *turn_number;
        self.in_attack_step = *in_attack_step;
        self.winner = *winner;
        self.arena.clone_from(arena);
        self.grim_reaper_bonus = *grim_reaper_bonus;
        self.skip_opponent_turn_owner = *skip_opponent_turn_owner;
        self.stack.clone_from(stack);
        self.resolving_cast_speed = *resolving_cast_speed;
        if !Arc::ptr_eq(&self.overrides, overrides) {
            self.overrides = Arc::clone(overrides);
        }
    }
}

// Turn machine, combat, stack, and spell resolution are implemented in engine.rs.
