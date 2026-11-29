//! Decoupled action model.
//!
//! The engine exposes `legal_actions` / `apply_action`; agents only *choose*
//! among legal actions (a query), never drive the engine imperatively. This
//! collapses the Python engine's agent-driven turn loop into an engine-driven
//! loop where the agent is a pure policy `choose(&GameState, &[Action]) -> usize`.
//!
//! This is the architecture MCTS needs later (enumerate -> apply -> evaluate),
//! and it decouples the turn machine from any specific agent.

use crate::types::CardId;

/// An additional casting cost, identified by card UID rather than a zone index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExileCost {
    Hand(u32),
    Board(u32),
}

/// A play or action the policy can choose. `Pass` ends the current window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    Pass,
    /// Play a card from hand by hand-index, with an optional target uid and mode.
    PlayCard {
        hand_idx: usize,
        target_uid: u32,
        target_pidx: i32,
        target_kind: u8,
        mode: u8,
        alt_mode: u8,
        exile: Option<ExileCost>,
    },
    /// Enter an attack step with a set of attackers (encoded separately).
    Attack {
        attacker_set: u32, // index into a side table of attacker lists
    },
    /// Hero solo-attacks a specific enemy patron (Sand Spear / Vindicator weapon).
    HeroAttackPatron { target_uid: u32 },
    /// Activate a patron's tap ability (mana dorks, Fruit of Eternality).
    ActivateAbility { patron_uid: u32 },
}

impl Action {
    pub fn play(hand_idx: usize) -> Action {
        Self::play_with_cost(hand_idx, None)
    }

    pub fn play_with_cost(hand_idx: usize, exile: Option<ExileCost>) -> Action {
        Action::PlayCard {
            hand_idx,
            target_uid: 0,
            target_pidx: -1,
            target_kind: 0,
            mode: 0,
            alt_mode: 0,
            exile,
        }
    }

    pub fn play_target(hand_idx: usize, target_uid: u32) -> Action {
        Self::play_at(hand_idx, target_uid, -1, 1, 0)
    }

    pub fn play_at(hand_idx: usize, target_uid: u32, target_pidx: i32, target_kind: u8, mode: u8) -> Action {
        Action::PlayCard { hand_idx, target_uid, target_pidx, target_kind, mode, alt_mode: 0, exile: None }
    }
}

/// Minimal choice points that remain genuine queries (Category A), separate
/// from the main action loop. Kept small; most are simple yes/no or pick-target.
#[derive(Clone, Copy, Debug)]
pub enum Choice {
    RevealDeathWard { incoming: i32 },
    Blockers,           // engine will enumerate assignments; agent scores
    OutriderPay { cost: i32 },
    // (expanded as cards that need them are ported)
}

/// The agent policy interface. Decoupled: the engine presents legal actions and
/// the agent returns the index of the one to take. No engine mutation by the
/// agent. A separate method handles the small Category-A choices.
pub trait Policy {
    /// Pick a main-phase action from the legal set. Return an index into `actions`.
    fn choose_action(&self, gs: &crate::state::GameState, pidx: usize, actions: &[Action]) -> usize;

    /// Yes/no: reveal Death Ward against incoming lethal. Default: always.
    fn reveal_death_ward(&self, _gs: &crate::state::GameState, _pidx: usize, _incoming: i32) -> bool {
        true
    }

    /// Scarlet Outrider: pay life for the attack bonus?
    fn outrider_pay(&self, _gs: &crate::state::GameState, _pidx: usize, _cost: i32) -> bool {
        false
    }

    /// Mulligan: return hand indices to toss. Default: keep all.
    fn mulligan(&self, _gs: &crate::state::GameState, _pidx: usize) -> Vec<usize> {
        Vec::new()
    }

    /// Discard to hand size: return hand indices to discard.
    fn discards(&self, _gs: &crate::state::GameState, _pidx: usize, _n: usize) -> Vec<usize> {
        Vec::new()
    }

    /// Defender block assignment. Given attacker descriptors (uid, is_hero,
    /// effective attack, keyword bits), return for each attacker index an
    /// optional blocker patron uid. The engine validates legality.
    fn choose_blocks(
        &self,
        _gs: &crate::state::GameState,
        _pidx: usize,
        _attackers: &[AttackerInfo],
    ) -> Vec<Option<u32>> {
        Vec::new()
    }

    /// Interrupt: opponent just cast `spell_id`. Should we Sand Monster it
    /// (negate -> top of their deck, summon a 2/1)? Only asked if we hold one
    /// and can pay. Default: no.
    fn sand_monster(&self, _gs: &crate::state::GameState, _pidx: usize, _spell_id: crate::types::CardId) -> bool {
        false
    }

    /// Interrupt: opponent played a Node/Rune/Arena named `name`. Dispell it?
    fn cast_dispell(&self, _gs: &crate::state::GameState, _pidx: usize, _name: &str) -> bool {
        false
    }

    /// Choose an optional play during a declared attack. Index zero is Pass.
    fn choose_combat_play(
        &self,
        _gs: &crate::state::GameState,
        _pidx: usize,
        _attackers: &[AttackerInfo],
        _before_blockers: bool,
        _actions: &[Action],
    ) -> usize {
        0
    }

    /// Response window: with something on the stack, optionally play a Fast/
    /// Instant response. Return Some(action) to respond, None to pass. Called
    /// repeatedly until both players pass. The action is validated by the engine.
    fn respond_to_stack(&self, _gs: &crate::state::GameState, _pidx: usize) -> Option<Action> {
        None
    }
}

/// Lightweight attacker descriptor passed to the defender's block decision.
#[derive(Clone, Copy)]
pub struct AttackerInfo {
    pub uid: u32,
    pub is_hero: bool,
    pub attack: i32,
    pub keywords: u16,
    pub vitality: i32, // attacker's own vitality (0 for hero)
    pub blocker_uid: Option<u32>, // populated after blockers are assigned
}

/// Which card a deck slot refers to, for deck specs coming from Python.
pub type DeckSpec = Vec<(CardId, i32)>;
