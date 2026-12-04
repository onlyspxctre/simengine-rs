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
    /// Play a card from `playable_exile` (e.g. Drakespotter Dragon or Retrospection spell).
    PlayExile {
        exile_idx: usize,
        target_uid: u32,
        target_pidx: i32,
        target_kind: u8,
        mode: u8,
        alt_mode: u8,
        exile: Option<ExileCost>,
    },
    /// Play a card from graveyard (Junk Golem).
    PlayGraveyard {
        gy_idx: usize,
    },
    /// Cast Shackling Chains on three distinct target patrons.
    PlayShackling {
        hand_idx: usize,
        targets: [u32; 3],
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
///
/// Most agents only change `choose_action`: implement [`MainPhasePolicy`] and
/// every other decision falls through to the Heuristic agent. Implement
/// `Policy` directly only for scripted or wrapper policies.
///
/// The defaults below are the *bare-rules* fallbacks used by scripted test
/// policies and `NullPolicy`. They are deliberately simple; none of them is a
/// strategy any production agent uses:
///
/// | Decision                | Bare-rules default                        |
/// |-------------------------|-------------------------------------------|
/// | `allows_interrupts`     | true                                      |
/// | `reveal_death_ward`     | always reveal (no agent overrides this)   |
/// | `outrider_pay`          | never pay                                 |
/// | `mulligan`              | keep all                                  |
/// | `discards`              | discard nothing (hand stays over the cap) |
/// | `choose_blocks`         | no blocks                                 |
/// | `sand_monster`          | never                                     |
/// | `cast_dispell`          | never                                     |
/// | `choose_combat_play`    | pass                                      |
/// | `respond_to_stack`      | pass                                      |
/// | `predict`               | Prophecy: all to bottom; else keep order  |
/// | `predict_opponent`      | keep order                                |
/// | `scavenger_mode`        | reclaim only when the deck is nearly out  |
/// | `sentinel_target`       | simple counter-target rule                |
/// | `chained_dragon_target` | always hit the enemy hero                 |
/// | `lightning_option`      | pay at <= 10 vitality, else take 2        |
pub trait Policy {
    /// Whether this policy can ever cast interrupt spells (Sand Monster /
    /// Dispell) or stack/combat responses. `NullPolicy` returns `false` so
    /// one-step evaluation clones can resolve directly without empty windows.
    fn allows_interrupts(&self) -> bool {
        true
    }

    /// Pick a main-phase action from the legal set. Return an index into `actions`.
    fn choose_action(&self, gs: &crate::state::GameState, pidx: usize, actions: &[Action]) -> usize;

    /// Yes/no: reveal Death Ward against incoming lethal. Default: always.
    /// No agent implements a real decision here; every agent reveals.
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

    /// Discard to hand size: return hand indices to discard. Default: none.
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

    /// Interrupt: opponent played the Node/Rune/Arena `perm_id`. Dispell it?
    fn cast_dispell(&self, _gs: &crate::state::GameState, _pidx: usize, _perm_id: CardId) -> bool {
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

    /// Predict(X): return (keep_top_indices, put_bottom_indices) partitioning 0..top.len().
    fn predict(
        &self,
        _gs: &crate::state::GameState,
        _pidx: usize,
        top: &[crate::state::CardInst],
        is_prophecy: bool,
    ) -> (Vec<usize>, Vec<usize>) {
        if is_prophecy {
            (Vec::new(), (0..top.len()).collect())
        } else {
            ((0..top.len()).collect(), Vec::new())
        }
    }

    /// Predict(X) on opponent's deck: return (keep_top_indices, put_bottom_indices).
    fn predict_opponent(
        &self,
        _gs: &crate::state::GameState,
        _pidx: usize,
        _opp_idx: usize,
        top: &[crate::state::CardInst],
    ) -> (Vec<usize>, Vec<usize>) {
        ((0..top.len()).collect(), Vec::new())
    }

    /// Dustbound Scavenger Bloom mode: true = reclaim Slumber card, false = mill 2.
    fn scavenger_mode(&self, gs: &crate::state::GameState, pidx: usize) -> bool {
        let p = &gs.players[pidx];
        p.main_deck.len() <= 2 && p.graveyard.iter().any(|c| c.def().is_slumber_card)
    }

    /// Sentinel of Ritual Bloom counter target: (target_pidx, patron_uid, delta).
    fn sentinel_target(
        &self,
        gs: &crate::state::GameState,
        pidx: usize,
        allow_sleeping: bool,
    ) -> Option<(usize, u32, i32)> {
        let opp = 1 - pidx;
        if allow_sleeping {
            if let Some(pt) = gs.players[pidx]
                .board
                .iter()
                .filter(|pt| pt.slumber_counters > 0)
                .max_by_key(|pt| pt.base_attack)
            {
                return Some((pidx, pt.uid, -1));
            }
            if let Some(pt) = gs.players[opp]
                .board
                .iter()
                .filter(|pt| pt.slumber_counters > 0)
                .max_by_key(|pt| pt.base_attack)
            {
                return Some((opp, pt.uid, 1));
            }
        }
        if let Some(pt) = gs.players[opp]
            .board
            .iter()
            .find(|pt| !pt.is_asleep() && pt.plus_counters > 0)
        {
            return Some((opp, pt.uid, -1));
        }
        if let Some(pt) = gs.players[pidx]
            .board
            .iter()
            .filter(|pt| !pt.is_asleep() && pt.plus_counters > 0)
            .max_by_key(|pt| pt.base_attack)
        {
            return Some((pidx, pt.uid, 1));
        }
        None
    }

    /// Chained Dragon Enrage target: (is_hero, target_pidx, patron_uid).
    fn chained_dragon_target(
        &self,
        _gs: &crate::state::GameState,
        pidx: usize,
        _dmg: i32,
    ) -> (bool, usize, u32) {
        (true, 1 - pidx, 0)
    }

    /// Lightning Arena draw-phase choice: 0 = take 2, 1 = pay 2 gray, 2 = take 12 to destroy.
    fn lightning_option(&self, gs: &crate::state::GameState, pidx: usize) -> u8 {
        if gs.players[pidx].vitality <= 10 && gs.can_pay(pidx, 0, 2) {
            1
        } else {
            0
        }
    }
}

impl Policy for &dyn Policy {
    fn allows_interrupts(&self) -> bool { (**self).allows_interrupts() }
    fn choose_action(&self, gs: &crate::state::GameState, pidx: usize, actions: &[Action]) -> usize { (**self).choose_action(gs, pidx, actions) }
    fn reveal_death_ward(&self, gs: &crate::state::GameState, pidx: usize, incoming: i32) -> bool { (**self).reveal_death_ward(gs, pidx, incoming) }
    fn outrider_pay(&self, gs: &crate::state::GameState, pidx: usize, cost: i32) -> bool { (**self).outrider_pay(gs, pidx, cost) }
    fn mulligan(&self, gs: &crate::state::GameState, pidx: usize) -> Vec<usize> { (**self).mulligan(gs, pidx) }
    fn discards(&self, gs: &crate::state::GameState, pidx: usize, n: usize) -> Vec<usize> { (**self).discards(gs, pidx, n) }
    fn choose_blocks(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> { (**self).choose_blocks(gs, pidx, attackers) }
    fn sand_monster(&self, gs: &crate::state::GameState, pidx: usize, spell_id: CardId) -> bool { (**self).sand_monster(gs, pidx, spell_id) }
    fn cast_dispell(&self, gs: &crate::state::GameState, pidx: usize, perm_id: CardId) -> bool { (**self).cast_dispell(gs, pidx, perm_id) }
    fn choose_combat_play(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize { (**self).choose_combat_play(gs, pidx, attackers, before_blockers, actions) }
    fn respond_to_stack(&self, gs: &crate::state::GameState, pidx: usize) -> Option<Action> { (**self).respond_to_stack(gs, pidx) }
    fn predict(&self, gs: &crate::state::GameState, pidx: usize, top: &[crate::state::CardInst], is_prophecy: bool) -> (Vec<usize>, Vec<usize>) { (**self).predict(gs, pidx, top, is_prophecy) }
    fn predict_opponent(&self, gs: &crate::state::GameState, pidx: usize, opp_idx: usize, top: &[crate::state::CardInst]) -> (Vec<usize>, Vec<usize>) { (**self).predict_opponent(gs, pidx, opp_idx, top) }
    fn scavenger_mode(&self, gs: &crate::state::GameState, pidx: usize) -> bool { (**self).scavenger_mode(gs, pidx) }
    fn sentinel_target(&self, gs: &crate::state::GameState, pidx: usize, allow_sleeping: bool) -> Option<(usize, u32, i32)> { (**self).sentinel_target(gs, pidx, allow_sleeping) }
    fn chained_dragon_target(&self, gs: &crate::state::GameState, pidx: usize, dmg: i32) -> (bool, usize, u32) { (**self).chained_dragon_target(gs, pidx, dmg) }
    fn lightning_option(&self, gs: &crate::state::GameState, pidx: usize) -> u8 { (**self).lightning_option(gs, pidx) }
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
