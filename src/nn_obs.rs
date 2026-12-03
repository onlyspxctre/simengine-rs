//! Imperfect-information state & dynamic action encoder ("tokenizer") for RL / NN policies.
//!
//! Converts `GameState` (from `pidx`'s perspective, hiding opponent's secret hand
//! and deck order) and `&[Action]` into fixed-width token IDs (`0` = PAD/EMPTY,
//! `card_id + 1` = card token) plus normalized numeric features ready for JAX/NN
//! embedding lookup.

use crate::action::{Action, ExileCost};
use crate::registry::{card_count, card_def};
use crate::state::{GameState, Patron};
use crate::types::{CardId, Keywords};

pub const MAX_HAND: usize = 12;
pub const MAX_BOARD: usize = 8;
pub const MAX_EXILE: usize = 6;
pub const MAX_GY: usize = 12;
pub const MAX_NODES: usize = 4;
pub const STATE_TOKS_LEN: usize = 3 + MAX_HAND + MAX_BOARD * 2 + MAX_EXILE + MAX_GY + MAX_NODES; // 53

pub const N_SCALARS: usize = 20;
pub const N_HAND_FEATS: usize = 4;
pub const N_BOARD_FEATS: usize = 9;
pub const N_ACTION_FEATS: usize = 12;

/// Number of card token IDs (`0` reserved for PAD/EMPTY, `1..=card_count()` for cards).
#[inline]
pub fn card_vocab_size() -> usize {
    card_count() + 1
}

#[inline]
pub fn card_tok(id: CardId) -> u16 {
    (id as u16) + 1
}

#[derive(Clone, Debug, PartialEq)]
pub struct StateObs {
    pub scalars: [f32; N_SCALARS],
    pub my_weapon_tok: u16,
    pub opp_weapon_tok: u16,
    pub arena_tok: u16,
    pub hand_toks: [u16; MAX_HAND],
    pub hand_feats: [[f32; N_HAND_FEATS]; MAX_HAND],
    pub my_board_toks: [u16; MAX_BOARD],
    pub my_board_feats: [[f32; N_BOARD_FEATS]; MAX_BOARD],
    pub opp_board_toks: [u16; MAX_BOARD],
    pub opp_board_feats: [[f32; N_BOARD_FEATS]; MAX_BOARD],
    pub exile_toks: [u16; MAX_EXILE],
    pub gy_toks: [u16; MAX_GY],
    pub node_toks: [u16; MAX_NODES],
}

#[derive(Clone, Debug, PartialEq)]
pub struct ActionObs {
    /// 0=Pass, 1=PlayCard, 2=PlayExile, 3=PlayGraveyard, 4=PlayShackling,
    /// 5=Attack, 6=HeroAttackPatron, 7=ActivateAbility
    pub kind: u8,
    pub card_tok: u16,
    pub target_tok: u16,
    pub exile_tok: u16,
    pub feats: [f32; N_ACTION_FEATS],
}

fn find_patron(gs: &GameState, uid: u32) -> Option<(usize, &Patron)> {
    for p_idx in 0..2 {
        if let Some(pt) = gs.players[p_idx].board.iter().find(|p| p.uid == uid) {
            return Some((p_idx, pt));
        }
    }
    None
}

fn find_card_by_uid(gs: &GameState, pidx: usize, uid: u32) -> Option<CardId> {
    let p = &gs.players[pidx];
    if let Some(c) = p.hand.iter().find(|c| c.uid == uid) {
        return Some(c.id);
    }
    if let Some(pt) = p.board.iter().find(|pt| pt.uid == uid) {
        return Some(pt.id);
    }
    None
}

fn encode_board(
    gs: &GameState,
    pidx: usize,
    toks: &mut [u16; MAX_BOARD],
    feats: &mut [[f32; N_BOARD_FEATS]; MAX_BOARD],
) {
    for (slot, pt) in gs.players[pidx].board.iter().take(MAX_BOARD).enumerate() {
        toks[slot] = card_tok(pt.id);
        let kw = pt.keyword_mask();
        let kw_norm = (kw & (Keywords::CLEAVING
            | Keywords::FIRST_STRIKE
            | Keywords::VINDICATOR
            | Keywords::SPELLGUARD
            | Keywords::MENACING
            | Keywords::HASTE))
            .count_ones() as f32
            / 6.0;
        feats[slot] = [
            pt.current_attack(gs) as f32 / 10.0,
            pt.vitality as f32 / 10.0,
            pt.max_vitality as f32 / 10.0,
            pt.plus_counters as f32 / 5.0,
            pt.shackle_counters as f32 / 5.0,
            pt.slumber_counters as f32 / 5.0,
            if pt.tapped { 1.0 } else { 0.0 },
            if pt.summoning_sick { 1.0 } else { 0.0 },
            kw_norm,
        ];
    }
}

/// Encode `gs` from `pidx`'s imperfect-information perspective (never reads
/// opponent's hidden hand cards or deck order).
pub fn encode_state(gs: &GameState, pidx: usize) -> StateObs {
    let opp = 1 - pidx;
    let me = &gs.players[pidx];
    let ov = &gs.players[opp];

    let scalars = [
        me.vitality as f32 / 30.0,
        ov.vitality as f32 / 30.0,
        (me.vitality - ov.vitality) as f32 / 30.0,
        me.untapped_sources() as f32 / 10.0,
        me.sources_total as f32 / 10.0,
        ov.sources_total as f32 / 10.0,
        me.floating_colored as f32 / 10.0,
        me.floating_neutral as f32 / 10.0,
        gs.turn_number as f32 / 20.0,
        me.hand.len() as f32 / 10.0,
        ov.hand.len() as f32 / 10.0,
        me.main_deck.len() as f32 / 40.0,
        ov.main_deck.len() as f32 / 40.0,
        me.graveyard.len() as f32 / 20.0,
        ov.graveyard.len() as f32 / 20.0,
        me.exile.len() as f32 / 20.0,
        ov.exile.len() as f32 / 20.0,
        gs.grim_reaper_bonus as f32 / 10.0,
        me.weapon.as_ref().map(|w| w.attack).unwrap_or(0) as f32 / 6.0,
        ov.weapon.as_ref().map(|w| w.attack).unwrap_or(0) as f32 / 6.0,
    ];

    let mut hand_toks = [0u16; MAX_HAND];
    let mut hand_feats = [[0.0f32; N_HAND_FEATS]; MAX_HAND];
    let avail_c = me.available_colored_mana();
    let avail_t = me.available_total_mana();
    for (i, c) in me.hand.iter().take(MAX_HAND).enumerate() {
        hand_toks[i] = card_tok(c.id);
        let (cc, gc) = gs.card_cost(pidx, c.id);
        let playable = if avail_c >= cc && avail_t >= cc + gc { 1.0 } else { 0.0 };
        hand_feats[i] = [
            c.wither_penalty as f32 / 5.0,
            cc as f32 / 10.0,
            gc as f32 / 10.0,
            playable,
        ];
    }

    let mut my_board_toks = [0u16; MAX_BOARD];
    let mut my_board_feats = [[0.0f32; N_BOARD_FEATS]; MAX_BOARD];
    encode_board(gs, pidx, &mut my_board_toks, &mut my_board_feats);

    let mut opp_board_toks = [0u16; MAX_BOARD];
    let mut opp_board_feats = [[0.0f32; N_BOARD_FEATS]; MAX_BOARD];
    encode_board(gs, opp, &mut opp_board_toks, &mut opp_board_feats);

    let mut exile_toks = [0u16; MAX_EXILE];
    for (i, (c, _)) in me.playable_exile.iter().take(MAX_EXILE).enumerate() {
        exile_toks[i] = card_tok(c.id);
    }

    let mut gy_toks = [0u16; MAX_GY];
    for (i, c) in me.graveyard.iter().rev().take(MAX_GY).enumerate() {
        gy_toks[i] = card_tok(c.id);
    }

    let mut node_toks = [0u16; MAX_NODES];
    for (i, perm) in me.nodes.iter().chain(ov.nodes.iter()).take(MAX_NODES).enumerate() {
        node_toks[i] = card_tok(perm.id);
    }

    StateObs {
        scalars,
        my_weapon_tok: me.weapon.as_ref().map(|w| card_tok(w.id)).unwrap_or(0),
        opp_weapon_tok: ov.weapon.as_ref().map(|w| card_tok(w.id)).unwrap_or(0),
        arena_tok: gs.arena.as_ref().map(|a| card_tok(a.id)).unwrap_or(0),
        hand_toks,
        hand_feats,
        my_board_toks,
        my_board_feats,
        opp_board_toks,
        opp_board_feats,
        exile_toks,
        gy_toks,
        node_toks,
    }
}

fn encode_target_and_exile(
    gs: &GameState,
    pidx: usize,
    target_uid: u32,
    target_pidx: i32,
    target_kind: u8,
    exile: Option<ExileCost>,
) -> (u16, u16, [f32; 7]) {
    let mut target_tok = 0u16;
    let mut is_opp = 0.0f32;
    let mut is_self = 0.0f32;
    let mut is_hero = 0.0f32;
    let mut tgt_atk = 0.0f32;
    let mut tgt_vit = 0.0f32;
    let mut tgt_asleep = 0.0f32;

    if target_uid != 0 {
        if let Some((owner_idx, pt)) = find_patron(gs, target_uid) {
            target_tok = card_tok(pt.id);
            if owner_idx == pidx {
                is_self = 1.0;
            } else {
                is_opp = 1.0;
            }
            tgt_atk = pt.current_attack(gs) as f32 / 10.0;
            tgt_vit = pt.vitality as f32 / 10.0;
            tgt_asleep = if pt.is_asleep() { 1.0 } else { 0.0 };
        }
    } else if target_pidx >= 0 {
        is_hero = 1.0;
        if target_pidx as usize == pidx {
            is_self = 1.0;
        } else {
            is_opp = 1.0;
        }
    } else if target_kind != 0 {
        is_hero = 1.0;
    }

    let (exile_tok, exile_board) = match exile {
        Some(ExileCost::Hand(uid)) => (
            find_card_by_uid(gs, pidx, uid).map(card_tok).unwrap_or(0),
            0.0,
        ),
        Some(ExileCost::Board(uid)) => (
            find_card_by_uid(gs, pidx, uid).map(card_tok).unwrap_or(0),
            1.0,
        ),
        None => (0, 0.0),
    };

    (
        target_tok,
        exile_tok,
        [is_opp, is_self, is_hero, tgt_atk, tgt_vit, tgt_asleep, exile_board],
    )
}

/// Encode a single legal `Action` into `(kind, card_tok, target_tok, exile_tok, feats)`.
pub fn encode_action(gs: &GameState, pidx: usize, act: Action) -> ActionObs {
    let me = &gs.players[pidx];
    match act {
        Action::Pass => ActionObs {
            kind: 0,
            card_tok: 0,
            target_tok: 0,
            exile_tok: 0,
            feats: [0.0; N_ACTION_FEATS],
        },
        Action::PlayCard {
            hand_idx,
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        } => {
            let cid = me.hand.get(hand_idx).map(|c| card_tok(c.id)).unwrap_or(0);
            let (target_tok, exile_tok, tf) =
                encode_target_and_exile(gs, pidx, target_uid, target_pidx, target_kind, exile);
            ActionObs {
                kind: 1,
                card_tok: cid,
                target_tok,
                exile_tok,
                feats: [
                    tf[0], tf[1], tf[2],
                    mode as f32 / 4.0,
                    alt_mode as f32 / 4.0,
                    tf[3], tf[4], tf[5], tf[6],
                    0.0, 0.0, 0.0,
                ],
            }
        }
        Action::PlayExile {
            exile_idx,
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        } => {
            let cid = me.playable_exile.get(exile_idx).map(|(c, _)| card_tok(c.id)).unwrap_or(0);
            let (target_tok, exile_tok, tf) =
                encode_target_and_exile(gs, pidx, target_uid, target_pidx, target_kind, exile);
            ActionObs {
                kind: 2,
                card_tok: cid,
                target_tok,
                exile_tok,
                feats: [
                    tf[0], tf[1], tf[2],
                    mode as f32 / 4.0,
                    alt_mode as f32 / 4.0,
                    tf[3], tf[4], tf[5], tf[6],
                    0.0, 0.0, 0.0,
                ],
            }
        }
        Action::PlayGraveyard { gy_idx } => {
            let cid = me.graveyard.get(gy_idx).map(|c| card_tok(c.id)).unwrap_or(0);
            ActionObs {
                kind: 3,
                card_tok: cid,
                target_tok: 0,
                exile_tok: 0,
                feats: [0.0; N_ACTION_FEATS],
            }
        }
        Action::PlayShackling { hand_idx, targets } => {
            let cid = me.hand.get(hand_idx).map(|c| card_tok(c.id)).unwrap_or(0);
            let first_tgt = targets.iter().copied().find(|&u| u != 0).unwrap_or(0);
            let (target_tok, _, tf) = encode_target_and_exile(gs, pidx, first_tgt, -1, 0, None);
            let n_tgt = targets.iter().filter(|&&u| u != 0).count() as f32 / 3.0;
            ActionObs {
                kind: 4,
                card_tok: cid,
                target_tok,
                exile_tok: 0,
                feats: [
                    tf[0], tf[1], tf[2],
                    0.0, 0.0,
                    tf[3], tf[4], tf[5], 0.0,
                    n_tgt, 0.0, 0.0,
                ],
            }
        }
        Action::Attack { .. } => {
            let mut feats = [0.0; N_ACTION_FEATS];
            feats[10] = 1.0;
            ActionObs {
                kind: 5,
                card_tok: 0,
                target_tok: 0,
                exile_tok: 0,
                feats,
            }
        }
        Action::HeroAttackPatron { target_uid } => {
            let (target_tok, _, tf) = encode_target_and_exile(gs, pidx, target_uid, -1, 0, None);
            ActionObs {
                kind: 6,
                card_tok: me.weapon.as_ref().map(|w| card_tok(w.id)).unwrap_or(0),
                target_tok,
                exile_tok: 0,
                feats: [
                    tf[0], tf[1], 0.0,
                    0.0, 0.0,
                    tf[3], tf[4], tf[5], 0.0,
                    0.0, 1.0, 0.0,
                ],
            }
        }
        Action::ActivateAbility { patron_uid } => {
            let cid = find_patron(gs, patron_uid).map(|(_, pt)| card_tok(pt.id)).unwrap_or(0);
            let mut feats = [0.0; N_ACTION_FEATS];
            feats[11] = 1.0;
            // Distinguish mana-producing vs non-mana ability via card_def if needed.
            let _ = card_def;
            ActionObs {
                kind: 7,
                card_tok: cid,
                target_tok: 0,
                exile_tok: 0,
                feats,
            }
        }
    }
}

pub fn encode_actions(gs: &GameState, pidx: usize, actions: &[Action]) -> Vec<ActionObs> {
    actions.iter().map(|&a| encode_action(gs, pidx, a)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::new_game;
    use crate::registry::id_by_name;
    use crate::state::{CardInst, Flags, Patron};
    use crate::types::Faction;

    fn sample_game() -> GameState {
        let g = id_by_name("Null Golem").unwrap();
        let f = id_by_name("Flame Spear").unwrap();
        let d0 = vec![(g, 20), (f, 20)];
        let d1 = vec![(g, 20), (f, 20)];
        new_game(&d0, Faction::Arcadia, &d1, Faction::Legion, Flags::default(), 123)
    }

    #[test]
    fn state_encoder_hides_opponent_hand_and_deck_identities() {
        let mut gs1 = sample_game();
        let g = id_by_name("Null Golem").unwrap();
        let u0 = gs1.new_uid();
        let u1 = gs1.new_uid();
        gs1.players[0].hand.push(CardInst { uid: u0, id: g, owner: 0, wither_penalty: 0 });
        gs1.players[1].hand.push(CardInst { uid: u1, id: g, owner: 1, wither_penalty: 0 });
        let mut gs2 = gs1.clone();
        // Mutate opponent's hidden hand & deck card IDs while keeping lengths identical.
        let other = id_by_name("Meteor Shower").unwrap();
        for c in gs2.players[1].hand.iter_mut() {
            c.id = other;
        }
        for c in gs2.players[1].main_deck.iter_mut() {
            c.id = other;
        }
        assert_eq!(encode_state(&gs1, 0), encode_state(&gs2, 0));

        // Sanity: player 0's own hand IS reflected.
        gs1.players[0].hand[0].id = other;
        assert_ne!(encode_state(&gs1, 0), encode_state(&gs2, 0));
    }

    #[test]
    fn action_encoder_handles_all_action_variants() {
        let mut gs = sample_game();
        let g_id = id_by_name("Null Golem").unwrap();
        let shackle_id = id_by_name("Shackling Chains").unwrap();
        let uid_opp = gs.new_uid();
        gs.players[1].board.push(Patron {
            uid: uid_opp,
            id: g_id,
            owner: 1,
            controller: 1,
            base_attack: 3,
            max_vitality: 4,
            vitality: 4,
            plus_counters: 0,
            shackle_counters: 0,
            slumber_counters: 0,
            summoning_sick: false,
            tapped: false,
            attacked_this_turn: 0,
            temp_keywords: 0,
            kw_add: 0,
            kw_remove: 0,
            exile_on_destroy: false,
        });
        let ex_uid = gs.new_uid();
        gs.players[0].playable_exile.push((
            CardInst { uid: ex_uid, id: g_id, owner: 0, wither_penalty: 0 },
            1,
        ));
        let gy_uid = gs.new_uid();
        gs.players[0].graveyard.push(CardInst { uid: gy_uid, id: g_id, owner: 0, wither_penalty: 0 });
        let sh_uid = gs.new_uid();
        gs.players[0].hand.push(CardInst { uid: sh_uid, id: shackle_id, owner: 0, wither_penalty: 0 });
        let sh_idx = gs.players[0].hand.len() - 1;

        let acts = vec![
            Action::Pass,
            Action::play(0),
            Action::PlayExile {
                exile_idx: 0,
                target_uid: 0,
                target_pidx: -1,
                target_kind: 0,
                mode: 0,
                alt_mode: 0,
                exile: None,
            },
            Action::PlayGraveyard { gy_idx: 0 },
            Action::PlayShackling { hand_idx: sh_idx, targets: [uid_opp, 0, 0] },
            Action::Attack { attacker_set: 0 },
            Action::HeroAttackPatron { target_uid: uid_opp },
            Action::ActivateAbility { patron_uid: uid_opp },
        ];
        let enc = encode_actions(&gs, 0, &acts);
        assert_eq!(enc.len(), acts.len());
        assert_eq!(enc[0].kind, 0);
        assert_eq!(enc[1].kind, 1);
        assert_ne!(enc[1].card_tok, 0);
        assert_eq!(enc[4].target_tok, card_tok(g_id));
        assert_eq!(enc[6].feats[10], 1.0);
        assert_eq!(enc[7].feats[11], 1.0);
    }
}
