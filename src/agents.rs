//! Decoupled agent policies.
//!
//! All agents implement `Policy` over the engine's enumerated legal actions.
//! This module provides `HeuristicPolicy` (adapted from Python's deck-aware
//! `HeuristicAgent` in `ai.py`) plus shared tactical helpers (exact DFS
//! blocking, combat plays, stack responses, mulligans, discards, and interrupts)
//! reused by `LinearPolicy` and the Monte Carlo / MCTS agents.

use crate::action::{Action, AttackerInfo, ExileCost, Policy};
use crate::card_hooks_impls::FLAME_SPEAR_DAMAGE;
use crate::engine::{
    apply_action_eval, hand_cast_cost, legal_cast_speed, should_send_attacker,
};
use crate::registry::card_def;
use crate::state::{CardInst, GameState, Patron, Player};
use crate::types::*;

// ---------------- Archetype & card-value helpers ----------------

fn player_has_any(p: &Player, ids: &[Card]) -> bool {
    p.hand.iter().any(|c| ids.contains(&c.id))
        || p.main_deck.iter().any(|c| ids.contains(&c.id))
        || p.graveyard.iter().any(|c| ids.contains(&c.id))
        || p.board.iter().any(|pt| ids.contains(&pt.id))
}

fn is_control_ankhena(p: &Player) -> bool {
    p.color == Faction::Ankhena
        && player_has_any(p, &[Card::EmbalmedCorpse, Card::EntropicReversal, Card::WarpedReality])
}

fn is_enrage_legion(p: &Player) -> bool {
    p.color == Faction::Legion
        && player_has_any(p, &[Card::WartornBarbarian, Card::Scorn, Card::ShacklingChains])
}

/// Mirror Python's `_card_keep_value`: higher means harder to pitch/exile.
pub(crate) fn card_keep_value(gs: &GameState, pidx: usize, c: &CardInst) -> f32 {
    let p = &gs.players[pidx];
    match c.id {
        Card::PrismaticCrystal => {
            if p.sources_total >= 7 {
                2.5
            } else {
                5.0
            }
        }
        Card::EntropicReversal => {
            if p.main_deck.len() <= 10 {
                8.0
            } else {
                2.5
            }
        }
        Card::DestroyerOfTimelines => {
            if p.main_deck.len() <= 8 {
                9.0
            } else {
                3.5
            }
        }
        Card::Kingslayer | Card::GalacticCollapse | Card::MeteorShower | Card::OmegaDefender | Card::Banish => 7.5,
        Card::TimelessChampion | Card::SlumberingDragon | Card::TheGodrays | Card::AlphaDefender
        | Card::WartornBarbarian => 6.5,
        Card::FlameSpear | Card::FlashOfKnowledge | Card::TimePassage | Card::SandSpear | Card::ChainedDragon
        | Card::Minotaur | Card::ManaSlice => 5.5,
        Card::ShacklingChains | Card::ThrivingTrades | Card::GreedyGoblin | Card::ScholarOfArcadia
        | Card::JunkGolem => 2.0,
        _ => 4.0,
    }
}

/// Threat score of a patron (mirrors Python's `_threat_score`).
pub(crate) fn patron_threat(gs: &GameState, pt: &Patron) -> f32 {
    if pt.is_asleep() {
        let base = pt.base_attack as f32 + pt.max_vitality as f32 * 0.5;
        return base / (pt.slumber_counters + 1).max(1) as f32;
    }
    let mut s = pt.current_attack(gs) as f32 * 2.2 + pt.vitality as f32 * 0.9;
    let kw = pt.keyword_mask();
    if kw & Keywords::CLEAVING != 0 {
        s += 3.0;
    }
    if kw & Keywords::FIRST_STRIKE != 0 {
        s += 2.0;
    }
    if kw & Keywords::VINDICATOR != 0 {
        s += 2.0;
    }
    if kw & Keywords::SPELLGUARD != 0 {
        s += 2.0;
    }
    match pt.id {
        Card::TimelineRemnant => s += 4.5,
        Card::WartornBarbarian => s += 3.5 + pt.plus_counters as f32 * 1.5,
        Card::ChainedDragon => s += 3.5,
        Card::FruitOfEternality => s += 2.5,
        Card::DestroyerOfTimelines => s += 2.0,
        _ => {}
    }
    if kw & Keywords::FEEBLE != 0 {
        s -= 1.0;
    }
    s
}

// ---------------- Shared mulligan, discard, and interrupt policies ----------------

/// Deck- and matchup-aware mulligan (mirrors Python `choose_mulligan`).
pub fn heuristic_mulligan(gs: &GameState, pidx: usize) -> Vec<usize> {
    let p = &gs.players[pidx];
    let opp_color = gs.players[1 - pidx].color;
    let enrage = is_enrage_legion(p);
    let ctrl_ankh = is_control_ankhena(p);

    let has_in_hand = |ids: &[Card]| p.hand.iter().any(|c| ids.contains(&c.id));
    let mut seen: Vec<Card> = Vec::new();
    let mut toss = Vec::new();

    for (i, c) in p.hand.iter().enumerate() {
        let id = c.id;
        let dup = seen.contains(&id);
        let keep = match p.color {
            Faction::Legion if !enrage => {
                matches!(
                    id,
                    Card::ScarletDefect
                        | Card::CrimsonCavalier
                        | Card::CrimsonStainedAxe
                        | Card::HeedlessLegionnaire
                        | Card::GreedyGoblin
                ) || (id == Card::FlameSpear && opp_color == Faction::Ankhena)
                    || (id == Card::Flurry && opp_color == Faction::Arcadia)
                    || (id == Card::ScarletVanguard && has_in_hand(&[Card::Flurry]))
            }
            Faction::Legion => {
                matches!(
                    id,
                    Card::ScarletDefect
                        | Card::ScarletVanguard
                        | Card::HeedlessLegionnaire
                        | Card::ChainedDragon
                ) || (id == Card::Flurry
                    && has_in_hand(&[Card::ScarletVanguard, Card::WartornBarbarian, Card::ChainedDragon]))
                    || (id == Card::Scorn && has_in_hand(&[Card::ChainedDragon]))
                    || (id == Card::FlameSpear && opp_color == Faction::Legion)
            }
            Faction::Ankhena if !ctrl_ankh => {
                matches!(
                    id,
                    Card::DustboundScavenger
                        | Card::DisplacedWarrior
                        | Card::FruitOfEternality
                        | Card::TimePassage
                ) || (id == Card::SandSpear && !dup)
                    || (id == Card::TheGodrays && opp_color == Faction::Legion && !dup)
                    || (id == Card::ShiftingEntropy && opp_color == Faction::Arcadia && !dup)
            }
            Faction::Ankhena => {
                matches!(
                    id,
                    Card::EmbalmedCorpse
                        | Card::DustboundScavenger
                        | Card::FruitOfEternality
                        | Card::TimePassage
                ) || (id == Card::TheGodrays && opp_color == Faction::Legion && !dup)
                    || (id == Card::ShiftingEntropy && opp_color == Faction::Arcadia && !dup)
                    || (id == Card::WarpedReality && opp_color == Faction::Arcadia && !dup)
            }
            Faction::Arcadia => {
                matches!(
                    id,
                    Card::ScholarOfArcadia
                        | Card::ClairvoyantMage
                        | Card::ManaShield
                        | Card::BetaDefender
                        | Card::NullGolem
                        | Card::ManabornCentipede
                ) || (id == Card::ManaSlice && (opp_color == Faction::Legion || !dup))
                    || (id == Card::AncientProphecy && opp_color == Faction::Legion && !dup)
                    || (id == Card::FlashOfKnowledge && !dup)
            }
            Faction::Neutral => gs.printed_total_cost(c.id) <= 3,
        };
        if keep {
            if !dup {
                seen.push(id);
            }
        } else {
            toss.push(i);
        }
    }
    toss
}

/// Discard the lowest-keep-value cards first (mirrors Python `choose_discards`).
pub fn heuristic_discards(gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
    let hand = &gs.players[pidx].hand;
    let mut idx: Vec<usize> = (0..hand.len()).collect();
    idx.sort_by(|&a, &b| {
        let ka = card_keep_value(gs, pidx, &hand[a]);
        let kb = card_keep_value(gs, pidx, &hand[b]);
        ka.partial_cmp(&kb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| gs.printed_total_cost(hand[a].id).cmp(&gs.printed_total_cost(hand[b].id)))
    });
    idx.into_iter().take(n).collect()
}

/// Scarlet Outrider life-payment decision (mirrors Python `should_outrider_pay`).
pub fn heuristic_outrider_pay(gs: &GameState, pidx: usize, cost_dmg: i32) -> bool {
    let p = &gs.players[pidx];
    let h = gs.hardened_amount();
    let net = (cost_dmg - h).max(0);
    if net >= p.vitality - 2 {
        return false;
    }
    (cost_dmg <= 3 && p.vitality >= 10) || (cost_dmg <= 5 && p.vitality >= 16)
}

/// Sand Monster interrupt decision (mirrors Python `should_sand_monster`).
pub fn heuristic_sand_monster(gs: &GameState, pidx: usize, spell_id: CardId) -> bool {
    let d = card_def(spell_id);
    if d.is_token {
        return false;
    }
    if matches!(
        d.id,
        Card::GalacticCollapse
            | Card::MeteorShower
            | Card::Lightning
            | Card::Banish
            | Card::FlameSpear
            | Card::Decapitate
            | Card::AncientProphecy
            | Card::FlashOfKnowledge
            | Card::Dispell
            | Card::SpoilsOfWar
            | Card::ShacklingChains
            | Card::Retrospection
            | Card::DeathWard
    ) {
        return true;
    }
    if d.id == Card::ManaShield && gs.active_player == pidx {
        return true;
    }
    if matches!(d.id, Card::Scorn | Card::Flurry) {
        let opp = 1 - pidx;
        let opp_enrage = gs.players[opp].board.iter().any(|pt| {
            !pt.is_asleep()
                && matches!(pt.id, Card::ChainedDragon | Card::WartornBarbarian | Card::ScarletVanguard)
        });
        let my_1hp = gs.players[pidx]
            .board
            .iter()
            .any(|pt| !pt.is_asleep() && pt.vitality == 1);
        if opp_enrage || my_1hp {
            return true;
        }
    }
    gs.printed_total_cost(spell_id) >= 3
}

/// Dispell interrupt decision (mirrors Python `should_cast_dispell`).
pub fn heuristic_cast_dispell(gs: &GameState, pidx: usize, perm_id: CardId) -> bool {
    if matches!(
        perm_id,
        Card::DeathWard | Card::TheGodrays | Card::ShiftingEntropy | Card::Lightning
    ) {
        return true;
    }
    if perm_id == Card::WarpedReality {
        let p = &gs.players[pidx];
        return (p.hand.len() as i32) > p.sources_total + 1;
    }
    false
}

/// Predict(X) decision (mirrors Python `choose_predict`).
pub fn heuristic_predict(
    gs: &GameState,
    pidx: usize,
    top: &[CardInst],
    is_prophecy: bool,
) -> (Vec<usize>, Vec<usize>) {
    let p = &gs.players[pidx];
    if is_prophecy {
        let mut ranked: Vec<(usize, f32)> = top
            .iter()
            .enumerate()
            .map(|(i, c)| (i, card_keep_value(gs, pidx, c)))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let opp_threat: i32 = gs.players[1 - pidx]
            .board
            .iter()
            .filter(|pt| !pt.is_asleep())
            .map(|pt| pt.current_attack(gs))
            .sum();
        if top.len() == 3
            && matches!(top[ranked[0].0].id, Card::GalacticCollapse | Card::MeteorShower)
            && p.sources_total >= 7
            && opp_threat < 8
        {
            return (vec![ranked[0].0], vec![ranked[1].0, ranked[2].0]);
        }
        return (Vec::new(), (0..top.len()).collect());
    }
    let mut keep: Vec<(usize, f32)> = Vec::new();
    let mut bot: Vec<usize> = Vec::new();
    for (i, c) in top.iter().enumerate() {
        let val = card_keep_value(gs, pidx, c);
        if gs.printed_total_cost(c.id) > p.sources_total + 3 && p.vitality < 18 {
            bot.push(i);
        } else if val >= 4.5 {
            keep.push((i, val));
        } else {
            bot.push(i);
        }
    }
    keep.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    (keep.into_iter().map(|(i, _)| i).collect(), bot)
}

/// Opponent Predict(X) decision (mirrors Python `choose_predict_opponent`).
pub fn heuristic_predict_opponent(
    gs: &GameState,
    _pidx: usize,
    opp_idx: usize,
    top: &[CardInst],
) -> (Vec<usize>, Vec<usize>) {
    let mut keep: Vec<(usize, f32)> = Vec::new();
    let mut bot: Vec<usize> = Vec::new();
    for (i, c) in top.iter().enumerate() {
        let val = card_keep_value(gs, opp_idx, c);
        if val >= 5.0 {
            bot.push(i);
        } else {
            keep.push((i, val));
        }
    }
    keep.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    (keep.into_iter().map(|(i, _)| i).collect(), bot)
}

/// Dustbound Scavenger Bloom mode (mirrors Python `choose_scavenger_mode`).
pub fn heuristic_scavenger_mode(gs: &GameState, pidx: usize) -> bool {
    let p = &gs.players[pidx];
    let ctrl_ankh = is_control_ankhena(p);
    if p.main_deck.len() <= 2 {
        return !ctrl_ankh && p.graveyard.iter().any(|c| c.def().is_slumber_card);
    }
    if ctrl_ankh || p.graveyard.len() < 10 {
        return false;
    }
    let has_drag_in_hand = p.hand.iter().any(|c| c.id == Card::SlumberingDragon);
    !has_drag_in_hand && p.graveyard.iter().any(|c| c.id == Card::SlumberingDragon)
}

/// Sentinel of Ritual Bloom counter target (mirrors Python `choose_sentinel_target`).
pub fn heuristic_sentinel_target(
    gs: &GameState,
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
        .find(|pt| !pt.is_asleep() && pt.plus_counters > 0)
    {
        return Some((pidx, pt.uid, 1));
    }
    None
}

/// Chained Dragon Enrage target (mirrors Python `choose_chained_dragon_target`).
pub fn heuristic_chained_dragon_target(
    gs: &GameState,
    pidx: usize,
    dmg: i32,
) -> (bool, usize, u32) {
    let opp = 1 - pidx;
    let p_opp = &gs.players[opp];
    let h = gs.hardened_amount();
    let eff = (dmg - h).max(0);
    if eff >= p_opp.vitality {
        return (true, opp, 0);
    }
    if let Some(pt) = p_opp
        .board
        .iter()
        .filter(|pt| !pt.is_asleep() && pt.vitality > 0 && pt.vitality <= eff && patron_threat(gs, pt) >= 7.0)
        .max_by(|a, b| {
            patron_threat(gs, a)
                .partial_cmp(&patron_threat(gs, b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    {
        return (false, opp, pt.uid);
    }
    (true, opp, 0)
}

/// Lightning Arena draw-phase choice (mirrors Python `choose_lightning_option`).
pub fn heuristic_lightning_option(gs: &GameState, pidx: usize) -> u8 {
    let p = &gs.players[pidx];
    let h = gs.hardened_amount();
    let dmg2 = (2 - h).max(0);
    if dmg2 == 0 {
        return 0;
    }
    let dmg12 = (12 - h).max(0);
    if p.vitality <= dmg2 && p.sources_total >= 2 && gs.can_pay(pidx, 0, 2) {
        return 1;
    }
    if p.color != Faction::Arcadia
        && p.vitality >= dmg12 + 12
        && gs.players[1 - pidx].vitality <= 14
    {
        return 2;
    }
    if p.vitality <= 10 && p.sources_total >= 6 && gs.can_pay(pidx, 0, 2) {
        return 1;
    }
    0
}

// ---------------- Shared exact DFS blocking ----------------

fn score_single_block(
    gs: &GameState,
    def: usize,
    info: &AttackerInfo,
    blk: &Patron,
    h: i32,
    must_survive: bool,
) -> f32 {
    let p_def = &gs.players[def];
    let opp = 1 - def;
    let atk_dmg = info.attack;
    let atk_fs = info.keywords & Keywords::FIRST_STRIKE != 0;
    let atk_cl = info.keywords & Keywords::CLEAVING != 0;
    let blk_dmg = blk.current_attack(gs);

    let face_if_unblocked = (atk_dmg - h).max(0);
    let face_if_blocked = if atk_cl {
        let excess = (atk_dmg - (blk.vitality + h)).max(0);
        (excess - h).max(0)
    } else {
        0
    };
    let saved_hp = face_if_unblocked - face_if_blocked;

    let blk_dies = (atk_dmg - h).max(0) >= blk.vitality;
    let atk_dies =
        !info.is_hero && !(atk_fs && blk_dies) && (blk_dmg - h).max(0) >= info.vitality;

    let chained_bonus = if blk.id == Card::ChainedDragon && atk_dmg > 0 {
        (atk_dmg - h).clamp(0, 3) as f32 * 1.3
    } else {
        0.0
    };

    let mut blk_loss = if blk_dies {
        patron_threat(gs, blk)
    } else {
        (atk_dmg - h).max(0) as f32 * 0.25
    };
    if info.is_hero
        && gs.players[opp]
            .weapon
            .as_ref()
            .is_some_and(|w| w.id == Card::SandSpear)
    {
        blk_loss += patron_threat(gs, blk) * 0.6;
    }

    let atk_gain = if atk_dies {
        gs.find_patron(info.uid)
            .map_or(0.0, |(p, i)| patron_threat(gs, &gs.players[p].board[i]))
    } else {
        0.0
    };

    let hp_weight = if face_if_unblocked >= p_def.vitality {
        10.0
    } else if p_def.vitality <= 12 || must_survive {
        2.6
    } else if p_def.vitality <= 20 {
        1.5
    } else {
        0.9
    };

    saved_hp as f32 * hp_weight + atk_gain + chained_bonus - blk_loss
}

/// Shared blocking logic: exact DFS over small boards (matching Python's
/// `_exact_block_search`), with a greedy fallback on large boards.
pub fn heuristic_block_plan(
    gs: &GameState,
    def: usize,
    attackers: &[AttackerInfo],
) -> Vec<Option<u32>> {
    let h = gs.hardened_amount();
    let avail: Vec<&Patron> = gs.players[def]
        .board
        .iter()
        .filter(|p| p.can_block())
        .collect();
    let mut plan = vec![None; attackers.len()];
    if avail.is_empty() {
        return plan;
    }

    let mut open_positions: Vec<(usize, &AttackerInfo)> = attackers
        .iter()
        .enumerate()
        .filter(|(_, info)| {
            info.keywords & Keywords::MENACING == 0
                && ((info.attack - h).max(0) > 0 || info.is_hero)
        })
        .collect();
    if open_positions.is_empty() {
        return plan;
    }

    if open_positions.len() <= 4 && avail.len() <= 5 {
        let def_vit = gs.players[def].vitality;
        let total_unblocked: i32 = open_positions
            .iter()
            .map(|(_, info)| (info.attack - h).max(0))
            .sum();
        let must_survive = total_unblocked >= def_vit;

        struct DfsCtx<'a> {
            gs: &'a GameState,
            def: usize,
            open: &'a [(usize, &'a AttackerInfo)],
            avail: &'a [&'a Patron],
            h: i32,
            def_vit: i32,
            must_survive: bool,
            best_score: f32,
            best_assign: Vec<Option<u32>>,
        }

        fn dfs(
            ctx: &mut DfsCtx<'_>,
            idx: usize,
            used_mask: u32,
            cur_score: f32,
            cur_unblocked: i32,
            cur_assign: &mut Vec<Option<u32>>,
        ) {
            if idx == ctx.open.len() {
                let survival_bonus = if ctx.must_survive && cur_unblocked < ctx.def_vit {
                    500.0
                } else {
                    0.0
                };
                if cur_score + survival_bonus > ctx.best_score {
                    ctx.best_score = cur_score + survival_bonus;
                    ctx.best_assign.clone_from(cur_assign);
                }
                return;
            }
            let (_, info) = ctx.open[idx];
            let net_face = (info.attack - ctx.h).max(0);
            cur_assign[idx] = None;
            dfs(
                ctx,
                idx + 1,
                used_mask,
                cur_score,
                cur_unblocked + net_face,
                cur_assign,
            );

            let atk_cl = info.keywords & Keywords::CLEAVING != 0;
            for (bi, &blk) in ctx.avail.iter().enumerate() {
                if used_mask & (1 << bi) != 0 {
                    continue;
                }
                let sc = score_single_block(ctx.gs, ctx.def, info, blk, ctx.h, ctx.must_survive);
                let face_after = if atk_cl {
                    ((info.attack - (blk.vitality + ctx.h)).max(0) - ctx.h).max(0)
                } else {
                    0
                };
                cur_assign[idx] = Some(blk.uid);
                dfs(
                    ctx,
                    idx + 1,
                    used_mask | (1 << bi),
                    cur_score + sc,
                    cur_unblocked + face_after,
                    cur_assign,
                );
            }
            cur_assign[idx] = None;
        }

        let n_open = open_positions.len();
        let mut ctx = DfsCtx {
            gs,
            def,
            open: &open_positions,
            avail: &avail,
            h,
            def_vit,
            must_survive,
            best_score: 0.0,
            best_assign: vec![None; n_open],
        };
        let mut cur = vec![None; n_open];
        dfs(&mut ctx, 0, 0, 0.0, 0, &mut cur);
        for (idx, &(pos, _)) in open_positions.iter().enumerate() {
            plan[pos] = ctx.best_assign[idx];
        }
        return plan;
    }

    // Greedy fallback for huge boards (>5 open attackers or >6 blockers).
    open_positions.sort_by_key(|&(_, info)| -((info.attack - h).max(0)));
    let mut used = vec![false; avail.len()];
    let def_vit = gs.players[def].vitality;
    for (pos, info) in open_positions {
        let net_face = (info.attack - h).max(0);
        let must_survive = net_face >= def_vit - 6;
        let mut best: Option<(usize, f32)> = None;
        for (bi, &blk) in avail.iter().enumerate() {
            if used[bi] {
                continue;
            }
            let sc = score_single_block(gs, def, info, blk, h, must_survive);
            if sc > 0.0 && best.is_none_or(|(_, bsc)| sc > bsc) {
                best = Some((bi, sc));
            }
        }
        if let Some((bi, _)) = best {
            used[bi] = true;
            plan[pos] = Some(avail[bi].uid);
        }
    }
    plan
}

// ---------------- Shared combat window & stack response ----------------

/// Shared combat tactics (mirrors Python `defender_window` and
/// `attacker_after_blockers`). Index 0 in `actions` is always Pass.
pub fn heuristic_combat_play(
    gs: &GameState,
    pidx: usize,
    attackers: &[AttackerInfo],
    before_blockers: bool,
    actions: &[Action],
) -> usize {
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    let h = gs.hardened_amount();

    // Attacker after blockers: remove dangerous assigned blockers.
    if pidx == gs.active_player && !before_blockers {
        for (i, action) in actions.iter().enumerate() {
            let Action::PlayCard {
                hand_idx,
                target_uid,
                ..
            } = *action
            else {
                continue;
            };
            let Some(a) = attackers.iter().find(|a| a.blocker_uid == Some(target_uid)) else {
                continue;
            };
            if gs.stack.iter().any(|item| item.target_uid == target_uid) {
                continue;
            }
            let Some((side, j)) = gs.find_patron(target_uid) else {
                continue;
            };
            let pt = &gs.players[side].board[j];
            match p.hand[hand_idx].id {
                Card::Decapitate if a.attack > h => return i,
                Card::FlameSpear
                    if pt.vitality <= (FLAME_SPEAR_DAMAGE - h).max(0)
                        && (a.attack >= 4
                            || gs.players[opp].vitality
                                <= a.attack
                                    + (FLAME_SPEAR_DAMAGE - pt.vitality - 2 * h).max(0)) =>
                {
                    return i
                }
                _ => {}
            }
        }
        return 0;
    }

    if pidx == gs.active_player {
        return 0;
    }

    // Defender after blockers: Mana Slice to finish off a blocked attacker for 0 net mana.
    if !before_blockers {
        let slice_dmg = (2 - h).max(0);
        if slice_dmg > 0 {
            let mut best_msl: Option<(usize, f32)> = None;
            for (i, action) in actions.iter().enumerate() {
                let Action::PlayCard {
                    hand_idx,
                    target_uid,
                    ..
                } = *action
                else {
                    continue;
                };
                if p.hand[hand_idx].id != Card::ManaSlice {
                    continue;
                }
                let Some(a) = attackers
                    .iter()
                    .find(|a| !a.is_hero && a.uid == target_uid && a.blocker_uid.is_some())
                else {
                    continue;
                };
                let Some((side, j)) = gs.find_patron(target_uid) else {
                    continue;
                };
                let atk_pt = &gs.players[side].board[j];
                if atk_pt.id == Card::ChainedDragon {
                    continue;
                }
                let Some(buid) = a.blocker_uid else { continue };
                let Some((bside, bj)) = gs.find_patron(buid) else {
                    continue;
                };
                let blk_dmg = (gs.players[bside].board[bj].current_attack(gs) - h).max(0);
                if a.vitality <= slice_dmg || a.vitality <= slice_dmg + blk_dmg {
                    let th = patron_threat(gs, atk_pt);
                    if best_msl.is_none_or(|(_, bth)| th > bth) {
                        best_msl = Some((i, th));
                    }
                }
            }
            if let Some((i, _)) = best_msl {
                return i;
            }
        }
        return 0;
    }

    // Defender before blockers:
    // 0. Mana Slice kills <= (2-h) HP attacking patron cleanly.
    let slice_dmg = (2 - h).max(0);
    if slice_dmg > 0 {
        let mut best_slice: Option<(usize, f32)> = None;
        for (i, action) in actions.iter().enumerate() {
            let Action::PlayCard {
                hand_idx,
                target_uid,
                ..
            } = *action
            else {
                continue;
            };
            if p.hand[hand_idx].id != Card::ManaSlice {
                continue;
            }
            if let Some(a) = attackers.iter().find(|a| !a.is_hero && a.uid == target_uid) {
                if a.vitality <= slice_dmg {
                    if let Some((side, j)) = gs.find_patron(target_uid) {
                        let pt = &gs.players[side].board[j];
                        if pt.id != Card::ChainedDragon {
                            let th = patron_threat(gs, pt);
                            if best_slice.is_none_or(|(_, bth)| th > bth) {
                                best_slice = Some((i, th));
                            }
                        }
                    }
                }
            }
        }
        if let Some((i, _)) = best_slice {
            return i;
        }
    }

    let incoming: i32 = attackers.iter().map(|a| (a.attack - h).max(0)).sum();
    let n_blockers = p.board.iter().filter(|pt| pt.can_block()).count();
    let need_blockers =
        incoming >= p.vitality - 6 || (attackers.len() > n_blockers && incoming >= 3);
    let useful_block = attackers.iter().any(|a| {
        a.attack > h
            && a.keywords & Keywords::MENACING == 0
            && (a.attack >= 3 || incoming >= p.vitality - 8)
    });
    if !need_blockers || !useful_block {
        return 0;
    }

    // Check Prismatic Crystal if +1 colored mana unlocks Alpha/Omega/Beta/Mana Shield.
    if let Some(pc_i) = actions.iter().position(|a| {
        matches!(*a, Action::PlayCard { hand_idx, .. } if p.hand[hand_idx].id == Card::PrismaticCrystal)
    }) {
        let avail_col = p.available_colored_mana();
        let avail_tot = p.available_total_mana();
        let unlocks_def = p.hand.iter().any(|c| {
            let (col, gray) = gs.card_cost(pidx, c.id);
            let need = col + gray;
            let want = match c.id {
                Card::AlphaDefender => incoming >= p.vitality - 8,
                Card::OmegaDefender | Card::BetaDefender | Card::ManaShield => true,
                _ => false,
            };
            want && !gs.can_pay(pidx, col, gray) && avail_col + 1 >= col && avail_tot + 1 >= need
        });
        if unlocks_def {
            return pc_i;
        }
    }

    // 1. Alpha Defender if big attacker (atk >= 3 or hero) or near lethal incoming.
    let alpha_needed =
        incoming >= p.vitality - 8 || attackers.iter().any(|a| a.is_hero || a.attack >= 3);
    if alpha_needed {
        let alpha = actions
            .iter()
            .enumerate()
            .filter_map(|(i, action)| {
                let Action::PlayCard {
                    hand_idx,
                    exile: Some(exile),
                    ..
                } = action
                else {
                    return None;
                };
                if p.hand.get(*hand_idx)?.id != Card::AlphaDefender {
                    return None;
                }
                let key = match exile {
                    ExileCost::Hand(uid) => {
                        let c = p.hand.iter().find(|c| c.uid == *uid)?;
                        (2, (card_keep_value(gs, pidx, c) * 100.0) as i32)
                    }
                    ExileCost::Board(uid) => match p.board.iter().find(|pt| pt.uid == *uid) {
                        Some(pt) => match pt.id {
                            Card::ManaShieldToken => (0, 0),
                            Card::ScholarOfArcadia | Card::ClairvoyantMage => {
                                (1, pt.current_attack(gs) * 2 + pt.vitality)
                            }
                            _ => (3, pt.current_attack(gs) * 2 + pt.vitality),
                        },
                        None => (4, 0),
                    },
                };
                Some((i, key))
            })
            .min_by_key(|&(_, key)| key)
            .map(|(i, _)| i);
        if let Some(i) = alpha {
            return i;
        }
    }

    // 2. Mana Shield > Beta Defender > Omega Defender.
    for preferred in [Card::ManaShield, Card::BetaDefender, Card::OmegaDefender] {
        if let Some(i) = actions.iter().position(|a| {
            matches!(*a, Action::PlayCard { hand_idx, .. } if p.hand[hand_idx].id == preferred)
        }) {
            return i;
        }
    }
    0
}

fn best_banish_target(gs: &GameState, pidx: usize, min_score: f32) -> Option<(u32, usize, u8, f32)> {
    let opp = 1 - pidx;
    let p_opp = &gs.players[opp];
    let mut best_sc = min_score;
    let mut best: Option<(u32, usize, u8, f32)> = None;

    if let Some(w) = p_opp.weapon.as_ref() {
        let w_sc = if w.id == Card::Kingslayer { 15.0 } else { 11.0 };
        if w_sc >= best_sc {
            best_sc = w_sc;
            best = Some((w.uid, opp, 3, w_sc));
        }
    }
    for pt in &p_opp.board {
        if !pt.can_be_targeted_by_spell(false) || pt.def().immune_exile_obliterate {
            continue;
        }
        let sc = patron_threat(gs, pt);
        if sc >= best_sc {
            best_sc = sc;
            best = Some((pt.uid, opp, 1, sc));
        }
    }
    for n in &p_opp.nodes {
        let n_sc = if matches!(n.id, Card::TheGodrays | Card::ShiftingEntropy) {
            8.5
        } else {
            5.0
        };
        if n_sc >= best_sc {
            best_sc = n_sc;
            best = Some((n.uid, opp, 4, n_sc));
        }
    }
    best
}

fn can_cast_in_response(gs: &GameState, pidx: usize, hand_idx: usize) -> Option<(i32, i32)> {
    let c = gs.players[pidx].hand.get(hand_idx)?;
    legal_cast_speed(gs, pidx, c.id)?;
    let (col, gray) = hand_cast_cost(gs, pidx, c.id, 0)?;
    gs.can_pay(pidx, col, gray).then_some((col, gray))
}

/// Stack response window (mirrors Python `respond_to_stack`).
pub fn heuristic_respond_to_stack(gs: &GameState, pidx: usize) -> Option<Action> {
    let top = gs.stack.last()?;
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    let p_opp = &gs.players[opp];
    let h = gs.hardened_amount();
    let opp_on_stack = gs.stack.iter().any(|s| s.controller != pidx);
    let can_fok_window = pidx != gs.active_player || opp_on_stack;
    let opp_top = pidx != gs.active_player && top.controller == opp;

    // 0. Prismatic Crystal to unlock Flash of Knowledge or Banish on opponent's turn.
    if let Some(pc_i) = p.hand.iter().position(|c| c.id == Card::PrismaticCrystal) {
        if can_cast_in_response(gs, pidx, pc_i).is_some() {
            let avail_col = p.available_colored_mana();
            let avail_tot = p.available_total_mana();
            let mut need_pc = false;
            if can_fok_window {
                if let Some(fok_c) = p.hand.iter().find(|c| c.id == Card::FlashOfKnowledge) {
                    if legal_cast_speed(gs, pidx, fok_c.id).is_some() {
                        if let Some((col, gray)) = hand_cast_cost(gs, pidx, fok_c.id, 0) {
                            if !gs.can_pay(pidx, col, gray)
                                && avail_col + 1 >= col
                                && avail_tot + 1 >= col + gray
                            {
                                need_pc = true;
                            }
                        }
                    }
                }
            }
            if !need_pc && opp_top {
                if let Some(ban_c) = p.hand.iter().find(|c| c.id == Card::Banish) {
                    if legal_cast_speed(gs, pidx, ban_c.id).is_some() {
                        if let Some((col, gray)) = hand_cast_cost(gs, pidx, ban_c.id, 0) {
                            if !gs.can_pay(pidx, col, gray)
                                && avail_col + 1 >= col
                                && avail_tot + 1 >= col + gray
                                && best_banish_target(gs, pidx, 9.5).is_some()
                            {
                                need_pc = true;
                            }
                        }
                    }
                }
            }
            if need_pc {
                return Some(Action::play(pc_i));
            }
        }
    }

    // 1. Flash of Knowledge interrupt, reserving mana if combat lethal threatens.
    if can_fok_window {
        if let Some(fok_i) = p.hand.iter().position(|c| c.id == Card::FlashOfKnowledge) {
            if let Some((fok_col, _)) = can_cast_in_response(gs, pidx, fok_i) {
                let mut reserve = 0;
                let opp_board_atk: i32 = p_opp
                    .board
                    .iter()
                    .filter(|pt| !pt.is_asleep())
                    .map(|pt| pt.current_attack(gs))
                    .sum();
                if opp_board_atk >= p.vitality - 6 {
                    if p.hand.iter().any(|c| c.id == Card::AlphaDefender)
                        && p.untapped_sources() >= 6
                    {
                        reserve = 6;
                    } else if p.hand.iter().any(|c| c.id == Card::ManaShield) {
                        reserve = (p.sources_total - 6).max(1);
                    } else if p.hand.iter().any(|c| c.id == Card::BetaDefender) {
                        reserve = 2;
                    }
                }
                if p.available_colored_mana() - fok_col >= reserve {
                    return Some(Action::play(fok_i));
                }
            }
        }
    }

    if !opp_top {
        return None;
    }

    // 2. Banish high-value target on opponent's turn.
    if let Some(ban_i) = p.hand.iter().position(|c| c.id == Card::Banish) {
        if can_cast_in_response(gs, pidx, ban_i).is_some() {
            if let Some((uid, tp, kind, _)) = best_banish_target(gs, pidx, 9.5) {
                return Some(Action::play_at(ban_i, uid, tp as i32, kind, 0));
            }
        }
    }

    // 3. Fast removal / burn on opponent's turn: Decapitate, Flame Spear (v1), Time Passage, Mana Slice.
    if let Some(dec_i) = p.hand.iter().position(|c| c.id == Card::Decapitate) {
        if can_cast_in_response(gs, pidx, dec_i).is_some() {
            if let Some(pt) = p_opp
                .board
                .iter()
                .filter(|pt| {
                    pt.can_be_targeted_by_spell(false)
                        && pt.is_damaged()
                        && !pt.def().immune_exile_obliterate
                        && patron_threat(gs, pt) >= 5.5
                })
                .max_by(|a, b| {
                    patron_threat(gs, a)
                        .partial_cmp(&patron_threat(gs, b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                return Some(Action::play_target(dec_i, pt.uid));
            }
        }
    }

    if let Some(fs_i) = p.hand.iter().position(|c| c.id == Card::FlameSpear) {
        if can_cast_in_response(gs, pidx, fs_i).is_some() {
            let eff = (FLAME_SPEAR_DAMAGE - h).max(0);
            if let Some(my_cd) = p.board.iter().find(|pt| {
                pt.id == Card::ChainedDragon
                    && pt.can_be_targeted_by_spell(false)
                    && pt.vitality > eff
            }) {
                if (6 - h).max(0) >= p_opp.vitality
                    || p_opp.board.is_empty()
                    || p_opp.board.iter().any(|pt| pt.shackle_counters > 0)
                {
                    return Some(Action::play_target(fs_i, my_cd.uid));
                }
            }
            let best_tgt = p_opp
                .board
                .iter()
                .filter(|pt| pt.can_be_targeted_by_spell(false) && pt.id != Card::ChainedDragon)
                .filter_map(|pt| {
                    let needed = pt.vitality + h;
                    let cleave = (FLAME_SPEAR_DAMAGE - needed).max(0);
                    let cleave_face = (cleave - h).max(0);
                    let kills = eff >= pt.vitality;
                    if !(kills || cleave_face >= p_opp.vitality || pt.shackle_counters > 0) {
                        return None;
                    }
                    let mut val = if kills { patron_threat(gs, pt) } else { 2.5 }
                        + cleave_face as f32 * 1.4;
                    if cleave_face >= p_opp.vitality {
                        val += 100.0;
                    }
                    Some((pt.uid, val))
                })
                .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((uid, _)) = best_tgt {
                return Some(Action::play_target(fs_i, uid));
            }
        }
    }

    if let Some(tp_i) = p.hand.iter().position(|c| c.id == Card::TimePassage) {
        if can_cast_in_response(gs, pidx, tp_i).is_some()
            && (p.main_deck.len() as i32) >= gs.flags.time_passage_min_deck
        {
            let dmg = (gs.flags.time_passage_dmg - h).max(0);
            if dmg >= p_opp.vitality {
                return Some(Action::play_at(tp_i, 0, opp as i32, 2, 1));
            }
            if let Some(pt) = p_opp
                .board
                .iter()
                .filter(|pt| pt.can_be_targeted_by_spell(false) && pt.vitality <= dmg)
                .max_by(|a, b| {
                    patron_threat(gs, a)
                        .partial_cmp(&patron_threat(gs, b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                return Some(Action::play_at(tp_i, pt.uid, opp as i32, 1, 1));
            }
        }
    }

    if let Some(msl_i) = p.hand.iter().position(|c| c.id == Card::ManaSlice) {
        if can_cast_in_response(gs, pidx, msl_i).is_some() {
            let dmg = (2 - h).max(0);
            if let Some(pt) = p_opp
                .board
                .iter()
                .filter(|pt| {
                    pt.can_be_targeted_by_spell(false)
                        && pt.id != Card::ChainedDragon
                        && pt.vitality <= dmg
                        && patron_threat(gs, pt) >= 4.0
                })
                .max_by(|a, b| {
                    patron_threat(gs, a)
                        .partial_cmp(&patron_threat(gs, b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            {
                return Some(Action::play_target(msl_i, pt.uid));
            }
        }
    }

    None
}

// ---------------- Main-phase heuristic evaluation ----------------

fn hold_mana_budget(gs: &GameState, pidx: usize) -> i32 {
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    let p_opp = &gs.players[opp];
    if gs.has_timeline_remnant(opp) {
        return 0;
    }
    let opp_has_board = p_opp.board.iter().any(|pt| !pt.is_asleep());

    if p.color == Faction::Arcadia {
        let mut hold = 0;
        let (fok_min_src, fok_hold) = if gs.flags.flash_of_knowledge_mode == 0 {
            (2, 1)
        } else {
            (4, 2)
        };
        if p.hand.iter().any(|c| c.id == Card::FlashOfKnowledge)
            && p.sources_total >= fok_min_src
            && p.hand.len() <= 7
        {
            hold = hold.max(fok_hold);
        }
        if p.hand.iter().any(|c| c.id == Card::ManaSlice)
            && (opp_has_board || p_opp.color == Faction::Legion)
        {
            hold = hold.max(1);
        }
        if opp_has_board || p_opp.sources_total >= 3 {
            if p.hand.iter().any(|c| c.id == Card::ManaShield) {
                hold = hold.max((p.sources_total - 6).max(1));
            }
            if p.hand.iter().any(|c| c.id == Card::BetaDefender) {
                hold = hold.max(2);
            }
            if p.hand.iter().any(|c| c.id == Card::Banish)
                && best_banish_target(gs, pidx, 7.5).is_some()
            {
                hold = hold.max(5);
            }
            if p.hand.iter().any(|c| c.id == Card::AlphaDefender)
                && p.sources_total >= 6
                && (!p.board.is_empty() || p.hand.len() > 1)
            {
                let big_threat = p_opp
                    .board
                    .iter()
                    .any(|pt| !pt.is_asleep() && pt.current_attack(gs) >= 4);
                if p.vitality <= 14
                    || (p_opp.color == Faction::Legion && p_opp.sources_total >= 6)
                    || big_threat
                {
                    hold = hold.max(6);
                }
            }
        }
        return hold;
    }

    if p.color == Faction::Ankhena && p.hand.iter().any(|c| c.id == Card::SandMonster) {
        if p_opp.color == Faction::Arcadia && p.sources_total >= 6 && !p.board.is_empty() {
            return 2;
        }
        if p_opp.color == Faction::Legion
            && p.sources_total >= 5
            && !p.board.is_empty()
            && is_control_ankhena(p)
        {
            return 2;
        }
    }
    0
}

fn should_tap_mana_dork(gs: &GameState, pidx: usize, is_colored: bool) -> bool {
    let p = &gs.players[pidx];
    let cur_tot = p.available_total_mana();
    let cur_col = p.available_colored_mana() + i32::from(is_colored);
    for c in &p.hand {
        if matches!(
            c.id,
            Card::DeathWard
                | Card::ShacklingChains
                | Card::Decapitate
                | Card::Scorn
                | Card::Flurry
        ) {
            continue;
        }
        let (col, gray) = gs.card_cost(pidx, c.id);
        let need = col + gray;
        if need == cur_tot + 1 && cur_col >= col {
            if c.id == Card::Drakespotter && need <= 4 {
                continue;
            }
            return true;
        }
    }
    false
}

fn should_use_prismatic_crystal(gs: &GameState, pidx: usize, hold_mana: i32) -> bool {
    let p = &gs.players[pidx];
    let cur_tot = p.available_total_mana();
    let cur_col = p.available_colored_mana();
    for c in &p.hand {
        if c.id == Card::PrismaticCrystal || legal_cast_speed(gs, pidx, c.id).is_none() {
            continue;
        }
        if c.id == Card::GreedyGoblin {
            if let Some((col, gray)) = hand_cast_cost(gs, pidx, c.id, 2) {
                let need = col + gray;
                if !gs.can_pay(pidx, col, gray)
                    && cur_col + 1 >= col
                    && cur_tot + 1 >= need
                    && (hold_mana == 0 || cur_tot + 1 - need >= hold_mana)
                {
                    return true;
                }
            }
            continue;
        }
        let (col, gray) = gs.card_cost(pidx, c.id);
        let need = col + gray;
        if gs.can_pay(pidx, col, gray) || cur_col + 1 < col || cur_tot + 1 < need {
            continue;
        }
        if hold_mana > 0
            && !matches!(
                c.id,
                Card::MeteorShower
                    | Card::Lightning
                    | Card::ScholarOfArcadia
                    | Card::ClairvoyantMage
                    | Card::NullGolem
                    | Card::AncientProphecy
                    | Card::TheGodrays
                    | Card::TimelessChampion
                    | Card::SlumberingDragon
                    | Card::EclipseTheSun
                    | Card::SandSpear
                    | Card::DestroyerOfTimelines
            )
            && cur_tot + 1 - need < hold_mana
        {
            continue;
        }
        return true;
    }
    false
}

fn score_card_play(
    gs: &GameState,
    pidx: usize,
    c: &CardInst,
    target_uid: u32,
    target_pidx: i32,
    target_kind: u8,
    mode: u8,
    alt_mode: u8,
    exile: Option<ExileCost>,
) -> f32 {
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    let p_opp = &gs.players[opp];
    let d = c.def();
    let h = gs.hardened_amount();

    if c.id == Card::PrismaticCrystal {
        let hold = hold_mana_budget(gs, pidx);
        return if should_use_prismatic_crystal(gs, pidx, hold) {
            1.5
        } else {
            -10.0
        };
    }

    if c.id == Card::DisplacedWarrior && alt_mode == 1 {
        return if gs.turn_number <= 6 { 9.0 } else { 5.5 };
    }
    if c.id == Card::GreedyGoblin && alt_mode == 2 {
        return 7.2;
    }

    // Hold mana reservation check (mirrors Python _play_best_card).
    let hold = hold_mana_budget(gs, pidx);
    if hold > 0 {
        let (col, gray) = hand_cast_cost(gs, pidx, c.id, alt_mode).unwrap_or((0, 0));
        let exempt = matches!(
            c.id,
            Card::GalacticCollapse
                | Card::MeteorShower
                | Card::Lightning
                | Card::ScholarOfArcadia
                | Card::ClairvoyantMage
                | Card::NullGolem
                | Card::AncientProphecy
                | Card::TheGodrays
                | Card::TimelessChampion
                | Card::SlumberingDragon
                | Card::EclipseTheSun
                | Card::SandSpear
                | Card::DestroyerOfTimelines
        );
        let late_soft_hold = matches!(
            c.id,
            Card::ClairvoyantMage | Card::NullGolem | Card::AncientProphecy
        ) && p.sources_total >= 5;
        if (!exempt || late_soft_hold) && p.available_total_mana() - (col + gray) < hold {
            return -10.0;
        }
    }

    match c.id {
        Card::DestroyerOfTimelines => {
            if p.main_deck.len() <= 10 {
                22.0
            } else {
                10.2
            }
        }
        Card::EntropicReversal => {
            if (p.main_deck.len() <= 1 && p.graveyard.len() >= 10)
                || (p.main_deck.is_empty() && p.graveyard.len() >= 4)
            {
                18.0
            } else {
                -10.0
            }
        }
        Card::SlumberingDragon => 11.5,
        Card::EclipseTheSun => {
            let my_pw: i32 = p
                .board
                .iter()
                .filter(|pt| pt.is_asleep())
                .map(|pt| pt.base_attack)
                .sum();
            let op_pw: i32 = p_opp
                .board
                .iter()
                .filter(|pt| pt.is_asleep())
                .map(|pt| pt.base_attack)
                .sum();
            if my_pw >= op_pw + 4 {
                11.2
            } else {
                -10.0
            }
        }
        Card::TheGodrays => {
            if p.nodes.iter().any(|n| n.id == Card::TheGodrays) {
                return -10.0;
            }
            if p_opp.color == Faction::Legion || p_opp.board.len() >= 2 || p.vitality <= 20 {
                10.8
            } else {
                4.0
            }
        }
        Card::ShiftingEntropy => {
            if p.nodes.iter().any(|n| n.id == Card::ShiftingEntropy) {
                return -10.0;
            }
            if p_opp.color == Faction::Arcadia
                || (p_opp.color == Faction::Legion && p.hand.len() >= 3)
            {
                9.2
            } else {
                4.5
            }
        }
        Card::WarpedReality => {
            if gs
                .arena
                .as_ref()
                .is_some_and(|a| a.id == Card::WarpedReality)
            {
                return -10.0;
            }
            if (p_opp.hand.len() as i32) > p_opp.sources_total {
                8.8
            } else {
                -10.0
            }
        }
        Card::SandSpear => {
            if p.weapon.as_ref().is_some_and(|w| w.id == Card::SandSpear) {
                -10.0
            } else {
                9.8
            }
        }
        Card::Kingslayer => {
            if p.weapon.as_ref().is_some_and(|w| w.id == Card::Kingslayer) {
                return -10.0;
            }
            let rem_atk = 5 - c.wither_penalty;
            if rem_atk <= 1 {
                2.5
            } else if rem_atk == 2 {
                5.5
            } else {
                10.0 + rem_atk as f32
            }
        }
        Card::CrimsonStainedAxe => {
            if p.weapon.is_some() {
                -10.0
            } else {
                10.5
            }
        }
        Card::Drakespotter => {
            let has_dragon = p.main_deck.iter().any(|dc| dc.def().is_dragon);
            if !has_dragon {
                return 6.0;
            }
            let has_sd = p
                .board
                .iter()
                .any(|pt| pt.id == Card::ScarletDefect && !pt.is_asleep() && !pt.tapped);
            let avail = p.available_total_mana();
            if avail >= 6 || (avail == 5 && has_sd) {
                11.8
            } else if p.vitality <= 14 && p_opp.board.len() >= 2 && p.board.is_empty() {
                5.5
            } else {
                -10.0
            }
        }
        Card::TimelessChampion => 11.0,
        Card::TimelineRemnant => {
            if p_opp.color == Faction::Arcadia {
                9.8
            } else {
                7.2
            }
        }
        Card::SentinelOfRitual => {
            if gs.flags.sentinel_targets_sleeping
                && p.board.iter().any(|pt| pt.slumber_counters > 0)
            {
                9.5
            } else if p_opp
                .board
                .iter()
                .any(|pt| !pt.is_asleep() && pt.plus_counters > 0)
            {
                8.5
            } else {
                6.2
            }
        }
        Card::DustboundScavenger => 7.8,
        Card::EmbalmedCorpse => 7.6,
        Card::FruitOfEternality => {
            if p_opp.color == Faction::Legion {
                7.5
            } else {
                5.8
            }
        }
        Card::DisplacedWarrior => 8.5,
        Card::GreedyGoblin => 5.2,
        Card::CrimsonCavalier => 8.4,
        Card::ScarletDefect => {
            if gs.turn_number <= 3 {
                7.6
            } else {
                4.5
            }
        }
        Card::FarmerOfThePrairie => {
            if gs.turn_number <= 5 {
                7.8
            } else {
                4.5
            }
        }
        Card::ScarletVanguard => 7.8,
        Card::HeedlessLegionnaire => 9.4,
        Card::ChainedDragon => 9.5,
        Card::ScarletOutrider => 9.8,
        Card::Minotaur => 11.2,
        Card::WartornBarbarian => 10.5,
        Card::Scorn => {
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            if tp != pidx {
                return -20.0;
            }
            let pt = &gs.players[tp].board[i];
            let dmg6 = (6 - h).max(0);
            match pt.id {
                Card::ChainedDragon if pt.vitality > dmg6 => 12.0,
                Card::WartornBarbarian if pt.vitality > dmg6 => 10.0,
                Card::GreedyGoblin if pt.attacked_this_turn > 0 && p.hand.len() <= 4 => 7.8,
                _ => -10.0,
            }
        }
        Card::Flurry => {
            if p.vitality <= 3 {
                return -10.0;
            }
            let enr = p.board.iter().any(|pt| {
                !pt.is_asleep()
                    && matches!(
                        pt.id,
                        Card::ScarletVanguard | Card::WartornBarbarian | Card::ChainedDragon
                    )
            });
            let kills = p_opp
                .board
                .iter()
                .any(|pt| !pt.is_asleep() && pt.vitality <= (1 - h).max(0));
            if enr {
                9.0
            } else if kills {
                7.5
            } else {
                -10.0
            }
        }
        Card::Decapitate => {
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            if tp == pidx {
                return -20.0;
            }
            let pt = &gs.players[tp].board[i];
            let th = patron_threat(gs, pt);
            if pt.is_damaged() && th >= 5.0 {
                10.2 + th * 0.05
            } else {
                -10.0
            }
        }
        Card::Fossilize => {
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            if tp == pidx {
                return -20.0;
            }
            let pt = &gs.players[tp].board[i];
            if !pt.is_asleep() {
                return -10.0;
            }
            let th = pt.base_attack as f32 * 1.1 + pt.vitality as f32 * 0.55;
            if th >= 4.0 {
                10.0 + th * 0.05
            } else {
                -4.0
            }
        }
        Card::ShacklingChains => -10.0,
        Card::SpoilsOfWar => {
            if p.board.iter().any(|pt| pt.is_damaged()) {
                9.6
            } else if p.available_total_mana() >= 5 || p.hand.len() <= 2 {
                5.8
            } else {
                -10.0
            }
        }
        Card::FlameSpear => {
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            let pt = &gs.players[tp].board[i];
            let eff = (FLAME_SPEAR_DAMAGE - h).max(0);
            if tp == pidx {
                if pt.id == Card::ChainedDragon
                    && pt.vitality > eff
                    && ((3 - h).max(0) >= p_opp.vitality
                        || p_opp.board.iter().any(|x| x.shackle_counters > 0))
                {
                    return 10.0;
                }
                if p_opp.vitality <= 10 && pt.vitality <= 2 {
                    return 9.5;
                }
                return -20.0;
            }
            if pt.id == Card::ChainedDragon {
                return -10.0;
            }
            let th = patron_threat(gs, pt);
            if th >= 3.5 && pt.vitality <= eff + 2 {
                10.5 + th * 0.05
            } else {
                -10.0
            }
        }
        Card::DeathWard => {
            if p.runes.iter().any(|r| r.id == Card::DeathWard) {
                return -10.0;
            }
            if p.vitality <= 18 || p.available_total_mana() >= 6 {
                6.5
            } else {
                3.5
            }
        }
        Card::TimePassage => {
            if (p.main_deck.len() as i32) < gs.flags.time_passage_min_deck {
                return -10.0;
            }
            if mode == 0 {
                return if p.vitality <= 24 { 7.5 } else { -10.0 };
            }
            let dmg = (gs.flags.time_passage_dmg - h).max(0);
            if target_kind == 2 {
                if target_pidx == pidx as i32 {
                    return -20.0;
                }
                if dmg >= p_opp.vitality {
                    return 100.0;
                }
                if p.color == Faction::Ankhena && p.main_deck.len() >= 4 {
                    return 6.8;
                }
                return -10.0;
            }
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            if tp == pidx {
                return -20.0;
            }
            let pt = &gs.players[tp].board[i];
            if pt.id == Card::ChainedDragon || pt.vitality > dmg {
                return -10.0;
            }
            9.4 + patron_threat(gs, pt) * 0.05
        }
        Card::ThrivingTrades => {
            if p.main_deck.len() >= 2 && (p.hand.len() <= 3 || is_control_ankhena(p)) {
                5.0
            } else {
                -10.0
            }
        }
        Card::ScholarOfArcadia => {
            if gs.turn_number <= 3 {
                7.4
            } else {
                4.0
            }
        }
        Card::ManabornCentipede => 6.2,
        Card::ChromaticGolem => 5.5,
        Card::ClairvoyantMage => 8.8,
        Card::NullGolem => 8.6,
        Card::BetaDefender => {
            if p_opp.board.is_empty() && p.sources_total >= 4 {
                4.5
            } else {
                -10.0
            }
        }
        Card::OmegaDefender => {
            let spells_gy = p
                .graveyard
                .iter()
                .filter(|gc| gc.def().kind == Kind::Spell)
                .count();
            if spells_gy >= 4 && p_opp.board.is_empty() {
                10.0
            } else {
                -10.0
            }
        }
        Card::ManaShield => -10.0,
        Card::ManaSlice => {
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            if tp == pidx {
                return -20.0;
            }
            let pt = &gs.players[tp].board[i];
            if pt.id == Card::ChainedDragon || pt.vitality > (2 - h).max(0) {
                return -10.0;
            }
            let slices = p.hand.iter().filter(|hc| hc.id == Card::ManaSlice).count();
            let priority_tgt = matches!(
                pt.id,
                Card::TimelineRemnant | Card::FruitOfEternality | Card::FarmerOfThePrairie | Card::ClairvoyantMage
            );
            if gs.has_timeline_remnant(opp)
                || priority_tgt
                || slices >= 2
                || p.available_total_mana() >= 7
            {
                7.5 + patron_threat(gs, pt) * 0.05
            } else {
                -10.0
            }
        }
        Card::MindScramble => {
            if p_opp.main_deck.len() >= 2 {
                5.8
            } else {
                -10.0
            }
        }
        Card::Repress => {
            if p.hand.len() < 3 {
                return -10.0;
            }
            let Some(ExileCost::Hand(uid)) = exile else {
                return -10.0;
            };
            let Some(ec) = p.hand.iter().find(|hc| hc.uid == uid) else {
                return -10.0;
            };
            let kv = card_keep_value(gs, pidx, ec);
            if kv <= 5.5 || p.hand.len() >= 6 {
                6.8 - kv * 0.25
            } else {
                -10.0
            }
        }
        Card::Retrospection => {
            if target_kind != 7 {
                return -10.0;
            }
            let Some(sp) = p
                .graveyard
                .iter()
                .find(|gc| gc.uid == target_uid && gc.def().kind == Kind::Spell)
            else {
                return -10.0;
            };
            let (sc_col, sc_gray) = gs.card_cost(pidx, sp.id);
            let need_more = sc_col + sc_gray;
            if p.available_total_mana() - 2 < need_more {
                return -10.0;
            }
            match sp.id {
                Card::Banish if best_banish_target(gs, pidx, 7.0).is_none() => return -10.0,
                Card::MeteorShower | Card::GalacticCollapse if p_opp.board.len() < 2 => return -10.0,
                _ => {}
            }
            8.0 + card_keep_value(gs, pidx, sp) * 0.3
        }
        Card::AncientProphecy => {
            let Some((tp, i)) = gs.find_patron(target_uid) else {
                return -10.0;
            };
            if tp == pidx {
                return -20.0;
            }
            let pt = &gs.players[tp].board[i];
            if pt.id == Card::ChainedDragon || pt.vitality > (6 - h).max(0) {
                return -10.0;
            }
            let th = patron_threat(gs, pt);
            if th >= 3.5 {
                9.6 + th * 0.05
            } else {
                -10.0
            }
        }
        Card::FlashOfKnowledge => {
            if p.hand.len() <= 3 || p.available_total_mana() >= 8 || gs.has_timeline_remnant(opp) {
                6.2
            } else {
                -10.0
            }
        }
        Card::Lightning => {
            if gs.arena.as_ref().is_some_and(|a| a.id == Card::Lightning) {
                return -10.0;
            }
            let min_hp = if p_opp.color == Faction::Legion {
                22
            } else {
                16
            };
            if p.vitality >= min_hp {
                9.5
            } else {
                -10.0
            }
        }
        Card::Banish => {
            if target_pidx == pidx as i32 && target_kind >= 2 {
                return -20.0;
            }
            let sc = match target_kind {
                1 => match gs.find_patron(target_uid) {
                    Some((tp, i)) if tp == opp => patron_threat(gs, &gs.players[tp].board[i]),
                    _ => return -20.0,
                },
                3 => p_opp.weapon.as_ref().map_or(-20.0, |w| {
                    if w.id == Card::Kingslayer {
                        15.0
                    } else {
                        11.0
                    }
                }),
                4 => p_opp
                    .nodes
                    .iter()
                    .find(|n| n.uid == target_uid)
                    .map_or(-20.0, |n| {
                        if matches!(n.id, Card::TheGodrays | Card::ShiftingEntropy) {
                            8.5
                        } else {
                            5.0
                        }
                    }),
                5 | 6 => 6.0,
                _ => -20.0,
            };
            if sc >= 7.0 {
                11.2 + sc * 0.05
            } else {
                -10.0
            }
        }
        Card::MeteorShower => {
            let opp_awake: Vec<&Patron> = p_opp.board.iter().filter(|pt| !pt.is_asleep()).collect();
            let opp_atk: i32 = opp_awake.iter().map(|pt| pt.current_attack(gs)).sum();
            if opp_awake.len() >= 2
                || opp_atk >= 5
                || p_opp.vitality <= (gs.flags.meteor_shower_dmg - h).max(0)
            {
                13.0
            } else {
                -10.0
            }
        }
        Card::EternalSlumber => {
            let my_sleep: f32 = p
                .board
                .iter()
                .filter(|pt| pt.is_asleep())
                .map(|pt| patron_threat(gs, pt))
                .sum();
            if my_sleep >= 4.0 {
                return -10.0;
            }
            let opp_sleep: f32 = p_opp
                .board
                .iter()
                .filter(|pt| pt.is_asleep())
                .map(|pt| patron_threat(gs, pt))
                .sum();
            let opp_awake: Vec<&Patron> = p_opp.board.iter().filter(|pt| !pt.is_asleep()).collect();
            let opp_awake_atk: i32 = opp_awake.iter().map(|pt| pt.current_attack(gs)).sum();
            if opp_sleep >= 4.0 || opp_awake_atk >= 6 || opp_awake.len() >= 2 {
                12.0
            } else {
                -10.0
            }
        }
        Card::GalacticCollapse => {
            let opp_val: f32 = p_opp
                .board
                .iter()
                .filter(|pt| !pt.def().immune_exile_obliterate)
                .map(|pt| patron_threat(gs, pt))
                .sum();
            let my_val: f32 = p
                .board
                .iter()
                .filter(|pt| !pt.def().immune_exile_obliterate)
                .map(|pt| patron_threat(gs, pt))
                .sum();
            if opp_val >= my_val + 4.0 || (p_opp.board.is_empty() && p.board.len() <= 1) {
                14.0
            } else {
                -10.0
            }
        }
        _ => {
            let base = gs.printed_total_cost(c.id) as f32;
            let kind_bump = match d.kind {
                Kind::Patron => 2.0,
                Kind::Weapon => 2.5,
                Kind::Spell => 1.0,
            };
            let o = gs.overrides.get(&c.id).copied().unwrap_or_default();
            let body = (o.attack.unwrap_or(d.attack) as f32) * 0.6
                + (o.vitality.unwrap_or(d.vitality) as f32) * 0.4;
            base + kind_bump + body * 0.3
        }
    }
}

fn attack_value(gs: &GameState, pidx: usize) -> f32 {
    let p = &gs.players[pidx];
    let opp = 1 - pidx;
    let p_opp = &gs.players[opp];
    let h = gs.hardened_amount();

    let opp_ready_atk: i32 = p_opp
        .board
        .iter()
        .filter(|pt| !pt.is_asleep())
        .map(|pt| (pt.current_attack(gs) - h).max(0))
        .sum();
    let be_cautious = p.vitality <= opp_ready_atk + 4;
    let n_blockers = p_opp.board.iter().filter(|pt| pt.can_block()).count();
    let n_ready = p
        .board
        .iter()
        .filter(|pt| pt.can_attack() && pt.current_attack(gs) > 0)
        .count();

    let my_atk: i32 = p
        .board
        .iter()
        .filter(|pt| pt.can_attack() && pt.current_attack(gs) > 0)
        .filter(|pt| should_send_attacker(gs, pidx, opp, pt, be_cautious, n_blockers, n_ready, h))
        .map(|pt| (pt.current_attack(gs) - h).max(0))
        .sum();

    let weapon_atk = match p.weapon.as_ref() {
        Some(w) if w.id == Card::Kingslayer || p.hero_attacks_this_turn == 0 => {
            let safe = match w.id {
                Card::CrimsonStainedAxe => {
                    let net_self = (gs.flags.axe_self_dmg - h).max(0);
                    let death_ward = p.runes.iter().any(|r| r.id == Card::DeathWard);
                    !(net_self >= p.vitality && !death_ward)
                        && (n_blockers == 0
                            || (w.attack - h).max(0) >= p_opp.vitality
                            || p_opp.board.iter().any(|b| {
                                b.can_block()
                                    && b.vitality <= (w.attack - h).max(0)
                                    && (b.current_attack(gs) - h).max(0) <= 4
                            }))
                }
                Card::SandSpear => true,
                _ => true,
            };
            if safe {
                (w.attack - h).max(0)
            } else {
                0
            }
        }
        _ => 0,
    };

    let total = my_atk + weapon_atk;
    if total == 0 {
        return -10.0;
    }
    if total >= p_opp.vitality {
        return 1000.0;
    }
    let mut v = total as f32 * 1.4 - n_blockers as f32 * 0.8;
    if be_cautious {
        v -= 4.0;
    }
    v
}

fn hero_attack_patron_value(gs: &GameState, pidx: usize, target_uid: u32) -> f32 {
    let p = &gs.players[pidx];
    let Some(w) = p.weapon.as_ref() else {
        return -10.0;
    };
    let Some((tp, i)) = gs.find_patron(target_uid) else {
        return -10.0;
    };
    let pt = &gs.players[tp].board[i];
    let h = gs.hardened_amount();
    let w_eff = (w.attack - h).max(0);
    let clean_fs_kill = w.has_keyword(Keywords::FIRST_STRIKE) && pt.vitality <= w_eff;
    if clean_fs_kill {
        return patron_threat(gs, pt) + 4.0;
    }
    if w.id == Card::SandSpear && w.has_keyword(Keywords::FIRST_STRIKE) {
        return patron_threat(gs, pt) + 3.5;
    }
    let retal = (pt.current_attack(gs) - h).max(0);
    let margin = if is_control_ankhena(p) { 10 } else { 4 };
    if retal <= p.vitality - margin && retal <= 4 {
        patron_threat(gs, pt) + 2.0
    } else {
        -10.0
    }
}

/// Tactical scoring of a candidate main-phase action, from `pidx`'s view.
pub fn action_value(gs: &GameState, pidx: usize, act: &Action) -> f32 {
    match *act {
        Action::Pass => 0.0,
        Action::Attack { .. } => attack_value(gs, pidx),
        Action::HeroAttackPatron { target_uid } => hero_attack_patron_value(gs, pidx, target_uid),
        Action::ActivateAbility { patron_uid } => {
            let Some((p, i)) = gs.find_patron(patron_uid) else {
                return -10.0;
            };
            match gs.players[p].board[i].id {
                Card::FruitOfEternality => {
                    if gs.players[pidx].vitality <= 27 {
                        14.0
                    } else {
                        -10.0
                    }
                }
                Card::ScarletDefect | Card::ChromaticGolem => {
                    if should_tap_mana_dork(gs, pidx, true) {
                        0.5
                    } else {
                        -10.0
                    }
                }
                Card::FarmerOfThePrairie => {
                    if should_tap_mana_dork(gs, pidx, false) {
                        0.5
                    } else {
                        -10.0
                    }
                }
                _ => -10.0,
            }
        }
        Action::PlayCard {
            hand_idx,
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        } => score_card_play(
            gs,
            pidx,
            &gs.players[pidx].hand[hand_idx],
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        ),
        Action::PlayExile {
            exile_idx,
            target_uid,
            target_pidx,
            target_kind,
            mode,
            alt_mode,
            exile,
        } => {
            let c = &gs.players[pidx].playable_exile[exile_idx].0;
            let base = score_card_play(
                gs,
                pidx,
                c,
                target_uid,
                target_pidx,
                target_kind,
                mode,
                alt_mode,
                exile,
            );
            if base > -5.0 {
                25.0 + card_keep_value(gs, pidx, c) + base * 0.05
            } else {
                base
            }
        }
        Action::PlayGraveyard { .. } => {
            let hold = hold_mana_budget(gs, pidx);
            let cost = if gs.flags.junk_golem_gy_cost > 0 { 4 } else { 0 };
            if hold > 0 && gs.players[pidx].available_total_mana() - cost < hold {
                -10.0
            } else if gs.flags.junk_golem_gy_cost > 0 {
                3.2
            } else {
                8.8
            }
        }
        Action::PlayShackling { targets, .. } => {
            let p = &gs.players[pidx];
            let opp = 1 - pidx;
            let hold = hold_mana_budget(gs, pidx);
            if hold > 0 && p.available_total_mana() - 2 < hold {
                return -10.0;
            }
            if !p.hand.iter().any(|hc| hc.id == Card::FlameSpear) {
                return -10.0;
            }
            let opp_count = targets
                .iter()
                .filter(|&&u| gs.find_patron(u).is_some_and(|(tp, _)| tp == opp))
                .count();
            if opp_count < 2 {
                return -10.0;
            }
            let own_cd = targets.iter().any(|&u| {
                gs.find_patron(u)
                    .is_some_and(|(tp, i)| tp == pidx && gs.players[tp].board[i].id == Card::ChainedDragon)
            });
            if own_cd {
                11.5
            } else {
                9.0
            }
        }
    }
}

/// Resolve each root candidate with the same one-step model used by Linear.
/// A modeled win outranks the policy's score; a modeled loss is never passed
/// to its scorer or rollout search.
pub(crate) fn with_terminal_guard(
    gs: &GameState,
    pidx: usize,
    actions: &[Action],
    choose: impl FnOnce(&[Action]) -> usize,
) -> usize {
    if actions.len() <= 1 {
        return 0;
    }
    if actions.len() <= 64 {
        let mut safe_mask: u64 = 0;
        let mut safe_count = 0usize;
        let mut first_safe = 0usize;
        let mut sim_buf: Option<GameState> = None;
        for (i, &action) in actions.iter().enumerate() {
            if action != Action::Pass {
                let sim = match sim_buf.as_mut() {
                    Some(s) => {
                        s.copy_from(gs);
                        s
                    }
                    None => sim_buf.insert(gs.clone()),
                };
                apply_action_eval(sim, pidx, action);
                match sim.winner {
                    Some(winner) if winner == pidx => return i,
                    Some(_) => continue,
                    None => {}
                }
            }
            if safe_count == 0 {
                first_safe = i;
            }
            safe_mask |= 1u64 << i;
            safe_count += 1;
        }
        if safe_count == actions.len() {
            return choose(actions);
        }
        if safe_count <= 1 {
            return first_safe;
        }
        let mut safe_idx = Vec::with_capacity(safe_count);
        let mut candidates = Vec::with_capacity(safe_count);
        for (i, &action) in actions.iter().enumerate() {
            if (safe_mask & (1u64 << i)) != 0 {
                safe_idx.push(i);
                candidates.push(action);
            }
        }
        return safe_idx[choose(&candidates)];
    }

    let mut safe = Vec::with_capacity(actions.len());
    for (i, &action) in actions.iter().enumerate() {
        if action != Action::Pass {
            let mut sim = gs.clone();
            apply_action_eval(&mut sim, pidx, action);
            match sim.winner {
                Some(winner) if winner == pidx => return i,
                Some(_) => continue,
                None => {}
            }
        }
        safe.push(i);
    }
    if safe.len() == actions.len() {
        return choose(actions);
    }
    if safe.len() <= 1 {
        return safe.first().copied().unwrap_or(0);
    }
    let candidates: Vec<Action> = safe.iter().map(|&i| actions[i]).collect();
    safe[choose(&candidates)]
}

/// Rank already-vetted root moves.
pub(crate) fn heuristic_choice(gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
    let mut best = 0usize; // Pass
    let mut best_v = 0.01f32;
    for (i, a) in actions.iter().enumerate() {
        let v = action_value(gs, pidx, a);
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// An agent that chooses its own main-phase actions and plays every other
/// decision (blocks, combat plays, responses, mulligans, Predict, ...) exactly
/// like the Heuristic agent. All production agents are built this way.
///
/// Implement this instead of `Policy`; the blanket impl below supplies the
/// rest. To give an agent its own blocking (say), implement `Policy` directly.
pub trait MainPhasePolicy {
    fn choose_main_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize;
}

impl<T: MainPhasePolicy> Policy for T {
    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        self.choose_main_action(gs, pidx, actions)
    }
    fn outrider_pay(&self, gs: &GameState, pidx: usize, cost: i32) -> bool {
        heuristic_outrider_pay(gs, pidx, cost)
    }
    fn mulligan(&self, gs: &GameState, pidx: usize) -> Vec<usize> {
        heuristic_mulligan(gs, pidx)
    }
    fn discards(&self, gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
        heuristic_discards(gs, pidx, n)
    }
    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
        heuristic_block_plan(gs, pidx, attackers)
    }
    fn sand_monster(&self, gs: &GameState, pidx: usize, spell_id: CardId) -> bool {
        heuristic_sand_monster(gs, pidx, spell_id)
    }
    fn cast_dispell(&self, gs: &GameState, pidx: usize, perm_id: CardId) -> bool {
        heuristic_cast_dispell(gs, pidx, perm_id)
    }
    fn choose_combat_play(
        &self,
        gs: &GameState,
        pidx: usize,
        attackers: &[AttackerInfo],
        before_blockers: bool,
        actions: &[Action],
    ) -> usize {
        heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }
    fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
        heuristic_respond_to_stack(gs, pidx)
    }
    fn predict(&self, gs: &GameState, pidx: usize, top: &[CardInst], is_prophecy: bool) -> (Vec<usize>, Vec<usize>) {
        heuristic_predict(gs, pidx, top, is_prophecy)
    }
    fn predict_opponent(&self, gs: &GameState, pidx: usize, opp_idx: usize, top: &[CardInst]) -> (Vec<usize>, Vec<usize>) {
        heuristic_predict_opponent(gs, pidx, opp_idx, top)
    }
    fn scavenger_mode(&self, gs: &GameState, pidx: usize) -> bool {
        heuristic_scavenger_mode(gs, pidx)
    }
    fn sentinel_target(&self, gs: &GameState, pidx: usize, allow_sleeping: bool) -> Option<(usize, u32, i32)> {
        heuristic_sentinel_target(gs, pidx, allow_sleeping)
    }
    fn chained_dragon_target(&self, gs: &GameState, pidx: usize, dmg: i32) -> (bool, usize, u32) {
        heuristic_chained_dragon_target(gs, pidx, dmg)
    }
    fn lightning_option(&self, gs: &GameState, pidx: usize) -> u8 {
        heuristic_lightning_option(gs, pidx)
    }
}

/// HeuristicAgent: deck-aware tactical policy adapted from Python `ai.py`.
pub struct HeuristicPolicy;

impl MainPhasePolicy for HeuristicPolicy {
    fn choose_main_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        with_terminal_guard(gs, pidx, actions, |safe| heuristic_choice(gs, pidx, safe))
    }
}
