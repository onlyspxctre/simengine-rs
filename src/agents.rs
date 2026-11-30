//! Decoupled agent policies.
//!
//! Both agents implement `Policy::choose_action` over the engine's enumerated
//! legal actions. This is the rewrite (not a port) agreed for stage 2: the
//! Python HeuristicAgent drove the engine imperatively; here the engine drives
//! and the agent only scores/picks. Parity is statistical (similar win rates),
//! not move-for-move.

use crate::action::{Action, AttackerInfo, ExileCost, Policy};
use crate::card_hooks_impls::FLAME_SPEAR_DAMAGE;
use crate::engine::{apply_action_eval, legal_actions};
use crate::registry::card_def;
use crate::state::GameState;
use crate::types::*;

/// Shared blocking logic: prevent lethal first, then make profitable trades.
pub fn heuristic_block_plan(gs: &GameState, def: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
    let h = gs.hardened_amount();
    let mut avail: Vec<u32> = gs.players[def]
        .board
        .iter()
        .filter(|p| p.can_block())
        .map(|p| p.uid)
        .collect();
    let mut plan = vec![None; attackers.len()];
    let incoming: i32 = attackers.iter().map(|a| (a.attack - h).max(0)).sum();
    let must_survive = incoming >= gs.players[def].vitality;

    let mut order: Vec<usize> = (0..attackers.len()).collect();
    order.sort_by_key(|&k| -((attackers[k].attack - h).max(0)));

    let patron_stats = |uid: u32| -> Option<(i32, i32)> {
        gs.find_patron(uid).map(|(p, i)| {
            let pt = &gs.players[p].board[i];
            (pt.current_attack(gs), pt.vitality)
        })
    };

    for k in order {
        let info = attackers[k];
        if info.keywords & Keywords::MENACING != 0 {
            continue;
        }
        let eff = (info.attack - h).max(0);
        if eff == 0 {
            continue;
        }
        let mut best: Option<(usize, i32)> = None;
        for (ai, &buid) in avail.iter().enumerate() {
            let (b_atk, b_vit) = match patron_stats(buid) {
                Some(s) => s,
                None => continue,
            };
            let atk_fs = info.keywords & Keywords::FIRST_STRIKE != 0;
            let blk_kills = (b_atk - h).max(0) >= info.vitality && !info.is_hero;
            let blk_dies = eff >= b_vit;
            let mut score = 0i32;
            if blk_kills && !(atk_fs && blk_dies) {
                score += info.attack * 2 + info.vitality;
            }
            if blk_dies {
                score -= b_atk * 2 + b_vit;
            } else {
                score += 1;
            }
            if must_survive {
                score += eff * 3;
            }
            if best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((ai, score));
            }
        }
        if let Some((ai, score)) = best {
            if score > 0 || must_survive {
                plan[k] = Some(avail[ai]);
                avail.remove(ai);
            }
        }
    }
    plan
}

/// Shared combat tactics. The engine decides timing and targets; the policy
/// only chooses from the legal plays for the current window.
pub fn heuristic_combat_play(
    gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action],
) -> usize {
    let p = &gs.players[pidx];
    let h = gs.hardened_amount();
    if pidx == gs.active_player && !before_blockers {
        for (i, action) in actions.iter().enumerate() {
            let Action::PlayCard { hand_idx, target_uid, .. } = *action else { continue };
            let Some(a) = attackers.iter().find(|a| a.blocker_uid == Some(target_uid)) else { continue };
            if gs.stack.iter().any(|item| item.target_uid == target_uid) { continue; }
            let Some((side, j)) = gs.find_patron(target_uid) else { continue };
            let pt = &gs.players[side].board[j];
            match p.hand[hand_idx].name() {
                "Decapitate" if a.attack > h => return i,
                "Flame Spear" if pt.vitality <= FLAME_SPEAR_DAMAGE - h && a.attack >= 4 => return i,
                _ => {}
            }
        }
        return 0;
    }
    if !before_blockers || pidx == gs.active_player { return 0; }
    let incoming: i32 = attackers.iter().map(|a| (a.attack - h).max(0)).sum();
    let n_blockers = p.board.iter().filter(|pt| pt.can_block()).count();
    let need_blockers = incoming >= p.vitality - 6 || (attackers.len() > n_blockers && incoming >= 3);
    let useful_block = attackers.iter().any(|a| {
        a.attack > h && a.keywords & Keywords::MENACING == 0
            && (a.attack >= 3 || incoming >= p.vitality - 8)
    });
    if !need_blockers || !useful_block {
        return 0;
    }

    for (i, action) in actions.iter().enumerate() {
        let Action::PlayCard { hand_idx, target_uid, .. } = *action else { continue };
        if p.hand[hand_idx].name() == "Mana Slice"
            && attackers.iter().any(|a| !a.is_hero && a.uid == target_uid && a.vitality <= 2 - h)
        {
            return i;
        }
    }

    let alpha = actions.iter().enumerate().filter_map(|(i, action)| {
        let Action::PlayCard { hand_idx, exile: Some(exile), .. } = action else { return None };
        if p.hand.get(*hand_idx)?.name() != "Alpha Defender" {
            return None;
        }
        let key = match exile {
            ExileCost::Hand(uid) => (2, p.hand.iter().find(|c| c.uid == *uid)?.def().total_cost()),
            ExileCost::Board(uid) => match p.board.iter().find(|pt| pt.uid == *uid) {
                Some(pt) => match pt.name() {
                    "Mana Shield Token" => (0, 0),
                    "Scholar of Arcadia" | "Clairvoyant Mage" => (1, pt.current_attack(gs) * 2 + pt.vitality),
                    _ => (3, pt.current_attack(gs) * 2 + pt.vitality),
                },
                None => (4, 0), // Other legal permanents are a last resort.
            },
        };
        Some((i, key))
    }).min_by_key(|&(_, key)| key).map(|(i, _)| i);
    alpha.unwrap_or_else(|| actions.iter().position(|a| match *a {
        Action::PlayCard { hand_idx, .. } => matches!(p.hand[hand_idx].name(), "Mana Shield" | "Beta Defender" | "Omega Defender"),
        _ => false,
    }).unwrap_or(0))
}

/// Shared tactical scoring of a candidate action, from pidx's view. Higher is
/// better. Captures the heuristic's priorities: develop board, attack when
/// profitable, play removal on threats, curve out.
pub fn action_value(gs: &GameState, pidx: usize, act: &Action) -> f32 {
    match act {
        Action::Pass => 0.0,
        Action::Attack { .. } => attack_value(gs, pidx),
        Action::PlayCard { hand_idx, target_uid, target_pidx, target_kind, exile, .. } => {
            let c = &gs.players[pidx].hand[*hand_idx];
            let extra_cost = match exile {
                Some(ExileCost::Hand(uid)) => gs.players[pidx].hand.iter()
                    .find(|c| c.uid == *uid).map_or(0.0, |c| 0.05 * gs.printed_total_cost(c.id) as f32),
                _ => 0.0,
            };
            let base = play_value(gs, pidx, c.id) - extra_cost;
            if *target_kind >= 2 {
                if *target_pidx == pidx as i32 { -20.0 } else if *target_kind == 3 { base + 4.0 } else { base }
            } else if *target_uid != 0 {
                base + target_bonus(gs, pidx, c.id, *target_uid)
            } else {
                base
            }
        }
        Action::ActivateAbility { patron_uid } => {
            // Fruit heal when hurt; mana dorks only when they enable a play (approx: small value).
            let name = gs.find_patron(*patron_uid).map(|(p,i)| gs.players[p].board[i].name()).unwrap_or("");
            match name {
                "Fruit of Eternality" => if gs.players[pidx].vitality <= 24 { 3.0 } else { -1.0 },
                _ => 0.2,
            }
        }
        Action::HeroAttackPatron { target_uid } => {
            // Sand Spear slumbering/killing a threat: value the threat removed.
            if let Some((tp, i)) = gs.find_patron(*target_uid) {
                let th = threat(gs, tp, i);
                th + 2.0
            } else {
                0.0
            }
        }
    }
}

/// Threat score of a patron (mirrors the Python _threat_score shape).
fn threat(gs: &GameState, pidx: usize, i: usize) -> f32 {
    let pt = &gs.players[pidx].board[i];
    if pt.is_asleep() {
        return pt.base_attack as f32 * 0.5;
    }
    let mut s = pt.current_attack(gs) as f32 * 2.2 + pt.vitality as f32 * 0.9;
    if pt.has_keyword(Keywords::CLEAVING) { s += 3.0; }
    if pt.has_keyword(Keywords::FIRST_STRIKE) { s += 2.0; }
    if pt.has_keyword(Keywords::VINDICATOR) { s += 2.0; }
    s
}

fn target_bonus(gs: &GameState, pidx: usize, id: CardId, target_uid: u32) -> f32 {
    let d = card_def(id);
    if let Some((tp, i)) = gs.find_patron(target_uid) {
        if tp == pidx {
            // Scorn trades friendly vitality for a draw; other removal should
            // not target our side just because the rules permit it.
            return if d.name == "Scorn" { 2.0 } else { -20.0 };
        }
        // removal: value = threat removed, scaled; bonus if it kills.
        let th = threat(gs, tp, i);
        let h = gs.hardened_amount();
        let dmg = match d.name {
            "Flame Spear" => (FLAME_SPEAR_DAMAGE - h).max(0),
            "Mana Slice" => (2 - h).max(0),
            "Ancient Prophecy" => (6 - h).max(0),
            "Time Passage" => (gs.flags.time_passage_dmg - h).max(0),
            "Banish" | "Decapitate" => 999,
            _ => 0,
        };
        let kills = dmg >= gs.players[tp].board[i].vitality;
        return if kills { th + 4.0 } else { th * 0.3 };
    }
    0.0
}

fn play_value(gs: &GameState, pidx: usize, id: CardId) -> f32 {
    let d = card_def(id);
    let opp = 1 - pidx;
    let name = d.name;
    // Reactive / instant-speed answers: hold them for the opponent's turn unless
    // there's a reason to use them now. Control decks win by keeping interaction up.
    let is_reactive = matches!(name,
        "Mana Shield" | "Beta Defender" | "Mana Slice" | "Flash of Knowledge"
        | "Banish" | "Dispell" | "Scorn" | "Flurry" | "Alpha Defender" | "Omega Defender");
    if is_reactive {
        // Only play proactively if the board demands it (e.g. we're behind on board).
        let my_board: i32 = gs.players[pidx].board.iter().filter(|p| !p.is_asleep()).count() as i32;
        let opp_board: i32 = gs.players[opp].board.iter().filter(|p| !p.is_asleep()).count() as i32;
        if opp_board <= my_board {
            return -0.5; // hold it
        }
    }
    // Board wipes / sweepers: value by how much enemy board they clear.
    if matches!(name, "Meteor Shower" | "Eternal Slumber" | "Galactic Collapse") {
        let opp_awake = gs.players[opp].board.iter().filter(|p| !p.is_asleep()).count() as f32;
        if opp_awake >= 2.0 {
            return 8.0 + opp_awake * 2.0;
        }
        return -0.5; // don't sweep an empty board
    }
    // Card advantage / engines: Spoils, Repress, Thriving, Greedy Goblin draw.
    if matches!(name, "Spoils of War" | "Repress" | "Thriving Trades") {
        return 5.0;
    }
    // Lifegain / stabilization value more when low.
    if name == "Fruit of Eternality" {
        return if gs.players[pidx].vitality <= 24 { 6.0 } else { 4.0 };
    }
    // Default: curve out, bump patrons for board presence.
    let base = gs.printed_total_cost(id) as f32;
    let kind_bump = match d.kind {
        Kind::Patron => 2.0,
        Kind::Weapon => 2.5, // weapons (Sand Spear/Kingslayer) are strong tempo/threats
        Kind::Spell => 1.0,
    };
    let body = (d.attack as f32) * 0.6 + (d.vitality as f32) * 0.4;
    base + kind_bump + body * 0.3
}

fn attack_value(gs: &GameState, pidx: usize) -> f32 {
    let opp = 1 - pidx;
    let h = gs.hardened_amount();
    // Only count attackers we would actually send (profitable ones), so the
    // agent doesn't value a suicidal all-out swing. Approximate: unblocked or
    // evasive damage.
    let my_atk: i32 = gs.players[pidx]
        .board
        .iter()
        .filter(|p| p.can_attack() && p.current_attack(gs) > 0)
        .map(|p| (p.current_attack(gs) - h).max(0))
        .sum();
    let weapon_atk = if gs.players[pidx].weapon.is_some() && gs.players[pidx].hero_attacks_this_turn == 0 {
        (gs.players[pidx].weapon.as_ref().unwrap().attack - h).max(0)
    } else {
        0
    };
    let total = my_atk + weapon_atk;
    if total >= gs.players[opp].vitality {
        return 1000.0; // lethal
    }
    // Under pressure with no evasion, holding back can be better than swinging;
    // the engine's selectivity handles the actual hold, but we shouldn't over-
    // value attacking when we're the deck getting raced.
    let opp_ready_atk: i32 = gs.players[opp].board.iter()
        .filter(|p| !p.is_asleep()).map(|p| (p.current_attack(gs) - h).max(0)).sum();
    let be_cautious = gs.players[pidx].vitality <= opp_ready_atk + 4;
    let opp_blockers = gs.players[opp].board.iter().filter(|p| p.can_block()).count() as f32;
    let mut v = total as f32 * 1.4 - opp_blockers * 0.8;
    if be_cautious {
        v -= 4.0; // prefer developing / holding when being raced
    }
    v
}

/// Resolve each root candidate with the same one-step model used by Linear.
/// A modeled win outranks the policy's score; a modeled loss is never passed
/// to its scorer or rollout search. This doesn't predict unseen responses and
/// doesn't change which actions are legal in the engine.
pub(crate) fn with_terminal_guard(
    gs: &GameState, pidx: usize, actions: &[Action], choose: impl FnOnce(&[Action]) -> usize,
) -> usize {
    // The main-phase engine always offers Pass at index zero.
    if actions.len() <= 1 { return 0; }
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

/// Rank already-vetted root moves. Also used by rollout agents for their
/// heuristic baseline, so they don't run the terminal check twice.
pub(crate) fn heuristic_choice(gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
    let mut best = 0usize; // Pass
    let mut best_v = 0.01f32; // tiny threshold above Pass
    for (i, a) in actions.iter().enumerate() {
        let v = action_value(gs, pidx, a);
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// HeuristicAgent: greedily take the highest-value non-losing move.
pub struct HeuristicPolicy;

impl Policy for HeuristicPolicy {
    fn choose_action(&self, gs: &GameState, pidx: usize, actions: &[Action]) -> usize {
        with_terminal_guard(gs, pidx, actions, |safe| heuristic_choice(gs, pidx, safe))
    }

    fn mulligan(&self, gs: &GameState, pidx: usize) -> Vec<usize> {
        // Toss cards costing > 3 (keep a playable early curve).
        gs.players[pidx]
            .hand
            .iter()
            .enumerate()
            .filter(|(_, c)| gs.printed_total_cost(c.id) > 3)
            .map(|(i, _)| i)
            .collect()
    }

    fn discards(&self, gs: &GameState, pidx: usize, n: usize) -> Vec<usize> {
        // Discard the cheapest cards (keep impactful ones).
        let mut idx: Vec<usize> = (0..gs.players[pidx].hand.len()).collect();
        idx.sort_by_key(|&i| gs.printed_total_cost(gs.players[pidx].hand[i].id));
        idx.into_iter().take(n).collect()
    }

    fn choose_blocks(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo]) -> Vec<Option<u32>> {
        heuristic_block_plan(gs, pidx, attackers)
    }

    fn sand_monster(&self, gs: &GameState, _pidx: usize, spell_id: CardId) -> bool {
        // Counter high-impact or expensive spells.
        let d = card_def(spell_id);
        matches!(d.name, "Meteor Shower" | "Banish" | "Flame Spear" | "Ancient Prophecy"
            | "Eternal Slumber" | "Eclipse the Sun" | "Lightning") || gs.printed_total_cost(spell_id) >= 3
    }

    fn cast_dispell(&self, _gs: &GameState, _pidx: usize, name: &str) -> bool {
        matches!(name, "The Godrays" | "Shifting Entropy" | "Warped Reality" | "Lightning")
    }

    fn choose_combat_play(&self, gs: &GameState, pidx: usize, attackers: &[AttackerInfo], before_blockers: bool, actions: &[Action]) -> usize {
        heuristic_combat_play(gs, pidx, attackers, before_blockers, actions)
    }

    fn respond_to_stack(&self, gs: &GameState, pidx: usize) -> Option<Action> {
        // On the opponent's turn (we're not active), use a Fast/Instant removal
        // from hand on their best threat, if we have one affordable. This is the
        // decoupled analogue of Python's respond_to_stack opp-turn removal.
        let opp = 1 - pidx;
        // only respond on opponent's turn (our own-turn plays go through the main loop)
        if gs.active_player == pidx {
            return None;
        }
        // Find a Fast/Instant removal spell we can cast and a good enemy target.
        let best_target = gs.players[opp]
            .board
            .iter()
            .filter(|p| !p.is_asleep() && p.can_be_targeted_by_spell(false))
            .max_by_key(|p| p.current_attack(gs) * 2 + p.vitality)
            .map(|p| (p.uid, p.vitality, p.current_attack(gs)));
        for (i, c) in gs.players[pidx].hand.iter().enumerate() {
            let d = card_def(c.id);
            let base = match d.speed { Speed::Slow => 0u8, Speed::Fast => 1, Speed::Instant => 2 };
            if gs.effective_speed(pidx, base) == 0 {
                continue; // not fast enough to respond
            }
            let (col, gray) = gs.card_cost(pidx, c.id);
            if !gs.can_pay(pidx, col, gray) {
                continue;
            }
            // Only respond with worthwhile removal on a real threat.
            if let Some((tuid, tvit, tatk)) = best_target {
                let h = gs.hardened_amount();
                let kills = match d.name {
                    "Flame Spear" => (FLAME_SPEAR_DAMAGE - h).max(0) >= tvit,
                    "Mana Slice" => (2 - h).max(0) >= tvit,
                    "Banish" => true,
                    "Decapitate" => false, // needs damaged; skip in response for simplicity
                    _ => false,
                };
                if kills && tatk >= 2 {
                    return Some(Action::play_target(i, tuid));
                }
            }
        }
        None
    }
}

#[allow(dead_code)]
fn _unused(gs: &GameState, pidx: usize) {
    let _ = legal_actions(gs, pidx);
}
