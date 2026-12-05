use pyo3::prelude::*;

pub mod types;
pub mod registry;
pub mod registry_data;
pub mod card_hooks_impls;
pub mod state;
pub mod action;
pub mod engine;
pub mod agents;
pub mod weights;
pub mod linear_agent;
pub mod fastflatmc_agent;
pub mod nn_obs;
pub mod neural_agent;
pub mod nnue_weights;
pub mod nnue_agent;
pub mod ismcts_agent;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod golden;

use crate::agents::HeuristicPolicy;
use crate::linear_agent::LinearPolicy;
use crate::fastflatmc_agent::FastFlatMcPolicy;
use crate::engine::{new_game, play_game};
use crate::state::Flags;
use rayon::prelude::*;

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

/// Build a deck spec (Vec<(CardId, count)>) from a Python dict {name: count}.
fn parse_deck(d: &pyo3::Bound<'_, pyo3::types::PyDict>) -> PyResult<Vec<(CardId, i32)>> {
    use pyo3::types::PyDictMethods;
    let mut out = Vec::new();
    for (k, v) in d.iter() {
        let name: String = k.extract()?;
        let cnt: i32 = v.extract()?;
        match crate::registry::id_by_name(&name) {
            Some(id) => out.push((id, cnt)),
            None => {
                return Err(pyo3::exceptions::PyKeyError::new_err(format!(
                    "unknown card: {name}"
                )))
            }
        }
    }
    Ok(out)
}

fn parse_color(s: &str) -> Faction {
    match s {
        "Legion" => Faction::Legion,
        "Ankhena" => Faction::Ankhena,
        "Arcadia" => Faction::Arcadia,
        _ => Faction::Neutral,
    }
}

/// Build Flags from Python preset rule_flags (overrides on top of defaults).
/// Unknown/absent keys keep the canonical default. String flags are mapped to the u8
/// encoding used internally.
fn flags_from_dict(d: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>) -> Flags {
    use pyo3::types::PyDictMethods;
    let mut f = Flags::default();
    let d = match d {
        Some(d) => d,
        None => return f,
    };
    macro_rules! geti {
        ($k:literal, $field:ident) => {
            if let Ok(Some(v)) = d.get_item($k) {
                if let Ok(x) = v.extract::<i32>() { f.$field = x; }
            }
        };
    }
    macro_rules! getb {
        ($k:literal, $field:ident) => {
            if let Ok(Some(v)) = d.get_item($k) {
                if let Ok(x) = v.extract::<bool>() { f.$field = x; }
            }
        };
    }
    geti!("godrays_hardened", godrays_hardened);
    geti!("time_passage_dmg", time_passage_dmg);
    geti!("meteor_shower_dmg", meteor_shower_dmg);
    geti!("axe_self_dmg", axe_self_dmg);
    geti!("junk_golem_gy_cost", junk_golem_gy_cost);
    geti!("time_passage_min_deck", time_passage_min_deck);
    // hero_heal_cap may be None in Python (uncapped); treat None as a large cap.
    if let Ok(Some(v)) = d.get_item("hero_heal_cap") {
        f.hero_heal_cap = v.extract::<i32>().unwrap_or(1_000_000);
    }
    getb!("outrider_cost_is_drawn", outrider_cost_is_drawn);
    getb!("destroyer_mills_10", destroyer_mills_10);
    getb!("eclipse_grants_haste", eclipse_grants_haste);
    getb!("entropic_reversal_exiles", entropic_reversal_exiles);
    getb!("p2_prismatic_crystal", p2_prismatic_crystal);
    getb!("counterspell_enabled", counterspell_enabled);
    getb!("sentinel_targets_sleeping", sentinel_targets_sleeping);
    getb!("vanguard_enrage_vindicator", vanguard_enrage_vindicator);
    getb!("outrider_bonus_cleaving", outrider_bonus_cleaving);
    // string enums -> u8
    if let Ok(Some(v)) = d.get_item("sand_monster_return_mode") {
        if let Ok(s) = v.extract::<String>() {
            f.sand_monster_return_mode = match s.as_str() {
                "hand_slow_0" => 0, "deck_top_0" => 1, _ => 2, // deck_top_normal
            };
        }
    }
    if let Ok(Some(v)) = d.get_item("eternal_slumber_mode") {
        if let Ok(s) = v.extract::<String>() {
            // 0 = opponent-only (default v5+), 1 = both boards
            f.eternal_slumber_mode = if s.contains("opp_only") { 0 } else { 1 };
        }
    }
    if let Ok(Some(v)) = d.get_item("flash_of_knowledge_mode") {
        if let Ok(s) = v.extract::<String>() {
            f.flash_of_knowledge_mode = if s == "interrupt_1" { 0 } else { 1 };
        }
    }
    f
}

fn kw_bit(name: &str) -> u16 {
    match name {
        "Haste" => Keywords::HASTE,
        "First Strike" => Keywords::FIRST_STRIKE,
        "Cleaving" => Keywords::CLEAVING,
        "Menacing" => Keywords::MENACING,
        "Vindicator" => Keywords::VINDICATOR,
        "Can't Block" => Keywords::CANT_BLOCK,
        "Feeble" => Keywords::FEEBLE,
        "Spellguard" => Keywords::SPELLGUARD,
        "Evanescent" => Keywords::EVANESCENT,
        "Enrage" => Keywords::ENRAGE,
        "Wither" => Keywords::WITHER,
        _ => 0,
    }
}

/// Build per-card overrides from Python dict {name: {colored_cost, gray_cost,
/// attack, vitality, durability, kw_add, kw_remove, speed}}.
fn overrides_from_dict(
    d: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<crate::state::OverrideMap> {
    use pyo3::types::{PyDictMethods, PyAnyMethods};
    let mut out = crate::state::OverrideMap::default();
    let d = match d { Some(d) => d, None => return Ok(out) };
    for (k, v) in d.iter() {
        let name: String = k.extract()?;
        let id = match crate::registry::id_by_name(&name) {
            Some(i) => i,
            None => return Err(pyo3::exceptions::PyKeyError::new_err(format!("unknown card: {name}"))),
        };
        let od: pyo3::Bound<'_, pyo3::types::PyDict> = v.extract()?;
        let mut o = crate::state::CardOverride::default();
        for (key, slot) in [("colored_cost", &mut o.colored_cost), ("gray_cost", &mut o.gray_cost)] {
            if let Some(x) = od.get_item(key)? {
                let pips = x.extract::<i32>()?;
                if pips < 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!("{name}: {key} cannot be negative")));
                }
                *slot = Some(pips);
            }
        }
        if let Ok(Some(x)) = od.get_item("attack") { o.attack = x.extract::<i32>().ok(); }
        if let Ok(Some(x)) = od.get_item("vitality") { o.vitality = x.extract::<i32>().ok(); }
        if let Ok(Some(x)) = od.get_item("durability") { o.durability = x.extract::<i32>().ok(); }
        if let Ok(Some(x)) = od.get_item("speed") {
            if let Ok(s) = x.extract::<String>() {
                o.speed = Some(match s.as_str() { "Fast" => 1, "Instant" => 2, _ => 0 });
            }
        }
        if let Ok(Some(x)) = od.get_item("kw_add") {
            if let Ok(list) = x.extract::<Vec<String>>() {
                for n in list { o.kw_add |= kw_bit(&n); }
            }
        }
        if let Ok(Some(x)) = od.get_item("kw_remove") {
            if let Ok(list) = x.extract::<Vec<String>>() {
                for n in list { o.kw_remove |= kw_bit(&n); }
            }
        }
        out.insert(id, o);
    }
    Ok(out)
}

/// Enum-dispatched policy wrapper avoiding heap allocation and vtable indirection
/// at the Python/`play_batch` boundary.
pub(crate) enum AgentPolicy {
    Heuristic(HeuristicPolicy),
    Linear(LinearPolicy),
    FastFlatMc(FastFlatMcPolicy),
    Neural(crate::neural_agent::NeuralPolicy),
    Nnue(crate::nnue_agent::NnuePolicy),
    Ismcts(crate::ismcts_agent::IsmctsPolicy),
}

/// Every agent the engine can build. The discriminant is the integer code
/// used across the Python boundary (`play_batch`, training collectors,
/// `run_sim.py --agent`). Python never hardcodes these numbers: it looks them
/// up by name through `sim_core.agent_codes()`, so renumbering here is safe.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Agent {
    Heuristic = 0,
    Linear = 1,
    FastFlatMc = 2,
    FastFlatMcLin = 3,
    /// Falls back to Heuristic when no neural weights are passed.
    Neural = 4,
    Nnue = 5,
    FastFlatMcNnue = 6,
    FastFlatMcNnueLin = 7,
    IsmctsNnue = 8,
    /// Falls back to Heuristic when no neural weights are passed.
    IsmctsCardNet = 9,
}

impl Agent {
    /// In code order, so `ALL[code]` is the agent with that code.
    pub(crate) const ALL: [Agent; 10] = [
        Agent::Heuristic,
        Agent::Linear,
        Agent::FastFlatMc,
        Agent::FastFlatMcLin,
        Agent::Neural,
        Agent::Nnue,
        Agent::FastFlatMcNnue,
        Agent::FastFlatMcNnueLin,
        Agent::IsmctsNnue,
        Agent::IsmctsCardNet,
    ];

    pub(crate) fn from_code(code: u8) -> Option<Agent> {
        Self::ALL.get(code as usize).copied()
    }

    /// Display name; also the stable key Python uses to look up codes.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Agent::Heuristic => "Heuristic",
            Agent::Linear => "Linear",
            Agent::FastFlatMc => "FastFlatMC",
            Agent::FastFlatMcLin => "FastFlatMC-lin",
            Agent::Neural => "Neural",
            Agent::Nnue => "NNUE",
            Agent::FastFlatMcNnue => "FastFlatMC-NNUE",
            Agent::FastFlatMcNnueLin => "FastFlatMC-NNUE-lin",
            Agent::IsmctsNnue => "ISMCTS-NNUE",
            Agent::IsmctsCardNet => "ISMCTS-CardNet",
        }
    }
}

/// Convert a Python-side agent code, rejecting codes outside the table instead
/// of silently playing Heuristic.
fn agent_arg(code: u8) -> PyResult<Agent> {
    Agent::from_code(code).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unknown agent code {code}; valid codes: {:?}",
            Agent::ALL.iter().map(|a| (*a as u8, a.name())).collect::<Vec<_>>()
        ))
    })
}

/// Optional runtime weights; `None` uses each agent's compiled-in defaults.
#[derive(Clone, Copy, Default)]
pub(crate) struct AgentWeights<'a> {
    pub linear: Option<[f32; 21]>,
    pub neural: Option<&'a std::sync::Arc<crate::neural_agent::NeuralWeights>>,
    pub nnue: Option<&'a std::sync::Arc<crate::nnue_weights::NnueWeights>>,
}

impl AgentPolicy {
    /// Build `agent`. `seed` seeds search agents; callers choose their own
    /// per-seat seed scheme, which existing results depend on.
    pub(crate) fn new(agent: Agent, seed: u64, w: &AgentWeights) -> AgentPolicy {
        use crate::ismcts_agent::IsmctsPolicy;
        use crate::nnue_agent::NnuePolicy;
        use std::sync::Arc;
        match agent {
            Agent::Heuristic => AgentPolicy::Heuristic(HeuristicPolicy),
            Agent::Linear => AgentPolicy::Linear(match w.linear {
                Some(weights) => LinearPolicy { weights },
                None => LinearPolicy::default(),
            }),
            Agent::FastFlatMc => AgentPolicy::FastFlatMc(FastFlatMcPolicy { seed, ..Default::default() }),
            Agent::FastFlatMcLin => {
                AgentPolicy::FastFlatMc(FastFlatMcPolicy { linear_rollout: true, seed, ..Default::default() })
            }
            Agent::Neural => match w.neural {
                Some(nn) => AgentPolicy::Neural(crate::neural_agent::NeuralPolicy { weights: Arc::clone(nn) }),
                None => AgentPolicy::Heuristic(HeuristicPolicy),
            },
            Agent::Nnue => AgentPolicy::Nnue(match w.nnue {
                Some(nnue) => NnuePolicy::from_arc(Arc::clone(nnue)),
                None => NnuePolicy::default(),
            }),
            Agent::FastFlatMcNnue => AgentPolicy::FastFlatMc(FastFlatMcPolicy {
                nnue_rollout: true,
                nnue_weights: w.nnue.map(Arc::clone),
                seed,
                ..Default::default()
            }),
            Agent::FastFlatMcNnueLin => AgentPolicy::FastFlatMc(FastFlatMcPolicy {
                linear_rollout: true,
                nnue_shortlist: true,
                nnue_weights: w.nnue.map(Arc::clone),
                seed,
                ..Default::default()
            }),
            Agent::IsmctsNnue => AgentPolicy::Ismcts(match w.nnue {
                Some(nnue) => IsmctsPolicy::with_nnue(Arc::clone(nnue), seed),
                None => IsmctsPolicy::with_seed(seed),
            }),
            Agent::IsmctsCardNet => match w.neural {
                Some(nn) => AgentPolicy::Ismcts(IsmctsPolicy::with_cardnet(Arc::clone(nn), seed)),
                None => AgentPolicy::Heuristic(HeuristicPolicy),
            },
        }
    }
}

macro_rules! delegate_policy {
    ($self:expr, $method:ident ( $($arg:expr),* )) => {
        match $self {
            AgentPolicy::Heuristic(p) => p.$method($($arg),*),
            AgentPolicy::Linear(p) => p.$method($($arg),*),
            AgentPolicy::FastFlatMc(p) => p.$method($($arg),*),
            AgentPolicy::Neural(p) => p.$method($($arg),*),
            AgentPolicy::Nnue(p) => p.$method($($arg),*),
            AgentPolicy::Ismcts(p) => p.$method($($arg),*),
        }
    };
}

impl crate::action::Policy for AgentPolicy {
    fn allows_interrupts(&self) -> bool { delegate_policy!(self, allows_interrupts()) }
    fn choose_action(&self, gs: &crate::state::GameState, pidx: usize, actions: &[crate::action::Action]) -> usize { delegate_policy!(self, choose_action(gs, pidx, actions)) }
    fn reveal_death_ward(&self, gs: &crate::state::GameState, pidx: usize, incoming: i32) -> bool { delegate_policy!(self, reveal_death_ward(gs, pidx, incoming)) }
    fn outrider_pay(&self, gs: &crate::state::GameState, pidx: usize, cost: i32) -> bool { delegate_policy!(self, outrider_pay(gs, pidx, cost)) }
    fn mulligan(&self, gs: &crate::state::GameState, pidx: usize) -> Vec<usize> { delegate_policy!(self, mulligan(gs, pidx)) }
    fn discards(&self, gs: &crate::state::GameState, pidx: usize, n: usize) -> Vec<usize> { delegate_policy!(self, discards(gs, pidx, n)) }
    fn choose_blocks(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[crate::action::AttackerInfo]) -> Vec<Option<u32>> { delegate_policy!(self, choose_blocks(gs, pidx, attackers)) }
    fn sand_monster(&self, gs: &crate::state::GameState, pidx: usize, spell_id: CardId) -> bool { delegate_policy!(self, sand_monster(gs, pidx, spell_id)) }
    fn cast_dispell(&self, gs: &crate::state::GameState, pidx: usize, perm_id: CardId) -> bool { delegate_policy!(self, cast_dispell(gs, pidx, perm_id)) }
    fn choose_combat_play(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[crate::action::AttackerInfo], before_blockers: bool, actions: &[crate::action::Action]) -> usize { delegate_policy!(self, choose_combat_play(gs, pidx, attackers, before_blockers, actions)) }
    fn respond_to_stack(&self, gs: &crate::state::GameState, pidx: usize) -> Option<crate::action::Action> { delegate_policy!(self, respond_to_stack(gs, pidx)) }
    fn predict(&self, gs: &crate::state::GameState, pidx: usize, top: &[crate::state::CardInst], is_prophecy: bool) -> (Vec<usize>, Vec<usize>) { delegate_policy!(self, predict(gs, pidx, top, is_prophecy)) }
    fn predict_opponent(&self, gs: &crate::state::GameState, pidx: usize, opp_idx: usize, top: &[crate::state::CardInst]) -> (Vec<usize>, Vec<usize>) { delegate_policy!(self, predict_opponent(gs, pidx, opp_idx, top)) }
    fn scavenger_mode(&self, gs: &crate::state::GameState, pidx: usize) -> bool { delegate_policy!(self, scavenger_mode(gs, pidx)) }
    fn sentinel_target(&self, gs: &crate::state::GameState, pidx: usize, allow_sleeping: bool) -> Option<(usize, u32, i32)> { delegate_policy!(self, sentinel_target(gs, pidx, allow_sleeping)) }
    fn chained_dragon_target(&self, gs: &crate::state::GameState, pidx: usize, dmg: i32) -> (bool, usize, u32) { delegate_policy!(self, chained_dragon_target(gs, pidx, dmg)) }
    fn lightning_option(&self, gs: &crate::state::GameState, pidx: usize) -> u8 { delegate_policy!(self, lightning_option(gs, pidx)) }
}

fn run_one(
    deck0: &[(CardId, i32)],
    color0: Faction,
    agent0: Agent,
    deck1: &[(CardId, i32)],
    color1: Faction,
    agent1: Agent,
    flags: Flags,
    overrides: &crate::state::OverrideMap,
    lin_w: Option<[f32; 21]>,
    nn_w: Option<&std::sync::Arc<crate::neural_agent::NeuralWeights>>,
    nnue_w: Option<&std::sync::Arc<crate::nnue_weights::NnueWeights>>,
    seed: u64,
) -> usize {
    let mut gs = new_game(deck0, color0, deck1, color1, flags, seed);
    gs.overrides = overrides.clone().into();
    let seat_seed = |seat: u64| seed.wrapping_mul(7).wrapping_add(seat);
    let weights = AgentWeights { linear: lin_w, neural: nn_w, nnue: nnue_w };
    let p0 = AgentPolicy::new(agent0, seat_seed(0), &weights);
    let p1 = AgentPolicy::new(agent1, seat_seed(1), &weights);
    play_game(&mut gs, &p0, &p1)
}

/// Batch entrypoint: run N games across all cores. Each task is a tuple
/// (deck0 dict, color0, agent0, deck1 dict, color1, agent1, seed). flags shared.
/// Returns a list of winning seat indices (0/1).
#[pyfunction]
#[pyo3(signature = (deck0, color0, agent0, deck1, color1, agent1, seeds, flags=None, overrides=None, linear_weights=None, neural_weights=None, nnue_weights=None))]
#[allow(clippy::too_many_arguments)]
fn play_batch(
    py: Python<'_>,
    deck0: &pyo3::Bound<'_, pyo3::types::PyDict>,
    color0: &str,
    agent0: u8,
    deck1: &pyo3::Bound<'_, pyo3::types::PyDict>,
    color1: &str,
    agent1: u8,
    seeds: Vec<u64>,
    flags: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
    overrides: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
    linear_weights: Option<Vec<f32>>,
    neural_weights: Option<Vec<f32>>,
    nnue_weights: Option<Vec<f32>>,
) -> PyResult<Vec<usize>> {
    let (agent0, agent1) = (agent_arg(agent0)?, agent_arg(agent1)?);
    let d0 = parse_deck(deck0)?;
    let d1 = parse_deck(deck1)?;
    let c0 = parse_color(color0);
    let c1 = parse_color(color1);
    let flags = flags_from_dict(flags);
    let ovr = overrides_from_dict(overrides)?;
    let lin_w: Option<[f32; 21]> = match linear_weights {
        Some(v) if v.len() == 21 => {
            let mut a = [0.0f32; 21];
            a.copy_from_slice(&v);
            Some(a)
        }
        _ => None,
    };
    let nn_w: Option<std::sync::Arc<crate::neural_agent::NeuralWeights>> = match neural_weights {
        Some(v) => Some(std::sync::Arc::new(
            crate::neural_agent::NeuralWeights::from_f32_slice(&v, crate::nn_obs::card_vocab_size())
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        )),
        None => None,
    };
    let nnue_w: Option<std::sync::Arc<crate::nnue_weights::NnueWeights>> = match nnue_weights {
        Some(v) => Some(std::sync::Arc::new(
            crate::nnue_agent::nnue_from_f32_slice(&v)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        )),
        None => None,
    };
    let results = py.detach(|| {
        seeds
            .par_iter()
            .map(|&s| run_one(&d0, c0, agent0, &d1, c1, agent1, flags, &ovr, lin_w, nn_w.as_ref(), nnue_w.as_ref(), s))
            .collect::<Vec<usize>>()
    });
    Ok(results)
}
/// Parity harness: dump every card's static fields for diffing against cards.py.
#[pyfunction]
fn dump_cards(py: Python<'_>) -> PyResult<Py<pyo3::types::PyList>> {
    use pyo3::types::{PyDict, PyList};
    let list = PyList::empty(py);
    for i in 0..registry::card_count() {
        let d = registry::card_def_at(i);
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
        row.set_item("card_type", d.card_type)?;
        row.set_item("spell_subtype", subtype_str(d.spell_subtype))?;
        row.set_item("node_duration", d.node_duration)?;
        row.set_item("slumber_on_bloom", d.slumber_on_bloom)?;
        row.set_item("is_slumber_card", d.is_slumber_card)?;
        row.set_item("immune_exile_obliterate", d.immune_exile_obliterate)?;
        row.set_item("is_token", d.is_token)?;
        row.set_item("is_dragon", d.is_dragon)?;
        row.set_item("keywords", d.keywords.0)?;
        list.append(row)?;
    }
    let _ = REGISTRY;
    Ok(list.into())
}

/// Collect (features, label) training samples from self-play games under the
/// given agent (default heuristic=0). Plays all ordered deck pairings, sampling
/// player-0 features at the given turns. Returns (list_of_21f_lists, list_of_0/1).
#[pyfunction]
#[pyo3(signature = (decks, n_games, agent=0, sample_turns=vec![4,8,12,16,20,26], flags=None, overrides=None))]
#[allow(clippy::too_many_arguments)]
fn collect_features(
    py: Python<'_>,
    decks: &pyo3::Bound<'_, pyo3::types::PyList>,
    n_games: usize,
    agent: u8,
    sample_turns: Vec<i32>,
    flags: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
    overrides: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<(Vec<Vec<f32>>, Vec<u8>)> {
    use pyo3::types::{PyAnyMethods, PyListMethods};
    // decks: list of (deck_dict, color_str) tuples
    let mut specs: Vec<(Vec<(CardId, i32)>, Faction)> = Vec::new();
    for item in decks.iter() {
        let tup: (pyo3::Bound<'_, pyo3::types::PyDict>, String) = item.extract()?;
        specs.push((parse_deck(&tup.0)?, parse_color(&tup.1)));
    }
    let fl = flags_from_dict(flags);
    let ovr = overrides_from_dict(overrides)?;
    let nd = specs.len();
    let turns = sample_turns;

    let tasks: Vec<(usize, usize, u64)> = (0..n_games)
        .map(|g| {
            let i = (g / nd) % nd;
            let mut j = g % nd;
            if i == j { j = (j + 1) % nd; }
            (i, j, g as u64 + 1)
        })
        .collect();

    let results: Vec<(Vec<[f32; 21]>, bool)> = py.detach(|| {
        tasks
            .par_iter()
            .map(|&(i, j, seed)| {
                let (d0, c0) = &specs[i];
                let (d1, c1) = &specs[j];
                let mut gs = crate::engine::new_game(d0, *c0, d1, *c1, fl, seed);
                gs.overrides = ovr.clone().into();
                let h = HeuristicPolicy;
                // agent only affects piloting; for data collection default heuristic
                let _ = agent;
                crate::engine::play_game_collecting(&mut gs, &h, &h, &turns)
            })
            .collect()
    });

    let mut feats: Vec<Vec<f32>> = Vec::new();
    let mut labels: Vec<u8> = Vec::new();
    for (snaps, p0_won) in results {
        for s in snaps {
            feats.push(s.to_vec());
            labels.push(if p0_won { 1 } else { 0 });
        }
    }
    Ok((feats, labels))
}

#[pyfunction]
fn nn_vocab_size() -> usize {
    crate::nn_obs::card_vocab_size()
}

/// `collect_ppo_rollout` opponent value meaning "PPO plays both seats".
const PPO_SELF_PLAY: u8 = 99;

#[pyfunction]
#[pyo3(signature = (weights_bytes, decks, n_games, opp_mode=PPO_SELF_PLAY, base_seed=1, gamma=0.99, gae_lam=0.95, flags=None, overrides=None))]
#[allow(clippy::too_many_arguments)]
fn collect_ppo_rollout<'py>(
    py: Python<'py>,
    weights_bytes: &[u8],
    decks: Vec<(Py<pyo3::types::PyDict>, String)>,
    n_games: usize,
    opp_mode: u8,
    base_seed: u64,
    gamma: f32,
    gae_lam: f32,
    flags: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
    overrides: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    use pyo3::types::{PyBytes, PyDict};
    if weights_bytes.len() % 4 != 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("weights_bytes len must be multiple of 4"));
    }
    let f32s: Vec<f32> = weights_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let weights = std::sync::Arc::new(
        crate::neural_agent::NeuralWeights::from_f32_slice(&f32s, crate::nn_obs::card_vocab_size())
            .map_err(pyo3::exceptions::PyValueError::new_err)?,
    );
    let mut specs = Vec::with_capacity(decks.len());
    for (d, c) in decks {
        specs.push(crate::neural_agent::DeckSpec {
            cards: parse_deck(d.bind(py))?,
            color: parse_color(&c),
        });
    }
    // `opp_mode` is an agent code, or PPO_SELF_PLAY for PPO-vs-PPO.
    let opp = if opp_mode == PPO_SELF_PLAY { None } else { Some(agent_arg(opp_mode)?) };
    let fl = flags_from_dict(flags);
    let ovr = overrides_from_dict(overrides)?;
    let b = py.detach(|| {
        crate::neural_agent::collect_ppo_rollout(
            weights, &specs, fl, &ovr, n_games, opp, base_seed, gamma, gae_lam,
        )
    });

    let d = PyDict::new(py);
    let f32_bytes = |v: &[f32]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        PyBytes::new(py, slice).unbind()
    };
    let u16_bytes = |v: &[u16]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        PyBytes::new(py, slice).unbind()
    };
    let u32_bytes = |v: &[u32]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        PyBytes::new(py, slice).unbind()
    };
    d.set_item("scalars", f32_bytes(&b.scalars))?;
    d.set_item("toks", u16_bytes(&b.toks))?;
    d.set_item("hand_feats", f32_bytes(&b.hand_feats))?;
    d.set_item("my_board_feats", f32_bytes(&b.my_board_feats))?;
    d.set_item("opp_board_feats", f32_bytes(&b.opp_board_feats))?;
    d.set_item("act_toks", u16_bytes(&b.act_toks))?;
    d.set_item("act_feats", f32_bytes(&b.act_feats))?;
    d.set_item("act_counts", u32_bytes(&b.act_counts))?;
    d.set_item("chosen", u32_bytes(&b.chosen))?;
    d.set_item("old_logp", f32_bytes(&b.old_logp))?;
    d.set_item("rets", f32_bytes(&b.rets))?;
    d.set_item("advs", f32_bytes(&b.advs))?;
    d.set_item("n_steps", b.n_steps)?;
    d.set_item("ppo_wins", b.ppo_wins)?;
    d.set_item("n_games", b.n_games)?;
    Ok(d.unbind())
}

struct NnuePair {
    pidx: u8,
    won: u8,
    sp_best: Vec<u16>,
    den_best: [f32; 21],
    prior_best: f32,
    sp_other: Vec<u16>,
    den_other: [f32; 21],
    prior_other: f32,
}

struct NnueRankCollector {
    inner: FastFlatMcPolicy,
    pairs: std::cell::RefCell<Vec<NnuePair>>,
}

impl crate::action::Policy for NnueRankCollector {
    fn allows_interrupts(&self) -> bool { self.inner.allows_interrupts() }
    fn reveal_death_ward(&self, gs: &crate::state::GameState, pidx: usize, incoming: i32) -> bool { self.inner.reveal_death_ward(gs, pidx, incoming) }
    fn outrider_pay(&self, gs: &crate::state::GameState, pidx: usize, cost: i32) -> bool { self.inner.outrider_pay(gs, pidx, cost) }
    fn mulligan(&self, gs: &crate::state::GameState, pidx: usize) -> Vec<usize> { self.inner.mulligan(gs, pidx) }
    fn discards(&self, gs: &crate::state::GameState, pidx: usize, n: usize) -> Vec<usize> { self.inner.discards(gs, pidx, n) }
    fn choose_blocks(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[crate::action::AttackerInfo]) -> Vec<Option<u32>> { self.inner.choose_blocks(gs, pidx, attackers) }
    fn sand_monster(&self, gs: &crate::state::GameState, pidx: usize, spell_id: CardId) -> bool { self.inner.sand_monster(gs, pidx, spell_id) }
    fn cast_dispell(&self, gs: &crate::state::GameState, pidx: usize, perm_id: CardId) -> bool { self.inner.cast_dispell(gs, pidx, perm_id) }
    fn choose_combat_play(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[crate::action::AttackerInfo], before_blockers: bool, actions: &[crate::action::Action]) -> usize { self.inner.choose_combat_play(gs, pidx, attackers, before_blockers, actions) }
    fn respond_to_stack(&self, gs: &crate::state::GameState, pidx: usize) -> Option<crate::action::Action> { self.inner.respond_to_stack(gs, pidx) }
    fn predict(&self, gs: &crate::state::GameState, pidx: usize, top: &[crate::state::CardInst], is_prophecy: bool) -> (Vec<usize>, Vec<usize>) { self.inner.predict(gs, pidx, top, is_prophecy) }
    fn predict_opponent(&self, gs: &crate::state::GameState, pidx: usize, opp_idx: usize, top: &[crate::state::CardInst]) -> (Vec<usize>, Vec<usize>) { self.inner.predict_opponent(gs, pidx, opp_idx, top) }
    fn scavenger_mode(&self, gs: &crate::state::GameState, pidx: usize) -> bool { self.inner.scavenger_mode(gs, pidx) }
    fn sentinel_target(&self, gs: &crate::state::GameState, pidx: usize, allow_sleeping: bool) -> Option<(usize, u32, i32)> { self.inner.sentinel_target(gs, pidx, allow_sleeping) }
    fn chained_dragon_target(&self, gs: &crate::state::GameState, pidx: usize, dmg: i32) -> (bool, usize, u32) { self.inner.chained_dragon_target(gs, pidx, dmg) }
    fn lightning_option(&self, gs: &crate::state::GameState, pidx: usize) -> u8 { self.inner.lightning_option(gs, pidx) }

    fn choose_action(&self, gs: &crate::state::GameState, pidx: usize, actions: &[crate::action::Action]) -> usize {
        let chosen = self.inner.choose_action(gs, pidx, actions);
        if actions.len() < 2 {
            return chosen;
        }
        let mut sim = gs.clone();
        crate::engine::apply_action_eval(&mut sim, pidx, actions[chosen]);
        if sim.winner.is_some() {
            return chosen;
        }
        let mut sp_best = Vec::with_capacity(32);
        crate::nnue_agent::extract_sparse_into(&sim, pidx, &mut sp_best);
        let den_best = crate::linear_agent::extract_features(&sim, pidx);
        let prior_best = crate::linear_agent::heuristic_prior(gs, pidx, actions[chosen]);

        let mut recorded = 0usize;
        let mut pairs = self.pairs.borrow_mut();
        for (j, &act) in actions.iter().enumerate() {
            if j == chosen || crate::linear_agent::is_dominated_play(gs, pidx, act) {
                continue;
            }
            sim.copy_from(gs);
            crate::engine::apply_action_eval(&mut sim, pidx, act);
            if sim.winner.is_some() {
                continue;
            }
            let mut sp_other = Vec::with_capacity(32);
            crate::nnue_agent::extract_sparse_into(&sim, pidx, &mut sp_other);
            let den_other = crate::linear_agent::extract_features(&sim, pidx);
            let prior_other = crate::linear_agent::heuristic_prior(gs, pidx, act);
            pairs.push(NnuePair {
                pidx: pidx as u8,
                won: 0,
                sp_best: sp_best.clone(),
                den_best,
                prior_best,
                sp_other,
                den_other,
                prior_other,
            });
            recorded += 1;
            if recorded >= 6 {
                break;
            }
        }
        chosen
    }
}

#[pyfunction]
#[pyo3(signature = (decks, n_games, base_seed=1, flags=None, overrides=None))]
fn collect_nnue_rankings<'py>(
    py: Python<'py>,
    decks: &pyo3::Bound<'_, pyo3::types::PyList>,
    n_games: usize,
    base_seed: u64,
    flags: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
    overrides: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    use pyo3::types::{PyAnyMethods, PyBytes, PyDict, PyListMethods};
    let mut specs: Vec<(Vec<(CardId, i32)>, Faction)> = Vec::new();
    for item in decks.iter() {
        let tup: (pyo3::Bound<'_, pyo3::types::PyDict>, String) = item.extract()?;
        specs.push((parse_deck(&tup.0)?, parse_color(&tup.1)));
    }
    let fl = flags_from_dict(flags);
    let ovr = overrides_from_dict(overrides)?;
    let nd = specs.len();
    let tasks: Vec<(usize, usize, u64)> = (0..n_games)
        .map(|g| {
            let i = (g / nd) % nd;
            let mut j = g % nd;
            if i == j { j = (j + 1) % nd; }
            (i, j, base_seed + g as u64)
        })
        .collect();

    let chunks: Vec<Vec<NnuePair>> = py.detach(|| {
        tasks
            .par_iter()
            .map(|&(i, j, seed)| {
                let (d0, c0) = &specs[i];
                let (d1, c1) = &specs[j];
                let mut gs = new_game(d0, *c0, d1, *c1, fl, seed);
                gs.overrides = ovr.clone().into();
                let p0 = NnueRankCollector {
                    inner: FastFlatMcPolicy { linear_rollout: true, top_k: 6, margin: 0.02, seed: seed.wrapping_mul(7), ..Default::default() },
                    pairs: std::cell::RefCell::new(Vec::new()),
                };
                let p1 = NnueRankCollector {
                    inner: FastFlatMcPolicy { linear_rollout: true, top_k: 6, margin: 0.02, seed: seed.wrapping_mul(7).wrapping_add(1), ..Default::default() },
                    pairs: std::cell::RefCell::new(Vec::new()),
                };
                let winner = play_game(&mut gs, &p0, &p1);
                let mut v = p0.pairs.into_inner();
                v.extend(p1.pairs.into_inner());
                for p in &mut v {
                    p.won = u8::from(p.pidx as usize == winner);
                }
                v
            })
            .collect()
    });

    let mut sp_best: Vec<u16> = Vec::new();
    let mut off_best: Vec<u32> = Vec::with_capacity(n_games * 32);
    let mut den_best: Vec<f32> = Vec::new();
    let mut prior_best: Vec<f32> = Vec::new();
    let mut sp_other: Vec<u16> = Vec::new();
    let mut off_other: Vec<u32> = Vec::with_capacity(n_games * 32);
    let mut den_other: Vec<f32> = Vec::new();
    let mut prior_other: Vec<f32> = Vec::new();
    let mut won: Vec<u8> = Vec::with_capacity(n_games * 32);
    let mut n_pairs = 0usize;

    for ch in chunks {
        for p in ch {
            off_best.push(sp_best.len() as u32);
            sp_best.extend_from_slice(&p.sp_best);
            den_best.extend_from_slice(&p.den_best);
            prior_best.push(p.prior_best);

            off_other.push(sp_other.len() as u32);
            sp_other.extend_from_slice(&p.sp_other);
            den_other.extend_from_slice(&p.den_other);
            prior_other.push(p.prior_other);
            won.push(p.won);
            n_pairs += 1;
        }
    }

    let d = PyDict::new(py);
    let f32_bytes = |v: &[f32]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        PyBytes::new(py, slice).unbind()
    };
    let u16_bytes = |v: &[u16]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        PyBytes::new(py, slice).unbind()
    };
    let u32_bytes = |v: &[u32]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        PyBytes::new(py, slice).unbind()
    };
    d.set_item("sp_best", u16_bytes(&sp_best))?;
    d.set_item("off_best", u32_bytes(&off_best))?;
    d.set_item("den_best", f32_bytes(&den_best))?;
    d.set_item("prior_best", f32_bytes(&prior_best))?;
    d.set_item("sp_other", u16_bytes(&sp_other))?;
    d.set_item("off_other", u32_bytes(&off_other))?;
    d.set_item("den_other", f32_bytes(&den_other))?;
    d.set_item("prior_other", f32_bytes(&prior_other))?;
    d.set_item("won", PyBytes::new(py, &won).unbind())?;
    d.set_item("n_pairs", n_pairs)?;
    Ok(d.unbind())
}

struct CandRec {
    sp: Vec<u16>,
    den: [f32; 21],
    prior: f32,
    pi: f32,
}

struct SelfPlayDecision {
    pidx: u8,
    won: u8,
    sp_root: Vec<u16>,
    den_root: [f32; 21],
    cands: Vec<CandRec>,
}

struct IsmctsSelfPlayCollector {
    inner: crate::ismcts_agent::IsmctsPolicy,
    temp_turns: i32,
    rng: std::cell::RefCell<crate::state::Rng>,
    records: std::cell::RefCell<Vec<SelfPlayDecision>>,
}

impl crate::action::Policy for IsmctsSelfPlayCollector {
    fn allows_interrupts(&self) -> bool { self.inner.allows_interrupts() }
    fn reveal_death_ward(&self, gs: &crate::state::GameState, pidx: usize, incoming: i32) -> bool { self.inner.reveal_death_ward(gs, pidx, incoming) }
    fn outrider_pay(&self, gs: &crate::state::GameState, pidx: usize, cost: i32) -> bool { self.inner.outrider_pay(gs, pidx, cost) }
    fn mulligan(&self, gs: &crate::state::GameState, pidx: usize) -> Vec<usize> { self.inner.mulligan(gs, pidx) }
    fn discards(&self, gs: &crate::state::GameState, pidx: usize, n: usize) -> Vec<usize> { self.inner.discards(gs, pidx, n) }
    fn choose_blocks(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[crate::action::AttackerInfo]) -> Vec<Option<u32>> { self.inner.choose_blocks(gs, pidx, attackers) }
    fn sand_monster(&self, gs: &crate::state::GameState, pidx: usize, spell_id: CardId) -> bool { self.inner.sand_monster(gs, pidx, spell_id) }
    fn cast_dispell(&self, gs: &crate::state::GameState, pidx: usize, perm_id: CardId) -> bool { self.inner.cast_dispell(gs, pidx, perm_id) }
    fn choose_combat_play(&self, gs: &crate::state::GameState, pidx: usize, attackers: &[crate::action::AttackerInfo], before_blockers: bool, actions: &[crate::action::Action]) -> usize { self.inner.choose_combat_play(gs, pidx, attackers, before_blockers, actions) }
    fn respond_to_stack(&self, gs: &crate::state::GameState, pidx: usize) -> Option<crate::action::Action> { self.inner.respond_to_stack(gs, pidx) }
    fn predict(&self, gs: &crate::state::GameState, pidx: usize, top: &[crate::state::CardInst], is_prophecy: bool) -> (Vec<usize>, Vec<usize>) { self.inner.predict(gs, pidx, top, is_prophecy) }
    fn predict_opponent(&self, gs: &crate::state::GameState, pidx: usize, opp_idx: usize, top: &[crate::state::CardInst]) -> (Vec<usize>, Vec<usize>) { self.inner.predict_opponent(gs, pidx, opp_idx, top) }
    fn scavenger_mode(&self, gs: &crate::state::GameState, pidx: usize) -> bool { self.inner.scavenger_mode(gs, pidx) }
    fn sentinel_target(&self, gs: &crate::state::GameState, pidx: usize, allow_sleeping: bool) -> Option<(usize, u32, i32)> { self.inner.sentinel_target(gs, pidx, allow_sleeping) }
    fn chained_dragon_target(&self, gs: &crate::state::GameState, pidx: usize, dmg: i32) -> (bool, usize, u32) { self.inner.chained_dragon_target(gs, pidx, dmg) }
    fn lightning_option(&self, gs: &crate::state::GameState, pidx: usize) -> u8 { self.inner.lightning_option(gs, pidx) }

    fn choose_action(&self, gs: &crate::state::GameState, pidx: usize, actions: &[crate::action::Action]) -> usize {
        crate::agents::with_terminal_guard(gs, pidx, actions, |safe| {
            if safe.len() <= 1 {
                return 0;
            }
            let (best_i, visits) = self.inner.search_nonterminal_visits(gs, pidx, safe);
            let total_v: u32 = visits.iter().sum();

            let chosen = if gs.turn_number <= self.temp_turns && total_v > 0 {
                let u = ((self.rng.borrow_mut().next_u64() >> 11) as f32 / ((1u64 << 53) as f32))
                    * total_v as f32;
                let mut acc = 0.0f32;
                let mut pick = best_i;
                for (k, &v) in visits.iter().enumerate() {
                    acc += v as f32;
                    if u <= acc {
                        pick = k;
                        break;
                    }
                }
                pick
            } else {
                best_i
            };

            let mut sp_root = Vec::with_capacity(32);
            crate::nnue_agent::extract_sparse_into(gs, pidx, &mut sp_root);
            let den_root = crate::linear_agent::extract_features(gs, pidx);

            let mut sim = gs.clone();
            let mut cands = Vec::with_capacity(safe.len());
            let mut pi_sum = 0.0f32;
            for (k, &act) in safe.iter().enumerate() {
                let pi = if total_v > 0 {
                    visits[k] as f32 / total_v as f32
                } else {
                    1.0 / safe.len() as f32
                };
                if act == crate::action::Action::Pass {
                    cands.push(CandRec {
                        sp: sp_root.clone(),
                        den: den_root,
                        prior: 0.0,
                        pi,
                    });
                    pi_sum += pi;
                } else {
                    sim.copy_from(gs);
                    crate::engine::apply_action_eval(&mut sim, pidx, act);
                    if sim.winner.is_some() {
                        continue;
                    }
                    let mut sp_c = Vec::with_capacity(32);
                    crate::nnue_agent::extract_sparse_into(&sim, pidx, &mut sp_c);
                    let den_c = crate::linear_agent::extract_features(&sim, pidx);
                    let prior_c = crate::linear_agent::heuristic_prior(gs, pidx, act);
                    cands.push(CandRec {
                        sp: sp_c,
                        den: den_c,
                        prior: prior_c,
                        pi,
                    });
                    pi_sum += pi;
                }
            }
            if cands.len() >= 2 && pi_sum > 0.0 {
                let inv = 1.0 / pi_sum;
                for c in &mut cands {
                    c.pi *= inv;
                }
                self.records.borrow_mut().push(SelfPlayDecision {
                    pidx: pidx as u8,
                    won: 0,
                    sp_root,
                    den_root,
                    cands,
                });
            }
            chosen
        })
    }
}

#[pyfunction]
#[pyo3(signature = (nnue_weights, decks, n_games, opp_mode=Agent::IsmctsNnue as u8, worlds=12, sims_per_world=12, temp_turns=6, base_seed=1, flags=None, overrides=None))]
#[allow(clippy::too_many_arguments)]
fn collect_ismcts_selfplay<'py>(
    py: Python<'py>,
    nnue_weights: Option<Vec<f32>>,
    decks: &pyo3::Bound<'_, pyo3::types::PyList>,
    n_games: usize,
    opp_mode: u8,
    worlds: usize,
    sims_per_world: usize,
    temp_turns: i32,
    base_seed: u64,
    flags: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
    overrides: Option<&pyo3::Bound<'_, pyo3::types::PyDict>>,
) -> PyResult<Py<pyo3::types::PyDict>> {
    use pyo3::types::{PyAnyMethods, PyBytes, PyDict, PyListMethods};
    let mut specs: Vec<(Vec<(CardId, i32)>, Faction)> = Vec::new();
    for item in decks.iter() {
        let tup: (pyo3::Bound<'_, pyo3::types::PyDict>, String) = item.extract()?;
        specs.push((parse_deck(&tup.0)?, parse_color(&tup.1)));
    }
    // `opp_mode` is an agent code: ISMCTS-NNUE means self-play on both seats.
    let opp = agent_arg(opp_mode)?;
    let fl = flags_from_dict(flags);
    let ovr = overrides_from_dict(overrides)?;
    let nnue_arc: Option<std::sync::Arc<crate::nnue_weights::NnueWeights>> = match nnue_weights {
        Some(v) => Some(std::sync::Arc::new(
            crate::nnue_agent::nnue_from_f32_slice(&v)
                .map_err(pyo3::exceptions::PyValueError::new_err)?,
        )),
        None => None,
    };

    let nd = specs.len();
    let tasks: Vec<(usize, usize, u64)> = (0..n_games)
        .map(|g| {
            let i = (g / nd) % nd;
            let mut j = g % nd;
            if i == j {
                j = (j + 1) % nd;
            }
            (i, j, base_seed + g as u64)
        })
        .collect();

    let mk_ismcts = |seed: u64| -> crate::ismcts_agent::IsmctsPolicy {
        let mut p = match &nnue_arc {
            Some(w) => crate::ismcts_agent::IsmctsPolicy::with_nnue(std::sync::Arc::clone(w), seed),
            None => crate::ismcts_agent::IsmctsPolicy::with_seed(seed),
        };
        p.worlds = worlds;
        p.sims_per_world = sims_per_world;
        p
    };

    let chunks: Vec<Vec<SelfPlayDecision>> = py.detach(|| {
        tasks
            .par_iter()
            .map(|&(i, j, seed)| {
                let (d0, c0) = &specs[i];
                let (d1, c1) = &specs[j];
                let mut gs = new_game(d0, *c0, d1, *c1, fl, seed);
                gs.overrides = ovr.clone().into();
                if opp == Agent::IsmctsNnue {
                    let p0 = IsmctsSelfPlayCollector {
                        inner: mk_ismcts(seed.wrapping_mul(7)),
                        temp_turns,
                        rng: std::cell::RefCell::new(crate::state::Rng::new(seed.wrapping_mul(11).wrapping_add(1))),
                        records: std::cell::RefCell::new(Vec::new()),
                    };
                    let p1 = IsmctsSelfPlayCollector {
                        inner: mk_ismcts(seed.wrapping_mul(7).wrapping_add(1)),
                        temp_turns,
                        rng: std::cell::RefCell::new(crate::state::Rng::new(seed.wrapping_mul(11).wrapping_add(2))),
                        records: std::cell::RefCell::new(Vec::new()),
                    };
                    let winner = play_game(&mut gs, &p0, &p1);
                    let mut v = p0.records.into_inner();
                    v.extend(p1.records.into_inner());
                    for r in &mut v {
                        r.won = u8::from(r.pidx as usize == winner);
                    }
                    v
                } else {
                    let seat = (seed as usize) % 2;
                    let col = IsmctsSelfPlayCollector {
                        inner: mk_ismcts(seed.wrapping_mul(7).wrapping_add(seat as u64)),
                        temp_turns,
                        rng: std::cell::RefCell::new(crate::state::Rng::new(seed.wrapping_mul(11).wrapping_add(3))),
                        records: std::cell::RefCell::new(Vec::new()),
                    };
                    // Opponents: Linear, FastFlatMC-lin, NNUE (current weights);
                    // any other agent plays Heuristic.
                    let opp = match opp {
                        Agent::Linear | Agent::FastFlatMcLin | Agent::Nnue => opp,
                        _ => Agent::Heuristic,
                    };
                    let weights = AgentWeights { nnue: nnue_arc.as_ref(), ..Default::default() };
                    let opp = AgentPolicy::new(opp, seed.wrapping_mul(13), &weights);
                    let winner = if seat == 0 {
                        play_game(&mut gs, &col, &opp)
                    } else {
                        play_game(&mut gs, &opp, &col)
                    };
                    let mut v = col.records.into_inner();
                    for r in &mut v {
                        r.won = u8::from(r.pidx as usize == winner);
                    }
                    v
                }
            })
            .collect()
    });

    let mut root_sp: Vec<u16> = Vec::new();
    let mut root_off: Vec<u32> = Vec::with_capacity(n_games * 20);
    let mut root_den: Vec<f32> = Vec::new();
    let mut root_won: Vec<u8> = Vec::with_capacity(n_games * 20);
    let mut cand_counts: Vec<u32> = Vec::with_capacity(n_games * 20);
    let mut cand_sp: Vec<u16> = Vec::new();
    let mut cand_off: Vec<u32> = Vec::with_capacity(n_games * 120);
    let mut cand_den: Vec<f32> = Vec::new();
    let mut cand_prior: Vec<f32> = Vec::new();
    let mut cand_pi: Vec<f32> = Vec::new();
    let mut n_decisions = 0usize;
    let mut n_cands = 0usize;

    for ch in chunks {
        for r in ch {
            root_off.push(root_sp.len() as u32);
            root_sp.extend_from_slice(&r.sp_root);
            root_den.extend_from_slice(&r.den_root);
            root_won.push(r.won);
            cand_counts.push(r.cands.len() as u32);
            for c in r.cands {
                cand_off.push(cand_sp.len() as u32);
                cand_sp.extend_from_slice(&c.sp);
                cand_den.extend_from_slice(&c.den);
                cand_prior.push(c.prior);
                cand_pi.push(c.pi);
                n_cands += 1;
            }
            n_decisions += 1;
        }
    }

    let d = PyDict::new(py);
    let f32_bytes = |v: &[f32]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        PyBytes::new(py, slice).unbind()
    };
    let u16_bytes = |v: &[u16]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) };
        PyBytes::new(py, slice).unbind()
    };
    let u32_bytes = |v: &[u32]| -> Py<PyBytes> {
        let slice = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        PyBytes::new(py, slice).unbind()
    };
    d.set_item("root_sp", u16_bytes(&root_sp))?;
    d.set_item("root_off", u32_bytes(&root_off))?;
    d.set_item("root_den", f32_bytes(&root_den))?;
    d.set_item("root_won", PyBytes::new(py, &root_won).unbind())?;
    d.set_item("cand_counts", u32_bytes(&cand_counts))?;
    d.set_item("cand_sp", u16_bytes(&cand_sp))?;
    d.set_item("cand_off", u32_bytes(&cand_off))?;
    d.set_item("cand_den", f32_bytes(&cand_den))?;
    d.set_item("cand_prior", f32_bytes(&cand_prior))?;
    d.set_item("cand_pi", f32_bytes(&cand_pi))?;
    d.set_item("n_decisions", n_decisions)?;
    d.set_item("n_cands", n_cands)?;
    Ok(d.unbind())
}

/// Agent name -> integer code, from `Agent`. Python looks codes up by name
/// so the numbering can change without breaking scripts.
#[pyfunction]
fn agent_codes() -> std::collections::BTreeMap<&'static str, u8> {
    Agent::ALL.iter().map(|&a| (a.name(), a as u8)).collect()
}

#[pymodule]
fn sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ping, m)?)?;
    m.add_function(wrap_pyfunction!(dump_cards, m)?)?;
    m.add_function(wrap_pyfunction!(play_batch, m)?)?;
    m.add_function(wrap_pyfunction!(agent_codes, m)?)?;
    m.add("PPO_SELF_PLAY", PPO_SELF_PLAY)?;
    m.add_function(wrap_pyfunction!(collect_features, m)?)?;
    m.add_function(wrap_pyfunction!(collect_nnue_rankings, m)?)?;
    m.add_function(wrap_pyfunction!(collect_ismcts_selfplay, m)?)?;
    m.add_function(wrap_pyfunction!(nn_vocab_size, m)?)?;
    m.add_function(wrap_pyfunction!(collect_ppo_rollout, m)?)?;
    Ok(())
}
