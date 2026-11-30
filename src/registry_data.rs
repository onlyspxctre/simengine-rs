//! Static card registry: one row per card (CardDef + behavior hooks).
//!
//! CardDef values are a faithful copy of cards.py. For stage 1 (core engine)
//! most cards use `Vanilla` hooks; real behavioral hooks are filled in during
//! the card-port stage. The ORDER here defines each card's CardId (its index).

use crate::card_hooks_impls::*;
use crate::registry::{CardEntry, Vanilla};
use crate::types::*;

static VANILLA: Vanilla = Vanilla;
// Behavioral hook singletons (zero-sized).
static FLURRY: Flurry = Flurry;
static DECAPITATE: Decapitate = Decapitate;
static FLAME_SPEAR: FlameSpear = FlameSpear;
static SPOILS: SpoilsOfWar = SpoilsOfWar;
static SCORN: Scorn = Scorn;
static SHACKLING: ShacklingChains = ShacklingChains;
static VANGUARD: ScarletVanguard = ScarletVanguard;
static WARTORN: WartornBarbarian = WartornBarbarian;
static CHAINED: ChainedDragon = ChainedDragon;
static SLUM_DRAGON: SlumberingDragon = SlumberingDragon;
static FRUIT: FruitOfEternality = FruitOfEternality;
static THRIVING: ThrivingTrades = ThrivingTrades;
static TIME_PASSAGE: TimePassage = TimePassage;
static ECLIPSE: EclipseTheSun = EclipseTheSun;
static ETERNAL: EternalSlumber = EternalSlumber;
static MANA_SLICE: ManaSlice = ManaSlice;
static MANA_SHIELD: ManaShield = ManaShield;
static FOK: FlashOfKnowledge = FlashOfKnowledge;
static REPRESS: Repress = Repress;
static MIND_SCRAMBLE: MindScramble = MindScramble;
static RETROSPECTION: Retrospection = Retrospection;
static METEOR: MeteorShower = MeteorShower;
static BANISH: Banish = Banish;
static PROPHECY: AncientProphecy = AncientProphecy;
static PRISMATIC: PrismaticCrystal = PrismaticCrystal;
static DESTROYER: DestroyerOfTimelines = DestroyerOfTimelines;
static SCAVENGER: DustboundScavenger = DustboundScavenger;
static SENTINEL: SentinelOfRitual = SentinelOfRitual;
static DRAKESPOTTER: Drakespotter = Drakespotter;
static ENTROPIC: EntropicReversal = EntropicReversal;
static SCHOLAR: ScholarOfArcadia = ScholarOfArcadia;
static CLAIRVOYANT: ClairvoyantMage = ClairvoyantMage;
static CENTIPEDE: ManabornCentipede = ManabornCentipede;
static VENGEFUL: VengefulDragon = VengefulDragon;
static GALACTIC: GalacticCollapse = GalacticCollapse;

/// Compact constructor with sensible defaults; override via the struct-update
/// syntax at each call site for the few non-default fields.
const fn base(
    id: CardId,
    name: &'static str,
    faction: Faction,
    kind: Kind,
    colored_cost: i32,
    gray_cost: i32,
    speed: Speed,
) -> CardDef {
    CardDef {
        id,
        name,
        faction,
        kind,
        colored_cost,
        gray_cost,
        speed,
        attack: 0,
        vitality: 0,
        durability: 0,
        keywords: Keywords(0),
        spell_subtype: SpellSubtype::None,
        node_duration: 0,
        slumber_on_bloom: 0,
        is_slumber_card: false,
        immune_exile_obliterate: false,
        is_token: false,
        is_dragon: false,
        card_type: "",
    }
}

use Faction::*;
use Kind::*;
use Speed::*;

// Keyword shorthands.
const HASTE: u16 = Keywords::HASTE;
const FS: u16 = Keywords::FIRST_STRIKE;
const CLV: u16 = Keywords::CLEAVING;
const MEN: u16 = Keywords::MENACING;
const VIN: u16 = Keywords::VINDICATOR;
const CB: u16 = Keywords::CANT_BLOCK;
const FBL: u16 = Keywords::FEEBLE;
const SG: u16 = Keywords::SPELLGUARD;
const EVA: u16 = Keywords::EVANESCENT;
const ENR: u16 = Keywords::ENRAGE;
const WTH: u16 = Keywords::WITHER;

// The registry. Index == CardId; keep in sync with the `id` field.
pub static REGISTRY: &[CardEntry] = &[
    // --- Neutral patrons ---
    CardEntry { def: CardDef { attack: 1, vitality: 1, keywords: Keywords(HASTE), ..base(0, "Scarlet Defect", Neutral, Patron, 0, 1, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 2, vitality: 2, ..base(1, "Greedy Goblin", Neutral, Patron, 0, 2, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 2, vitality: 1, ..base(2, "Farmer of the Prairie", Neutral, Patron, 0, 2, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 1, vitality: 4, ..base(3, "Junk Golem", Neutral, Patron, 0, 4, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 1, vitality: 4, ..base(4, "Chromatic Golem", Neutral, Patron, 0, 3, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 3, vitality: 7, ..base(5, "Ogre of the Acre", Neutral, Patron, 0, 5, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 6, vitality: 7, ..base(6, "Rockfaced Troll", Neutral, Patron, 0, 6, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 8, vitality: 8, is_dragon: true, ..base(7, "Vengeful Dragon", Neutral, Patron, 0, 20, Slow) }, hooks: &VENGEFUL },

    // --- Tokens ---
    CardEntry { def: CardDef { attack: 1, vitality: 1, keywords: Keywords(HASTE | FS | EVA), is_token: true, ..base(8, "The Grim Reaper", Neutral, Patron, 0, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 0, vitality: 2, is_token: true, ..base(9, "Mana Shield Token", Arcadia, Patron, 0, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 10, vitality: 10, keywords: Keywords(CB), is_token: true, ..base(10, "Cosmic Eradicator", Arcadia, Patron, 0, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { is_token: true, ..base(11, "Prismatic Crystal", Neutral, Spell, 0, 0, Instant) }, hooks: &PRISMATIC },

    // --- Legion spells ---
    CardEntry { def: base(12, "Scorn", Legion, Spell, 1, 0, Instant), hooks: &SCORN },
    CardEntry { def: base(13, "Flurry", Legion, Spell, 1, 0, Fast), hooks: &FLURRY },
    CardEntry { def: base(14, "Decapitate", Legion, Spell, 1, 1, Fast), hooks: &DECAPITATE },
    CardEntry { def: base(15, "Shackling Chains", Legion, Spell, 1, 1, Slow), hooks: &SHACKLING },
    CardEntry { def: base(16, "Spoils of War", Legion, Spell, 2, 0, Slow), hooks: &SPOILS },
    CardEntry { def: CardDef { keywords: Keywords(CLV), card_type: "Fire", ..base(17, "Flame Spear", Legion, Spell, 2, 1, Slow) }, hooks: &FLAME_SPEAR },
    CardEntry { def: CardDef { spell_subtype: SpellSubtype::Rune, ..base(18, "Death Ward", Legion, Spell, 3, 0, Slow) }, hooks: &VANILLA },

    // --- Legion weapons ---
    CardEntry { def: CardDef { attack: 3, durability: 2, ..base(19, "Crimson Stained Axe", Legion, Weapon, 2, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 5, durability: 2, keywords: Keywords(FS | WTH), ..base(20, "Kingslayer", Legion, Weapon, 6, 0, Slow) }, hooks: &VANILLA },

    // --- Legion patrons ---
    CardEntry { def: CardDef { attack: 2, vitality: 2, keywords: Keywords(CB), ..base(21, "Crimson Cavalier", Legion, Patron, 1, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 2, vitality: 2, ..base(22, "Drakespotter", Legion, Patron, 1, 1, Slow) }, hooks: &DRAKESPOTTER },
    CardEntry { def: CardDef { attack: 1, vitality: 3, keywords: Keywords(ENR), ..base(23, "Scarlet Vanguard", Legion, Patron, 2, 0, Slow) }, hooks: &VANGUARD },
    CardEntry { def: CardDef { attack: 4, vitality: 2, keywords: Keywords(CLV | CB), ..base(24, "Heedless Legionnaire", Legion, Patron, 2, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 0, vitality: 8, keywords: Keywords(ENR), is_dragon: true, ..base(25, "Chained Dragon", Legion, Patron, 1, 3, Slow) }, hooks: &CHAINED },
    CardEntry { def: CardDef { attack: 2, vitality: 3, keywords: Keywords(HASTE), ..base(26, "Scarlet Outrider", Legion, Patron, 3, 1, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 4, vitality: 3, keywords: Keywords(HASTE | CLV | CB), ..base(27, "Minotaur", Legion, Patron, 2, 3, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 2, vitality: 6, keywords: Keywords(ENR), ..base(28, "Wartorn Barbarian", Legion, Patron, 4, 2, Slow) }, hooks: &WARTORN },

    // --- Ankhena spells ---
    CardEntry { def: base(29, "Thriving Trades", Ankhena, Spell, 1, 0, Instant), hooks: &THRIVING },
    CardEntry { def: base(30, "Time Passage", Ankhena, Spell, 2, 0, Fast), hooks: &TIME_PASSAGE },
    CardEntry { def: CardDef { spell_subtype: SpellSubtype::Node, node_duration: 3, ..base(31, "Shifting Entropy", Ankhena, Spell, 3, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { spell_subtype: SpellSubtype::Arena, ..base(32, "Warped Reality", Ankhena, Spell, 3, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { spell_subtype: SpellSubtype::Node, node_duration: 2, ..base(33, "The Godrays", Ankhena, Spell, 3, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { is_slumber_card: true, ..base(34, "Eclipse the Sun", Ankhena, Spell, 5, 0, Slow) }, hooks: &ECLIPSE },
    CardEntry { def: CardDef { is_slumber_card: true, ..base(35, "Eternal Slumber", Ankhena, Spell, 5, 1, Slow) }, hooks: &ETERNAL },
    CardEntry { def: base(36, "Entropic Reversal", Ankhena, Spell, 6, 0, Slow), hooks: &ENTROPIC },

    // --- Ankhena weapon ---
    CardEntry { def: CardDef { attack: 2, durability: 3, keywords: Keywords(FS | VIN), is_slumber_card: true, ..base(37, "Sand Spear", Ankhena, Weapon, 4, 0, Slow) }, hooks: &VANILLA },

    // --- Ankhena patrons ---
    CardEntry { def: CardDef { attack: 1, vitality: 4, keywords: Keywords(FBL), card_type: "Undead", ..base(38, "Embalmed Corpse", Ankhena, Patron, 1, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 1, vitality: 1, is_slumber_card: true, ..base(39, "Dustbound Scavenger", Ankhena, Patron, 1, 0, Slow) }, hooks: &SCAVENGER },
    CardEntry { def: CardDef { attack: 0, vitality: 4, is_slumber_card: true, ..base(40, "Fruit of Eternality", Ankhena, Patron, 2, 0, Slow) }, hooks: &FRUIT },
    CardEntry { def: CardDef { attack: 2, vitality: 1, ..base(41, "Sand Monster", Ankhena, Patron, 2, 0, Instant) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 3, vitality: 3, ..base(42, "Sentinel of Ritual", Ankhena, Patron, 3, 0, Slow) }, hooks: &SENTINEL },
    CardEntry { def: CardDef { attack: 4, vitality: 4, is_slumber_card: true, ..base(43, "Displaced Warrior", Ankhena, Patron, 1, 3, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 4, vitality: 4, keywords: Keywords(FBL), ..base(44, "Timeline Remnant", Ankhena, Patron, 5, 0, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 6, vitality: 6, keywords: Keywords(SG), immune_exile_obliterate: true, ..base(45, "Timeless Champion", Ankhena, Patron, 4, 2, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 8, vitality: 8, slumber_on_bloom: 3, is_slumber_card: true, is_dragon: true, ..base(46, "Slumbering Dragon", Ankhena, Patron, 10, 0, Slow) }, hooks: &SLUM_DRAGON },
    CardEntry { def: CardDef { attack: 4, vitality: 8, ..base(47, "Destroyer of Timelines", Ankhena, Patron, 7, 0, Slow) }, hooks: &DESTROYER },

    // --- Arcadia spells ---
    CardEntry { def: base(48, "Mana Shield", Arcadia, Spell, 1, 0, Instant), hooks: &MANA_SHIELD },
    CardEntry { def: base(49, "Mana Slice", Arcadia, Spell, 1, 0, Instant), hooks: &MANA_SLICE },
    CardEntry { def: CardDef { card_type: "Mind", ..base(50, "Repress", Arcadia, Spell, 1, 1, Slow) }, hooks: &REPRESS },
    CardEntry { def: CardDef { card_type: "Corrupt, Mind", ..base(51, "Mind Scramble", Arcadia, Spell, 2, 0, Fast) }, hooks: &MIND_SCRAMBLE },
    CardEntry { def: CardDef { card_type: "Mind", ..base(52, "Retrospection", Arcadia, Spell, 1, 1, Slow) }, hooks: &RETROSPECTION },
    CardEntry { def: base(53, "Ancient Prophecy", Arcadia, Spell, 2, 1, Slow), hooks: &PROPHECY },
    CardEntry { def: base(54, "Dispell", Arcadia, Spell, 3, 0, Fast), hooks: &VANILLA },
    CardEntry { def: CardDef { card_type: "Mind", ..base(55, "Flash of Knowledge", Arcadia, Spell, 2, 2, Fast) }, hooks: &FOK },
    CardEntry { def: CardDef { spell_subtype: SpellSubtype::Arena, ..base(56, "Lightning", Arcadia, Spell, 5, 1, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { card_type: "Corrupt", ..base(57, "Banish", Arcadia, Spell, 3, 2, Fast) }, hooks: &BANISH },
    CardEntry { def: CardDef { card_type: "Celestial", ..base(58, "Meteor Shower", Arcadia, Spell, 8, 0, Slow) }, hooks: &METEOR },
    CardEntry { def: CardDef { card_type: "Celestial", ..base(59, "Galactic Collapse", Arcadia, Spell, 10, 0, Slow) }, hooks: &GALACTIC },

    // --- Arcadia patrons ---
    CardEntry { def: CardDef { attack: 1, vitality: 1, ..base(60, "Scholar of Arcadia", Arcadia, Patron, 1, 0, Slow) }, hooks: &SCHOLAR },
    CardEntry { def: CardDef { attack: 1, vitality: 2, ..base(61, "Manaborn Centipede", Arcadia, Patron, 1, 0, Slow) }, hooks: &CENTIPEDE },
    CardEntry { def: CardDef { attack: 2, vitality: 2, card_type: "Golem", ..base(62, "Beta Defender", Arcadia, Patron, 2, 0, Instant) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 1, vitality: 3, ..base(63, "Clairvoyant Mage", Arcadia, Patron, 1, 1, Slow) }, hooks: &CLAIRVOYANT },
    CardEntry { def: CardDef { attack: 2, vitality: 2, keywords: Keywords(SG), ..base(64, "Null Golem", Arcadia, Patron, 2, 1, Slow) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 8, vitality: 8, ..base(65, "Alpha Defender", Arcadia, Patron, 6, 0, Instant) }, hooks: &VANILLA },
    CardEntry { def: CardDef { attack: 0, vitality: 8, card_type: "Golem", ..base(66, "Omega Defender", Arcadia, Patron, 4, 4, Instant) }, hooks: &VANILLA },
];
