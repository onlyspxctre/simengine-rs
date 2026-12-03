//! Core types: keyword bitflags, card identifiers, and static card data.
//!
//! The trait-based card architecture lives in `card.rs`; this module holds the
//! plain data those traits operate over.

/// Keywords as a bitflag set (u16). Cheap to copy and test, no string hashing.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Keywords(pub u16);

impl Keywords {
    pub const HASTE: u16 = 1 << 0;
    pub const FIRST_STRIKE: u16 = 1 << 1;
    pub const CLEAVING: u16 = 1 << 2;
    pub const MENACING: u16 = 1 << 3;
    pub const VINDICATOR: u16 = 1 << 4;
    pub const CANT_BLOCK: u16 = 1 << 5;
    pub const FEEBLE: u16 = 1 << 6;
    pub const SPELLGUARD: u16 = 1 << 7;
    pub const EVANESCENT: u16 = 1 << 8;
    pub const ENRAGE: u16 = 1 << 9;
    pub const WITHER: u16 = 1 << 10;

    pub fn has(self, flag: u16) -> bool {
        self.0 & flag != 0
    }
    pub fn with(self, flag: u16) -> Keywords {
        Keywords(self.0 | flag)
    }
}

/// Faction / color.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Faction {
    Neutral,
    Legion,
    Ankhena,
    Arcadia,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Patron,
    Spell,
    Weapon,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Speed {
    Slow,
    Fast,
    Instant,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpellSubtype {
    None,
    Node,
    Rune,
    Arena,
}

/// Dense card identifier enum. Discriminant equals the static registry index.
#[repr(u16)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Card {
    ScarletDefect = 0,
    GreedyGoblin = 1,
    FarmerOfThePrairie = 2,
    JunkGolem = 3,
    ChromaticGolem = 4,
    OgreOfTheAcre = 5,
    RockfacedTroll = 6,
    VengefulDragon = 7,
    TheGrimReaper = 8,
    ManaShieldToken = 9,
    CosmicEradicator = 10,
    PrismaticCrystal = 11,
    Scorn = 12,
    Flurry = 13,
    Decapitate = 14,
    ShacklingChains = 15,
    SpoilsOfWar = 16,
    FlameSpear = 17,
    DeathWard = 18,
    CrimsonStainedAxe = 19,
    Kingslayer = 20,
    CrimsonCavalier = 21,
    Drakespotter = 22,
    ScarletVanguard = 23,
    HeedlessLegionnaire = 24,
    ChainedDragon = 25,
    ScarletOutrider = 26,
    Minotaur = 27,
    WartornBarbarian = 28,
    ThrivingTrades = 29,
    TimePassage = 30,
    ShiftingEntropy = 31,
    WarpedReality = 32,
    TheGodrays = 33,
    EclipseTheSun = 34,
    EternalSlumber = 35,
    EntropicReversal = 36,
    SandSpear = 37,
    EmbalmedCorpse = 38,
    DustboundScavenger = 39,
    FruitOfEternality = 40,
    SandMonster = 41,
    SentinelOfRitual = 42,
    DisplacedWarrior = 43,
    TimelineRemnant = 44,
    TimelessChampion = 45,
    SlumberingDragon = 46,
    DestroyerOfTimelines = 47,
    ManaShield = 48,
    ManaSlice = 49,
    Repress = 50,
    MindScramble = 51,
    Retrospection = 52,
    AncientProphecy = 53,
    Dispell = 54,
    FlashOfKnowledge = 55,
    Lightning = 56,
    Banish = 57,
    MeteorShower = 58,
    GalacticCollapse = 59,
    ScholarOfArcadia = 60,
    ManabornCentipede = 61,
    BetaDefender = 62,
    ClairvoyantMage = 63,
    NullGolem = 64,
    AlphaDefender = 65,
    OmegaDefender = 66,
    Fossilize = 67,
}

pub type CardId = Card;

/// Static, immutable card data. Mirrors the Python CardDef fields.
#[derive(Clone, Copy)]
pub struct CardDef {
    pub id: CardId,
    pub name: &'static str,
    pub faction: Faction,
    pub kind: Kind,
    pub colored_cost: i32,
    pub gray_cost: i32,
    pub speed: Speed,
    pub attack: i32,
    pub vitality: i32,
    pub durability: i32,
    pub keywords: Keywords,
    pub spell_subtype: SpellSubtype,
    pub node_duration: i32,
    pub slumber_on_bloom: i32,
    pub is_slumber_card: bool,
    pub immune_exile_obliterate: bool,
    pub is_token: bool,
    pub is_dragon: bool,
    pub card_type: &'static str,
}

impl CardDef {
    pub const fn total_cost(&self) -> i32 {
        self.colored_cost + self.gray_cost
    }
}
