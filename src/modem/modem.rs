use crate::error::{Error, Result};
use crate::sequence::MaximalLengthSequence;
use num_complex::Complex32;
use std::f32::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

mod apsk;
mod arbitrary;
mod arbitrary_illinois_logo;
mod arbitrary_optimized;
mod arbitrary_virginia_tech_logo;
mod ask;
mod bpsk;
mod dpsk;
mod ook;
mod pi4dqpsk;
mod psk;
mod qam;
mod qpsk;
mod sqam128;
mod sqam32;
mod v29_constellation;

const MAX_MOD_BITS_PER_SYMBOL: usize = 8;
const SOFTBIT_ERASURE: u8 = 127;
const SOFTBIT_0: u8 = 0;
const SOFTBIT_1: u8 = 255;

#[derive(Debug, Clone, Copy, PartialEq)]
/// Constellation used by [`Modem`].
///
/// The number in a variant is its constellation size. The `Psk`, `Dpsk`,
/// `Ask`, `Qam` and `Apsk` families come in each size from 2 or 4 up to 256.
/// The `Psk`, `Dpsk`, `Ask` and `Qam` symbols are Gray coded, so neighboring
/// points differ in one bit. The remaining variants each have a fixed table.
/// Every built-in constellation has unit average energy.
pub enum ModulationScheme {
    /// No modulation scheme.
    Unknown,

    /// 2-point phase-shift keying.
    ///
    /// Points are evenly spaced on the unit circle, with symbol 0 at phase
    /// zero. The same holds for the larger `Psk` sizes.
    Psk2,
    /// 4-point phase-shift keying.
    Psk4,
    /// 8-point phase-shift keying.
    Psk8,
    /// 16-point phase-shift keying.
    Psk16,
    /// 32-point phase-shift keying.
    Psk32,
    /// 64-point phase-shift keying.
    Psk64,
    /// 128-point phase-shift keying.
    Psk128,
    /// 256-point phase-shift keying.
    Psk256,

    /// 2-point differential phase-shift keying.
    ///
    /// Each symbol advances the phase by the angle of the matching `Psk`
    /// point, starting from phase zero after a reset. The same holds for the
    /// larger `Dpsk` sizes.
    Dpsk2,
    /// 4-point differential phase-shift keying.
    Dpsk4,
    /// 8-point differential phase-shift keying.
    Dpsk8,
    /// 16-point differential phase-shift keying.
    Dpsk16,
    /// 32-point differential phase-shift keying.
    Dpsk32,
    /// 64-point differential phase-shift keying.
    Dpsk64,
    /// 128-point differential phase-shift keying.
    Dpsk128,
    /// 256-point differential phase-shift keying.
    Dpsk256,

    /// 2-point amplitude-shift keying.
    ///
    /// Points are evenly spaced on the real axis, centered on zero. The same
    /// holds for the larger `Ask` sizes.
    Ask2,
    /// 4-point amplitude-shift keying.
    Ask4,
    /// 8-point amplitude-shift keying.
    Ask8,
    /// 16-point amplitude-shift keying.
    Ask16,
    /// 32-point amplitude-shift keying.
    Ask32,
    /// 64-point amplitude-shift keying.
    Ask64,
    /// 128-point amplitude-shift keying.
    Ask128,
    /// 256-point amplitude-shift keying.
    Ask256,

    /// 4-point quadrature amplitude modulation.
    ///
    /// Points lie on a grid. Sizes with an even number of bits per symbol
    /// use a square grid. Odd sizes use a grid twice as wide as it is tall,
    /// for example 8 by 4 for `Qam32`.
    Qam4,
    /// 8-point quadrature amplitude modulation.
    Qam8,
    /// 16-point quadrature amplitude modulation.
    Qam16,
    /// 32-point quadrature amplitude modulation.
    Qam32,
    /// 64-point quadrature amplitude modulation.
    Qam64,
    /// 128-point quadrature amplitude modulation.
    Qam128,
    /// 256-point quadrature amplitude modulation.
    Qam256,

    /// 4-point amplitude and phase-shift keying.
    ///
    /// Points lie on concentric rings. `Apsk4` has one point at the center and
    /// three on a ring.
    Apsk4,
    /// 8-point amplitude and phase-shift keying.
    Apsk8,
    /// 16-point amplitude and phase-shift keying.
    Apsk16,
    /// 32-point amplitude and phase-shift keying.
    Apsk32,
    /// 64-point amplitude and phase-shift keying.
    Apsk64,
    /// 128-point amplitude and phase-shift keying.
    Apsk128,
    /// 256-point amplitude and phase-shift keying.
    Apsk256,

    /// Binary phase-shift keying.
    ///
    /// Symbol 0 is `+1` and symbol 1 is `-1`. Unlike `Psk2`, this scheme has
    /// its own soft demodulator.
    Bpsk,
    /// Quadrature phase-shift keying.
    ///
    /// Bit 0 of the symbol sets the sign of the real part and bit 1 the sign
    /// of the imaginary part, with a zero bit giving a positive value. Unlike
    /// `Psk4`, this scheme has its own soft demodulator.
    Qpsk,
    /// On-off keying.
    ///
    /// Symbol 0 is the "on" point `sqrt(2)` and symbol 1 is zero.
    Ook,
    /// 32-point quadrature amplitude modulation on a cross-shaped grid.
    ///
    /// The points form a 6 by 6 grid without its four corners.
    Sqam32,
    /// 128-point quadrature amplitude modulation on a cross-shaped grid.
    ///
    /// The points form a 12 by 12 grid without a 2 by 2 block at each
    /// corner.
    Sqam128,
    /// V.29 star constellation.
    V29,
    /// Preset 16-point optimized constellation.
    Arb16Opt,
    /// Preset 32-point optimized constellation.
    Arb32Opt,
    /// Preset 64-point optimized constellation.
    Arb64Opt,
    /// Preset 128-point optimized constellation.
    Arb128Opt,
    /// Preset 256-point optimized constellation.
    Arb256Opt,
    /// 64-point Virginia Tech logo constellation.
    Arb64Vt,
    /// Pi/4 differential quadrature phase-shift keying.
    ///
    /// Symbols 0, 1, 2 and 3 advance the phase by `pi/4`, `3*pi/4`, `-pi/4`
    /// and `-3*pi/4`, starting from phase zero after a reset.
    Pi4Dqpsk,

    /// Constellation from a table.
    ///
    /// [`Modem::from_table`] creates one. Modems built from the preset tables
    /// use the same table code but report their own scheme.
    Arb,

    /// 64-point University of Illinois logo constellation.
    Arb64Ui,
}

/// Number of modulation-scheme variants, including [`ModulationScheme::Unknown`].
pub const NUM_MODULATION_SCHEMES: usize = ModulationScheme::Arb64Ui as usize + 1;

impl ModulationScheme {
    /// Every scheme that [`Modem::new`] accepts, in declaration order.
    ///
    /// This leaves out `Unknown`, which is not a scheme, and `Arb`, which has
    /// no constellation of its own.
    pub const ALL: [ModulationScheme; NUM_MODULATION_SCHEMES - 2] = [
        ModulationScheme::Psk2,
        ModulationScheme::Psk4,
        ModulationScheme::Psk8,
        ModulationScheme::Psk16,
        ModulationScheme::Psk32,
        ModulationScheme::Psk64,
        ModulationScheme::Psk128,
        ModulationScheme::Psk256,
        ModulationScheme::Dpsk2,
        ModulationScheme::Dpsk4,
        ModulationScheme::Dpsk8,
        ModulationScheme::Dpsk16,
        ModulationScheme::Dpsk32,
        ModulationScheme::Dpsk64,
        ModulationScheme::Dpsk128,
        ModulationScheme::Dpsk256,
        ModulationScheme::Ask2,
        ModulationScheme::Ask4,
        ModulationScheme::Ask8,
        ModulationScheme::Ask16,
        ModulationScheme::Ask32,
        ModulationScheme::Ask64,
        ModulationScheme::Ask128,
        ModulationScheme::Ask256,
        ModulationScheme::Qam4,
        ModulationScheme::Qam8,
        ModulationScheme::Qam16,
        ModulationScheme::Qam32,
        ModulationScheme::Qam64,
        ModulationScheme::Qam128,
        ModulationScheme::Qam256,
        ModulationScheme::Apsk4,
        ModulationScheme::Apsk8,
        ModulationScheme::Apsk16,
        ModulationScheme::Apsk32,
        ModulationScheme::Apsk64,
        ModulationScheme::Apsk128,
        ModulationScheme::Apsk256,
        ModulationScheme::Bpsk,
        ModulationScheme::Qpsk,
        ModulationScheme::Ook,
        ModulationScheme::Sqam32,
        ModulationScheme::Sqam128,
        ModulationScheme::V29,
        ModulationScheme::Arb16Opt,
        ModulationScheme::Arb32Opt,
        ModulationScheme::Arb64Opt,
        ModulationScheme::Arb128Opt,
        ModulationScheme::Arb256Opt,
        ModulationScheme::Arb64Vt,
        ModulationScheme::Pi4Dqpsk,
        ModulationScheme::Arb64Ui,
    ];

    /// Returns the scheme whose integer index is `index`, or `None` when
    /// `index` names no usable scheme.
    ///
    /// This turns a scheme stored as a number, such as in a frame header,
    /// back into the scheme. [`Self::Unknown`] and [`Self::Arb`] have
    /// indices, but this returns `None` for them, since [`Modem::new`]
    /// does not accept them.
    pub fn from_index(index: usize) -> Option<Self> {
        Self::ALL.into_iter().find(|s| *s as usize == index)
    }

    fn from_short_name(s: &str) -> Result<Self> {
        Ok(match s {
            "psk2" => ModulationScheme::Psk2,
            "psk4" => ModulationScheme::Psk4,
            "psk8" => ModulationScheme::Psk8,
            "psk16" => ModulationScheme::Psk16,
            "psk32" => ModulationScheme::Psk32,
            "psk64" => ModulationScheme::Psk64,
            "psk128" => ModulationScheme::Psk128,
            "psk256" => ModulationScheme::Psk256,
            "dpsk2" => ModulationScheme::Dpsk2,
            "dpsk4" => ModulationScheme::Dpsk4,
            "dpsk8" => ModulationScheme::Dpsk8,
            "dpsk16" => ModulationScheme::Dpsk16,
            "dpsk32" => ModulationScheme::Dpsk32,
            "dpsk64" => ModulationScheme::Dpsk64,
            "dpsk128" => ModulationScheme::Dpsk128,
            "dpsk256" => ModulationScheme::Dpsk256,
            "ask2" => ModulationScheme::Ask2,
            "ask4" => ModulationScheme::Ask4,
            "ask8" => ModulationScheme::Ask8,
            "ask16" => ModulationScheme::Ask16,
            "ask32" => ModulationScheme::Ask32,
            "ask64" => ModulationScheme::Ask64,
            "ask128" => ModulationScheme::Ask128,
            "ask256" => ModulationScheme::Ask256,
            "qam4" => ModulationScheme::Qam4,
            "qam8" => ModulationScheme::Qam8,
            "qam16" => ModulationScheme::Qam16,
            "qam32" => ModulationScheme::Qam32,
            "qam64" => ModulationScheme::Qam64,
            "qam128" => ModulationScheme::Qam128,
            "qam256" => ModulationScheme::Qam256,
            "apsk4" => ModulationScheme::Apsk4,
            "apsk8" => ModulationScheme::Apsk8,
            "apsk16" => ModulationScheme::Apsk16,
            "apsk32" => ModulationScheme::Apsk32,
            "apsk64" => ModulationScheme::Apsk64,
            "apsk128" => ModulationScheme::Apsk128,
            "apsk256" => ModulationScheme::Apsk256,
            "bpsk" => ModulationScheme::Bpsk,
            "qpsk" => ModulationScheme::Qpsk,
            "ook" => ModulationScheme::Ook,
            "sqam32" => ModulationScheme::Sqam32,
            "sqam128" => ModulationScheme::Sqam128,
            "V29" => ModulationScheme::V29,
            "arb16opt" => ModulationScheme::Arb16Opt,
            "arb32opt" => ModulationScheme::Arb32Opt,
            "arb64opt" => ModulationScheme::Arb64Opt,
            "arb128opt" => ModulationScheme::Arb128Opt,
            "arb256opt" => ModulationScheme::Arb256Opt,
            "arb64vt" => ModulationScheme::Arb64Vt,
            "arb64ui" => ModulationScheme::Arb64Ui,
            "pi4dqpsk" => ModulationScheme::Pi4Dqpsk,
            "arb" => ModulationScheme::Arb,
            _ => return Err(Error::Config(format!("unknown modulation scheme: {}", s))),
        })
    }

    /// Returns the short name, such as `"qam16"`.
    ///
    /// Every short name except `"unknown"` parses back to the same scheme with
    /// [`str::parse`].
    pub fn short_name(&self) -> &'static str {
        match self {
            ModulationScheme::Unknown => "unknown",
            ModulationScheme::Psk2 => "psk2",
            ModulationScheme::Psk4 => "psk4",
            ModulationScheme::Psk8 => "psk8",
            ModulationScheme::Psk16 => "psk16",
            ModulationScheme::Psk32 => "psk32",
            ModulationScheme::Psk64 => "psk64",
            ModulationScheme::Psk128 => "psk128",
            ModulationScheme::Psk256 => "psk256",
            ModulationScheme::Dpsk2 => "dpsk2",
            ModulationScheme::Dpsk4 => "dpsk4",
            ModulationScheme::Dpsk8 => "dpsk8",
            ModulationScheme::Dpsk16 => "dpsk16",
            ModulationScheme::Dpsk32 => "dpsk32",
            ModulationScheme::Dpsk64 => "dpsk64",
            ModulationScheme::Dpsk128 => "dpsk128",
            ModulationScheme::Dpsk256 => "dpsk256",
            ModulationScheme::Ask2 => "ask2",
            ModulationScheme::Ask4 => "ask4",
            ModulationScheme::Ask8 => "ask8",
            ModulationScheme::Ask16 => "ask16",
            ModulationScheme::Ask32 => "ask32",
            ModulationScheme::Ask64 => "ask64",
            ModulationScheme::Ask128 => "ask128",
            ModulationScheme::Ask256 => "ask256",
            ModulationScheme::Qam4 => "qam4",
            ModulationScheme::Qam8 => "qam8",
            ModulationScheme::Qam16 => "qam16",
            ModulationScheme::Qam32 => "qam32",
            ModulationScheme::Qam64 => "qam64",
            ModulationScheme::Qam128 => "qam128",
            ModulationScheme::Qam256 => "qam256",
            ModulationScheme::Apsk4 => "apsk4",
            ModulationScheme::Apsk8 => "apsk8",
            ModulationScheme::Apsk16 => "apsk16",
            ModulationScheme::Apsk32 => "apsk32",
            ModulationScheme::Apsk64 => "apsk64",
            ModulationScheme::Apsk128 => "apsk128",
            ModulationScheme::Apsk256 => "apsk256",
            ModulationScheme::Bpsk => "bpsk",
            ModulationScheme::Qpsk => "qpsk",
            ModulationScheme::Ook => "ook",
            ModulationScheme::Sqam32 => "sqam32",
            ModulationScheme::Sqam128 => "sqam128",
            ModulationScheme::V29 => "V29",
            ModulationScheme::Arb16Opt => "arb16opt",
            ModulationScheme::Arb32Opt => "arb32opt",
            ModulationScheme::Arb64Opt => "arb64opt",
            ModulationScheme::Arb128Opt => "arb128opt",
            ModulationScheme::Arb256Opt => "arb256opt",
            ModulationScheme::Arb64Vt => "arb64vt",
            ModulationScheme::Arb64Ui => "arb64ui",
            ModulationScheme::Pi4Dqpsk => "pi4dqpsk",
            ModulationScheme::Arb => "arb",
        }
    }

    /// Returns a descriptive name, such as `"phase-shift keying (8)"`.
    pub fn long_name(&self) -> &'static str {
        match self {
            ModulationScheme::Unknown => "unknown",
            ModulationScheme::Psk2 => "phase-shift keying (2)",
            ModulationScheme::Psk4 => "phase-shift keying (4)",
            ModulationScheme::Psk8 => "phase-shift keying (8)",
            ModulationScheme::Psk16 => "phase-shift keying (16)",
            ModulationScheme::Psk32 => "phase-shift keying (32)",
            ModulationScheme::Psk64 => "phase-shift keying (64)",
            ModulationScheme::Psk128 => "phase-shift keying (128)",
            ModulationScheme::Psk256 => "phase-shift keying (256)",
            ModulationScheme::Dpsk2 => "differential phase-shift keying (2)",
            ModulationScheme::Dpsk4 => "differential phase-shift keying (4)",
            ModulationScheme::Dpsk8 => "differential phase-shift keying (8)",
            ModulationScheme::Dpsk16 => "differential phase-shift keying (16)",
            ModulationScheme::Dpsk32 => "differential phase-shift keying (32)",
            ModulationScheme::Dpsk64 => "differential phase-shift keying (64)",
            ModulationScheme::Dpsk128 => "differential phase-shift keying (128)",
            ModulationScheme::Dpsk256 => "differential phase-shift keying (256)",
            ModulationScheme::Ask2 => "amplitude-shift keying (2)",
            ModulationScheme::Ask4 => "amplitude-shift keying (4)",
            ModulationScheme::Ask8 => "amplitude-shift keying (8)",
            ModulationScheme::Ask16 => "amplitude-shift keying (16)",
            ModulationScheme::Ask32 => "amplitude-shift keying (32)",
            ModulationScheme::Ask64 => "amplitude-shift keying (64)",
            ModulationScheme::Ask128 => "amplitude-shift keying (128)",
            ModulationScheme::Ask256 => "amplitude-shift keying (256)",
            ModulationScheme::Qam4 => "quadrature amplitude-shift keying (4)",
            ModulationScheme::Qam8 => "quadrature amplitude-shift keying (8)",
            ModulationScheme::Qam16 => "quadrature amplitude-shift keying (16)",
            ModulationScheme::Qam32 => "quadrature amplitude-shift keying (32)",
            ModulationScheme::Qam64 => "quadrature amplitude-shift keying (64)",
            ModulationScheme::Qam128 => "quadrature amplitude-shift keying (128)",
            ModulationScheme::Qam256 => "quadrature amplitude-shift keying (256)",
            ModulationScheme::Apsk4 => "amplitude/phase-shift keying (4)",
            ModulationScheme::Apsk8 => "amplitude/phase-shift keying (8)",
            ModulationScheme::Apsk16 => "amplitude/phase-shift keying (16)",
            ModulationScheme::Apsk32 => "amplitude/phase-shift keying (32)",
            ModulationScheme::Apsk64 => "amplitude/phase-shift keying (64)",
            ModulationScheme::Apsk128 => "amplitude/phase-shift keying (128)",
            ModulationScheme::Apsk256 => "amplitude/phase-shift keying (256)",
            ModulationScheme::Bpsk => "binary phase-shift keying",
            ModulationScheme::Qpsk => "quaternary phase-shift keying",
            ModulationScheme::Ook => "ook (on/off keying)",
            ModulationScheme::Sqam32 => "'square' 32-QAM",
            ModulationScheme::Sqam128 => "'square' 128-QAM",
            ModulationScheme::V29 => "V.29",
            ModulationScheme::Arb16Opt => "arb16opt (optimal 16-qam)",
            ModulationScheme::Arb32Opt => "arb32opt (optimal 32-qam)",
            ModulationScheme::Arb64Opt => "arb64opt (optimal 64-qam)",
            ModulationScheme::Arb128Opt => "arb128opt (optimal 128-qam)",
            ModulationScheme::Arb256Opt => "arb256opt (optimal 256-qam)",
            ModulationScheme::Arb64Vt => "arb64vt (64-qam vt logo)",
            ModulationScheme::Arb64Ui => "arb64ui (64-qam ui logo)",
            ModulationScheme::Pi4Dqpsk => "pi/4 differential QPSK",
            ModulationScheme::Arb => "arbitrary constellation",
        }
    }

    /// Returns whether this is one of the `Psk` sizes.
    ///
    /// [`ModulationScheme::Bpsk`] and [`ModulationScheme::Qpsk`] are not.
    pub fn is_psk(&self) -> bool {
        matches!(
            self,
            ModulationScheme::Psk2
                | ModulationScheme::Psk4
                | ModulationScheme::Psk8
                | ModulationScheme::Psk16
                | ModulationScheme::Psk32
                | ModulationScheme::Psk64
                | ModulationScheme::Psk128
                | ModulationScheme::Psk256
        )
    }

    /// Returns whether this is one of the `Dpsk` sizes.
    pub fn is_dpsk(&self) -> bool {
        matches!(
            self,
            ModulationScheme::Dpsk2
                | ModulationScheme::Dpsk4
                | ModulationScheme::Dpsk8
                | ModulationScheme::Dpsk16
                | ModulationScheme::Dpsk32
                | ModulationScheme::Dpsk64
                | ModulationScheme::Dpsk128
                | ModulationScheme::Dpsk256
        )
    }

    /// Returns whether this is one of the `Ask` sizes.
    pub fn is_ask(&self) -> bool {
        matches!(
            self,
            ModulationScheme::Ask2
                | ModulationScheme::Ask4
                | ModulationScheme::Ask8
                | ModulationScheme::Ask16
                | ModulationScheme::Ask32
                | ModulationScheme::Ask64
                | ModulationScheme::Ask128
                | ModulationScheme::Ask256
        )
    }

    /// Returns whether this is one of the `Qam` sizes.
    ///
    /// [`ModulationScheme::Sqam32`] and [`ModulationScheme::Sqam128`] are not.
    pub fn is_qam(&self) -> bool {
        matches!(
            self,
            ModulationScheme::Qam4
                | ModulationScheme::Qam8
                | ModulationScheme::Qam16
                | ModulationScheme::Qam32
                | ModulationScheme::Qam64
                | ModulationScheme::Qam128
                | ModulationScheme::Qam256
        )
    }

    /// Returns whether this is one of the `Apsk` sizes.
    pub fn is_apsk(&self) -> bool {
        matches!(
            self,
            ModulationScheme::Apsk4
                | ModulationScheme::Apsk8
                | ModulationScheme::Apsk16
                | ModulationScheme::Apsk32
                | ModulationScheme::Apsk64
                | ModulationScheme::Apsk128
                | ModulationScheme::Apsk256
        )
    }

    /// Returns the number of bits per symbol.
    ///
    /// `Unknown` and `Arb` have no fixed size and return zero. For a modem
    /// built from a table, use [`Modem::bps`].
    pub fn bits_per_symbol(&self) -> usize {
        match self {
            ModulationScheme::Unknown => 0,
            ModulationScheme::Psk2 | ModulationScheme::Dpsk2 | ModulationScheme::Ask2 => 1,
            ModulationScheme::Psk4 | ModulationScheme::Dpsk4 | ModulationScheme::Ask4 => 2,
            ModulationScheme::Psk8 | ModulationScheme::Dpsk8 | ModulationScheme::Ask8 => 3,
            ModulationScheme::Psk16 | ModulationScheme::Dpsk16 | ModulationScheme::Ask16 => 4,
            ModulationScheme::Psk32 | ModulationScheme::Dpsk32 | ModulationScheme::Ask32 => 5,
            ModulationScheme::Psk64 | ModulationScheme::Dpsk64 | ModulationScheme::Ask64 => 6,
            ModulationScheme::Psk128 | ModulationScheme::Dpsk128 | ModulationScheme::Ask128 => 7,
            ModulationScheme::Psk256 | ModulationScheme::Dpsk256 | ModulationScheme::Ask256 => 8,
            ModulationScheme::Qam4 | ModulationScheme::Apsk4 => 2,
            ModulationScheme::Qam8 | ModulationScheme::Apsk8 => 3,
            ModulationScheme::Qam16 | ModulationScheme::Apsk16 => 4,
            ModulationScheme::Qam32 | ModulationScheme::Apsk32 => 5,
            ModulationScheme::Qam64 | ModulationScheme::Apsk64 => 6,
            ModulationScheme::Qam128 | ModulationScheme::Apsk128 => 7,
            ModulationScheme::Qam256 | ModulationScheme::Apsk256 => 8,
            ModulationScheme::Bpsk => 1,
            ModulationScheme::Qpsk => 2,
            ModulationScheme::Ook => 1,
            ModulationScheme::Sqam32 => 5,
            ModulationScheme::Sqam128 => 7,
            ModulationScheme::V29 => 4,
            ModulationScheme::Arb16Opt => 4,
            ModulationScheme::Arb32Opt => 5,
            ModulationScheme::Arb64Opt => 6,
            ModulationScheme::Arb128Opt => 7,
            ModulationScheme::Arb256Opt => 8,
            ModulationScheme::Arb64Vt => 6,
            ModulationScheme::Arb64Ui => 6,
            ModulationScheme::Pi4Dqpsk => 2,
            ModulationScheme::Arb => 0,
        }
    }
}

impl std::str::FromStr for ModulationScheme {
    type Err = Error;

    /// Parses a scheme from its short name, as returned by
    /// [`ModulationScheme::short_name`].
    ///
    /// Returns an error for any other string, including `"unknown"`.
    fn from_str(s: &str) -> Result<Self> {
        Self::from_short_name(s)
    }
}

/// Modulator: maps a symbol to a constellation point
type ModulateFn = fn(&mut Modem, u32) -> Result<Complex32>;
/// Hard demodulator: maps a received sample to the nearest symbol
type DemodulateFn = fn(&mut Modem, Complex32) -> Result<u32>;
/// Soft demodulator: maps a received sample to a symbol and per-bit soft values
type DemodulateSoftFn = fn(&mut Modem, Complex32, &mut [u8]) -> Result<u32>;

#[derive(Debug, Clone)]
/// Maps symbols to complex constellation points and back.
///
/// Symbols are integers from zero to `constellation_size() - 1`.
/// [`Self::modulate`] maps one symbol to a point. [`Self::demodulate`] picks
/// the symbol for one received sample, and [`Self::demodulate_soft`] also
/// gives a soft value for each bit. After a demodulation, the diagnostic
/// getters describe how far the sample was from the chosen point.
///
/// The differential schemes, `Dpsk` and `Pi4Dqpsk`, keep the phase of the
/// previous symbol. Modulating and demodulating both update that phase, so
/// use separate modems for the two directions, and call [`Self::reset`]
/// between independent streams. The other schemes keep no state between
/// symbols.
///
/// ```
/// # use yagi::modem::{Modem, ModulationScheme};
/// let mut modem = Modem::new(ModulationScheme::Qam16).unwrap();
///
/// // Modulate symbol and then demodulate back
/// for symbol in 0..16 {
///     let point = modem.modulate(symbol).unwrap();
///     assert_eq!(modem.demodulate(point).unwrap(), symbol);
/// }
/// ```
pub struct Modem {
    // common data
    scheme: ModulationScheme,  // modulation scheme
    bits_per_symbol: usize,    // bits per symbol (modulation depth)
    constellation_size: usize, // constellation size, M=2^m

    // Reference vector for demodulating linear arrays
    //
    // By storing these values in an array they do not need to be
    // calculated during run-time.  This speeds up the demodulation by
    // approximately 8%.
    reference: Option<[f32; MAX_MOD_BITS_PER_SYMBOL]>,

    // modulation
    symbol_map: Option<Vec<Complex32>>, // complete symbol map

    // demodulation
    r: Complex32,     // received state vector
    x_hat: Complex32, // estimated symbol (demodulator)

    // common data structure shared between specific modem types
    data: Option<ModemData>,

    // modulate function pointer
    modulate_func: ModulateFn,

    // demodulate function pointer
    demodulate_func: DemodulateFn,

    // soft demodulation
    demodulate_soft_func: Option<DemodulateSoftFn>,

    // soft demodulation
    // neighbors array
    demod_soft_neighbors: Option<Vec<u8>>, // array of nearest neighbors
    demod_soft_p: u32,                     // number of neighbors in array

    randomizer: MaximalLengthSequence,
}

#[derive(Debug, Clone)]
enum ModemData {
    Psk(psk::Psk),
    Dpsk(dpsk::Dpsk),
    Ask(ask::Ask),
    Qam(qam::Qam),
    Apsk(apsk::Apsk),
    Sqam32(sqam32::Sqam32),
    Sqam128(sqam128::Sqam128),
    Pi4Dqpsk(pi4dqpsk::Pi4Dqpsk),
}

impl ModemData {
    pub fn reset(&mut self) {
        match self {
            ModemData::Dpsk(dpsk) => {
                dpsk.reset();
            }
            ModemData::Pi4Dqpsk(pi4dqpsk) => {
                pi4dqpsk.reset();
            }
            _ => {}
        }
    }
}

impl Modem {
    /// Creates a modem for a built-in constellation.
    ///
    /// # Errors
    ///
    /// Returns an error when `scheme` is [`ModulationScheme::Unknown`] or
    /// [`ModulationScheme::Arb`]. Use [`Self::from_table`] for your own
    /// constellation.
    pub fn new(scheme: ModulationScheme) -> Result<Self> {
        match scheme {
            // linear schemes
            s if s.is_psk() => Modem::new_psk(s),
            s if s.is_dpsk() => Modem::new_dpsk(s),
            s if s.is_ask() => Modem::new_ask(s),
            s if s.is_qam() => Modem::new_qam(s),
            s if s.is_apsk() => Modem::new_apsk(s),

            // specific modem types
            ModulationScheme::Bpsk => Modem::new_bpsk(),
            ModulationScheme::Qpsk => Modem::new_qpsk(),
            ModulationScheme::Ook => Modem::new_ook(),
            ModulationScheme::Sqam32 => Modem::new_sqam32(),
            ModulationScheme::Sqam128 => Modem::new_sqam128(),
            ModulationScheme::Pi4Dqpsk => Modem::new_pi4dqpsk(),

            // preset arbitrary constellations
            ModulationScheme::V29 => Modem::new_arb_preset(ModulationScheme::V29, &v29_constellation::MODEM_ARB_V29),
            ModulationScheme::Arb16Opt => {
                Modem::new_arb_preset(ModulationScheme::Arb16Opt, &arbitrary_optimized::MODEM_ARB16OPT)
            }
            ModulationScheme::Arb32Opt => {
                Modem::new_arb_preset(ModulationScheme::Arb32Opt, &arbitrary_optimized::MODEM_ARB32OPT)
            }
            ModulationScheme::Arb64Opt => {
                Modem::new_arb_preset(ModulationScheme::Arb64Opt, &arbitrary_optimized::MODEM_ARB64OPT)
            }
            ModulationScheme::Arb128Opt => {
                Modem::new_arb_preset(ModulationScheme::Arb128Opt, &arbitrary_optimized::MODEM_ARB128OPT)
            }
            ModulationScheme::Arb256Opt => {
                Modem::new_arb_preset(ModulationScheme::Arb256Opt, &arbitrary_optimized::MODEM_ARB256OPT)
            }
            ModulationScheme::Arb64Vt => {
                Modem::new_arb_preset(ModulationScheme::Arb64Vt, &arbitrary_virginia_tech_logo::MODEM_ARB_VT64)
            }
            ModulationScheme::Arb64Ui => {
                Modem::new_arb_preset(ModulationScheme::Arb64Ui, &arbitrary_illinois_logo::MODEM_ARB_UI64)
            }

            _ => Err(Error::Config("modulation scheme not supported".into())),
        }
    }

    /// Creates a modem from a table of constellation points.
    ///
    /// The index into `table` is the symbol value. The modem copies the table,
    /// shifts it to zero mean and scales it to unit average energy. A table
    /// whose points are all equal has no energy after the shift, and its
    /// points become NaN. Demodulation picks the nearest point.
    ///
    /// # Errors
    ///
    /// Returns an error when the length of `table` is not a power of two
    /// from 2 to 256, contains nonfinite points, or has zero energy after
    /// centering.
    pub fn from_table(table: &[Complex32]) -> Result<Self> {
        let bits_per_symbol = crate::math::nextpow2(table.len() as u32)? as usize;
        if (1 << bits_per_symbol) != table.len() {
            return Err(Error::Config("table size must be power of 2".into()));
        }
        let modem = Modem::new_arb(ModulationScheme::Arb, table, bits_per_symbol)?;
        Ok(modem)
    }

    /// Returns a differential scheme to phase zero and clears the diagnostics.
    ///
    /// The diagnostics then describe a received sample and a chosen point of
    /// `1`. This does not restart the sequence used by
    /// [`Self::random_symbol`].
    pub fn reset(&mut self) {
        self.r = Complex32::new(1.0, 0.0);
        self.x_hat = self.r;
        if let Some(data) = &mut self.data {
            data.reset();
        }
    }

    /// Returns the number of bits per symbol.
    pub fn bps(&self) -> usize {
        self.bits_per_symbol
    }

    /// Returns the modulation scheme.
    ///
    /// A modem created with [`Self::from_table`] reports
    /// [`ModulationScheme::Arb`].
    pub fn scheme(&self) -> ModulationScheme {
        self.scheme
    }

    /// Returns the number of constellation points.
    pub fn constellation_size(&self) -> usize {
        self.constellation_size
    }

    /// Returns a pseudo-random symbol in the constellation.
    ///
    /// The symbols come from a fixed sequence, so every new modem of the same
    /// size returns the same symbols. [`Self::reset`] does not restart the
    /// sequence.
    pub fn random_symbol(&mut self) -> u32 {
        self.randomizer.generate_symbol(self.bits_per_symbol as u32)
        // rand::random::<u32>() % self.constellation_size as u32
    }

    /// Returns the constellation point for `symbol_in`.
    ///
    /// For a differential scheme, this also advances the phase.
    ///
    /// # Errors
    ///
    /// Returns an error when `symbol_in` is `constellation_size()` or more.
    /// The modem is unchanged on error.
    #[inline]
    pub fn modulate(&mut self, symbol_in: u32) -> Result<Complex32> {
        if symbol_in >= self.constellation_size as u32 {
            return Err(Error::Config("input symbol exceeds constellation size".into()));
        }
        if let Some(ref symbol_map) = self.symbol_map {
            Ok(symbol_map[symbol_in as usize])
        } else {
            (self.modulate_func)(self, symbol_in)
        }
    }

    /// Returns the symbol decided for one received sample.
    ///
    /// For most schemes this is the symbol whose point is nearest the sample.
    /// `Apsk` picks a ring by magnitude first and then the point on it by
    /// phase. A differential scheme decides on the phase change since the
    /// previous sample, and this sample's phase becomes the new reference.
    ///
    /// Call [`Self::demodulator_sample`], [`Self::demodulator_phase_error`]
    /// or [`Self::demodulator_evm`] afterwards to inspect the decision. This
    /// never returns an error.
    pub fn demodulate(&mut self, symbol_in: Complex32) -> Result<u32> {
        (self.demodulate_func)(self, symbol_in)
    }

    /// Demodulates like [`Self::demodulate`] and also writes a soft value for
    /// each bit.
    ///
    /// The first [`Self::bps`] values of `soft_bits` are written, most
    /// significant bit first. A value of 0 means a confident zero bit, 255 a
    /// confident one bit and 127 no preference. The values are a rough
    /// confidence, not calibrated likelihoods.
    ///
    /// Use the returned symbol as the hard decision. Near a decision boundary
    /// a soft value can come out at exactly 127, which [`pack_soft_bits`]
    /// reads as a zero bit, so packing the soft values can give a different
    /// symbol.
    ///
    /// Some schemes give only hard values of 0 and 255: `Psk2`, `Psk4`, all
    /// `Dpsk` sizes, `Ask2`, `Ask256`, `Qam4`, `Ook`, `Sqam32`, `Sqam128` and
    /// `Pi4Dqpsk`.
    ///
    /// This never returns an error.
    ///
    /// # Panics
    ///
    /// Panics when `soft_bits` is shorter than [`Self::bps`]. The modem may
    /// already have been updated when that happens.
    pub fn demodulate_soft(&mut self, symbol_in: Complex32, soft_bits: &mut [u8]) -> Result<u32> {
        if let Some(demodulate_soft_func) = self.demodulate_soft_func {
            return demodulate_soft_func(self, symbol_in, soft_bits);
        }

        if self.demod_soft_neighbors.is_some() && self.demod_soft_p > 0 {
            return self.demodulate_soft_table(symbol_in, soft_bits);
        }

        let symbol_out = (self.demodulate_func)(self, symbol_in)?;
        unpack_soft_bits(symbol_out, self.bits_per_symbol, soft_bits)?;
        Ok(symbol_out)
    }

    /// Returns the constellation point chosen by the last demodulation.
    pub fn demodulator_sample(&self) -> Complex32 {
        self.x_hat
    }

    /// Returns the phase error of the last demodulation.
    ///
    /// The value is the imaginary part of the received sample times the
    /// conjugate of the chosen point. For a small error it is about the phase
    /// error in radians, scaled by the magnitudes of the two. It is positive
    /// when the received sample is ahead of the point, that is,
    /// counterclockwise from it.
    pub fn demodulator_phase_error(&self) -> f32 {
        (self.r * self.x_hat.conj()).im
    }

    /// Returns the distance between the received sample and the chosen point
    /// in the last demodulation.
    ///
    /// This is the linear error-vector magnitude, not normalized and not in
    /// dB.
    pub fn demodulator_evm(&self) -> f32 {
        (self.x_hat - self.r).norm()
    }

    #[allow(dead_code)]
    fn modulate_map(&mut self, symbol_in: u32) -> Result<Complex32> {
        if symbol_in >= self.constellation_size as u32 {
            return Err(Error::Config("input symbol exceeds maximum".into()));
        }
        if let Some(ref symbol_map) = self.symbol_map {
            Ok(symbol_map[symbol_in as usize])
        } else {
            Err(Error::Config("symbol table not initialized".into()))
        }
    }

    fn demodulate_linear_array_ref(&mut self, v: f32, m: usize) -> Result<(u32, f32)> {
        let mut s = 0;
        let mut v = v;
        let ref_table = self.reference.as_ref().unwrap();
        for k in 0..m {
            s <<= 1;
            if v > 0.0 {
                s |= 1;
                v -= ref_table[m - k - 1];
            } else {
                s |= 0;
                v += ref_table[m - k - 1];
            }
        }
        Ok((s, v))
    }

    fn demodulate_soft_table(&mut self, symbol_in: Complex32, soft_bits: &mut [u8]) -> Result<u32> {
        let symbol_out = (self.demodulate_func)(self, symbol_in)?;
        let bps = self.bits_per_symbol;
        let gamma = 1.2 * self.constellation_size as f32;
        // new_base() limits bps to MAX_MOD_BITS_PER_SYMBOL
        let mut dmin_0 = [8.0f32; MAX_MOD_BITS_PER_SYMBOL];
        let mut dmin_1 = [8.0f32; MAX_MOD_BITS_PER_SYMBOL];

        let d = ((symbol_in - self.x_hat) * (symbol_in - self.x_hat).conj()).re;
        for k in 0..bps {
            let bit = (symbol_out >> (bps - k - 1)) & 0x01;
            if bit != 0 {
                dmin_1[k] = d;
            } else {
                dmin_0[k] = d;
            }
        }

        let p = self.demod_soft_p;

        for i in 0..p {
            let neighbor = self.demod_soft_neighbors.as_ref().unwrap()[(symbol_out * p + i) as usize] as u32;
            let x_hat = self.modulate(neighbor)?;
            let e = symbol_in - x_hat;
            let d = (e.re * e.re) + (e.im * e.im);
            for k in 0..bps {
                let bit = (neighbor >> (bps - k - 1)) & 0x01;
                if bit != 0 {
                    if d < dmin_1[k] {
                        dmin_1[k] = d;
                    }
                } else {
                    if d < dmin_0[k] {
                        dmin_0[k] = d;
                    }
                }
            }
        }

        for k in 0..bps {
            let soft_bit = ((dmin_0[k] - dmin_1[k]) * gamma) * 16.0 + 127.0;
            let soft_bit = soft_bit.clamp(0.0, 255.0) as u8;
            soft_bits[k] = soft_bit;
        }

        Ok(symbol_out)
    }

    fn new_base(bits_per_symbol: usize, scheme: ModulationScheme) -> Result<Self> {
        if bits_per_symbol < 1 {
            return Err(Error::Config("modem must have at least 1 bit per symbol".into()));
        }
        if bits_per_symbol > MAX_MOD_BITS_PER_SYMBOL {
            return Err(Error::Config("maximum number of bits per symbol exceeded".into()));
        }

        let (mod_fn, demod_fn) = match scheme {
            ModulationScheme::Psk2 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk4 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk8 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk16 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk32 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk64 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk128 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Psk256 => (Self::modulate_psk as _, Self::demodulate_psk as _),
            ModulationScheme::Dpsk2 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk4 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk8 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk16 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk32 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk64 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk128 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Dpsk256 => (Self::modulate_dpsk as _, Self::demodulate_dpsk as _),
            ModulationScheme::Ask2 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask4 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask8 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask16 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask32 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask64 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask128 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Ask256 => (Self::modulate_ask as _, Self::demodulate_ask as _),
            ModulationScheme::Qam4 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Qam8 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Qam16 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Qam32 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Qam64 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Qam128 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Qam256 => (Self::modulate_qam as _, Self::demodulate_qam as _),
            ModulationScheme::Apsk4 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Apsk8 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Apsk16 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Apsk32 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Apsk64 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Apsk128 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Apsk256 => (Self::modulate_apsk as _, Self::demodulate_apsk as _),
            ModulationScheme::Bpsk => (Self::modulate_bpsk as _, Self::demodulate_bpsk as _),
            ModulationScheme::Qpsk => (Self::modulate_qpsk as _, Self::demodulate_qpsk as _),
            ModulationScheme::Ook => (Self::modulate_ook as _, Self::demodulate_ook as _),
            ModulationScheme::Sqam32 => (Self::modulate_sqam32 as _, Self::demodulate_sqam32 as _),
            ModulationScheme::Sqam128 => (Self::modulate_sqam128 as _, Self::demodulate_sqam128 as _),
            ModulationScheme::V29 => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb16Opt => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb32Opt => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb64Opt => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb128Opt => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb256Opt => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb64Vt => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Arb64Ui => (Self::modulate_arb as _, Self::demodulate_arb as _),
            ModulationScheme::Pi4Dqpsk => (Self::modulate_pi4dqpsk as _, Self::demodulate_pi4dqpsk as _),
            ModulationScheme::Arb => (Self::modulate_arb as _, Self::demodulate_arb as _),
            _ => return Err(Error::Config("modulation scheme not supported".into())),
        };

        let mut modem = Modem {
            scheme,
            bits_per_symbol,
            constellation_size: 1 << bits_per_symbol,
            reference: None,
            symbol_map: None,
            modulate_func: mod_fn,
            demodulate_func: demod_fn,
            demodulate_soft_func: None,
            demod_soft_neighbors: None,
            demod_soft_p: 0,
            data: None,
            r: Complex32::new(0.0, 0.0),
            x_hat: Complex32::new(0.0, 0.0),
            randomizer: MaximalLengthSequence::from_degree(11)?,
        };
        modem.reset();
        Ok(modem)
    }

    fn init_map(&mut self) -> Result<()> {
        if self.symbol_map.is_none() {
            return Err(Error::Internal("symbol map not initialized".into()));
        }
        if self.constellation_size == 0 || self.constellation_size > (1 << MAX_MOD_BITS_PER_SYMBOL) {
            return Err(Error::Internal("constellation size out of range".into()));
        }
        for i in 0..self.constellation_size {
            self.symbol_map.as_mut().unwrap()[i] = (self.modulate_func)(self, i as u32)?;
        }
        Ok(())
    }

    fn init_demod_soft_tab(&mut self, p: u32) -> Result<()> {
        if p > (self.constellation_size - 1) as u32 {
            return Err(Error::Internal("too many neighbors".into()));
        }
        let constellation_size = self.constellation_size;
        let mut neighbors = vec![None; constellation_size * p as usize];
        let mut c = vec![Complex32::new(0.0, 0.0); constellation_size];
        for (i, ci) in c.iter_mut().enumerate() {
            *ci = self.modulate(i as u32)?;
        }

        for i in 0..constellation_size {
            for k in 0..p {
                let mut dmin = 1e9f32;
                for j in 0..constellation_size {
                    let mut symbol_valid = true;
                    if i == j {
                        symbol_valid = false;
                    }

                    for l in 0..p {
                        if neighbors[i * p as usize + l as usize] == Some(j as u8) {
                            symbol_valid = false;
                        }
                    }

                    let d = (c[i] - c[j]).norm();

                    if d < dmin && symbol_valid {
                        dmin = d;
                        neighbors[i * p as usize + k as usize] = Some(j as u8);
                    }
                }
            }
        }
        let neighbors = neighbors
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::Internal("soft neighbor table is incomplete".into()))?;
        self.demod_soft_neighbors = Some(neighbors);
        self.demod_soft_p = p;
        Ok(())
    }
}

/// Encodes an integer with binary-reflected Gray code.
pub fn gray_encode(symbol_in: u32) -> u32 {
    symbol_in ^ (symbol_in >> 1)
}

/// Decodes a binary-reflected Gray-coded integer.
///
/// The result is correct for inputs below 512, which covers every symbol a
/// [`Modem`] uses. Larger inputs decode incorrectly.
pub fn gray_decode(symbol_in: u32) -> u32 {
    let mut mask = symbol_in;
    let mut symbol_out = symbol_in;

    // Run loop in blocks of 4 to reduce number of comparisons. Running
    // loop more times than MAX_MOD_BITS_PER_SYMBOL will not result in
    // decoding errors.
    for _ in (0..MAX_MOD_BITS_PER_SYMBOL).step_by(4) {
        symbol_out ^= mask >> 1;
        symbol_out ^= mask >> 2;
        symbol_out ^= mask >> 3;
        symbol_out ^= mask >> 4;
        mask >>= 4;
    }

    symbol_out
}

/// Packs soft bit values into a symbol.
///
/// The values of `soft_bits` are read, most significant bit
/// first. Values above 127 become one bits, and values of 127 or less,
/// including the no-preference value 127, become zero bits. So packing the
/// output of [`Modem::demodulate_soft`] can differ from the symbol it
/// returned.
///
/// # Errors
///
/// Returns an error when `soft_bits` holds more than eight values.
pub fn pack_soft_bits(soft_bits: &[u8]) -> Result<u32> {
    // validate input
    if soft_bits.len() > MAX_MOD_BITS_PER_SYMBOL {
        return Err(Error::Config(format!(
            "pack_soft_bits(), bits/symbol exceeds maximum ({})",
            MAX_MOD_BITS_PER_SYMBOL
        )));
    }

    let mut s = 0;
    for &bit in soft_bits {
        s <<= 1;
        s |= if bit > SOFTBIT_ERASURE { 1 } else { 0 };
    }
    Ok(s)
}

/// Expands the low `bps` bits of a symbol into soft bit values.
///
/// The first `bps` values of `soft_bits` are written, most significant bit
/// first. A zero bit becomes 0 and a one bit becomes 255.
///
/// # Errors
///
/// Returns an error when `bps` is greater than eight. `soft_bits` is
/// unchanged on error.
///
/// # Panics
///
/// Panics when `soft_bits` is shorter than `bps`.
pub fn unpack_soft_bits(sym_in: u32, bps: usize, soft_bits: &mut [u8]) -> Result<()> {
    // validate input
    if bps > MAX_MOD_BITS_PER_SYMBOL {
        return Err(Error::Config(format!(
            "unpack_soft_bits(), bits/symbol exceeds maximum ({})",
            MAX_MOD_BITS_PER_SYMBOL
        )));
    }

    for (i, bit) in soft_bits[..bps].iter_mut().enumerate() {
        *bit = if (sym_in >> (bps - i - 1)) & 0x0001 != 0 { SOFTBIT_1 } else { SOFTBIT_0 };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use test_macro::autotest_annotate;

    fn modemcf_test_mod_demod(ms: ModulationScheme) {
        // generate mod/demod
        let mut modem = Modem::new(ms).unwrap();
        let mut demod = Modem::new(ms).unwrap();

        // run the test
        let m = 1 << modem.bps();
        let mut e = 0.0f32;
        for i in 0..m {
            let x = modem.modulate(i as u32).unwrap();
            let s = demod.demodulate(x).unwrap();
            // println!("i: {}, x: {}, s: {}", i, x, s);
            assert_eq!(s, i as u32);

            assert_abs_diff_eq!(demod.demodulator_phase_error(), 0.0f32, epsilon = 1e-3);

            assert_abs_diff_eq!(demod.demodulator_evm(), 0.0f32, epsilon = 1e-3);

            e += (x * x.conj()).re;
        }
        e = (e / m as f32).sqrt();

        assert_abs_diff_eq!(e, 1.0f32, epsilon = 1e-3);
    }

    // AUTOTESTS: generic PSK
    #[test]
    #[autotest_annotate(autotest_mod_demod_psk2)]
    fn test_mod_demod_psk2() {
        modemcf_test_mod_demod(ModulationScheme::Psk2);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk4)]
    fn test_mod_demod_psk4() {
        modemcf_test_mod_demod(ModulationScheme::Psk4);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk8)]
    fn test_mod_demod_psk8() {
        modemcf_test_mod_demod(ModulationScheme::Psk8);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk16)]
    fn test_mod_demod_psk16() {
        modemcf_test_mod_demod(ModulationScheme::Psk16);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk32)]
    fn test_mod_demod_psk32() {
        modemcf_test_mod_demod(ModulationScheme::Psk32);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk64)]
    fn test_mod_demod_psk64() {
        modemcf_test_mod_demod(ModulationScheme::Psk64);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk128)]
    fn test_mod_demod_psk128() {
        modemcf_test_mod_demod(ModulationScheme::Psk128);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_psk256)]
    fn test_mod_demod_psk256() {
        modemcf_test_mod_demod(ModulationScheme::Psk256);
    }

    // AUTOTESTS: generic DPSK
    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk2)]
    fn test_mod_demod_dpsk2() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk2);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk4)]
    fn test_mod_demod_dpsk4() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk4);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk8)]
    fn test_mod_demod_dpsk8() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk8);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk16)]
    fn test_mod_demod_dpsk16() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk16);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk32)]
    fn test_mod_demod_dpsk32() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk32);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk64)]
    fn test_mod_demod_dpsk64() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk64);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk128)]
    fn test_mod_demod_dpsk128() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk128);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_dpsk256)]
    fn test_mod_demod_dpsk256() {
        modemcf_test_mod_demod(ModulationScheme::Dpsk256);
    }

    // AUTOTESTS: generic ASK
    #[test]
    #[autotest_annotate(autotest_mod_demod_ask2)]
    fn test_mod_demod_ask2() {
        modemcf_test_mod_demod(ModulationScheme::Ask2);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask4)]
    fn test_mod_demod_ask4() {
        modemcf_test_mod_demod(ModulationScheme::Ask4);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask8)]
    fn test_mod_demod_ask8() {
        modemcf_test_mod_demod(ModulationScheme::Ask8);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask16)]
    fn test_mod_demod_ask16() {
        modemcf_test_mod_demod(ModulationScheme::Ask16);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask32)]
    fn test_mod_demod_ask32() {
        modemcf_test_mod_demod(ModulationScheme::Ask32);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask64)]
    fn test_mod_demod_ask64() {
        modemcf_test_mod_demod(ModulationScheme::Ask64);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask128)]
    fn test_mod_demod_ask128() {
        modemcf_test_mod_demod(ModulationScheme::Ask128);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ask256)]
    fn test_mod_demod_ask256() {
        modemcf_test_mod_demod(ModulationScheme::Ask256);
    }

    // AUTOTESTS: generic QAM
    #[test]
    #[autotest_annotate(autotest_mod_demod_qam4)]
    fn test_mod_demod_qam4() {
        modemcf_test_mod_demod(ModulationScheme::Qam4);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qam8)]
    fn test_mod_demod_qam8() {
        modemcf_test_mod_demod(ModulationScheme::Qam8);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qam16)]
    fn test_mod_demod_qam16() {
        modemcf_test_mod_demod(ModulationScheme::Qam16);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qam32)]
    fn test_mod_demod_qam32() {
        modemcf_test_mod_demod(ModulationScheme::Qam32);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qam64)]
    fn test_mod_demod_qam64() {
        modemcf_test_mod_demod(ModulationScheme::Qam64);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qam128)]
    fn test_mod_demod_qam128() {
        modemcf_test_mod_demod(ModulationScheme::Qam128);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qam256)]
    fn test_mod_demod_qam256() {
        modemcf_test_mod_demod(ModulationScheme::Qam256);
    }

    // AUTOTESTS: generic APSK (maps to specific APSK modems internally)
    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk4)]
    fn test_mod_demod_apsk4() {
        modemcf_test_mod_demod(ModulationScheme::Apsk4);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk8)]
    fn test_mod_demod_apsk8() {
        modemcf_test_mod_demod(ModulationScheme::Apsk8);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk16)]
    fn test_mod_demod_apsk16() {
        modemcf_test_mod_demod(ModulationScheme::Apsk16);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk32)]
    fn test_mod_demod_apsk32() {
        modemcf_test_mod_demod(ModulationScheme::Apsk32);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk64)]
    fn test_mod_demod_apsk64() {
        modemcf_test_mod_demod(ModulationScheme::Apsk64);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk128)]
    fn test_mod_demod_apsk128() {
        modemcf_test_mod_demod(ModulationScheme::Apsk128);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_apsk256)]
    fn test_mod_demod_apsk256() {
        modemcf_test_mod_demod(ModulationScheme::Apsk256);
    }

    // AUTOTESTS: Specific modems
    #[test]
    #[autotest_annotate(autotest_mod_demod_bpsk)]
    fn test_mod_demod_bpsk() {
        modemcf_test_mod_demod(ModulationScheme::Bpsk);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_qpsk)]
    fn test_mod_demod_qpsk() {
        modemcf_test_mod_demod(ModulationScheme::Qpsk);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_ook)]
    fn test_mod_demod_ook() {
        modemcf_test_mod_demod(ModulationScheme::Ook);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_sqam32)]
    fn test_mod_demod_sqam32() {
        modemcf_test_mod_demod(ModulationScheme::Sqam32);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_sqam128)]
    fn test_mod_demod_sqam128() {
        modemcf_test_mod_demod(ModulationScheme::Sqam128);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_V29)]
    fn test_mod_demod_v29() {
        modemcf_test_mod_demod(ModulationScheme::V29);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_arb16opt)]
    fn test_mod_demod_arb16opt() {
        modemcf_test_mod_demod(ModulationScheme::Arb16Opt);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_arb32opt)]
    fn test_mod_demod_arb32opt() {
        modemcf_test_mod_demod(ModulationScheme::Arb32Opt);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_arb64opt)]
    fn test_mod_demod_arb64opt() {
        modemcf_test_mod_demod(ModulationScheme::Arb64Opt);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_arb128opt)]
    fn test_mod_demod_arb128opt() {
        modemcf_test_mod_demod(ModulationScheme::Arb128Opt);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_arb256opt)]
    fn test_mod_demod_arb256opt() {
        modemcf_test_mod_demod(ModulationScheme::Arb256Opt);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_arb64vt)]
    fn test_mod_demod_arb64vt() {
        modemcf_test_mod_demod(ModulationScheme::Arb64Vt);
    }

    #[test]
    fn test_mod_demod_arb64ui() {
        modemcf_test_mod_demod(ModulationScheme::Arb64Ui);
    }

    #[test]
    #[autotest_annotate(autotest_mod_demod_pi4dqpsk)]
    fn test_mod_demod_pi4dqpsk() {
        modemcf_test_mod_demod(ModulationScheme::Pi4Dqpsk);
    }

    fn modemcf_test_demodsoft(ms: ModulationScheme) {
        // generate mod/demod
        let mut modulator = Modem::new(ms).unwrap();
        let mut demodulator = Modem::new(ms).unwrap();

        // get bits per symbol
        let bps = demodulator.bps();

        // run the test
        let m = 1 << bps;
        let mut soft_bits = vec![0u8; bps];

        for i in 0..m {
            // modulate symbol
            let x = modulator.modulate(i).unwrap();

            // demodulate using soft-decision
            let s = demodulator.demodulate_soft(x, &mut soft_bits).unwrap();

            // check hard-decision output
            assert_eq!(s, i);

            // check soft bits
            let sym_soft = pack_soft_bits(&soft_bits).unwrap();
            assert_eq!(sym_soft, i);

            // check phase error, evm, etc.
            assert_abs_diff_eq!(demodulator.demodulator_phase_error(), 0.0, epsilon = 1e-3);
            assert_abs_diff_eq!(demodulator.demodulator_evm(), 0.0, epsilon = 1e-3);
        }
    }

    // AUTOTESTS: generic PSK
    #[test]
    #[autotest_annotate(autotest_demodsoft_psk2)]
    fn test_demodsoft_psk2() {
        modemcf_test_demodsoft(ModulationScheme::Psk2);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk4)]
    fn test_demodsoft_psk4() {
        modemcf_test_demodsoft(ModulationScheme::Psk4);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk8)]
    fn test_demodsoft_psk8() {
        modemcf_test_demodsoft(ModulationScheme::Psk8);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk16)]
    fn test_demodsoft_psk16() {
        modemcf_test_demodsoft(ModulationScheme::Psk16);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk32)]
    fn test_demodsoft_psk32() {
        modemcf_test_demodsoft(ModulationScheme::Psk32);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk64)]
    fn test_demodsoft_psk64() {
        modemcf_test_demodsoft(ModulationScheme::Psk64);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk128)]
    fn test_demodsoft_psk128() {
        modemcf_test_demodsoft(ModulationScheme::Psk128);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_psk256)]
    fn test_demodsoft_psk256() {
        modemcf_test_demodsoft(ModulationScheme::Psk256);
    }

    #[test]
    fn test_256_point_soft_neighbors_include_symbol_zero() {
        for scheme in [ModulationScheme::Psk256, ModulationScheme::Qam256, ModulationScheme::Apsk256] {
            let modem = Modem::new(scheme).unwrap();
            let neighbors = modem.demod_soft_neighbors.as_ref().unwrap();
            assert!(neighbors.contains(&0), "{scheme:?} has no symbol-zero neighbor");
        }

        let mut modem = Modem::new(ModulationScheme::Psk256).unwrap();
        assert!(modem.demod_soft_neighbors.as_ref().unwrap()[2..4].contains(&0));
        let symbol = modem.modulate(1).unwrap();
        let zero = modem.modulate(0).unwrap();
        let mut soft_bits = [0u8; 8];
        assert_eq!(modem.demodulate_soft(symbol, &mut soft_bits).unwrap(), 1);

        // Symbol zero is the closest point with the opposite low bit.
        let distance = (symbol - zero).norm_sqr();
        let expected = (127.0 + distance * (1.2 * 256.0) * 16.0).clamp(0.0, 255.0) as u8;
        assert_eq!(soft_bits[7], expected);
    }

    // AUTOTESTS: generic DPSK
    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk2)]
    fn test_demodsoft_dpsk2() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk2);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk4)]
    fn test_demodsoft_dpsk4() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk4);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk8)]
    fn test_demodsoft_dpsk8() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk8);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk16)]
    fn test_demodsoft_dpsk16() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk16);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk32)]
    fn test_demodsoft_dpsk32() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk32);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk64)]
    fn test_demodsoft_dpsk64() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk64);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk128)]
    fn test_demodsoft_dpsk128() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk128);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_dpsk256)]
    fn test_demodsoft_dpsk256() {
        modemcf_test_demodsoft(ModulationScheme::Dpsk256);
    }

    // AUTOTESTS: generic ASK
    #[test]
    #[autotest_annotate(autotest_demodsoft_ask2)]
    fn test_demodsoft_ask2() {
        modemcf_test_demodsoft(ModulationScheme::Ask2);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask4)]
    fn test_demodsoft_ask4() {
        modemcf_test_demodsoft(ModulationScheme::Ask4);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask8)]
    fn test_demodsoft_ask8() {
        modemcf_test_demodsoft(ModulationScheme::Ask8);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask16)]
    fn test_demodsoft_ask16() {
        modemcf_test_demodsoft(ModulationScheme::Ask16);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask32)]
    fn test_demodsoft_ask32() {
        modemcf_test_demodsoft(ModulationScheme::Ask32);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask64)]
    fn test_demodsoft_ask64() {
        modemcf_test_demodsoft(ModulationScheme::Ask64);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask128)]
    fn test_demodsoft_ask128() {
        modemcf_test_demodsoft(ModulationScheme::Ask128);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ask256)]
    fn test_demodsoft_ask256() {
        modemcf_test_demodsoft(ModulationScheme::Ask256);
    }

    // AUTOTESTS: generic QAM
    #[test]
    #[autotest_annotate(autotest_demodsoft_qam4)]
    fn test_demodsoft_qam4() {
        modemcf_test_demodsoft(ModulationScheme::Qam4);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qam8)]
    fn test_demodsoft_qam8() {
        modemcf_test_demodsoft(ModulationScheme::Qam8);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qam16)]
    fn test_demodsoft_qam16() {
        modemcf_test_demodsoft(ModulationScheme::Qam16);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qam32)]
    fn test_demodsoft_qam32() {
        modemcf_test_demodsoft(ModulationScheme::Qam32);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qam64)]
    fn test_demodsoft_qam64() {
        modemcf_test_demodsoft(ModulationScheme::Qam64);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qam128)]
    fn test_demodsoft_qam128() {
        modemcf_test_demodsoft(ModulationScheme::Qam128);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qam256)]
    fn test_demodsoft_qam256() {
        modemcf_test_demodsoft(ModulationScheme::Qam256);
    }

    // AUTOTESTS: generic APSK (maps to specific APSK modems internally)
    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk4)]
    fn test_demodsoft_apsk4() {
        modemcf_test_demodsoft(ModulationScheme::Apsk4);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk8)]
    fn test_demodsoft_apsk8() {
        modemcf_test_demodsoft(ModulationScheme::Apsk8);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk16)]
    fn test_demodsoft_apsk16() {
        modemcf_test_demodsoft(ModulationScheme::Apsk16);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk32)]
    fn test_demodsoft_apsk32() {
        modemcf_test_demodsoft(ModulationScheme::Apsk32);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk64)]
    fn test_demodsoft_apsk64() {
        modemcf_test_demodsoft(ModulationScheme::Apsk64);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk128)]
    fn test_demodsoft_apsk128() {
        modemcf_test_demodsoft(ModulationScheme::Apsk128);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_apsk256)]
    fn test_demodsoft_apsk256() {
        modemcf_test_demodsoft(ModulationScheme::Apsk256);
    }

    // AUTOTESTS: Specific modems
    #[test]
    #[autotest_annotate(autotest_demodsoft_bpsk)]
    fn test_demodsoft_bpsk() {
        modemcf_test_demodsoft(ModulationScheme::Bpsk);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_qpsk)]
    fn test_demodsoft_qpsk() {
        modemcf_test_demodsoft(ModulationScheme::Qpsk);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_ook)]
    fn test_demodsoft_ook() {
        modemcf_test_demodsoft(ModulationScheme::Ook);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_sqam32)]
    fn test_demodsoft_sqam32() {
        modemcf_test_demodsoft(ModulationScheme::Sqam32);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_sqam128)]
    fn test_demodsoft_sqam128() {
        modemcf_test_demodsoft(ModulationScheme::Sqam128);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_V29)]
    fn test_demodsoft_v29() {
        modemcf_test_demodsoft(ModulationScheme::V29);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_arb16opt)]
    fn test_demodsoft_arb16opt() {
        modemcf_test_demodsoft(ModulationScheme::Arb16Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_arb32opt)]
    fn test_demodsoft_arb32opt() {
        modemcf_test_demodsoft(ModulationScheme::Arb32Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_arb64opt)]
    fn test_demodsoft_arb64opt() {
        modemcf_test_demodsoft(ModulationScheme::Arb64Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_arb128opt)]
    fn test_demodsoft_arb128opt() {
        modemcf_test_demodsoft(ModulationScheme::Arb128Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_arb256opt)]
    fn test_demodsoft_arb256opt() {
        modemcf_test_demodsoft(ModulationScheme::Arb256Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_arb64vt)]
    fn test_demodsoft_arb64vt() {
        modemcf_test_demodsoft(ModulationScheme::Arb64Vt);
    }

    #[test]
    fn test_demodsoft_arb64ui() {
        modemcf_test_demodsoft(ModulationScheme::Arb64Ui);
    }

    #[test]
    #[autotest_annotate(autotest_demodsoft_pi4dqpsk)]
    fn test_demodsoft_pi4dqpsk() {
        modemcf_test_demodsoft(ModulationScheme::Pi4Dqpsk);
    }

    fn modemcf_test_demodstats(ms: ModulationScheme) {
        // generate mod/demod
        let mut modulator = Modem::new(ms).unwrap();
        let mut demodulator = Modem::new(ms).unwrap();

        // run the test
        let m = modulator.bps();
        let constellation_size = 1 << m;
        let phi = 0.01f32;

        for i in 0..constellation_size {
            // reset modem objects
            modulator.reset();
            demodulator.reset();

            // modulate symbol
            let x = modulator.modulate(i).unwrap();

            // ignore rare condition where modulated symbol is (0,0)
            // (e.g. APSK-8)
            if x.norm() < 1e-3f32 {
                continue;
            }

            // add phase offsets
            let x_hat = x * Complex32::from_polar(1.0, phi);

            // demod positive phase signal, and ensure demodulator
            // maps to appropriate symbol
            let s = demodulator.demodulate(x_hat).unwrap();
            // nb this assert isn't in original autotests
            assert_eq!(s, i);
            if s != i {
                println!("Warning: modem_test_demodstats(), output symbol does not match");
            }

            let demodstats = demodulator.demodulator_phase_error();
            assert!(demodstats > 0.0);
        }

        // repeat with negative phase error
        for i in 0..constellation_size {
            // reset modem objects
            modulator.reset();
            demodulator.reset();

            // modulate symbol
            let x = modulator.modulate(i).unwrap();

            // ignore rare condition where modulated symbol is (0,0)
            // (e.g. APSK-8)
            if x.norm() < 1e-3f32 {
                continue;
            }

            // add phase offsets
            let x_hat = x * Complex32::from_polar(1.0, -phi);

            // demod positive phase signal, and ensure demodulator
            // maps to appropriate symbol
            let s = demodulator.demodulate(x_hat).unwrap();
            // nb this assert isn't in original autotests
            assert_eq!(s, i);
            if s != i {
                println!("Warning: modem_test_demodstats(), output symbol does not match");
            }

            let demodstats = demodulator.demodulator_phase_error();
            assert!(demodstats < 0.0);
        }
    }

    // AUTOTESTS: generic PSK
    #[test]
    #[autotest_annotate(autotest_demodstats_psk2)]
    fn test_demodstats_psk2() {
        modemcf_test_demodstats(ModulationScheme::Psk2);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk4)]
    fn test_demodstats_psk4() {
        modemcf_test_demodstats(ModulationScheme::Psk4);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk8)]
    fn test_demodstats_psk8() {
        modemcf_test_demodstats(ModulationScheme::Psk8);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk16)]
    fn test_demodstats_psk16() {
        modemcf_test_demodstats(ModulationScheme::Psk16);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk32)]
    fn test_demodstats_psk32() {
        modemcf_test_demodstats(ModulationScheme::Psk32);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk64)]
    fn test_demodstats_psk64() {
        modemcf_test_demodstats(ModulationScheme::Psk64);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk128)]
    fn test_demodstats_psk128() {
        modemcf_test_demodstats(ModulationScheme::Psk128);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_psk256)]
    fn test_demodstats_psk256() {
        modemcf_test_demodstats(ModulationScheme::Psk256);
    }

    // AUTOTESTS: generic DPSK
    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk2)]
    fn test_demodstats_dpsk2() {
        modemcf_test_demodstats(ModulationScheme::Dpsk2);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk4)]
    fn test_demodstats_dpsk4() {
        modemcf_test_demodstats(ModulationScheme::Dpsk4);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk8)]
    fn test_demodstats_dpsk8() {
        modemcf_test_demodstats(ModulationScheme::Dpsk8);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk16)]
    fn test_demodstats_dpsk16() {
        modemcf_test_demodstats(ModulationScheme::Dpsk16);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk32)]
    fn test_demodstats_dpsk32() {
        modemcf_test_demodstats(ModulationScheme::Dpsk32);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk64)]
    fn test_demodstats_dpsk64() {
        modemcf_test_demodstats(ModulationScheme::Dpsk64);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk128)]
    fn test_demodstats_dpsk128() {
        modemcf_test_demodstats(ModulationScheme::Dpsk128);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_dpsk256)]
    fn test_demodstats_dpsk256() {
        modemcf_test_demodstats(ModulationScheme::Dpsk256);
    }

    // AUTOTESTS: generic ASK
    #[test]
    #[autotest_annotate(autotest_demodstats_ask2)]
    fn test_demodstats_ask2() {
        modemcf_test_demodstats(ModulationScheme::Ask2);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask4)]
    fn test_demodstats_ask4() {
        modemcf_test_demodstats(ModulationScheme::Ask4);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask8)]
    fn test_demodstats_ask8() {
        modemcf_test_demodstats(ModulationScheme::Ask8);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask16)]
    fn test_demodstats_ask16() {
        modemcf_test_demodstats(ModulationScheme::Ask16);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask32)]
    fn test_demodstats_ask32() {
        modemcf_test_demodstats(ModulationScheme::Ask32);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask64)]
    fn test_demodstats_ask64() {
        modemcf_test_demodstats(ModulationScheme::Ask64);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask128)]
    fn test_demodstats_ask128() {
        modemcf_test_demodstats(ModulationScheme::Ask128);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ask256)]
    fn test_demodstats_ask256() {
        modemcf_test_demodstats(ModulationScheme::Ask256);
    }

    // AUTOTESTS: generic QAM
    #[test]
    #[autotest_annotate(autotest_demodstats_qam4)]
    fn test_demodstats_qam4() {
        modemcf_test_demodstats(ModulationScheme::Qam4);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qam8)]
    fn test_demodstats_qam8() {
        modemcf_test_demodstats(ModulationScheme::Qam8);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qam16)]
    fn test_demodstats_qam16() {
        modemcf_test_demodstats(ModulationScheme::Qam16);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qam32)]
    fn test_demodstats_qam32() {
        modemcf_test_demodstats(ModulationScheme::Qam32);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qam64)]
    fn test_demodstats_qam64() {
        modemcf_test_demodstats(ModulationScheme::Qam64);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qam128)]
    fn test_demodstats_qam128() {
        modemcf_test_demodstats(ModulationScheme::Qam128);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qam256)]
    fn test_demodstats_qam256() {
        modemcf_test_demodstats(ModulationScheme::Qam256);
    }

    // AUTOTESTS: generic APSK (maps to specific APSK modems internally)
    #[test]
    #[autotest_annotate(autotest_demodstats_apsk4)]
    fn test_demodstats_apsk4() {
        modemcf_test_demodstats(ModulationScheme::Apsk4);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_apsk8)]
    fn test_demodstats_apsk8() {
        modemcf_test_demodstats(ModulationScheme::Apsk8);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_apsk16)]
    fn test_demodstats_apsk16() {
        modemcf_test_demodstats(ModulationScheme::Apsk16);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_apsk32)]
    fn test_demodstats_apsk32() {
        modemcf_test_demodstats(ModulationScheme::Apsk32);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_apsk64)]
    fn test_demodstats_apsk64() {
        modemcf_test_demodstats(ModulationScheme::Apsk64);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_apsk128)]
    fn test_demodstats_apsk128() {
        modemcf_test_demodstats(ModulationScheme::Apsk128);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_apsk256)]
    fn test_demodstats_apsk256() {
        modemcf_test_demodstats(ModulationScheme::Apsk256);
    }

    // AUTOTESTS: Specific modems
    #[test]
    #[autotest_annotate(autotest_demodstats_bpsk)]
    fn test_demodstats_bpsk() {
        modemcf_test_demodstats(ModulationScheme::Bpsk);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_qpsk)]
    fn test_demodstats_qpsk() {
        modemcf_test_demodstats(ModulationScheme::Qpsk);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_ook)]
    fn test_demodstats_ook() {
        modemcf_test_demodstats(ModulationScheme::Ook);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_sqam32)]
    fn test_demodstats_sqam32() {
        modemcf_test_demodstats(ModulationScheme::Sqam32);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_sqam128)]
    fn test_demodstats_sqam128() {
        modemcf_test_demodstats(ModulationScheme::Sqam128);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_V29)]
    fn test_demodstats_v29() {
        modemcf_test_demodstats(ModulationScheme::V29);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_arb16opt)]
    fn test_demodstats_arb16opt() {
        modemcf_test_demodstats(ModulationScheme::Arb16Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_arb32opt)]
    fn test_demodstats_arb32opt() {
        modemcf_test_demodstats(ModulationScheme::Arb32Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_arb64opt)]
    fn test_demodstats_arb64opt() {
        modemcf_test_demodstats(ModulationScheme::Arb64Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_arb128opt)]
    fn test_demodstats_arb128opt() {
        modemcf_test_demodstats(ModulationScheme::Arb128Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_arb256opt)]
    fn test_demodstats_arb256opt() {
        modemcf_test_demodstats(ModulationScheme::Arb256Opt);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_arb64vt)]
    fn test_demodstats_arb64vt() {
        modemcf_test_demodstats(ModulationScheme::Arb64Vt);
    }

    #[test]
    fn test_demodstats_arb64ui() {
        modemcf_test_demodstats(ModulationScheme::Arb64Ui);
    }

    #[test]
    #[autotest_annotate(autotest_demodstats_pi4dqpsk)]
    fn test_demodstats_pi4dqpsk() {
        modemcf_test_demodstats(ModulationScheme::Pi4Dqpsk);
    }

    fn modemcf_test_copy(ms: ModulationScheme) {
        // create modem and randomize internal state
        let mut modem_0 = Modem::new(ms).unwrap();
        let m = 1 << modem_0.bps();

        for _ in 0..10 {
            // modulate random symbol
            let _ = modem_0.modulate(rand::random::<u32>() % m);

            // demodulate random sample
            let _ = modem_0.demodulate(Complex32::new(crate::random::randnf(), crate::random::randnf()));
        }

        // copy modem
        let mut modem_1 = modem_0.clone();

        // ...
        for _ in 0..10 {
            // modulate random symbol
            let s = rand::random::<u32>() % m;
            let x0 = modem_0.modulate(s).unwrap();
            let x1 = modem_1.modulate(s).unwrap();
            assert_eq!(x0, x1);

            // demodulate random sample
            let x = Complex32::new(crate::random::randnf(), crate::random::randnf());
            let s0 = modem_0.demodulate(x).unwrap();
            let s1 = modem_1.demodulate(x).unwrap();
            assert_eq!(s0, s1);
        }
    }

    // AUTOTESTS: generic PSK
    #[test]
    #[autotest_annotate(autotest_modem_copy_psk2)]
    fn test_modem_copy_psk2() {
        modemcf_test_copy(ModulationScheme::Psk2);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk4)]
    fn test_modem_copy_psk4() {
        modemcf_test_copy(ModulationScheme::Psk4);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk8)]
    fn test_modem_copy_psk8() {
        modemcf_test_copy(ModulationScheme::Psk8);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk16)]
    fn test_modem_copy_psk16() {
        modemcf_test_copy(ModulationScheme::Psk16);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk32)]
    fn test_modem_copy_psk32() {
        modemcf_test_copy(ModulationScheme::Psk32);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk64)]
    fn test_modem_copy_psk64() {
        modemcf_test_copy(ModulationScheme::Psk64);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk128)]
    fn test_modem_copy_psk128() {
        modemcf_test_copy(ModulationScheme::Psk128);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_psk256)]
    fn test_modem_copy_psk256() {
        modemcf_test_copy(ModulationScheme::Psk256);
    }

    // AUTOTESTS: generic DPSK
    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk2)]
    fn test_modem_copy_dpsk2() {
        modemcf_test_copy(ModulationScheme::Dpsk2);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk4)]
    fn test_modem_copy_dpsk4() {
        modemcf_test_copy(ModulationScheme::Dpsk4);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk8)]
    fn test_modem_copy_dpsk8() {
        modemcf_test_copy(ModulationScheme::Dpsk8);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk16)]
    fn test_modem_copy_dpsk16() {
        modemcf_test_copy(ModulationScheme::Dpsk16);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk32)]
    fn test_modem_copy_dpsk32() {
        modemcf_test_copy(ModulationScheme::Dpsk32);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk64)]
    fn test_modem_copy_dpsk64() {
        modemcf_test_copy(ModulationScheme::Dpsk64);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk128)]
    fn test_modem_copy_dpsk128() {
        modemcf_test_copy(ModulationScheme::Dpsk128);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_dpsk256)]
    fn test_modem_copy_dpsk256() {
        modemcf_test_copy(ModulationScheme::Dpsk256);
    }

    // AUTOTESTS: generic ASK
    #[test]
    #[autotest_annotate(autotest_modem_copy_ask2)]
    fn test_modem_copy_ask2() {
        modemcf_test_copy(ModulationScheme::Ask2);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask4)]
    fn test_modem_copy_ask4() {
        modemcf_test_copy(ModulationScheme::Ask4);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask8)]
    fn test_modem_copy_ask8() {
        modemcf_test_copy(ModulationScheme::Ask8);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask16)]
    fn test_modem_copy_ask16() {
        modemcf_test_copy(ModulationScheme::Ask16);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask32)]
    fn test_modem_copy_ask32() {
        modemcf_test_copy(ModulationScheme::Ask32);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask64)]
    fn test_modem_copy_ask64() {
        modemcf_test_copy(ModulationScheme::Ask64);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask128)]
    fn test_modem_copy_ask128() {
        modemcf_test_copy(ModulationScheme::Ask128);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ask256)]
    fn test_modem_copy_ask256() {
        modemcf_test_copy(ModulationScheme::Ask256);
    }

    // AUTOTESTS: generic QAM
    #[test]
    #[autotest_annotate(autotest_modem_copy_qam4)]
    fn test_modem_copy_qam4() {
        modemcf_test_copy(ModulationScheme::Qam4);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qam8)]
    fn test_modem_copy_qam8() {
        modemcf_test_copy(ModulationScheme::Qam8);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qam16)]
    fn test_modem_copy_qam16() {
        modemcf_test_copy(ModulationScheme::Qam16);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qam32)]
    fn test_modem_copy_qam32() {
        modemcf_test_copy(ModulationScheme::Qam32);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qam64)]
    fn test_modem_copy_qam64() {
        modemcf_test_copy(ModulationScheme::Qam64);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qam128)]
    fn test_modem_copy_qam128() {
        modemcf_test_copy(ModulationScheme::Qam128);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qam256)]
    fn test_modem_copy_qam256() {
        modemcf_test_copy(ModulationScheme::Qam256);
    }

    // AUTOTESTS: generic APSK (maps to specific APSK modems internally)
    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk4)]
    fn test_modem_copy_apsk4() {
        modemcf_test_copy(ModulationScheme::Apsk4);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk8)]
    fn test_modem_copy_apsk8() {
        modemcf_test_copy(ModulationScheme::Apsk8);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk16)]
    fn test_modem_copy_apsk16() {
        modemcf_test_copy(ModulationScheme::Apsk16);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk32)]
    fn test_modem_copy_apsk32() {
        modemcf_test_copy(ModulationScheme::Apsk32);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk64)]
    fn test_modem_copy_apsk64() {
        modemcf_test_copy(ModulationScheme::Apsk64);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk128)]
    fn test_modem_copy_apsk128() {
        modemcf_test_copy(ModulationScheme::Apsk128);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_apsk256)]
    fn test_modem_copy_apsk256() {
        modemcf_test_copy(ModulationScheme::Apsk256);
    }

    // AUTOTESTS: Specific modems
    #[test]
    #[autotest_annotate(autotest_modem_copy_bpsk)]
    fn test_modem_copy_bpsk() {
        modemcf_test_copy(ModulationScheme::Bpsk);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_qpsk)]
    fn test_modem_copy_qpsk() {
        modemcf_test_copy(ModulationScheme::Qpsk);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_ook)]
    fn test_modem_copy_ook() {
        modemcf_test_copy(ModulationScheme::Ook);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_sqam32)]
    fn test_modem_copy_sqam32() {
        modemcf_test_copy(ModulationScheme::Sqam32);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_sqam128)]
    fn test_modem_copy_sqam128() {
        modemcf_test_copy(ModulationScheme::Sqam128);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_V29)]
    fn test_modem_copy_v29() {
        modemcf_test_copy(ModulationScheme::V29);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_arb16opt)]
    fn test_modem_copy_arb16opt() {
        modemcf_test_copy(ModulationScheme::Arb16Opt);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_arb32opt)]
    fn test_modem_copy_arb32opt() {
        modemcf_test_copy(ModulationScheme::Arb32Opt);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_arb64opt)]
    fn test_modem_copy_arb64opt() {
        modemcf_test_copy(ModulationScheme::Arb64Opt);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_arb128opt)]
    fn test_modem_copy_arb128opt() {
        modemcf_test_copy(ModulationScheme::Arb128Opt);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_arb256opt)]
    fn test_modem_copy_arb256opt() {
        modemcf_test_copy(ModulationScheme::Arb256Opt);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_arb64vt)]
    fn test_modem_copy_arb64vt() {
        modemcf_test_copy(ModulationScheme::Arb64Vt);
    }

    #[test]
    fn test_modem_copy_arb64ui() {
        modemcf_test_copy(ModulationScheme::Arb64Ui);
    }

    #[test]
    #[autotest_annotate(autotest_modem_copy_pi4dqpsk)]
    fn test_modem_copy_pi4dqpsk() {
        modemcf_test_copy(ModulationScheme::Pi4Dqpsk);
    }

    // (scheme, name, bps, psk, dpsk, ask, qam, apsk)
    const SCHEMES: &[(ModulationScheme, &str, usize, bool, bool, bool, bool, bool)] = &[
        (ModulationScheme::Psk2, "psk2", 1, true, false, false, false, false),
        (ModulationScheme::Psk4, "psk4", 2, true, false, false, false, false),
        (ModulationScheme::Psk8, "psk8", 3, true, false, false, false, false),
        (ModulationScheme::Psk16, "psk16", 4, true, false, false, false, false),
        (ModulationScheme::Psk32, "psk32", 5, true, false, false, false, false),
        (ModulationScheme::Psk64, "psk64", 6, true, false, false, false, false),
        (ModulationScheme::Psk128, "psk128", 7, true, false, false, false, false),
        (ModulationScheme::Psk256, "psk256", 8, true, false, false, false, false),
        (ModulationScheme::Dpsk2, "dpsk2", 1, false, true, false, false, false),
        (ModulationScheme::Dpsk4, "dpsk4", 2, false, true, false, false, false),
        (ModulationScheme::Dpsk8, "dpsk8", 3, false, true, false, false, false),
        (ModulationScheme::Dpsk16, "dpsk16", 4, false, true, false, false, false),
        (ModulationScheme::Dpsk32, "dpsk32", 5, false, true, false, false, false),
        (ModulationScheme::Dpsk64, "dpsk64", 6, false, true, false, false, false),
        (ModulationScheme::Dpsk128, "dpsk128", 7, false, true, false, false, false),
        (ModulationScheme::Dpsk256, "dpsk256", 8, false, true, false, false, false),
        (ModulationScheme::Ask2, "ask2", 1, false, false, true, false, false),
        (ModulationScheme::Ask4, "ask4", 2, false, false, true, false, false),
        (ModulationScheme::Ask8, "ask8", 3, false, false, true, false, false),
        (ModulationScheme::Ask16, "ask16", 4, false, false, true, false, false),
        (ModulationScheme::Ask32, "ask32", 5, false, false, true, false, false),
        (ModulationScheme::Ask64, "ask64", 6, false, false, true, false, false),
        (ModulationScheme::Ask128, "ask128", 7, false, false, true, false, false),
        (ModulationScheme::Ask256, "ask256", 8, false, false, true, false, false),
        (ModulationScheme::Qam4, "qam4", 2, false, false, false, true, false),
        (ModulationScheme::Qam8, "qam8", 3, false, false, false, true, false),
        (ModulationScheme::Qam16, "qam16", 4, false, false, false, true, false),
        (ModulationScheme::Qam32, "qam32", 5, false, false, false, true, false),
        (ModulationScheme::Qam64, "qam64", 6, false, false, false, true, false),
        (ModulationScheme::Qam128, "qam128", 7, false, false, false, true, false),
        (ModulationScheme::Qam256, "qam256", 8, false, false, false, true, false),
        (ModulationScheme::Apsk4, "apsk4", 2, false, false, false, false, true),
        (ModulationScheme::Apsk8, "apsk8", 3, false, false, false, false, true),
        (ModulationScheme::Apsk16, "apsk16", 4, false, false, false, false, true),
        (ModulationScheme::Apsk32, "apsk32", 5, false, false, false, false, true),
        (ModulationScheme::Apsk64, "apsk64", 6, false, false, false, false, true),
        (ModulationScheme::Apsk128, "apsk128", 7, false, false, false, false, true),
        (ModulationScheme::Apsk256, "apsk256", 8, false, false, false, false, true),
        // specific modem types belong to no family
        (ModulationScheme::Bpsk, "bpsk", 1, false, false, false, false, false),
        (ModulationScheme::Qpsk, "qpsk", 2, false, false, false, false, false),
        (ModulationScheme::Ook, "ook", 1, false, false, false, false, false),
        (ModulationScheme::Sqam32, "sqam32", 5, false, false, false, false, false),
        (ModulationScheme::Sqam128, "sqam128", 7, false, false, false, false, false),
        (ModulationScheme::V29, "V29", 4, false, false, false, false, false),
        (ModulationScheme::Arb16Opt, "arb16opt", 4, false, false, false, false, false),
        (ModulationScheme::Arb32Opt, "arb32opt", 5, false, false, false, false, false),
        (ModulationScheme::Arb64Opt, "arb64opt", 6, false, false, false, false, false),
        (ModulationScheme::Arb128Opt, "arb128opt", 7, false, false, false, false, false),
        (ModulationScheme::Arb256Opt, "arb256opt", 8, false, false, false, false, false),
        (ModulationScheme::Arb64Vt, "arb64vt", 6, false, false, false, false, false),
        (ModulationScheme::Arb64Ui, "arb64ui", 6, false, false, false, false, false),
        (ModulationScheme::Pi4Dqpsk, "pi4dqpsk", 2, false, false, false, false, false),
        // Arb left deliberately absent (cannot be created by new)
    ];

    #[test]
    #[autotest_annotate(autotest_modemcf_str2mod)]
    fn test_modemcf_str2mod() {
        // invalid case
        assert!("invalid scheme".parse::<ModulationScheme>().is_err());

        for &(scheme, name, ..) in SCHEMES {
            assert_eq!(name.parse::<ModulationScheme>().unwrap(), scheme, "from_str({})", name);
            assert_eq!(scheme.short_name(), name, "short_name({:?})", scheme);
        }
    }

    #[test]
    #[autotest_annotate(autotest_modemcf_types)]
    fn test_modemcf_types() {
        for &(scheme, _, _, psk, dpsk, ask, qam, apsk) in SCHEMES {
            assert_eq!(scheme.is_psk(), psk, "is_psk({:?})", scheme);
            assert_eq!(scheme.is_dpsk(), dpsk, "is_dpsk({:?})", scheme);
            assert_eq!(scheme.is_ask(), ask, "is_ask({:?})", scheme);
            assert_eq!(scheme.is_qam(), qam, "is_qam({:?})", scheme);
            assert_eq!(scheme.is_apsk(), apsk, "is_apsk({:?})", scheme);
        }

        assert!(!ModulationScheme::Unknown.is_psk());
        assert!(!ModulationScheme::Unknown.is_dpsk());
        assert!(!ModulationScheme::Unknown.is_ask());
        assert!(!ModulationScheme::Unknown.is_qam());
        assert!(!ModulationScheme::Unknown.is_apsk());
    }

    #[test]
    fn test_modemcf_families_disjoint() {
        for &(scheme, ..) in SCHEMES {
            let families = [scheme.is_psk(), scheme.is_dpsk(), scheme.is_ask(), scheme.is_qam(), scheme.is_apsk()];
            assert!(families.iter().filter(|&&b| b).count() <= 1, "{:?} belongs to more than one family", scheme);
        }
    }

    #[test]
    fn test_modemcf_bits_per_symbol_matches_modem() {
        for &(scheme, name, bps, ..) in SCHEMES {
            assert_eq!(scheme.bits_per_symbol(), bps, "bits_per_symbol({})", name);

            let modem = Modem::new(scheme).unwrap();
            assert_eq!(modem.bps(), bps, "{}: modem disagrees with scheme", name);
        }
    }

    #[test]
    fn test_modem_preset_reports_scheme() {
        let presets: [(ModulationScheme, &[Complex32]); 8] = [
            (ModulationScheme::V29, &v29_constellation::MODEM_ARB_V29),
            (ModulationScheme::Arb16Opt, &arbitrary_optimized::MODEM_ARB16OPT),
            (ModulationScheme::Arb32Opt, &arbitrary_optimized::MODEM_ARB32OPT),
            (ModulationScheme::Arb64Opt, &arbitrary_optimized::MODEM_ARB64OPT),
            (ModulationScheme::Arb128Opt, &arbitrary_optimized::MODEM_ARB128OPT),
            (ModulationScheme::Arb256Opt, &arbitrary_optimized::MODEM_ARB256OPT),
            (ModulationScheme::Arb64Vt, &arbitrary_virginia_tech_logo::MODEM_ARB_VT64),
            (ModulationScheme::Arb64Ui, &arbitrary_illinois_logo::MODEM_ARB_UI64),
        ];
        for (scheme, table) in presets {
            let mut preset = Modem::new(scheme).unwrap();
            let mut arb = Modem::from_table(table).unwrap();
            assert_eq!(preset.scheme(), scheme);
            assert_eq!(arb.scheme(), ModulationScheme::Arb);

            let bps = preset.bps();
            let mut soft_preset = vec![0u8; bps];
            let mut soft_arb = vec![0u8; bps];
            for s in 0..preset.constellation_size() as u32 {
                let x = preset.modulate(s).unwrap();
                assert_eq!(x, arb.modulate(s).unwrap(), "{:?} symbol {}", scheme, s);

                // perturb off the constellation point so soft bits are not trivial
                let y = x + Complex32::new(0.05, -0.03);
                let d_preset = preset.demodulate_soft(y, &mut soft_preset).unwrap();
                let d_arb = arb.demodulate_soft(y, &mut soft_arb).unwrap();
                assert_eq!(d_preset, d_arb, "{:?} symbol {}", scheme, s);
                assert_eq!(soft_preset, soft_arb, "{:?} symbol {}", scheme, s);
            }
        }
    }

    #[test]
    #[autotest_annotate(autotest_modemcf_print_schemes)]
    fn test_modemcf_all_covers_schemes() {
        // `ALL` omits exactly Unknown and Arb
        assert_eq!(ModulationScheme::ALL.len() + 2, NUM_MODULATION_SCHEMES);
        assert!(!ModulationScheme::ALL.contains(&ModulationScheme::Unknown));
        assert!(!ModulationScheme::ALL.contains(&ModulationScheme::Arb));

        // no duplicates
        let mut seen = std::collections::HashSet::new();
        for ms in ModulationScheme::ALL {
            assert!(seen.insert(ms.short_name()), "{:?} listed twice", ms);
            assert_eq!(ms.short_name().parse::<ModulationScheme>().unwrap(), ms);
        }

        let tabled: std::collections::HashSet<_> = SCHEMES.iter().map(|&(_, name, ..)| name).collect();
        assert_eq!(seen, tabled, "SCHEMES and ALL disagree");
    }

    #[test]
    fn test_modemcf_arb_not_in_all() {
        assert_eq!(ModulationScheme::Arb.short_name(), "arb");
        assert_eq!(ModulationScheme::Arb.bits_per_symbol(), 0);
        assert_eq!("arb".parse::<ModulationScheme>().unwrap(), ModulationScheme::Arb);
        assert!(Modem::new(ModulationScheme::Arb).is_err());
    }

    #[test]
    fn test_modemcf_long_name() {
        let mut seen = std::collections::HashSet::new();
        for &(scheme, name, ..) in SCHEMES {
            let long = scheme.long_name();
            assert!(!long.is_empty(), "{}: empty long name", name);
            assert!(seen.insert(long), "{}: duplicate long name {:?}", name, long);
        }
        assert_eq!(ModulationScheme::Arb.long_name(), "arbitrary constellation");
        assert_eq!(ModulationScheme::Unknown.long_name(), "unknown");
    }

    #[test]
    #[autotest_annotate(autotest_modem_config)]
    fn test_modem_config() {
        // Arb carries no constellation of its own (it needs a table)
        assert!(Modem::new(ModulationScheme::Arb).is_err());
        // not a scheme
        assert!(Modem::new(ModulationScheme::Unknown).is_err());

        // an arbitrary table must be a power of two long
        assert!(Modem::from_table(&[Complex32::new(0.0, 0.0); 3]).is_err());
        assert!(Modem::from_table(&[Complex32::new(1.0, -2.0); 2]).is_err());
        assert!(Modem::from_table(&[Complex32::new(f32::NAN, 0.0), Complex32::new(1.0, 0.0)]).is_err());

        let mut q = Modem::new(ModulationScheme::Qam64).unwrap();
        let m = 1 << q.bps();
        assert_eq!(m, 64);

        // modulating a symbol outside the constellation
        assert!(q.modulate(8193).is_err());
        assert!(q.modulate(m).is_err());
        assert!(q.modulate(m - 1).is_ok());

        // more soft-demodulation neighbors than there are other symbols
        assert!(q.init_demod_soft_tab(227).is_err());
    }
}
