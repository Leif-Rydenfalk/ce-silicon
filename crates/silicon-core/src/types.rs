use crate::netlist::{CircuitBuilder, NetId};

/// A compile-time-safe single-bit electrical wire in a silicon design.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Signal(pub NetId);

impl Signal {
    pub const VDD: Signal = Signal(NetId::VDD);
    pub const GND: Signal = Signal(NetId::GND);

    #[inline]
    pub const fn net(self) -> NetId {
        self.0
    }

    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b {
            Signal::VDD
        } else {
            Signal::GND
        }
    }
}

impl From<NetId> for Signal {
    #[inline]
    fn from(n: NetId) -> Self {
        Signal(n)
    }
}

impl From<Signal> for NetId {
    #[inline]
    fn from(s: Signal) -> Self {
        s.0
    }
}

/// A compile-time width-checked multi-bit silicon bus (`Bus<8>` can NEVER be wired into `Bus<16>`!).
/// Bit 0 is LSB, bit `W-1` is MSB.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Bus<const W: usize>(pub [Signal; W]);

impl<const W: usize> Bus<W> {
    #[inline]
    pub const fn new(signals: [Signal; W]) -> Self {
        Self(signals)
    }

    #[inline]
    pub fn from_fn(f: impl FnMut(usize) -> Signal) -> Self {
        Self(std::array::from_fn(f))
    }

    /// Constant bus tied directly to VDD/GND power rails (zero transistors!).
    #[inline]
    pub fn constant(val: u64) -> Self {
        Self(std::array::from_fn(|i| {
            Signal::from_bool(((val >> i) & 1) != 0)
        }))
    }

    #[inline]
    pub const fn width(&self) -> usize {
        W
    }

    /// Compile-time bounds-checked single-bit extraction!
    #[inline]
    pub const fn bit<const I: usize>(&self) -> Signal {
        const {
            assert!(I < W, "Bus::bit index out of bounds at compile time");
        }
        self.0[I]
    }

    #[inline]
    pub const fn lsb(&self) -> Signal {
        const {
            assert!(W > 0, "Cannot take lsb of 0-width Bus");
        }
        self.0[0]
    }

    #[inline]
    pub const fn msb(&self) -> Signal {
        const {
            assert!(W > 0, "Cannot take msb of 0-width Bus");
        }
        self.0[W - 1]
    }

    #[inline]
    pub fn at(&self, idx: usize) -> Signal {
        self.0[idx]
    }

    /// Compile-time bounds-checked sub-bus slicing: extracts `self[START .. START + LEN]`.
    #[inline]
    pub fn slice<const START: usize, const LEN: usize>(&self) -> Bus<LEN> {
        const {
            assert!(
                START + LEN <= W,
                "Bus::slice range exceeds bus width at compile time"
            );
        }
        Bus(std::array::from_fn(|i| self.0[START + i]))
    }

    /// Compile-time width-checked concatenation: `lo` in bits `0..W`, `hi` in bits `W..OUT`.
    #[inline]
    pub fn concat<const W2: usize, const OUT: usize>(&self, hi: Bus<W2>) -> Bus<OUT> {
        const {
            assert!(
                W + W2 == OUT,
                "Bus::concat output width must equal W + W2 at compile time"
            );
        }
        Bus(std::array::from_fn(|i| {
            if i < W {
                self.0[i]
            } else {
                hi.0[i - W]
            }
        }))
    }

    /// Map a per-bit operation across this bus, preserving compile-time width `W`.
    #[inline]
    pub fn map(&self, mut f: impl FnMut(Signal) -> Signal) -> Bus<W> {
        Bus(std::array::from_fn(|i| f(self.0[i])))
    }

    /// Combine two equal-width buses bit-by-bit (compile-time guaranteed same width `W`!).
    #[inline]
    pub fn zip_with(&self, other: Bus<W>, mut f: impl FnMut(Signal, Signal) -> Signal) -> Bus<W> {
        Bus(std::array::from_fn(|i| f(self.0[i], other.0[i])))
    }

    #[inline]
    pub fn nets(&self) -> [NetId; W] {
        std::array::from_fn(|i| self.0[i].0)
    }

    #[inline]
    pub fn to_net_vec(&self) -> Vec<NetId> {
        self.0.iter().map(|s| s.0).collect()
    }
}

/// Core recursive module abstraction: EVERY silicon block — from a 2T inverter to a 28T mirror
/// full adder to a full microprocessor — implements `SiliconModule` with compile-time-safe I/O.
pub trait SiliconModule {
    type Inputs;
    type Outputs;
    const NAME: &'static str;

    fn build(b: &mut CircuitBuilder, inputs: Self::Inputs) -> Self::Outputs;
}
