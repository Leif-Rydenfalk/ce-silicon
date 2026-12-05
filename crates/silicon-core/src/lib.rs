pub mod fast_sim;
pub mod macros;
pub mod netlist;
pub mod switch_sim;
pub mod thermal;
pub mod topology;
pub mod types;
pub mod validator;
pub mod vcd;

pub mod prelude {
    pub use crate::fast_sim::{CompiledSilicon, FastSiliconSim, Simd64SiliconSim};
    pub use crate::netlist::{Circuit, CircuitBuilder, DriveStrength, MosKind, NetId, ProcessNode};
    pub use crate::switch_sim::{LogicVal, SwitchSim};
    pub use crate::thermal::{CoolingSystem, ThermalEngine};
    pub use crate::topology::{DieBlock, DieTopology, InterconnectLink};
    pub use crate::types::{Bus, Signal, SiliconModule};
    pub use crate::validator::{analyze_silicon, SiliconReport};
    pub use crate::vcd::VcdWriter;
    pub use crate::{bus_concat, bus_const, bus_slice, silicon_module};
}
