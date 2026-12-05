pub mod benchmarks;
pub mod bist;
pub mod defects;
pub mod fast_sim;
pub mod formal_sat;
pub mod foundry;
pub mod lithography;
pub mod macros;
pub mod mask_export;
pub mod netlist;
pub mod pvt_signoff;
pub mod switch_sim;
pub mod thermal;
pub mod topology;
pub mod topology3d;
pub mod types;
pub mod validator;
pub mod vcd;

pub mod prelude {
    pub use crate::benchmarks::{CustomChipBenchmark, ReferenceHardware};
    pub use crate::bist::{
        misr32_step, run_power_on_self_test, ChipHealthState, ChipSelfAssessment,
    };
    pub use crate::defects::{
        inject_transistor_faults, run_defect_campaign, DefectCampaignReport, DefectScenarioResult,
        FastRng,
    };
    pub use crate::fast_sim::{CompiledSilicon, FastSiliconSim, Simd64SiliconSim};
    pub use crate::formal_sat::{
        prove_combinational_equivalence, FormalEquivReport, SatResult, SatSolver,
    };
    pub use crate::foundry::{FoundryDrcReport, FoundrySpec};
    pub use crate::lithography::{LithographyReport, LithographyScanner};
    pub use crate::mask_export::{generate_litho_masks, LithoMaskPackage, MaskRectNm};
    pub use crate::netlist::{Circuit, CircuitBuilder, DriveStrength, MosKind, NetId, ProcessNode};
    pub use crate::pvt_signoff::{
        emit_ngspice_calibration_deck, IrDropResult, PvtCornerResult, SignOffReport,
    };
    pub use crate::switch_sim::{LogicVal, SwitchSim};
    pub use crate::thermal::{CoolingSystem, ThermalEngine};
    pub use crate::topology::{DieBlock, DieTopology, InterconnectLink};
    pub use crate::topology3d::{
        Block3D, BlockRole, CoolingLocation3D, Link3D, PlacementHint, Thermal3DEngine, Topology3D,
    };
    pub use crate::types::{Bus, Signal, SiliconModule};
    pub use crate::validator::{analyze_silicon, SiliconReport};
    pub use crate::vcd::VcdWriter;
    pub use crate::{bus_concat, bus_const, bus_slice, silicon_module};
}
