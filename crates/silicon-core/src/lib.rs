pub mod benchmarks;
pub mod bist;
pub mod defects;
pub mod design_harness;
pub mod fast_sim;
pub mod formal_sat;
pub mod foundry;
pub mod gds_tapeout;
pub mod lithography;
pub mod macros;
pub mod mask_export;
pub mod memory_wall;
pub mod netlist;
pub mod pvt_signoff;
pub mod reality_validator;
pub mod rtl_fpga;
pub mod sparse_10t_physics;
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
    pub use crate::design_harness::{
        validate_and_benchmark_design, DesignSpec, DesignValidationReport, RealWorldPeerRow,
    };
    pub use crate::fast_sim::{
        CompiledSilicon, FastSiliconSim, FastSimFarm, FastSimFarmReport, Simd128SiliconSim,
        Simd64SiliconSim,
    };
    pub use crate::formal_sat::{
        prove_combinational_equivalence, FormalEquivReport, SatResult, SatSolver,
    };
    pub use crate::foundry::{FoundryDrcReport, FoundrySpec};
    pub use crate::gds_tapeout::{
        encode_binary_gdsii, run_130nm_physical_tapeout, verify_binary_gdsii, GdsLayer,
        LayoutRect, PhysicalLayout130nm, PhysicalTapeoutReport,
    };
    pub use crate::lithography::{LithographyReport, LithographyScanner};
    pub use crate::mask_export::{generate_litho_masks, LithoMaskPackage, MaskRectNm};
    pub use crate::memory_wall::{
        evaluate_memory_wall, run_memory_wall_analysis, HardwareMemoryTarget, LlmScaleSpec,
        MemoryWallRow, ModelCompressionArch, HARDWARE_TARGETS, MODEL_ARCH_CANDIDATES,
        REAL_LLM_SCALES,
    };
    pub use crate::netlist::{Circuit, CircuitBuilder, DriveStrength, MosKind, NetId, ProcessNode};
    pub use crate::pvt_signoff::{
        emit_ngspice_calibration_deck, IrDropResult, PvtCornerResult, SignOffReport,
    };
    pub use crate::reality_validator::{
        audit_physics_laws, project_honest_3nm_from_sky130, run_real_sky130_yosys_opensta,
        ArithmeticClass, HonestScaledProjection, RealSky130EdaReport,
    };
    pub use crate::rtl_fpga::{
        emit_synthesizable_sv_package, synthesize_and_simulate_fpga, FpgaBoardSpec,
        FpgaSynthReport, RtlFpgaSim, FPGA_BOARDS,
    };
    pub use crate::sparse_10t_physics::{
        evaluate_10t_pod, run_10t_10k_tok_s_shootout, HardwarePodSpec, SparseLlmArchSpec,
        SparsePodEvalResult,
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
