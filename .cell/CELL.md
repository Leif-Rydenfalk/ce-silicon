# `silicon.validator` (`.cell/`)

Universal human + AI handbook for invoking, validating, benchmarking, and exporting RTL from **`ce-silicon`** as a native CE-Net `.cell/` capability.

## Usage
```bash
# Build zero-dependency pure-Rust release binary (run on foreman-ops-1 / debian)
cargo build --release -p silicon-cli

# Direct .cell capability dispatcher (machine-readable JSON stdout)
./target/release/silicon-cli cell ValidateArch '{"arch":"edge30","foundry":"tsmc-n3e"}'
./target/release/silicon-cli cell ValidateArch '{"arch":"edge30","foundry":"sky130"}'
./target/release/silicon-cli cell CompareShotout '{}'
./target/release/silicon-cli cell ExportRtl '{"arch":"edge30","out_dir":"out_rtl_edge30"}'

# Human-readable SiCore-Edge30 full Strict Reality Validator shootout + held-out ML val_loss
./target/release/silicon-cli edge30 --out out_rtl_edge30 --steps 600

# ce-dotcell mesh serving (HTTP/REST + OpenAPI + MCP + ce-wire)
ce-dot serve ~/dev/ce-silicon --daemon
ce-dot call silicon.validator ValidateArch '{"arch":"edge30","foundry":"tsmc-n3e"}'
ce-dot call silicon.validator CompareShotout '{}'
ce-dot call silicon.validator ExportRtl '{"arch":"edge30","out_dir":"out_rtl_edge30"}'
```

## Identity & Capabilities
- **ID:** `cell:silicon.validator@0.2.0`
- **Name:** `silicon.validator`
- **Runtime:** `rust` (100% pure zero-dependency Rust std binary `target/release/silicon-cli`)
- **Protocols / APIs:** `ce-wire`, `http/rest`, `mcp`, `cli`
- **Schemas:** `schemas/openapi.json`, `schemas/mcp.json`
- **Strict Reality Guarantee:** Every transistor count, gate depth, MHz clock, IR-drop, thermal `Tj`, SAT formal proof, CMOS `1/2 C V^2 f` switching `pJ/op`, and Sky130/N3E roofline `tok/s` is computed directly from real NMOS/PMOS transistor netlists and audited by `audit_physics_laws` (zero mocks, zero unphysical claims).

## Operations
| Op | HTTP Path | Description |
|---|---|---|
| `ValidateArch` | `POST /ops/ValidateArch` | Build real NMOS/PMOS netlist for `arch` (`edge30`, `hyper-cim`, `sicore-ai32`, `sparse-router`, `master16-train`, `sicore-resilient`, `sicore64`, `ai-int8-tpu`) on `foundry` (`tsmc-n3e`, `sky130`, `intel-18a`, `cerebras-wse`) and return ERC, PVT, IR-drop, 3D thermal, DRC, SAT proof & physics audit JSON |
| `CompareShotout` | `POST /ops/CompareShotout` | Run real-transistor `SiCore-Edge30` (`1.58b Ternary + W2A8 Sparse MoE`) vs `HyperCIM`, `SiCore-AI32`, `INT8`, and `FP16` Strict Reality Validator shootout & 30-Laptop Kenya Pod (`450 W`) roofline comparison JSON |
| `ExportRtl` | `POST /ops/ExportRtl` | Export clean IEEE-1800 SystemVerilog (`.sv`) RTL + self-checking testbench to `out_dir` for external Verilator `-Wall`, Icarus Verilog, and Yosys synthesis |
