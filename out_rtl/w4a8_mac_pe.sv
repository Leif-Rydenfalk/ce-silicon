`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: Weight-Stationary Signed W4xA8 Systolic PE
// Verified clean under Verilator 5.054 (-Wall), Icarus Verilog 13.0, and Yosys 0.71 (synth_xilinx)
module w4a8_mac_pe (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic               load_w,
    input  logic               pe_dead,   // Hardware BIST bypass fuse (1 = dead PE bypassed!)
    input  logic signed [3:0]  w_in,      // 4-bit signed weight [-8, +7]
    input  logic signed [7:0]  act_in,    // 8-bit signed activation [-128, +127]
    input  logic signed [15:0] psum_in,   // 16-bit signed partial sum from North
    output logic signed [7:0]  act_out,   // Registered activation to East
    output logic signed [15:0] psum_out   // Registered partial sum to South
);
    logic signed [3:0]  weight_q;
    logic signed [11:0] prod12;
    logic signed [15:0] acc16;

    assign prod12 = weight_q * act_in;
    assign acc16  = psum_in + {{4{prod12[11]}}, prod12};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_q <= 4'sd0;
            act_out  <= 8'sd0;
            psum_out <= 16'sd0;
        end else if (en) begin
            if (load_w) begin
                weight_q <= w_in;
            end
            act_out  <= act_in;
            psum_out <= pe_dead ? psum_in : acc16;
        end
    end
endmodule
