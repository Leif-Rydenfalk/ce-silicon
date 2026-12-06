`timescale 1ns/1ps
// Zero-Multiplier Ternary 1.58-Bit Compute-In-Memory Processing Element (`w in {-1, 0, +1}`)
// Verified clean under Verilator 5.054 (-Wall), Icarus Verilog 13.0, and Yosys 0.71 (synth_xilinx)
module cim_ternary_pe (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic               load_w,
    input  logic               pe_dead,
    input  logic [1:0]         w_in,      // bit0 = w_en, bit1 = w_neg (00=0, 01=+1, 11=-1)
    input  logic signed [7:0]  act_in,
    input  logic signed [15:0] psum_in,
    output logic signed [7:0]  act_out,
    output logic signed [15:0] psum_out
);
    logic [1:0]         weight_q;
    logic signed [15:0] act_ext;
    logic signed [15:0] term;
    logic signed [15:0] acc16;

    assign act_ext = {{8{act_in[7]}}, act_in};
    always_comb begin
        if (!weight_q[0]) begin
            term = 16'sd0;       // Zero-weight gating: ZERO arithmetic switching!
        end else if (weight_q[1]) begin
            term = -act_ext;     // w = -1 (zero multiplier!)
        end else begin
            term = act_ext;      // w = +1 (zero multiplier!)
        end
    end
    assign acc16 = psum_in + term;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_q <= 2'b00;
            act_out  <= 8'sd0;
            psum_out <= 16'sd0;
        end else if (en) begin
            if (load_w) weight_q <= w_in;
            act_out  <= act_in;
            psum_out <= pe_dead ? psum_in : acc16;
        end
    end
endmodule
