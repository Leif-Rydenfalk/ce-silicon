`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: 4x4 Fault-Tolerant W4A8 Weight-Stationary Systolic Array
// Uses packed vector ports for 100% compatibility with Yosys synth_xilinx, Verilator, and Vivado!
module systolic_4x4_w4a8 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        load_w,
    input  logic [1:0]  w_row_sel,
    input  logic [15:0] pe_dead_mask,
    input  logic        do_relu,
    input  logic [15:0] w_col_flat,      // 4 x signed 4-bit weights
    input  logic [31:0] act_west_flat,   // 4 x signed 8-bit activations
    output logic [63:0] psum_south_flat, // 4 x signed 16-bit partial sums
    output logic [31:0] quant_out_flat   // 4 x signed 8-bit quantized outputs
);
    logic signed [7:0]  act_wire  [0:19]; // 4 rows x 5 cols: index r*5 + c
    logic signed [15:0] psum_wire [0:19]; // 5 rows x 4 cols: index r*4 + c

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_row
            assign act_wire[r*5 + 0] = $signed(act_west_flat[r*8 +: 8]);
        end
        for (c = 0; c < 4; c = c + 1) begin : gen_col_init
            assign psum_wire[c] = 16'sd0;
        end
        for (r = 0; r < 4; r = r + 1) begin : gen_pe_r
            for (c = 0; c < 4; c = c + 1) begin : gen_pe_c
                w4a8_mac_pe u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .en       (en),
                    .load_w   (load_w && (w_row_sel == r[1:0])),
                    .pe_dead  (pe_dead_mask[r*4 + c]),
                    .w_in     ($signed(w_col_flat[c*4 +: 4])),
                    .act_in   (act_wire[r*5 + c]),
                    .psum_in  (psum_wire[r*4 + c]),
                    .act_out  (act_wire[r*5 + c + 1]),
                    .psum_out (psum_wire[(r+1)*4 + c])
                );
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : gen_rq
            logic signed [7:0] q_lane;
            assign psum_south_flat[c*16 +: 16] = psum_wire[16 + c];
            relu_quant_sat u_rq (
                .acc16   (psum_wire[16 + c]),
                .do_relu (do_relu),
                .out8    (q_lane)
            );
            assign quant_out_flat[c*8 +: 8] = q_lane;
        end
    endgenerate
endmodule
