`timescale 1ns/1ps
// SiCore-HyperCIM: 4x8 (32-PE = 64 ops/cyc) Zero-Multiplier Ternary Compute-In-Memory Array
module hyper_cim_4x8 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         en,
    input  logic         load_w,
    input  logic [1:0]   w_row_sel,
    input  logic [31:0]  pe_dead_mask,
    input  logic [15:0]  w_col_flat,      // 8 x 2-bit ternary weights
    input  logic [31:0]  act_west_flat,   // 4 x signed 8-bit activations
    output logic [127:0] psum_south_flat  // 8 x signed 16-bit accumulators
);
    logic signed [7:0]  act_wire  [0:35]; // 4 rows x 9 cols (index r*9 + c)
    logic signed [15:0] psum_wire [0:39]; // 5 rows x 8 cols (index r*8 + c)

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_row
            assign act_wire[r*9] = $signed(act_west_flat[r*8 +: 8]);
        end
        for (c = 0; c < 8; c = c + 1) begin : gen_col_init
            assign psum_wire[c] = 16'sd0;
        end
        for (r = 0; r < 4; r = r + 1) begin : gen_pe_r
            for (c = 0; c < 8; c = c + 1) begin : gen_pe_c
                cim_ternary_pe u_cim (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .en       (en),
                    .load_w   (load_w && (w_row_sel == r[1:0])),
                    .pe_dead  (pe_dead_mask[r*8 + c]),
                    .w_in     (w_col_flat[c*2 +: 2]),
                    .act_in   (act_wire[r*9 + c]),
                    .psum_in  (psum_wire[r*8 + c]),
                    .act_out  (act_wire[r*9 + c + 1]),
                    .psum_out (psum_wire[(r+1)*8 + c])
                );
            end
        end
        for (c = 0; c < 8; c = c + 1) begin : gen_out
            assign psum_south_flat[c*16 +: 16] = psum_wire[32 + c];
        end
    endgenerate
endmodule
