`timescale 1ns/1ps
// Zero-Multiplier Ternary 1.58-Bit Compute-In-Memory Processing Element (v2: single-adder 4+4 CSel + parallel +-1 upper byte)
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
    logic [1:0] weight_q;

    wire       active = weight_q[0] & ~pe_dead;
    wire       sub    = weight_q[1];
    wire [7:0] b_lo   = act_in ^ {8{sub}};
    wire       hi_neg = act_in[7] ^ sub;

    // 4+4 Carry-Select lower byte: psum_in[7:0] + b_lo + sub
    wire [4:0] lo0    = {1'b0, psum_in[3:0]} + {1'b0, b_lo[3:0]} + {4'b0, sub};
    wire [4:0] hi_c0  = {1'b0, psum_in[7:4]} + {1'b0, b_lo[7:4]};
    wire [4:0] hi_c1  = {1'b0, psum_in[7:4]} + {1'b0, b_lo[7:4]} + 5'd1;
    wire [3:0] sum_m  = lo0[4] ? hi_c1[3:0] : hi_c0[3:0];
    wire       cout7  = lo0[4] ? hi_c1[4]   : hi_c0[4];

    // Parallel upper-byte increment/decrement (exact: unchanged, +1, or -1)
    wire [7:0] up_p1  = psum_in[15:8] + 8'd1;
    wire [7:0] up_m1  = psum_in[15:8] - 8'd1;
    wire [7:0] sum_hi = (~hi_neg &  cout7) ? up_p1 :
                        ( hi_neg & ~cout7) ? up_m1 :
                                             psum_in[15:8];

    wire signed [15:0] next_psum = active ? $signed({sum_hi, sum_m, lo0[3:0]}) : psum_in;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight_q <= 2'b00;
            act_out  <= 8'sd0;
            psum_out <= 16'sd0;
        end else if (en) begin
            if (load_w) weight_q <= w_in;
            act_out  <= act_in;
            psum_out <= next_psum;
        end
    end
endmodule
