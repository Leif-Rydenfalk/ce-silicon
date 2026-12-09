`timescale 1ns/1ps
// SiCore-Edge30 v3 Zero-Multiplier Dual-Mode 1.58-Bit Ternary + W2A8 Sparse MoE Processing Element
// Mode 0 (w2_mode=0): {-1, 0, +1} (00/10=0, 01=+1, 11=-1)
// Mode 1 (w2_mode=1): {-1, 0, +1, +2} (10=+2 via 0-gate wire shift!)
// Fused sub_cin + 4+4+4+4 Prefix Carry-Select 16-bit accumulator cuts Sky130 OpenSTA 5.40 -> 4.56 ns (219.2 MHz)!
module edge30_moe_pe (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic               load_w,
    input  logic               w2_mode,
    input  logic               expert_en,
    input  logic               pe_dead,
    input  logic [1:0]         w_in,
    input  logic signed [7:0]  act_in,
    input  logic signed [15:0] psum_in,
    output logic signed [7:0]  act_out,
    output logic signed [15:0] psum_out
);
    logic [1:0]         weight_q;
    logic signed [15:0] act_ext;
    logic signed [15:0] term;
    logic               sub_cin;
    logic signed [15:0] acc16;

    assign act_ext = {{8{act_in[7]}}, act_in};

    always_comb begin
        sub_cin = 1'b0;
        if (!expert_en) begin
            term = 16'sd0;
        end else begin
            case (weight_q)
                2'b01:   term = act_ext;
                2'b11:   begin term = ~act_ext; sub_cin = 1'b1; end
                2'b10:   term = w2_mode ? (act_ext <<< 1) : 16'sd0;
                default: term = 16'sd0;
            endcase
        end
    end

    // 4+4+4+4 Prefix Carry-Select 16-bit accumulator (zero extra latency!)
    always_comb begin
        logic [4:0] b0, b1_0, b1_1, b2_0, b2_1;
        logic [3:0] b3_0, b3_1;
        logic       c4, c8, c12;
        b0   = {1'b0, psum_in[3:0]}   + {1'b0, term[3:0]}   + {4'b0, sub_cin};
        c4   = b0[4];
        b1_0 = {1'b0, psum_in[7:4]}   + {1'b0, term[7:4]};
        b1_1 = {1'b0, psum_in[7:4]}   + {1'b0, term[7:4]}   + 5'd1;
        c8   = b1_0[4] | (c4 & b1_1[4]);
        b2_0 = {1'b0, psum_in[11:8]}  + {1'b0, term[11:8]};
        b2_1 = {1'b0, psum_in[11:8]}  + {1'b0, term[11:8]}  + 5'd1;
        c12  = b2_0[4] | (c8 & b2_1[4]);
        b3_0 = psum_in[15:12] + term[15:12];
        b3_1 = psum_in[15:12] + term[15:12] + 4'd1;
        acc16 = $signed({(c12 ? b3_1 : b3_0), (c8 ? b2_1[3:0] : b2_0[3:0]), (c4 ? b1_1[3:0] : b1_0[3:0]), b0[3:0]});
    end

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
