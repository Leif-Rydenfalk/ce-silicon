`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-XnorPop v2 (4x8 x 8-Wide XNOR-Popcount = 512 ops/cyc, 0 Multipliers!)
// Split-4 (pop-2) LUT + 3:2 CSA + 7-bit 3+4 CSel fused accumulation (zero bit-0 carry)
module sicore_xnorpop_4x8 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         load_w,
    input  logic [255:0] w_in_flat,
    input  logic [31:0]  act_west_flat,
    output logic [63:0]  psum_south_flat
);
    logic [7:0] w_reg   [0:31];
    logic [7:0] act_reg [0:31];
    logic [7:0] psm_reg [0:31];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : g_r
            for (c = 0; c < 8; c = c + 1) begin : g_c
                localparam int IDX = r * 8 + c;
                logic [7:0] a_in, xnor_v, p_next;

                if (c == 0) begin : g_a0
                    assign a_in = act_west_flat[r*8 +: 8];
                end else begin : g_ac
                    assign a_in = act_reg[r*8 + (c - 1)];
                end

                assign xnor_v = ~(w_reg[IDX] ^ a_in);

                // Exact 4-bit popcount-minus-2 in 3-bit signed: da, db in {-2,-1,0,+1,+2}
                logic p0a, g0a, p1a, g1a, p0b, g0b, p1b, g1b, da_neg, db_neg;
                logic [2:0] da, db;
                assign p0a    = xnor_v[0] ^ xnor_v[1];
                assign g0a    = xnor_v[0] & xnor_v[1];
                assign p1a    = xnor_v[2] ^ xnor_v[3];
                assign g1a    = xnor_v[2] & xnor_v[3];
                assign da_neg = ~((g0a | g1a) | (p0a & p1a));
                assign da     = {da_neg, da_neg | (g0a & g1a), p0a ^ p1a};

                assign p0b    = xnor_v[4] ^ xnor_v[5];
                assign g0b    = xnor_v[4] & xnor_v[5];
                assign p1b    = xnor_v[6] ^ xnor_v[7];
                assign g1b    = xnor_v[6] & xnor_v[7];
                assign db_neg = ~((g0b | g1b) | (p0b & p1b));
                assign db     = {db_neg, db_neg | (g0b & g1b), p0b ^ p1b};

                if (r == 0) begin : g_acc0
                    logic [3:0] s4;
                    assign s4     = {da[2], da} + {db[2], db};
                    assign p_next = {{3{s4[3]}}, s4, 1'b0};
                end else begin : g_accr
                    logic [7:0] p_in;
                    logic [6:0] da7, db7, csa_s, csa_c;
                    logic [3:0] lo3, hi4_c0, hi4_c1;
                    assign p_in   = psm_reg[(r - 1)*8 + c];
                    assign da7    = {{4{da[2]}}, da};
                    assign db7    = {{4{db[2]}}, db};
                    assign csa_s  = p_in[7:1] ^ da7 ^ db7;
                    assign csa_c  = {((p_in[6:1] & da7[5:0]) | (p_in[6:1] & db7[5:0]) | (da7[5:0] & db7[5:0])), 1'b0};
                    assign lo3    = {1'b0, csa_s[2:0]} + {1'b0, csa_c[2:0]};
                    assign hi4_c0 = csa_s[6:3] + csa_c[6:3];
                    assign hi4_c1 = csa_s[6:3] + csa_c[6:3] + 4'd1;
                    assign p_next = {(lo3[3] ? hi4_c1 : hi4_c0), lo3[2:0], p_in[0]};
                end

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 8'd0;
                        act_reg[IDX] <= 8'd0;
                        psm_reg[IDX] <= 8'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_in_flat[IDX*8 +: 8];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= p_next;
                    end
                end
            end
        end
        for (c = 0; c < 8; c = c + 1) begin : g_out
            assign psum_south_flat[c*8 +: 8] = psm_reg[24 + c];
        end
    endgenerate
endmodule
