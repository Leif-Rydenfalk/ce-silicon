// Pure-RTL Zero-Multiplier 4-Lane Bijective Signed Delta + ZigZag Varint Encoder v2
// 4+4 CSel delta + parallel cur==prev zero_mask + speculative small-varint + 2-level LUT popcount!
module varint_delta_encode4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] x0, x1, x2, x3,
    input  logic [7:0] prev0,
    output logic [7:0] zz0_q, zz1_q, zz2_q, zz3_q,
    output logic [3:0] zero_mask_q,
    output logic [2:0] small_cnt_q
);
    wire [7:0] cur_v  [0:3];
    wire [7:0] prev_v [0:3];
    wire [7:0] zz_v   [0:3];
    wire [3:0] zm_c;
    wire [3:0] sm_v;

    assign cur_v[0]  = x0;    assign prev_v[0] = prev0;
    assign cur_v[1]  = x1;    assign prev_v[1] = x0;
    assign cur_v[2]  = x2;    assign prev_v[2] = x1;
    assign cur_v[3]  = x3;    assign prev_v[3] = x2;

    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : g_lane
            wire [7:0] pinv  = ~prev_v[k];
            wire [4:0] d_lo  = {1'b0, cur_v[k][3:0]} + {1'b0, pinv[3:0]} + 5'd1;
            wire [3:0] d_hi0 = cur_v[k][7:4] + pinv[7:4];
            wire [3:0] d_hi1 = cur_v[k][7:4] + pinv[7:4] + 4'd1;
            wire [3:0] d_hi  = d_lo[4] ? d_hi1 : d_hi0;
            wire [7:0] d8    = {d_hi, d_lo[3:0]};

            assign zz_v[k] = {d8[6:0], 1'b0} ^ {8{d8[7]}};
            // Parallel equality check (zero dependency on subtractor!)
            assign zm_c[k] = (cur_v[k] == prev_v[k]);
            // Speculative small check (zz[7:4]==0 iff d[7:3]==5'b00000 or 5'b11111)
            wire sm0 = (~(|d_hi0) & ~d_lo[3]) | ((&d_hi0) & d_lo[3]);
            wire sm1 = (~(|d_hi1) & ~d_lo[3]) | ((&d_hi1) & d_lo[3]);
            assign sm_v[k] = d_lo[4] ? sm1 : sm0;
        end
    endgenerate

    // Exact 2-level 4-bit popcount for small_cnt
    wire p0 = sm_v[0] ^ sm_v[1];
    wire g0 = sm_v[0] & sm_v[1];
    wire p1 = sm_v[2] ^ sm_v[3];
    wire g1 = sm_v[2] & sm_v[3];
    wire [2:0] sc_c = {g0 & g1, (g0 ^ g1) | (p0 & p1), p0 ^ p1};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            zz0_q <= 8'd0; zz1_q <= 8'd0; zz2_q <= 8'd0; zz3_q <= 8'd0;
            zero_mask_q <= 4'd0;
            small_cnt_q <= 3'd0;
        end else if (en) begin
            zz0_q <= zz_v[0]; zz1_q <= zz_v[1]; zz2_q <= zz_v[2]; zz3_q <= zz_v[3];
            zero_mask_q <= zm_c;
            small_cnt_q <= sc_c;
        end
    end
endmodule
