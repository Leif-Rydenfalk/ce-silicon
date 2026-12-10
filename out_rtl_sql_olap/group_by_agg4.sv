// Pure-RTL Zero-Multiplier 4-Lane Masked SQL SUM/MAX/COUNT Streaming Aggregator v2
// 4:2 CSA + 3+3+4 Prefix CSel SUM + 1-level 6-pair parallel MAX4 + 2-level LUT popcount!
module group_by_agg4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] v0, v1, v2, v3,
    input  logic [3:0] mask,
    output logic [9:0] sum_q,
    output logic [7:0] max_q,
    output logic [2:0] cnt_q
);
    wire [7:0] g0 = mask[0] ? v0 : 8'd0;
    wire [7:0] g1 = mask[1] ? v1 : 8'd0;
    wire [7:0] g2 = mask[2] ? v2 : 8'd0;
    wire [7:0] g3 = mask[3] ? v3 : 8'd0;

    // 4:2 CSA + 3+3+4 Prefix CSel for sum10 = g0 + g1 + g2 + g3
    wire [9:0] a  = {2'd0, g0};
    wire [9:0] b  = {2'd0, g1};
    wire [9:0] c  = {2'd0, g2};
    wire [9:0] d  = {2'd0, g3};
    wire [9:0] s1 = a ^ b ^ c;
    wire [9:0] c1 = {((a[8:0] & b[8:0]) | (a[8:0] & c[8:0]) | (b[8:0] & c[8:0])), 1'b0};
    wire [9:0] s2 = s1 ^ c1 ^ d;
    wire [9:0] c2 = {((s1[8:0] & c1[8:0]) | (s1[8:0] & d[8:0]) | (c1[8:0] & d[8:0])), 1'b0};

    wire [3:0] p_lo = {1'b0, s2[2:0]} + {1'b0, c2[2:0]};
    wire [3:0] p_m0 = {1'b0, s2[5:3]} + {1'b0, c2[5:3]};
    wire [3:0] p_m1 = {1'b0, s2[5:3]} + {1'b0, c2[5:3]} + 4'd1;
    wire [3:0] p_h0 = s2[9:6] + c2[9:6];
    wire [3:0] p_h1 = s2[9:6] + c2[9:6] + 4'd1;
    wire       p_c6 = p_lo[3] ? p_m1[3] : p_m0[3];
    wire [9:0] sum_c = {(p_c6 ? p_h1 : p_h0), (p_lo[3] ? p_m1[2:0] : p_m0[2:0]), p_lo[2:0]};

    // 1-level 6-pair parallel MAX4
    wire ge01 = (g0 >= g1); wire ge02 = (g0 >= g2); wire ge03 = (g0 >= g3);
    wire ge12 = (g1 >= g2); wire ge13 = (g1 >= g3); wire ge23 = (g2 >= g3);
    wire w0 =  ge01 &  ge02 &  ge03;
    wire w1 = ~ge01 &  ge12 &  ge13;
    wire w2 = ~ge02 & ~ge12 &  ge23;
    wire w3 = ~ge03 & ~ge13 & ~ge23;
    wire [7:0] mx_c = ({8{w0}} & g0) | ({8{w1}} & g1) | ({8{w2}} & g2) | ({8{w3}} & g3);

    // 2-level 4-bit LUT popcount
    wire p0 = mask[0] ^ mask[1]; wire q0 = mask[0] & mask[1];
    wire p1 = mask[2] ^ mask[3]; wire q1 = mask[2] & mask[3];
    wire [2:0] cnt_c = {q0 & q1, (q0 ^ q1) | (p0 & p1), p0 ^ p1};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sum_q <= 10'd0;
            max_q <= 8'd0;
            cnt_q <= 3'd0;
        end else if (en) begin
            sum_q <= sum_c;
            max_q <= mx_c;
            cnt_q <= cnt_c;
        end
    end
endmodule
