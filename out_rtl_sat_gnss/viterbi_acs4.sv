// Pure-RTL Zero-Multiplier 4-State Rate-1/2 K=3 (G0=7, G1=5) Soft-Decision Viterbi ACS (v3)
// Zero-latency algebraic identities:
//   1) Fused 3:2 CSA + 4+4 Carry-Select for sat_add8(pm, a4 + b4) — eliminates serial 5-bit bm adders!
//   2) 2+2+2+2 parallel-prefix comparators for ACS & 1-level 6-pair parallel argmin4 (best_state)
//   3) Continuous assign (0 iverilog sorry: lines)
module viterbi_acs4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic       init_en,
    input  logic [3:0] rx0, rx1,
    output logic [7:0] pm0_q, pm1_q, pm2_q, pm3_q,
    output logic [3:0] surv_q,
    output logic [1:0] best_state_q
);
    // Fused 3-operand saturating add: sat8(pm + a4 + b4) via 3:2 CSA + 4+4 Carry-Select!
    function automatic [7:0] sat_add8_3(input [7:0] pm, input [3:0] a4, input [3:0] b4);
        logic [3:0] s_lo, c_lo;
        logic [4:0] lo, hi0, hi1, hi;
        begin
            // 4-bit 3:2 CSA on low nibble (pm[3:0], a4, b4)
            s_lo = pm[3:0] ^ a4 ^ b4;
            c_lo = (pm[3:0] & a4) | (a4 & b4) | (pm[3:0] & b4);
            // Low 4-bit sum: s_lo + {c_lo[2:0], 1'b0} (note c_lo[3] carries directly to bit 4!)
            lo   = {1'b0, s_lo} + {1'b0, c_lo[2:0], 1'b0};
            // High nibble: pm[7:4] + c_lo[3] + lo[4]
            hi0  = {1'b0, pm[7:4]} + {4'd0, c_lo[3]};
            hi1  = {1'b0, pm[7:4]} + {4'd0, c_lo[3]} + 5'd1;
            hi   = lo[4] ? hi1 : hi0;
            sat_add8_3 = hi[4] ? 8'hFF : {hi[3:0], lo[3:0]};
        end
    endfunction

    // 2+2+2+2 parallel-prefix unsigned <= comparator (a <= b  <=>  b >= a)
    function automatic logic ule8(input [7:0] a, input [7:0] b);
        logic g3, e3, g2, e2, g1, e1, ge0;
        logic g32, e32, ge10;
        begin
            g3  = (b[7] & ~a[7]) | (~(b[7] ^ a[7]) & b[6] & ~a[6]);
            e3  = ~(b[7] ^ a[7]) & ~(b[6] ^ a[6]);
            g2  = (b[5] & ~a[5]) | (~(b[5] ^ a[5]) & b[4] & ~a[4]);
            e2  = ~(b[5] ^ a[5]) & ~(b[4] ^ a[4]);
            g1  = (b[3] & ~a[3]) | (~(b[3] ^ a[3]) & b[2] & ~a[2]);
            e1  = ~(b[3] ^ a[3]) & ~(b[2] ^ a[2]);
            ge0 = (b[1] & ~a[1]) | (~(b[1] ^ a[1]) & (b[0] | ~a[0]));
            g32  = g3 | (e3 & g2);
            e32  = e3 & e2;
            ge10 = g1 | (e1 & ge0);
            ule8 = g32 | (e32 & ge10);
        end
    endfunction

    wire [3:0] nrx0 = ~rx0;
    wire [3:0] nrx1 = ~rx1;

    wire [7:0] c0_0 = sat_add8_3(pm0_q,  rx0,  rx1);
    wire [7:0] c0_1 = sat_add8_3(pm1_q, nrx0, nrx1);
    wire       s0   = ~ule8(c0_0, c0_1);  // c0_1 < c0_0
    wire [7:0] m0   = s0 ? c0_1 : c0_0;

    wire [7:0] c1_0 = sat_add8_3(pm2_q, nrx0,  rx1);
    wire [7:0] c1_1 = sat_add8_3(pm3_q,  rx0, nrx1);
    wire       s1   = ~ule8(c1_0, c1_1);
    wire [7:0] m1   = s1 ? c1_1 : c1_0;

    wire [7:0] c2_0 = sat_add8_3(pm0_q, nrx0, nrx1);
    wire [7:0] c2_1 = sat_add8_3(pm1_q,  rx0,  rx1);
    wire       s2   = ~ule8(c2_0, c2_1);
    wire [7:0] m2   = s2 ? c2_1 : c2_0;

    wire [7:0] c3_0 = sat_add8_3(pm2_q,  rx0, nrx1);
    wire [7:0] c3_1 = sat_add8_3(pm3_q, nrx0,  rx1);
    wire       s3   = ~ule8(c3_0, c3_1);
    wire [7:0] m3   = s3 ? c3_1 : c3_0;

    wire [3:0] surv_c = {s3, s2, s1, s0};

    // 1-level 6-pair parallel argmin4 (strictly smallest-index tie-breaking matching v1!)
    wire l01 = ule8(m0, m1);
    wire l02 = ule8(m0, m2);
    wire l03 = ule8(m0, m3);
    wire l12 = ule8(m1, m2);
    wire l13 = ule8(m1, m3);
    wire l23 = ule8(m2, m3);

    wire b0 =   l01  &   l02  & l03;
    wire b1 = (~l01) &   l12  & l13;
    wire b2 = (~l02) & (~l12) & l23;
    wire [1:0] best_c = {~(b0 | b1), b1 | (~(b0 | b1 | b2))};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pm0_q <= 8'd0; pm1_q <= 8'd0; pm2_q <= 8'd0; pm3_q <= 8'd0;
            surv_q <= 4'd0; best_state_q <= 2'd0;
        end else if (en) begin
            if (init_en) begin
                pm0_q <= 8'd0; pm1_q <= 8'd64; pm2_q <= 8'd64; pm3_q <= 8'd64;
            end else begin
                pm0_q <= m0; pm1_q <= m1; pm2_q <= m2; pm3_q <= m3;
            end
            surv_q       <= surv_c;
            best_state_q <= best_c;
        end
    end
endmodule
