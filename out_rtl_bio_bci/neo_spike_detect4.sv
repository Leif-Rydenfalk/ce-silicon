// Pure-RTL Zero-Multiplier 4-Channel L1-NEO Spike Detector (v3)
// Exact zero-latency state-retimed algebraic invariant:
//   k_q[c] === 2*p1[c] - p2[c] (exact from reset=0: on en, k_q <= 2*ch - p1, p1 <= ch)
//   => lap = k_q - ch (2-operand sub, eliminates 3-operand CSA & p2_0..3 registers!)
//   + Parallel 3+3+4 CSel for (k_q - ch) & (ch - k_q) (eliminates serial abs carry chain)
//   + 2+2+2+2 parallel-prefix uge8 comparators + 1-level max4 + LUT popcount
module neo_spike_detect4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] ch0, ch1, ch2, ch3,
    input  logic        [7:0] spike_thr,
    output logic        [3:0] spike_mask_q,
    output logic        [2:0] spike_cnt_q,
    output logic        [7:0] peak_neo_q
);
    logic signed [7:0] p1_0, p1_1, p1_2, p1_3;
    logic signed [9:0] k_0,  k_1,  k_2,  k_3;
    logic        [3:0] refrac_q;

    // 10-bit 3+3+4 Carry-Select adder (a + b + 1)
    function automatic [9:0] csel10_inc(input [9:0] a, input [9:0] b);
        logic [3:0] lo;
        logic [3:0] m0, m1, mid;
        logic [3:0] h0, h1;
        begin
            lo  = {1'b0, a[2:0]} + {1'b0, b[2:0]} + 4'd1;
            m0  = {1'b0, a[5:3]} + {1'b0, b[5:3]};
            m1  = {1'b0, a[5:3]} + {1'b0, b[5:3]} + 4'd1;
            mid = lo[3] ? m1 : m0;
            h0  = a[9:6] + b[9:6];
            h1  = a[9:6] + b[9:6] + 4'd1;
            csel10_inc = {mid[3] ? h1 : h0, mid[2:0], lo[2:0]};
        end
    endfunction

    // Parallel |k_q - ch| saturated to 8 bits (note |lap| <= 510 => ab[9] === 0 always)
    function automatic [7:0] neo_abs_sat8(
        input logic signed [9:0] k,
        input logic signed [7:0] ch
    );
        logic [9:0] ch10, lp;
        /* verilator lint_off UNUSEDSIGNAL */
        logic [9:0] ln;
        /* verilator lint_on UNUSEDSIGNAL */
        logic [7:0] ep, en_v;
        begin
            ch10 = {{2{ch[7]}}, ch};
            lp   = csel10_inc(k, ~ch10);     // k - ch
            ln   = csel10_inc(ch10, ~k);     // ch - k
            ep   = lp[8] ? 8'hFF : lp[7:0];
            en_v = ln[8] ? 8'hFF : ln[7:0];
            neo_abs_sat8 = lp[9] ? en_v : ep;
        end
    endfunction

    // 2+2+2+2 parallel-prefix unsigned >= comparator (zero ripple-carry!)
    function automatic logic uge8(input [7:0] a, input [7:0] b);
        logic g3, e3, g2, e2, g1, e1, ge0;
        logic g32, e32, ge10;
        begin
            g3  = (a[7] & ~b[7]) | (~(a[7] ^ b[7]) & a[6] & ~b[6]);
            e3  = ~(a[7] ^ b[7]) & ~(a[6] ^ b[6]);
            g2  = (a[5] & ~b[5]) | (~(a[5] ^ b[5]) & a[4] & ~b[4]);
            e2  = ~(a[5] ^ b[5]) & ~(a[4] ^ b[4]);
            g1  = (a[3] & ~b[3]) | (~(a[3] ^ b[3]) & a[2] & ~b[2]);
            e1  = ~(a[3] ^ b[3]) & ~(a[2] ^ b[2]);
            ge0 = (a[1] & ~b[1]) | (~(a[1] ^ b[1]) & (a[0] | ~b[0]));

            g32  = g3 | (e3 & g2);
            e32  = e3 & e2;
            ge10 = g1 | (e1 & ge0);
            uge8 = g32 | (e32 & ge10);
        end
    endfunction

    // Next-cycle precomputed k_next = 2*ch - p1 (runs completely in parallel!)
    wire signed [9:0] kn_0 = {ch0[7], ch0, 1'b0} - {{2{p1_0[7]}}, p1_0};
    wire signed [9:0] kn_1 = {ch1[7], ch1, 1'b0} - {{2{p1_1[7]}}, p1_1};
    wire signed [9:0] kn_2 = {ch2[7], ch2, 1'b0} - {{2{p1_2[7]}}, p1_2};
    wire signed [9:0] kn_3 = {ch3[7], ch3, 1'b0} - {{2{p1_3[7]}}, p1_3};

    wire [7:0] e0 = neo_abs_sat8(k_0, ch0);
    wire [7:0] e1 = neo_abs_sat8(k_1, ch1);
    wire [7:0] e2 = neo_abs_sat8(k_2, ch2);
    wire [7:0] e3 = neo_abs_sat8(k_3, ch3);

    wire [3:0] fire_c = {
        uge8(e3, spike_thr) & (~refrac_q[3]),
        uge8(e2, spike_thr) & (~refrac_q[2]),
        uge8(e1, spike_thr) & (~refrac_q[1]),
        uge8(e0, spike_thr) & (~refrac_q[0])
    };

    // Direct 4-input popcount
    wire p01_s = fire_c[0] ^ fire_c[1];
    wire p01_c = fire_c[0] & fire_c[1];
    wire p23_s = fire_c[2] ^ fire_c[3];
    wire p23_c = fire_c[2] & fire_c[3];
    wire [2:0] cnt_c = {
        (p01_c & p23_c),
        (p01_c ^ p23_c) ^ (p01_s & p23_s),
        (p01_s ^ p23_s)
    };

    // 1-level 6-pair parallel max4 with 2+2+2+2 prefix comparators + strictly one-hot AOI mux!
    wire g01 = uge8(e0, e1);
    wire g02 = uge8(e0, e2);
    wire g03 = uge8(e0, e3);
    wire g12 = uge8(e1, e2);
    wire g13 = uge8(e1, e3);
    wire g23 = uge8(e2, e3);

    wire w0 =   g01  &   g02  &   g03;
    wire w1 = (~g01) &   g12  &   g13;
    wire w2 = (~g02) & (~g12) &   g23;
    wire w3 = (~g03) & (~g13) & (~g23);
    wire [7:0] pk_c = ({8{w0}} & e0) | ({8{w1}} & e1) | ({8{w2}} & e2) | ({8{w3}} & e3);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p1_0 <= 8'sd0; p1_1 <= 8'sd0; p1_2 <= 8'sd0; p1_3 <= 8'sd0;
            k_0  <= 10'sd0; k_1 <= 10'sd0; k_2 <= 10'sd0; k_3 <= 10'sd0;
            refrac_q     <= 4'd0;
            spike_mask_q <= 4'd0;
            spike_cnt_q  <= 3'd0;
            peak_neo_q   <= 8'd0;
        end else if (en) begin
            p1_0 <= ch0;  p1_1 <= ch1;  p1_2 <= ch2;  p1_3 <= ch3;
            k_0  <= kn_0; k_1  <= kn_1; k_2  <= kn_2; k_3  <= kn_3;
            refrac_q     <= fire_c;
            spike_mask_q <= fire_c;
            spike_cnt_q  <= cnt_c;
            peak_neo_q   <= pk_c;
        end
    end
endmodule
