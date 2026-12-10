// Pure-RTL Zero-Multiplier Sign-Data Costas Carrier PLL + 2nd-Order PI Loop Filter + 12-bit NCO (v2)
// Zero-latency algebraic identities:
//   1) Parallel +/-q_val + speculative freq_q + perr[8:3] (zero 11-bit sat10 comparators!)
//   2) Parallel (phase_q + perr[8:1]) + 4+4+4 CSel merge with f_next
//   3) Parallel |i_val| / |q_val| + 2+2+2+2 prefix carrier_lock comparator (0 iverilog sorry: lines)
module costas_discrim8 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] i_val,
    input  logic signed [7:0] q_val,
    output logic signed [8:0] phase_err_q,
    output logic signed [9:0] freq_q,
    output logic       [11:0] phase_q,
    output logic              carrier_lock_q,
    output logic              data_bit_q
);
    // 12-bit 4+4+4 Carry-Select adder
    function automatic [11:0] csel12(input [11:0] a, input [11:0] b);
        logic [4:0] lo, m0, m1, mid;
        logic [3:0] h0, h1;
        begin
            lo  = {1'b0, a[3:0]} + {1'b0, b[3:0]};
            m0  = {1'b0, a[7:4]} + {1'b0, b[7:4]};
            m1  = {1'b0, a[7:4]} + {1'b0, b[7:4]} + 5'd1;
            mid = lo[4] ? m1 : m0;
            h0  = a[11:8] + b[11:8];
            h1  = a[11:8] + b[11:8] + 4'd1;
            csel12 = {mid[4] ? h1 : h0, mid[3:0], lo[3:0]};
        end
    endfunction

    // 2+2+2+2 parallel-prefix unsigned >= comparator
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

    // Parallel perr = +/- q_val (4+5 CSel negation)
    wire [4:0] nq_lo  = {1'b0, ~q_val[3:0]} + 5'd1;
    wire [4:0] nq_hi0 = {~q_val[7], ~q_val[7:4]};
    wire [4:0] nq_hi1 = {~q_val[7], ~q_val[7:4]} + 5'd1;
    wire signed [8:0] perr_neg = {nq_lo[4] ? nq_hi1 : nq_hi0, nq_lo[3:0]};
    wire signed [8:0] perr_pos = {q_val[7], q_val};
    wire signed [8:0] perr_c   = i_val[7] ? perr_neg : perr_pos;

    // 11-bit f_raw = freq_q + perr_c[8:3] via 4+4+3 CSel + 2-gate sat10 (no comparators!)
    wire [10:0] f_a = {freq_q[9], freq_q};
    wire [10:0] f_b = {{5{perr_c[8]}}, perr_c[8:3]};
    wire [4:0]  f_lo  = {1'b0, f_a[3:0]} + {1'b0, f_b[3:0]};
    wire [4:0]  f_m0  = {1'b0, f_a[7:4]} + {1'b0, f_b[7:4]};
    wire [4:0]  f_m1  = {1'b0, f_a[7:4]} + {1'b0, f_b[7:4]} + 5'd1;
    wire [4:0]  f_mid = f_lo[4] ? f_m1 : f_m0;
    wire [2:0]  f_h0  = f_a[10:8] + f_b[10:8];
    wire [2:0]  f_h1  = f_a[10:8] + f_b[10:8] + 3'd1;
    wire [10:0] f_raw = {f_mid[4] ? f_h1 : f_h0, f_mid[3:0], f_lo[3:0]};

    wire f_ov_pos = (~f_raw[10]) &  f_raw[9];
    wire f_ov_neg =   f_raw[10]  & (~f_raw[9]);
    wire signed [9:0] f_next = f_ov_pos ? 10'sd511 : (f_ov_neg ? -10'sd512 : f_raw[9:0]);

    // Precompute phase_q + perr_c[8:1] in parallel with f_next, then 4+4+4 CSel merge!
    wire [11:0] p_pre  = csel12(phase_q, {{4{perr_c[8]}}, perr_c[8:1]});
    wire [11:0] p_next = csel12(p_pre, {{2{f_next[9]}}, f_next});

    // Parallel |i_val| >= |q_val|
    wire [7:0] ai = i_val[7] ? (-i_val) : i_val;
    wire [7:0] aq = q_val[7] ? perr_neg[7:0] : q_val;
    wire       lock_c = uge8(ai, aq);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            phase_err_q    <= 9'sd0;
            freq_q         <= 10'sd0;
            phase_q        <= 12'd0;
            carrier_lock_q <= 1'b0;
            data_bit_q     <= 1'b0;
        end else if (en) begin
            phase_err_q    <= perr_c;
            freq_q         <= f_next;
            phase_q        <= p_next;
            carrier_lock_q <= lock_c;
            data_bit_q     <= ~i_val[7];
        end
    end
endmodule
