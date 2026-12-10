// Pure-RTL Zero-Multiplier Early/Prompt/Late 8-Chip BPSK Gold-Code PRN Correlator + DLL (v2)
// Zero-latency algebraic identities:
//   1) dot8(a, p) = sum_i (a_i ^ {11{p[i]}}) + popcount(p)  (eliminates 24x 11-bit negators!)
//   2) 9->2 Wallace 3:2 CSA tree + parallel 3+4+4 CSel for +dot & -dot (= ~S + ~C + 2)
//      (eliminates serial abs11 carry chain!)
//   3) 4+5 CSel DLL subtractor + 2+2+2+2 parallel-prefix lock comparator (0 iverilog sorry: lines)
module prn_correlator8 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic signed  [7:0] rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7,
    input  logic         [7:0] prn_p, prn_e, prn_l,
    input  logic         [7:0] lock_thr,
    output logic signed [10:0] corr_p_q,
    output logic signed  [8:0] dll_err_q,
    output logic               lock_det_q
);
    // 11-bit 3+4+4 Carry-Select adder (a + b + cin)
    function automatic [10:0] csel11(input [10:0] a, input [10:0] b, input logic cin);
        logic [3:0] lo;
        logic [4:0] m0, m1, mid;
        logic [3:0] h0, h1;
        begin
            lo  = {1'b0, a[2:0]} + {1'b0, b[2:0]} + {3'd0, cin};
            m0  = {1'b0, a[6:3]} + {1'b0, b[6:3]};
            m1  = {1'b0, a[6:3]} + {1'b0, b[6:3]} + 5'd1;
            mid = lo[3] ? m1 : m0;
            h0  = a[10:7] + b[10:7];
            h1  = a[10:7] + b[10:7] + 4'd1;
            csel11 = {mid[4] ? h1 : h0, mid[3:0], lo[2:0]};
        end
    endfunction

    // 9->2 Wallace CSA tree + parallel +dot & |dot|_sat8 (returns {dot[10:0], abs_sat8[7:0]})
    function automatic [18:0] dot8_and_abs_sat8(
        input logic signed [7:0] a0, a1, a2, a3, a4, a5, a6, a7,
        input logic        [7:0] p
    );
        logic [10:0] x0, x1, x2, x3, x4, x5, x6, x7, xp;
        logic [3:0]  pop;
        logic [10:0] s0, s1, s2, s3, s4, s5, sf, nsf, ncf, sn, cn;
        /* verilator lint_off UNUSEDSIGNAL */
        logic [10:0] k0, k1, k2, k3, k4, k5, kf, kn;
        logic [10:0] dp, dn;
        /* verilator lint_on UNUSEDSIGNAL */
        logic [10:0] c0, c1, c2, c3, c4, c5, cf;
        logic [7:0]  ep, en_v, ab8;
        begin
            x0 = {{3{a0[7]}}, a0} ^ {11{p[0]}};
            x1 = {{3{a1[7]}}, a1} ^ {11{p[1]}};
            x2 = {{3{a2[7]}}, a2} ^ {11{p[2]}};
            x3 = {{3{a3[7]}}, a3} ^ {11{p[3]}};
            x4 = {{3{a4[7]}}, a4} ^ {11{p[4]}};
            x5 = {{3{a5[7]}}, a5} ^ {11{p[5]}};
            x6 = {{3{a6[7]}}, a6} ^ {11{p[6]}};
            x7 = {{3{a7[7]}}, a7} ^ {11{p[7]}};
            pop = ({3'd0, p[0]} + {3'd0, p[1]}) + ({3'd0, p[2]} + {3'd0, p[3]})
                + ({3'd0, p[4]} + {3'd0, p[5]}) + ({3'd0, p[6]} + {3'd0, p[7]});
            xp  = {7'd0, pop};

            // L1: 9 -> 6
            s0 = x0 ^ x1 ^ x2; k0 = (x0 & x1) | (x1 & x2) | (x0 & x2); c0 = {k0[9:0], 1'b0};
            s1 = x3 ^ x4 ^ x5; k1 = (x3 & x4) | (x4 & x5) | (x3 & x5); c1 = {k1[9:0], 1'b0};
            s2 = x6 ^ x7 ^ xp; k2 = (x6 & x7) | (x7 & xp) | (x6 & xp); c2 = {k2[9:0], 1'b0};
            // L2: 6 -> 4
            s3 = s0 ^ c0 ^ s1; k3 = (s0 & c0) | (c0 & s1) | (s0 & s1); c3 = {k3[9:0], 1'b0};
            s4 = c1 ^ s2 ^ c2; k4 = (c1 & s2) | (s2 & c2) | (c1 & c2); c4 = {k4[9:0], 1'b0};
            // L3: 4 -> 3
            s5 = s3 ^ c3 ^ s4; k5 = (s3 & c3) | (c3 & s4) | (s3 & s4); c5 = {k5[9:0], 1'b0};
            // L4: 3 -> 2
            sf = s5 ^ c5 ^ c4; kf = (s5 & c5) | (c5 & c4) | (s5 & c4); cf = {kf[9:0], 1'b0};

            // Parallel +dot and -dot (= ~sf + ~cf + 2 via exact 1-gate CSA absorption of +2!)
            dp  = csel11(sf, cf, 1'b0);
            nsf = ~sf;
            ncf = ~cf;
            sn  = nsf ^ ncf ^ 11'd2;
            kn  = (nsf & ncf) | (ncf & 11'd2) | (nsf & 11'd2);
            cn  = {kn[9:0], 1'b0};
            dn  = csel11(sn, cn, 1'b0);
            ep   = (|dp[10:8]) ? 8'hFF : dp[7:0];
            en_v = (|dn[10:8]) ? 8'hFF : dn[7:0];
            ab8  = dp[10] ? en_v : ep;
            dot8_and_abs_sat8 = {dp, ab8};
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

    wire [18:0] res_p = dot8_and_abs_sat8(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, prn_p);
    /* verilator lint_off UNUSEDSIGNAL */
    wire [18:0] res_e = dot8_and_abs_sat8(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, prn_e);
    wire [18:0] res_l = dot8_and_abs_sat8(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, prn_l);
    /* verilator lint_on UNUSEDSIGNAL */

    wire signed [10:0] cp_c = res_p[18:8];
    wire         [7:0] ap_c = res_p[7:0];
    wire         [7:0] ae_c = res_e[7:0];
    wire         [7:0] al_c = res_l[7:0];

    // 4+5 Carry-Select DLL subtractor ({0, ae_c} - {0, al_c})
    wire [4:0] dll_lo  = {1'b0, ae_c[3:0]} + {1'b0, ~al_c[3:0]} + 5'd1;
    wire [4:0] dll_hi0 = {1'b0, ae_c[7:4]} + {1'b1, ~al_c[7:4]};
    wire [4:0] dll_hi1 = {1'b0, ae_c[7:4]} + {1'b1, ~al_c[7:4]} + 5'd1;
    wire signed [8:0] dll_c = {dll_lo[4] ? dll_hi1 : dll_hi0, dll_lo[3:0]};

    wire lock_c = uge8(ap_c, lock_thr);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            corr_p_q   <= 11'sd0;
            dll_err_q  <= 9'sd0;
            lock_det_q <= 1'b0;
        end else if (en) begin
            corr_p_q   <= cp_c;
            dll_err_q  <= dll_c;
            lock_det_q <= lock_c;
        end
    end
endmodule
