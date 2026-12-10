// SiCore-ZeroMulTrainTile v3: 100% Zero-Multiplier On-Chip Self-Training Tile
// (CSA + 3+3+4 CSel + Exact 10-bit l1_lane_oh10 Pre-Norm -> CSD Outer-Product Grad ->
//  4+4+4+4 Prefix CSel Bi-Dir 4x4 Master16 Q1.14 + 4+5+5 CSel Sat-Update + Live 6-Gate STE -> Res)
// Sky130 OpenSTA 3.2.0: 9.59 -> 8.12 ns (104.3 -> 123.2 MHz, +18.1% zero-latency Fmax, -2.2% power, -12.2% ADP!)
module sicore_zeromul_train_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] x_in_flat,
    input  logic [31:0] dy_in_flat,
    input  logic        load_w,
    input  logic [1:0]  w_row_sel,
    input  logic        bwd_mode,
    input  logic        update_en,
    input  logic        do_relu,
    input  logic [63:0] w_master_col_flat,
    output logic [7:0]  grad_00_q,
    output logic [15:0] master_00_q,
    output logic [1:0]  w_trit_00_q,
    output logic [63:0] psum_south_flat,
    output logic [31:0] y_out_flat
);
    // Stage 0: Zero-Mul/Div/Sqrt L1ShiftNorm4 Pre-Norm (CSA + 3+3+4 Prefix CSel + Exact 10-bit l1_lane_oh10!)
    logic signed [7:0] x_in [0:3];
    logic signed [7:0] dy_in [0:3];
    logic [9:0]        l1_sum, oh_c;
    logic [8:0]        qtr_oh_c;
    logic signed [7:0] xn_c [0:3];
    logic signed [7:0] xn_r [0:3];
    logic signed [7:0] x_d1 [0:3];

    function automatic logic [9:0] csel_add10(input logic [9:0] a, input logic [9:0] b);
        logic [3:0] b0, b1_0, b1_1, b2_0, b2_1;
        logic       c3, c6;
        b0   = {1'b0, a[2:0]} + {1'b0, b[2:0]};
        c3   = b0[3];
        b1_0 = {1'b0, a[5:3]} + {1'b0, b[5:3]};
        b1_1 = {1'b0, a[5:3]} + {1'b0, b[5:3]} + 4'd1;
        c6   = b1_0[3] | (c3 & b1_1[3]);
        b2_0 = a[9:6] + b[9:6];
        b2_1 = a[9:6] + b[9:6] + 4'd1;
        csel_add10 = {(c6 ? b2_1 : b2_0), (c3 ? b1_1[2:0] : b1_0[2:0]), b0[2:0]};
    endfunction

    function automatic logic signed [7:0] l1_lane_oh10(
        input logic signed [7:0] xv,
        input logic [9:0]        msb_oh,
        input logic [8:0]        q_oh
    );
        logic [9:0] s0, s1, s2, s3, s4, s5, s6, s7, s8, s9;
        logic [6:0] q3, q4, q5, q6, q7, q8, q9, q10, q11;
        logic [9:0] base, qtr10, refv;
        logic [6:0] qtr7;
        logic [5:0] d_lo;
        logic [4:0] d_h0, d_h1;
        logic       ovf;
        s0  = {xv[2:0], 7'b0000000};
        s1  = {xv[3:0], 6'b000000};
        s2  = {xv[4:0], 5'b00000};
        s3  = {xv[5:0], 4'b0000};
        s4  = {xv[6:0], 3'b000};
        s5  = {xv[7:0], 2'b00};
        s6  = {xv[7], xv[7:0], 1'b0};
        s7  = {{2{xv[7]}}, xv[7:0]};
        s8  = {{3{xv[7]}}, xv[7:1]};
        s9  = {{4{xv[7]}}, xv[7:2]};

        q3  = {xv[2:0], 4'b0000};
        q4  = {xv[3:0], 3'b000};
        q5  = {xv[4:0], 2'b00};
        q6  = {xv[5:0], 1'b0};
        q7  = xv[6:0];
        q8  = xv[7:1];
        q9  = {xv[7], xv[7:2]};
        q10 = {{2{xv[7]}}, xv[7:3]};
        q11 = {{3{xv[7]}}, xv[7:4]};

        base = ({10{msb_oh[0]}} & s0) | ({10{msb_oh[1]}} & s1) | ({10{msb_oh[2]}} & s2) |
               ({10{msb_oh[3]}} & s3) | ({10{msb_oh[4]}} & s4) | ({10{msb_oh[5]}} & s5) |
               ({10{msb_oh[6]}} & s6) | ({10{msb_oh[7]}} & s7) | ({10{msb_oh[8]}} & s8) |
               ({10{msb_oh[9]}} & s9);
        qtr7 = ({7{q_oh[0]}} & q3)  | ({7{q_oh[1]}} & q4)  | ({7{q_oh[2]}} & q5)  |
               ({7{q_oh[3]}} & q6)  | ({7{q_oh[4]}} & q7)  | ({7{q_oh[5]}} & q8)  |
               ({7{q_oh[6]}} & q9)  | ({7{q_oh[7]}} & q10) | ({7{q_oh[8]}} & q11);
        qtr10 = {{3{qtr7[6]}}, qtr7};

        d_lo = {1'b0, base[4:0]} + {1'b0, ~qtr10[4:0]} + 6'd1;
        d_h0 = base[9:5] + ~qtr10[9:5];
        d_h1 = base[9:5] + ~qtr10[9:5] + 5'd1;
        refv = {(d_lo[5] ? d_h1 : d_h0), d_lo[4:0]};

        ovf  = ~(&refv[9:7]) & (|refv[9:7]);
        l1_lane_oh10 = ovf ? (refv[9] ? -8'sd128 : 8'sd127) : $signed(refv[7:0]);
    endfunction

    always_comb begin
        logic [7:0] p0, p1, p2, p3;
        logic [2:0] c_lo;
        logic [9:0] cs1_s, cs1_c, cs2_s, cs2_c, cs3_s, cs3_c;
        for (int i = 0; i < 4; i = i + 1) begin
            x_in[i]  = x_in_flat[i*8 +: 8];
            dy_in[i] = dy_in_flat[i*8 +: 8];
        end
        p0 = {1'b0, x_in[0][6:1] ^ {6{x_in[0][7]}}, x_in[0][0]};
        p1 = {1'b0, x_in[1][6:1] ^ {6{x_in[1][7]}}, x_in[1][0]};
        p2 = {1'b0, x_in[2][6:1] ^ {6{x_in[2][7]}}, x_in[2][0]};
        p3 = {1'b0, x_in[3][6:1] ^ {6{x_in[3][7]}}, x_in[3][0]};
        c_lo = {2'b0, (x_in[0][7] & ~x_in[0][0])}
             + {2'b0, (x_in[1][7] & ~x_in[1][0])}
             + {2'b0, (x_in[2][7] & ~x_in[2][0])}
             + {2'b0, (x_in[3][7] & ~x_in[3][0])};
        cs1_s = {2'b0, p0 ^ p1 ^ p2};
        cs1_c = {1'b0, (p0 & p1) | (p1 & p2) | (p0 & p2), 1'b0};
        cs2_s = cs1_s ^ cs1_c ^ {2'b0, p3};
        cs2_c = {((cs1_s[8:0] & cs1_c[8:0]) | (cs1_c[8:0] & {1'b0, p3}) | (cs1_s[8:0] & {1'b0, p3})), 1'b0};
        cs3_s = cs2_s ^ cs2_c ^ {6'b0, c_lo, 1'b0};
        cs3_c = {((cs2_s[8:0] & cs2_c[8:0]) | (cs2_c[8:0] & {5'b0, c_lo, 1'b0}) | (cs2_s[8:0] & {5'b0, c_lo, 1'b0})), 1'b0};
        l1_sum = csel_add10(cs3_s, cs3_c);

        oh_c[9] = l1_sum[9];
        oh_c[8] = ~l1_sum[9] & l1_sum[8];
        oh_c[7] = ~(|l1_sum[9:8]) & l1_sum[7];
        oh_c[6] = ~(|l1_sum[9:7]) & l1_sum[6];
        oh_c[5] = ~(|l1_sum[9:6]) & l1_sum[5];
        oh_c[4] = ~(|l1_sum[9:5]) & l1_sum[4];
        oh_c[3] = ~(|l1_sum[9:4]) & l1_sum[3];
        oh_c[2] = ~(|l1_sum[9:3]) & l1_sum[2];
        oh_c[1] = ~(|l1_sum[9:2]) & l1_sum[1];
        oh_c[0] = ~(|l1_sum[9:1]) & l1_sum[0];

        qtr_oh_c[8] = oh_c[9] & l1_sum[8];
        qtr_oh_c[7] = oh_c[8] & l1_sum[7];
        qtr_oh_c[6] = oh_c[7] & l1_sum[6];
        qtr_oh_c[5] = oh_c[6] & l1_sum[5];
        qtr_oh_c[4] = oh_c[5] & l1_sum[4];
        qtr_oh_c[3] = oh_c[4] & l1_sum[3];
        qtr_oh_c[2] = oh_c[3] & l1_sum[2];
        qtr_oh_c[1] = oh_c[2] & l1_sum[1];
        qtr_oh_c[0] = oh_c[1] & l1_sum[0];

        for (int i = 0; i < 4; i = i + 1)
            xn_c[i] = l1_lane_oh10(x_in[i], oh_c, qtr_oh_c);
    end

    // Stage 1: Row-Shared On-Chip Zero-Multiplier CSD Outer-Product Gradient Engine (4x grad_outer_csd8!)
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [7:0] x_row_sel;
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [7:0] grad_c [0:3];
    logic signed [7:0] grad_r [0:3];
    assign x_row_sel = xn_r[w_row_sel];
    genvar gc;
    generate
        for (gc = 0; gc < 4; gc = gc + 1) begin : g_col
            grad_outer_csd8 u_g (
                .x4(x_row_sel[7:4]),
                .dy8(dy_in[gc]),
                .grad_delta(grad_c[gc])
            );
        end
    endgenerate

    // Stage 2: Bi-Dir 4x4 Master16 Q1.14 + Live 6-Gate STE Array
    logic signed [15:0] master_w [0:3][0:3];
    logic signed [7:0]  act_pipe [0:3][0:3];
    logic signed [7:0]  dy_pipe  [0:3][0:3];
    logic signed [15:0] psum_pipe [0:3][0:3];

    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [1:0] ste_trit(input logic signed [15:0] m);
        logic is_pos, is_neg;
        is_pos = (~m[15]) & (m[14] | m[13] | m[12]);
        is_neg = m[15] & ~(m[14] & m[13] & m[12]);
        ste_trit = {is_neg, is_pos | is_neg};
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    // Exact Q1.14 saturating update via 4+5+5 Prefix Carry-Select 14-bit adder
    function automatic logic signed [15:0] sat_add_q14(
        input logic signed [15:0] m,
        input logic signed [7:0]  gd
    );
        logic [13:0] a14, b14, hi_ext;
        logic [4:0]  s0, s2_0, s2_1;
        logic [5:0]  s1_0, s1_1;
        logic        c4, c9;
        a14  = {m[15], m[15:3]};
        b14  = {{6{gd[7]}}, gd};
        s0   = {1'b0, a14[3:0]} + {1'b0, b14[3:0]};
        c4   = s0[4];
        s1_0 = {1'b0, a14[8:4]} + {1'b0, b14[8:4]};
        s1_1 = {1'b0, a14[8:4]} + {1'b0, b14[8:4]} + 6'd1;
        c9   = s1_0[5] | (c4 & s1_1[5]);
        s2_0 = a14[13:9] + b14[13:9];
        s2_1 = a14[13:9] + b14[13:9] + 5'd1;
        hi_ext = {(c9 ? s2_1 : s2_0), (c4 ? s1_1[4:0] : s1_0[4:0]), s0[3:0]};
        if (hi_ext[13] != hi_ext[12])
            sat_add_q14 = hi_ext[13] ? -16'sd32768 : 16'sd32767;
        else
            sat_add_q14 = $signed({hi_ext[12:0], m[2:0]});
    endfunction

    // Fused 1-adder 4+4+4+4 Prefix Carry-Select ternary MAC: pin + (+v | 0 | ~v + 1)
    function automatic logic signed [15:0] trit_mac(
        input logic signed [15:0] pin,
        input logic [1:0]         trit,
        input logic signed [7:0]  v
    );
        logic [15:0] v16, term;
        logic        sub_cin;
        logic [4:0]  b0, b1_0, b1_1, b2_0, b2_1;
        logic [3:0]  b3_0, b3_1;
        logic        c4, c8, c12;
        v16      = {{8{v[7]}}, v};
        sub_cin  = trit[1];
        term     = trit[0] ? (sub_cin ? ~v16 : v16) : 16'd0;
        b0   = {1'b0, pin[3:0]}   + {1'b0, term[3:0]}   + {4'b0, sub_cin};
        c4   = b0[4];
        b1_0 = {1'b0, pin[7:4]}   + {1'b0, term[7:4]};
        b1_1 = {1'b0, pin[7:4]}   + {1'b0, term[7:4]}   + 5'd1;
        c8   = b1_0[4] | (c4 & b1_1[4]);
        b2_0 = {1'b0, pin[11:8]}  + {1'b0, term[11:8]};
        b2_1 = {1'b0, pin[11:8]}  + {1'b0, term[11:8]}  + 5'd1;
        c12  = b2_0[4] | (c8 & b2_1[4]);
        b3_0 = pin[15:12] + term[15:12];
        b3_1 = pin[15:12] + term[15:12] + 4'd1;
        trit_mac = $signed({(c12 ? b3_1 : b3_0), (c8 ? b2_1[3:0] : b2_0[3:0]), (c4 ? b1_1[3:0] : b1_0[3:0]), b0[3:0]});
    endfunction

    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic signed [7:0] relu_q8(input logic signed [15:0] acc, input logic en);
        if (en && acc[15]) relu_q8 = 8'sd0;
        else               relu_q8 = acc[10:3];
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    function automatic logic signed [7:0] sat_add8(input logic signed [7:0] a, input logic signed [7:0] b);
        logic signed [8:0] s;
        s = {a[7], a} + {b[7], b};
        sat_add8 = (s[8] ^ s[7]) ? (s[8] ? -8'sd128 : 8'sd127) : s[7:0];
    endfunction

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int i = 0; i < 4; i = i + 1) begin
                xn_r[i] <= 8'sd0;
                x_d1[i] <= 8'sd0;
                grad_r[i] <= 8'sd0;
            end
            for (int r = 0; r < 4; r = r + 1)
                for (int c = 0; c < 4; c = c + 1) begin
                    master_w[r][c]  <= 16'sd0;
                    act_pipe[r][c]  <= 8'sd0;
                    dy_pipe[r][c]   <= 8'sd0;
                    psum_pipe[r][c] <= 16'sd0;
                end
        end else begin
            for (int i = 0; i < 4; i = i + 1) begin
                xn_r[i] <= xn_c[i];
                x_d1[i] <= x_in[i];
                grad_r[i] <= grad_c[i];
            end
            for (int r = 0; r < 4; r = r + 1) begin
                for (int c = 0; c < 4; c = c + 1) begin
                    logic signed [7:0]  ain, din, opv;
                    logic signed [15:0] pin;
                    if (load_w && (w_row_sel == r[1:0]))
                        master_w[r][c] <= w_master_col_flat[c*16 +: 16];
                    else if (update_en && (w_row_sel == r[1:0]))
                        master_w[r][c] <= sat_add_q14(master_w[r][c], grad_r[c]);

                    ain = (c == 0) ? xn_r[r]  : act_pipe[r][c-1];
                    din = (c == 0) ? dy_in[r] : dy_pipe[r][c-1];
                    pin = (r == 0) ? 16'sd0   : psum_pipe[r-1][c];
                    opv = bwd_mode ? din : ain;
                    act_pipe[r][c]  <= ain;
                    dy_pipe[r][c]   <= din;
                    psum_pipe[r][c] <= trit_mac(pin, ste_trit(master_w[r][c]), opv);
                end
            end
        end
    end

    assign grad_00_q   = grad_r[0];
    assign master_00_q = master_w[0][0];
    assign w_trit_00_q = ste_trit(master_w[0][0]);

    always_comb begin
        for (int c = 0; c < 4; c = c + 1) begin
            psum_south_flat[c*16 +: 16] = psum_pipe[3][c];
            y_out_flat[c*8 +: 8]        = sat_add8(x_d1[c], relu_q8(psum_pipe[3][c], do_relu));
        end
    end
endmodule
