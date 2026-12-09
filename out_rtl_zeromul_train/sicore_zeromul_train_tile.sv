// SiCore-ZeroMulTrainTile: 100% Zero-Multiplier On-Chip Self-Training Tile
// (L1ShiftNorm4 -> CSD Outer-Product Grad -> Bi-Dir 4x4 Master16 Q1.14 + Live 6-Gate STE -> Res)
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
    // Stage 0: Zero-Mul/Div/Sqrt L1ShiftNorm4 Pre-Norm
    logic signed [7:0] x_in [0:3];
    logic signed [7:0] dy_in [0:3];
    logic [8:0]        ax [0:3];
    logic [9:0]        l1_sum;
    logic signed [7:0] xn_c [0:3];
    logic signed [7:0] xn_r [0:3];
    logic signed [7:0] x_d1 [0:3];

    function automatic logic signed [7:0] l1_lane_norm(
        input logic signed [7:0] xv,
        input logic [9:0]        den10
    );
        logic signed [15:0] x16, base, qtr, refv;
        logic [3:0] msb;
        logic half_bit;
        if (den10 == 10'd0) begin
            l1_lane_norm = 8'sd0;
        end else begin
            x16 = {xv[7], xv, 7'b0000000};
            if      (den10[9]) begin msb = 4'd9; half_bit = den10[8]; end
            else if (den10[8]) begin msb = 4'd8; half_bit = den10[7]; end
            else if (den10[7]) begin msb = 4'd7; half_bit = den10[6]; end
            else if (den10[6]) begin msb = 4'd6; half_bit = den10[5]; end
            else if (den10[5]) begin msb = 4'd5; half_bit = den10[4]; end
            else if (den10[4]) begin msb = 4'd4; half_bit = den10[3]; end
            else if (den10[3]) begin msb = 4'd3; half_bit = den10[2]; end
            else if (den10[2]) begin msb = 4'd2; half_bit = den10[1]; end
            else if (den10[1]) begin msb = 4'd1; half_bit = den10[0]; end
            else               begin msb = 4'd0; half_bit = 1'b0;     end
            base = x16 >>> msb;
            qtr  = half_bit ? (x16 >>> (msb + 4'd2)) : 16'sd0;
            refv = base - qtr;
            if (refv > 16'sd127)       l1_lane_norm = 8'sd127;
            else if (refv < -16'sd128) l1_lane_norm = -8'sd128;
            else                       l1_lane_norm = refv[7:0];
        end
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [8:0] x9;
            x_in[i]  = x_in_flat[i*8 +: 8];
            dy_in[i] = dy_in_flat[i*8 +: 8];
            x9       = {x_in[i][7], x_in[i]};
            ax[i]    = x_in[i][7] ? (-x9) : x9;
        end
        l1_sum = ({1'b0, ax[0]} + {1'b0, ax[1]}) + ({1'b0, ax[2]} + {1'b0, ax[3]});
        for (int i = 0; i < 4; i = i + 1)
            xn_c[i] = l1_lane_norm(x_in[i], l1_sum);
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

    // Exact 4-bit top-nibble STE: (m >= +4096) = ~m[15] & |m[14:12]; (m < -4096) = m[15] & ~&m[14:12]
    /* verilator lint_off UNUSEDSIGNAL */
    function automatic logic [1:0] ste_trit(input logic signed [15:0] m);
        logic is_pos, is_neg;
        is_pos = (~m[15]) & (m[14] | m[13] | m[12]);
        is_neg = m[15] & ~(m[14] & m[13] & m[12]);
        ste_trit = {is_neg, is_pos | is_neg};
    endfunction
    /* verilator lint_on UNUSEDSIGNAL */

    // Exact Q1.14 saturating update: low 3 bits of gd<<<3 are 0, so add only 13 high bits!
    function automatic logic signed [15:0] sat_add_q14(
        input logic signed [15:0] m,
        input logic signed [7:0]  gd
    );
        logic signed [13:0] hi_ext;
        hi_ext = {m[15], m[15:3]} + {{6{gd[7]}}, gd};
        if (hi_ext[13] != hi_ext[12])
            sat_add_q14 = hi_ext[13] ? -16'sd32768 : 16'sd32767;
        else
            sat_add_q14 = {hi_ext[12:0], m[2:0]};
    endfunction

    // Fused 1-adder ternary MAC: pin + (+v | 0 | ~v + 1)
    function automatic logic signed [15:0] trit_mac(
        input logic signed [15:0] pin,
        input logic [1:0]         trit,
        input logic signed [7:0]  v
    );
        logic signed [15:0] v16, term;
        logic               sub_cin;
        v16      = {{8{v[7]}}, v};
        sub_cin  = trit[1];
        term     = trit[0] ? (sub_cin ? ~v16 : v16) : 16'sd0;
        trit_mac = pin + term + {15'd0, sub_cin};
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
        if (s > 9'sd127)       sat_add8 = 8'sd127;
        else if (s < -9'sd128) sat_add8 = -8'sd128;
        else                   sat_add8 = s[7:0];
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
