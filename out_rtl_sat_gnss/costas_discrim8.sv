// Pure-RTL Zero-Multiplier Sign-Data Costas Carrier PLL + 2nd-Order PI Loop Filter + 12-bit NCO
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
    logic signed  [8:0] perr_c;
    logic signed [10:0] f_raw;
    logic signed  [9:0] f_next;
    logic        [11:0] p_next;
    logic         [7:0] ai, aq;

    always_comb begin
        perr_c = i_val[7] ? -{{1{q_val[7]}}, q_val} : {{1{q_val[7]}}, q_val};
        f_raw  = {{1{freq_q[9]}}, freq_q} + {{5{perr_c[8]}}, perr_c[8:3]};
        if (f_raw > 11'sd511)       f_next = 10'sd511;
        else if (f_raw < -11'sd512) f_next = -10'sd512;
        else                        f_next = f_raw[9:0];
        p_next = phase_q + {{2{f_next[9]}}, f_next} + {{4{perr_c[8]}}, perr_c[8:1]};
        ai     = i_val[7] ? (-i_val) : i_val;
        aq     = q_val[7] ? (-q_val) : q_val;
    end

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
            carrier_lock_q <= (ai >= aq);
            data_bit_q     <= !i_val[7];
        end
    end
endmodule
