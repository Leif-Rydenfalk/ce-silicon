// Formal wrapper for svpwm_safety_bridge, or with -DTILE for the whole tile
// (yosys 0.23 built-in SAT, temporal induction; no sby needed).
// All inputs are free every cycle. The checker only looks at ports plus its own monitor registers; the
// overcurrent condition is re-derived here with plain wide integer arithmetic, not copied from the DUT.
module formal_bridge #(parameter int DEAD = 2) (
    input logic clk, rst_n, en, clear_fault, deadtime_blank, desat_trip_n,
    input logic signed [7:0] v_alpha, v_beta, ia, ib,
    input logic [7:0] pwm_cnt, i_max
);
    logic [7:0] duty_a_q, duty_b_q, duty_c_q;
    logic [2:0] gate_hi_q, gate_lo_q;
    logic       fault_trip_q;
`ifdef TILE
    // same checker wrapped around the whole tile; the extra control inputs are free as well
    (* anyseq *) wire [2:0] oct;
    (* anyseq *) wire signed [7:0] id_ref, iq_ref;
    (* anyseq *) wire reset_int;
    logic signed [7:0] i_alpha_q, i_beta_q, id_q, iq_q, vd_q, vq_q;
    sicore_ev_motor_foc_tile #(.DEADTIME_CLKS(DEAD)) dut (.*);
`else
    svpwm_safety_bridge #(.DEADTIME_CLKS(DEAD)) dut (.*);
`endif

    // independent overcurrent expression (integers, no bit tricks)
    integer sa, sb, sc;
    logic   oc;
    always_comb begin
        sa = ia; sb = ib; sc = ia + ib;
        if (sa < 0) sa = -sa;
        if (sb < 0) sb = -sb;
        if (sc < 0) sc = -sc;
        if (sc > 255) sc = 255;
        oc = (sa > i_max) || (sb > i_max) || (sc > i_max) || !desat_trip_n;
    end

    // history
    logic        init = 1'b1;       // first cycle: no history yet
    logic        p_en = 0, p_clr = 0, p_oc = 0, p_flt = 0, p_rst_n = 0;
    logic [1:0]  last [3];          // 0 none, 1 hi, 2 lo (last conducting switch of the phase, sampled)
    logic [4:0]  offc [3];          // consecutive sampled both-off cycles since then (saturating)
    initial begin
        for (int i = 0; i < 3; i++) begin last[i] = 0; offc[i] = 5'd31; end
    end

    always @(posedge clk) begin
        init <= 1'b0;
        p_en <= en; p_clr <= clear_fault; p_oc <= oc; p_flt <= fault_trip_q; p_rst_n <= rst_n;
        for (int i = 0; i < 3; i++) begin
            if (gate_hi_q[i])      begin last[i] <= 2'd1; offc[i] <= 5'd0; end
            else if (gate_lo_q[i]) begin last[i] <= 2'd2; offc[i] <= 5'd0; end
            else if (offc[i] != 5'd31) offc[i] <= offc[i] + 5'd1;
        end
    end

    always @* begin
        // P1 disabled -> gates off, combinationally (no clock involved)
        if (!en)                 assert(gate_hi_q == 0 && gate_lo_q == 0);
        // P2 reset -> gates off
        if (!rst_n)              assert(gate_hi_q == 0 && gate_lo_q == 0);
        // P3 fault conditions -> gates off, combinationally
        if (oc || deadtime_blank) assert(gate_hi_q == 0 && gate_lo_q == 0);
        if (fault_trip_q)        assert(gate_hi_q == 0 && gate_lo_q == 0);
        // P4 no shoot-through
        assert((gate_hi_q & gate_lo_q) == 0);
        // P5 latch
        if (!init && p_rst_n && rst_n) begin
            if (p_oc)                                                assert(fault_trip_q);
            if (p_flt && !(p_clr && !p_en && !p_oc))                 assert(fault_trip_q);
            if (p_flt && (p_clr && !p_en && !p_oc))                  assert(!fault_trip_q);
            if (!p_flt && !p_oc)                                     assert(!fault_trip_q);
        end
        // P6 dead time (sampled per clock)
        for (int i = 0; i < 3; i++) begin
            if (gate_hi_q[i] && last[i] == 2'd2) assert(offc[i] >= DEAD);
            if (gate_lo_q[i] && last[i] == 2'd1) assert(offc[i] >= DEAD);
        end
    end
endmodule
