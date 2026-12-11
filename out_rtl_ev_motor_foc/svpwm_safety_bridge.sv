// Zero-Multiplier 3-Phase SVPWM Modulator + Shoot-Through / Dead-Time / Overcurrent / Desat Firewall.
// SIMULATION / FORMAL-VERIFICATION RTL ONLY. This is not silicon and not a certified ISO 26262 safety element.
//
// Safety behaviour (revised after a failed attack review):
//  * Gate outputs are masked COMBINATIONALLY: gate = registered_command & ~kill, with
//      kill = ~rst_n | ~en | fault_latched | overcurrent_now | ~desat_trip_n | deadtime_blank.
//    So a disabled tile, a tile in reset or a tile in fault never drives a gate, with no clock delay.
//  * The fault is LATCHED (fault_trip_q). It clears only on clear_fault while en == 0 and no trip condition
//    is present at that clock edge (a trip at the same edge wins). Reset also clears it.
//    The trip condition is monitored even while en == 0.
//  * Dead time is generated here: every hi<->lo change of a phase goes through "both off" for at least
//    DEADTIME_CLKS clocks. Kill/disable restarts that wait, so disable + re-enable mid-cycle keeps dead time.
//  * Inputs are assumed synchronous to clk (changes shortly after the edge). Only the combinational kill path
//    reacts between edges; it can only turn gates off.
module svpwm_safety_bridge #(
    parameter int DEADTIME_CLKS = 2   // both-off clocks between hi and lo of one phase; 1..16
) (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic              clear_fault,
    input  logic signed [7:0] v_alpha, v_beta,
    input  logic        [7:0] pwm_cnt,
    input  logic signed [7:0] ia, ib,
    input  logic        [7:0] i_max,
    input  logic              deadtime_blank,
    input  logic              desat_trip_n,
    output logic        [7:0] duty_a_q, duty_b_q, duty_c_q,
    output logic        [2:0] gate_hi_q, gate_lo_q,
    output logic              fault_trip_q
);
    localparam logic [3:0] DT_LOAD = 4'(DEADTIME_CLKS - 1);

    function automatic logic [7:0] sat_u8(input logic signed [9:0] v);
        begin
            if (v < 10'sd0)        sat_u8 = 8'd0;
            else if (v > 10'sd255) sat_u8 = 8'd255;
            else                   sat_u8 = v[7:0];
        end
    endfunction

    logic signed [9:0] va, vb_in, vb_t, neg_ha, vb, vc, mn01, vmin, mx01, vmax, voff;
    logic        [7:0] da_c, db_c, dc_c, abs_a, abs_b, abs_c;
    logic signed [8:0] ic9;
    logic        [8:0] ic_mag;
    logic              trip_c, kill, ra, rb, rc;
    logic        [2:0] want_hi;
    logic        [2:0] hi_r, lo_r;
    logic        [3:0] dt_cnt [3];

    always_comb begin
        va     = $signed({{2{v_alpha[7]}}, v_alpha});
        vb_in  = $signed({{2{v_beta[7]}}, v_beta});
        vb_t   = (vb_in >>> 1) + (vb_in >>> 2) + (vb_in >>> 3);
        neg_ha = -(va >>> 1);
        vb     = neg_ha + vb_t;
        vc     = neg_ha - vb_t;

        mn01 = (va <= vb) ? va : vb;
        vmin = (mn01 <= vc) ? mn01 : vc;
        mx01 = (va >= vb) ? va : vb;
        vmax = (mx01 >= vc) ? mx01 : vc;
        voff = (vmin + vmax) >>> 1;

        da_c = sat_u8(10'sd128 + (va - voff));
        db_c = sat_u8(10'sd128 + (vb - voff));
        dc_c = sat_u8(10'sd128 + (vc - voff));

        abs_a  = ia[7] ? (-ia) : ia;
        abs_b  = ib[7] ? (-ib) : ib;
        ic9    = $signed({ia[7], ia}) + $signed({ib[7], ib});
        ic_mag = ic9[8] ? (-ic9) : ic9;
        abs_c  = ic_mag[8] ? 8'hFF : ic_mag[7:0];

        trip_c  = (abs_a > i_max) || (abs_b > i_max) || (abs_c > i_max) || !desat_trip_n;
        kill    = !rst_n || !en || fault_trip_q || trip_c || deadtime_blank;
        ra      = (da_c > pwm_cnt);
        rb      = (db_c > pwm_cnt);
        rc      = (dc_c > pwm_cnt);
        want_hi = {rc, rb, ra};
    end

    // combinational gate masking: no clock needed to switch off
    assign gate_hi_q = kill ? 3'd0 : hi_r;
    assign gate_lo_q = kill ? 3'd0 : lo_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            duty_a_q <= 8'd0; duty_b_q <= 8'd0; duty_c_q <= 8'd0;
            hi_r <= 3'd0; lo_r <= 3'd0; fault_trip_q <= 1'b0;
            for (int i = 0; i < 3; i++) dt_cnt[i] <= DT_LOAD;
        end else begin
            // latch: set wins over clear; clear only while disabled
            if (trip_c)                     fault_trip_q <= 1'b1;
            else if (clear_fault && !en)    fault_trip_q <= 1'b0;

            if (en) begin
                duty_a_q <= da_c;
                duty_b_q <= db_c;
                duty_c_q <= dc_c;
            end

            for (int i = 0; i < 3; i++) begin
                if (kill) begin
                    hi_r[i] <= 1'b0; lo_r[i] <= 1'b0; dt_cnt[i] <= DT_LOAD;
                end else if (hi_r[i] && !want_hi[i]) begin
                    hi_r[i] <= 1'b0; dt_cnt[i] <= DT_LOAD;
                end else if (lo_r[i] && want_hi[i]) begin
                    lo_r[i] <= 1'b0; dt_cnt[i] <= DT_LOAD;
                end else if (!hi_r[i] && !lo_r[i]) begin
                    if (dt_cnt[i] != 4'd0) dt_cnt[i] <= dt_cnt[i] - 4'd1;
                    else begin hi_r[i] <= want_hi[i]; lo_r[i] <= !want_hi[i]; end
                end
            end
        end
    end
endmodule
