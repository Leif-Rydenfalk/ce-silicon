// Pure-RTL Zero-Multiplier 3-Phase SVPWM Modulator + ISO-26262 Shoot-Through & Overcurrent Firewall
module svpwm_safety_bridge (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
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
    logic              trip_c, allow_c, ra, rb, rc;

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
        allow_c = !trip_c && !deadtime_blank;
        ra      = (da_c > pwm_cnt);
        rb      = (db_c > pwm_cnt);
        rc      = (dc_c > pwm_cnt);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            duty_a_q <= 8'd0; duty_b_q <= 8'd0; duty_c_q <= 8'd0;
            gate_hi_q <= 3'd0; gate_lo_q <= 3'd0; fault_trip_q <= 1'b0;
        end else if (en) begin
            duty_a_q     <= da_c;
            duty_b_q     <= db_c;
            duty_c_q     <= dc_c;
            gate_hi_q    <= allow_c ? {rc, rb, ra} : 3'd0;
            gate_lo_q    <= allow_c ? {~rc, ~rb, ~ra} : 3'd0;
            fault_trip_q <= trip_c;
        end
    end
endmodule
