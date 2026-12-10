// Pure-RTL Zero-Multiplier 4-State Rate-1/2 K=3 (G0=7, G1=5) Soft-Decision Viterbi ACS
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
    function automatic logic [7:0] sat_add8(input logic [7:0] a, input logic [4:0] b);
        logic [8:0] s;
        begin
            s = {1'b0, a} + {4'd0, b};
            sat_add8 = s[8] ? 8'hFF : s[7:0];
        end
    endfunction

    logic [4:0] bm00, bm01, bm10, bm11;
    logic [7:0] c0_0, c0_1, c1_0, c1_1, c2_0, c2_1, c3_0, c3_1;
    logic [7:0] m0, m1, m2, m3, v01, v23;
    logic [3:0] surv_c;
    logic [1:0] id01, id23, best_c;

    always_comb begin
        bm00 = {1'b0, rx0}  + {1'b0, rx1};
        bm01 = {1'b0, rx0}  + {1'b0, ~rx1};
        bm10 = {1'b0, ~rx0} + {1'b0, rx1};
        bm11 = {1'b0, ~rx0} + {1'b0, ~rx1};

        c0_0 = sat_add8(pm0_q, bm00); c0_1 = sat_add8(pm1_q, bm11);
        surv_c[0] = (c0_1 < c0_0);    m0 = surv_c[0] ? c0_1 : c0_0;

        c1_0 = sat_add8(pm2_q, bm10); c1_1 = sat_add8(pm3_q, bm01);
        surv_c[1] = (c1_1 < c1_0);    m1 = surv_c[1] ? c1_1 : c1_0;

        c2_0 = sat_add8(pm0_q, bm11); c2_1 = sat_add8(pm1_q, bm00);
        surv_c[2] = (c2_1 < c2_0);    m2 = surv_c[2] ? c2_1 : c2_0;

        c3_0 = sat_add8(pm2_q, bm01); c3_1 = sat_add8(pm3_q, bm10);
        surv_c[3] = (c3_1 < c3_0);    m3 = surv_c[3] ? c3_1 : c3_0;

        if (m0 <= m1) begin id01 = 2'd0; v01 = m0; end else begin id01 = 2'd1; v01 = m1; end
        if (m2 <= m3) begin id23 = 2'd2; v23 = m2; end else begin id23 = 2'd3; v23 = m3; end
        best_c = (v01 <= v23) ? id01 : id23;
    end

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
