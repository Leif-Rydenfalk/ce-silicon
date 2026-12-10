// Pure-RTL Zero-Multiplier 4-Channel L1-NEO Spike Detector (DC & Linear-Drift Invariant + Refractory)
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
    logic signed [7:0] p2_0, p2_1, p2_2, p2_3;
    logic        [3:0] refrac_q;

    logic signed [9:0] lap0, lap1, lap2, lap3;
    logic        [9:0] ab0, ab1, ab2, ab3;
    logic        [7:0] e0, e1, e2, e3, m01, m23, pk_c;
    logic        [3:0] fire_c;
    logic        [2:0] cnt_c;

    always_comb begin
        lap0 = ({{2{p1_0[7]}}, p1_0} - {{2{p2_0[7]}}, p2_0}) + ({{2{p1_0[7]}}, p1_0} - {{2{ch0[7]}}, ch0});
        lap1 = ({{2{p1_1[7]}}, p1_1} - {{2{p2_1[7]}}, p2_1}) + ({{2{p1_1[7]}}, p1_1} - {{2{ch1[7]}}, ch1});
        lap2 = ({{2{p1_2[7]}}, p1_2} - {{2{p2_2[7]}}, p2_2}) + ({{2{p1_2[7]}}, p1_2} - {{2{ch2[7]}}, ch2});
        lap3 = ({{2{p1_3[7]}}, p1_3} - {{2{p2_3[7]}}, p2_3}) + ({{2{p1_3[7]}}, p1_3} - {{2{ch3[7]}}, ch3});

        ab0 = lap0[9] ? (-lap0) : lap0;
        ab1 = lap1[9] ? (-lap1) : lap1;
        ab2 = lap2[9] ? (-lap2) : lap2;
        ab3 = lap3[9] ? (-lap3) : lap3;

        e0 = (|ab0[9:8]) ? 8'hFF : ab0[7:0];
        e1 = (|ab1[9:8]) ? 8'hFF : ab1[7:0];
        e2 = (|ab2[9:8]) ? 8'hFF : ab2[7:0];
        e3 = (|ab3[9:8]) ? 8'hFF : ab3[7:0];

        fire_c[0] = (e0 >= spike_thr) && !refrac_q[0];
        fire_c[1] = (e1 >= spike_thr) && !refrac_q[1];
        fire_c[2] = (e2 >= spike_thr) && !refrac_q[2];
        fire_c[3] = (e3 >= spike_thr) && !refrac_q[3];

        cnt_c = {2'd0, fire_c[0]} + {2'd0, fire_c[1]} + {2'd0, fire_c[2]} + {2'd0, fire_c[3]};
        m01   = (e0 >= e1) ? e0 : e1;
        m23   = (e2 >= e3) ? e2 : e3;
        pk_c  = (m01 >= m23) ? m01 : m23;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            p1_0 <= 8'sd0; p1_1 <= 8'sd0; p1_2 <= 8'sd0; p1_3 <= 8'sd0;
            p2_0 <= 8'sd0; p2_1 <= 8'sd0; p2_2 <= 8'sd0; p2_3 <= 8'sd0;
            refrac_q     <= 4'd0;
            spike_mask_q <= 4'd0;
            spike_cnt_q  <= 3'd0;
            peak_neo_q   <= 8'd0;
        end else if (en) begin
            p2_0 <= p1_0; p2_1 <= p1_1; p2_2 <= p1_2; p2_3 <= p1_3;
            p1_0 <= ch0;  p1_1 <= ch1;  p1_2 <= ch2;  p1_3 <= ch3;
            refrac_q     <= fire_c;
            spike_mask_q <= fire_c;
            spike_cnt_q  <= cnt_c;
            peak_neo_q   <= pk_c;
        end
    end
endmodule
