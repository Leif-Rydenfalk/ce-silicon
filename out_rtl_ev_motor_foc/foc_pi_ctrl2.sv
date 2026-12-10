// Pure-RTL Zero-Multiplier Dual-Axis Id/Iq Shift-Add PI Current Regulators
module foc_pi_ctrl2 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] id_in, iq_in, id_ref, iq_ref,
    input  logic              reset_int,
    output logic signed [7:0] vd_q, vq_q, int_d_q, int_q_q
);
    function automatic logic signed [7:0] sat8(input logic signed [9:0] v);
        begin
            if (v > 10'sd127)       sat8 = 8'sd127;
            else if (v < -10'sd128) sat8 = -8'sd128;
            else                    sat8 = v[7:0];
        end
    endfunction

    logic signed [9:0] ed, eq, nd10, nq10, vd10, vq10;
    logic signed [7:0] nd_c, nq_c;

    always_comb begin
        ed   = $signed({{2{id_ref[7]}}, id_ref}) - $signed({{2{id_in[7]}}, id_in});
        eq   = $signed({{2{iq_ref[7]}}, iq_ref}) - $signed({{2{iq_in[7]}}, iq_in});
        nd10 = $signed({{2{int_d_q[7]}}, int_d_q}) + (ed >>> 3);
        nq10 = $signed({{2{int_q_q[7]}}, int_q_q}) + (eq >>> 3);
        nd_c = reset_int ? 8'sd0 : sat8(nd10);
        nq_c = reset_int ? 8'sd0 : sat8(nq10);
        vd10 = ed + $signed({{2{nd_c[7]}}, nd_c});
        vq10 = eq + $signed({{2{nq_c[7]}}, nq_c});
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vd_q <= 8'sd0; vq_q <= 8'sd0;
            int_d_q <= 8'sd0; int_q_q <= 8'sd0;
        end else if (en) begin
            int_d_q <= nd_c;
            int_q_q <= nq_c;
            vd_q    <= sat8(vd10);
            vq_q    <= sat8(vq10);
        end
    end
endmodule
