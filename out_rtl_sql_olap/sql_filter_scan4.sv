// Pure-RTL Zero-Multiplier 4-Row Columnar SQL Range Predicate Pushdown v2 (2-level LUT popcount, 0 DSP48E2)
module sql_filter_scan4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] x0, x1, x2, x3,
    input  logic [7:0] pred_lo,
    input  logic [7:0] pred_hi,
    output logic [3:0] match_mask_q,
    output logic [2:0] match_cnt_q
);
    wire [3:0] m_c = {
        (x3 >= pred_lo) & (x3 <= pred_hi),
        (x2 >= pred_lo) & (x2 <= pred_hi),
        (x1 >= pred_lo) & (x1 <= pred_hi),
        (x0 >= pred_lo) & (x0 <= pred_hi)
    };
    wire p0 = m_c[0] ^ m_c[1]; wire g0 = m_c[0] & m_c[1];
    wire p1 = m_c[2] ^ m_c[3]; wire g1 = m_c[2] & m_c[3];
    wire [2:0] cnt_c = {g0 & g1, (g0 ^ g1) | (p0 & p1), p0 ^ p1};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            match_mask_q <= 4'd0;
            match_cnt_q  <= 3'd0;
        end else if (en) begin
            match_mask_q <= m_c;
            match_cnt_q  <= cnt_c;
        end
    end
endmodule
