// Top-level SiCore-SqlOlapsTile (SQL Filter4 + BitonicSort4 + Masked GroupByAgg4)
module sicore_sql_olap_tile (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] x0, x1, x2, x3,
    input  logic [7:0] pred_lo,
    input  logic [7:0] pred_hi,
    input  logic [7:0] v0, v1, v2, v3,
    output logic [3:0] match_mask_q,
    output logic [2:0] match_cnt_q,
    output logic [7:0] s0_q, s1_q, s2_q, s3_q,
    output logic [9:0] sum_q,
    output logic [7:0] max_q,
    output logic [2:0] cnt_q
);
    sql_filter_scan4 u_flt (
        .clk(clk), .rst_n(rst_n), .en(en),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3), .pred_lo(pred_lo), .pred_hi(pred_hi),
        .match_mask_q(match_mask_q), .match_cnt_q(match_cnt_q)
    );

    bitonic_sort4 u_srt (
        .clk(clk), .rst_n(rst_n), .en(en),
        .k0(x0), .k1(x1), .k2(x2), .k3(x3),
        .s0_q(s0_q), .s1_q(s1_q), .s2_q(s2_q), .s3_q(s3_q)
    );

    group_by_agg4 u_agg (
        .clk(clk), .rst_n(rst_n), .en(en),
        .v0(v0), .v1(v1), .v2(v2), .v3(v3), .mask(match_mask_q),
        .sum_q(sum_q), .max_q(max_q), .cnt_q(cnt_q)
    );
endmodule
