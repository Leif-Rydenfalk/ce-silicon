// Top-level SiCore-NetPacketTile (TCAM LPM4 + RFC1071 IPv4 CSUM + Token-Bucket Policer)
module sicore_net_packet_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        rule_we,
    input  logic [1:0]  rule_slot,
    input  logic [15:0] rule_prefix,
    input  logic [15:0] rule_mask,
    input  logic [1:0]  rule_nhop,
    input  logic        rule_valid,
    input  logic [15:0] dst_ip,
    input  logic [15:0] w0, w1, w2, w3,
    input  logic        tb_init_en,
    input  logic [7:0]  refill,
    input  logic [7:0]  burst_cap,
    input  logic [7:0]  pkt_len,
    output logic        route_hit_q,
    output logic [1:0]  next_hop_q,
    output logic [1:0]  matched_rule_q,
    output logic [15:0] csum_q,
    output logic        hdr_valid_q,
    output logic        admit_q,
    output logic [7:0]  tokens_q
);
    tcam_lpm_route4 u_tcam (
        .clk(clk), .rst_n(rst_n), .en(en),
        .rule_we(rule_we), .rule_slot(rule_slot), .rule_prefix(rule_prefix),
        .rule_mask(rule_mask), .rule_nhop(rule_nhop), .rule_valid(rule_valid), .dst_ip(dst_ip),
        .route_hit_q(route_hit_q), .next_hop_q(next_hop_q), .matched_rule_q(matched_rule_q)
    );

    ipv4_csum_verify4 u_csum (
        .clk(clk), .rst_n(rst_n), .en(en),
        .w0(w0), .w1(w1), .w2(w2), .w3(w3),
        .csum_q(csum_q), .hdr_valid_q(hdr_valid_q)
    );

    token_bucket_policer u_tb (
        .clk(clk), .rst_n(rst_n), .en(en),
        .tb_init_en(tb_init_en), .refill(refill), .burst_cap(burst_cap), .pkt_len(pkt_len),
        .admit_q(admit_q), .tokens_q(tokens_q)
    );
endmodule
