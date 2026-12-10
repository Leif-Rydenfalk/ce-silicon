// Top-level SiCore-CompressLzTile (LZ77 Match4 + Bijective Delta-ZigZag4 + GF(2) CRC-16-CCITT)
module sicore_compress_lz_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        dict_we,
    input  logic [1:0]  dict_slot,
    input  logic [15:0] dict_sym,
    input  logic        dict_valid,
    input  logic [15:0] sym_in,
    input  logic [7:0]  x0, x1, x2, x3,
    input  logic [7:0]  prev0,
    input  logic        crc_clear,
    input  logic [7:0]  data_byte,
    input  logic [15:0] expected_crc,
    output logic        match_hit_q,
    output logic [1:0]  match_dist_q,
    output logic [15:0] literal_sym_q,
    output logic [7:0]  zz0_q, zz1_q, zz2_q, zz3_q,
    output logic [3:0]  zero_mask_q,
    output logic [2:0]  small_cnt_q,
    output logic [15:0] crc_q,
    output logic        crc_match_q
);
    lz_match_engine4 u_lz (
        .clk(clk), .rst_n(rst_n), .en(en),
        .dict_we(dict_we), .dict_slot(dict_slot), .dict_sym(dict_sym),
        .dict_valid(dict_valid), .sym_in(sym_in),
        .match_hit_q(match_hit_q), .match_dist_q(match_dist_q), .literal_sym_q(literal_sym_q)
    );

    varint_delta_encode4 u_vd (
        .clk(clk), .rst_n(rst_n), .en(en),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3), .prev0(prev0),
        .zz0_q(zz0_q), .zz1_q(zz1_q), .zz2_q(zz2_q), .zz3_q(zz3_q),
        .zero_mask_q(zero_mask_q), .small_cnt_q(small_cnt_q)
    );

    crc16_stream_engine u_crc (
        .clk(clk), .rst_n(rst_n), .en(en),
        .crc_clear(crc_clear), .data_byte(data_byte), .expected_crc(expected_crc),
        .crc_q(crc_q), .crc_match_q(crc_match_q)
    );
endmodule
