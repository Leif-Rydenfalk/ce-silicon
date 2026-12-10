// Pure-RTL Closed-Form 8-Bit Parallel GF(2) CRC-16-CCITT (0x1021) Checksum Engine v2 (3-level XOR, 0 LUT ROMs)
module crc16_stream_engine (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        crc_clear,
    input  logic [7:0]  data_byte,
    input  logic [15:0] expected_crc,
    output logic [15:0] crc_q,
    output logic        crc_match_q
);
    wire [7:0]  hi_in    = crc_clear ? 8'hFF : crc_q[15:8];
    wire [7:0]  lo_in    = crc_clear ? 8'hFF : crc_q[7:0];
    wire [7:0]  d        = hi_in ^ data_byte;
    wire [7:0]  t        = d ^ {4'd0, d[7:4]};
    wire [15:0] crc_next = {lo_in, 8'h00} ^ {t[3:0], 12'd0} ^ {3'd0, t, 5'd0} ^ {8'd0, t};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            crc_q       <= 16'hFFFF;
            crc_match_q <= 1'b0;
        end else if (en) begin
            crc_q       <= crc_next;
            crc_match_q <= (crc_next == expected_crc);
        end
    end
endmodule
