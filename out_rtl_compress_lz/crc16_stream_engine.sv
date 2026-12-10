// Pure-RTL Unrolled 8-Bit Parallel GF(2) CRC-16-CCITT (0x1021) Checksum Engine (0 LUT ROMs)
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
    logic [15:0] crc_next;
    logic [15:0] s;
    integer i;

    always_comb begin
        s = (crc_clear ? 16'hFFFF : crc_q) ^ {data_byte, 8'h00};
        for (i = 0; i < 8; i = i + 1) begin
            if (s[15]) s = {s[14:0], 1'b0} ^ 16'h1021;
            else       s = {s[14:0], 1'b0};
        end
        crc_next = s;
    end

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
