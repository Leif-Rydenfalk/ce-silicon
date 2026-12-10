// Pure-RTL Zero-Multiplier RFC 1071 Ones'-Complement IPv4/UDP Checksum Engine
module ipv4_csum_verify4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic [15:0] w0, w1, w2, w3,
    output logic [15:0] csum_q,
    output logic        hdr_valid_q
);
    function automatic logic [15:0] ones_add16(input logic [15:0] a, input logic [15:0] c);
        logic [16:0] s;
        begin
            s = {1'b0, a} + {1'b0, c};
            ones_add16 = s[15:0] + {15'd0, s[16]};
        end
    endfunction

    logic [15:0] s01, s23, tot;

    always_comb begin
        s01 = ones_add16(w0, w1);
        s23 = ones_add16(w2, w3);
        tot = ones_add16(s01, s23);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            csum_q      <= 16'd0;
            hdr_valid_q <= 1'b0;
        end else if (en) begin
            csum_q      <= ~tot;
            hdr_valid_q <= (tot == 16'hFFFF);
        end
    end
endmodule
