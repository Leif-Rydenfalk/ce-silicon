// Pure-RTL Zero-Multiplier 4-Lane Bijective Signed Delta + ZigZag Varint Encoder
module varint_delta_encode4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] x0, x1, x2, x3,
    input  logic [7:0] prev0,
    output logic [7:0] zz0_q, zz1_q, zz2_q, zz3_q,
    output logic [3:0] zero_mask_q,
    output logic [2:0] small_cnt_q
);
    function automatic logic [7:0] zz_enc(input logic [7:0] cur, input logic [7:0] prev);
        logic [7:0] d;
        logic [7:0] sm;
        begin
            d  = cur - prev;
            sm = {8{d[7]}};
            zz_enc = {d[6:0], 1'b0} ^ sm;
        end
    endfunction

    logic [7:0] z0, z1, z2, z3;
    logic [3:0] zm_c;
    logic [2:0] sc_c;

    always_comb begin
        z0 = zz_enc(x0, prev0);
        z1 = zz_enc(x1, x0);
        z2 = zz_enc(x2, x1);
        z3 = zz_enc(x3, x2);
        zm_c = {(z3 == 8'd0), (z2 == 8'd0), (z1 == 8'd0), (z0 == 8'd0)};
        sc_c = {2'd0, (z0[7:4] == 4'd0)}
             + {2'd0, (z1[7:4] == 4'd0)}
             + {2'd0, (z2[7:4] == 4'd0)}
             + {2'd0, (z3[7:4] == 4'd0)};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            zz0_q <= 8'd0; zz1_q <= 8'd0; zz2_q <= 8'd0; zz3_q <= 8'd0;
            zero_mask_q <= 4'd0;
            small_cnt_q <= 3'd0;
        end else if (en) begin
            zz0_q <= z0; zz1_q <= z1; zz2_q <= z2; zz3_q <= z3;
            zero_mask_q <= zm_c;
            small_cnt_q <= sc_c;
        end
    end
endmodule
