// Zero-Multiplier 3-Stage Shift-Add CORDIC RoPE Unit v4 (3+3+4 Prefix Carry-Select + 3:2 CSA Gain Comp + O(1) Sat)
module rope_cordic_pair8 (
    input  logic signed [7:0] x_in,
    input  logic signed [7:0] y_in,
    input  logic        [4:0] angle,
    output logic signed [7:0] x_out,
    output logic signed [7:0] y_out
);
    // 3+3+4 Prefix Carry-Select 10-bit Add/Sub (max 3-bit carry chain!)
    function automatic logic signed [9:0] csel10(
        input logic [9:0] a,
        input logic [9:0] b,
        input logic       cin
    );
        logic [3:0] b0, b1_0, b1_1;
        logic [3:0] b2_0, b2_1;
        logic c3, c6;
        b0   = {1'b0, a[2:0]} + {1'b0, b[2:0]} + {3'd0, cin};
        b1_0 = {1'b0, a[5:3]} + {1'b0, b[5:3]};
        b1_1 = {1'b0, a[5:3]} + {1'b0, b[5:3]} + 4'd1;
        b2_0 = a[9:6] + b[9:6];
        b2_1 = a[9:6] + b[9:6] + 4'd1;
        c3   = b0[3];
        c6   = b1_0[3] | (c3 & b1_1[3]);
        csel10 = $signed({(c6 ? b2_1 : b2_0), (c3 ? b1_1[2:0] : b1_0[2:0]), b0[2:0]});
    endfunction

    function automatic logic signed [9:0] csel_addsub10(
        input logic signed [9:0] a,
        input logic signed [9:0] b,
        input logic              sub
    );
        logic [9:0] bm;
        bm = sub ? ~b : b;
        csel_addsub10 = csel10(a, bm, sub);
    endfunction

    function automatic logic signed [9:0] csel_add10_c2(
        input logic [9:0] a,
        input logic [9:0] b
    );
        logic [3:0] b0, b1_0, b1_1;
        logic [3:0] b2_0, b2_1;
        logic c3, c6;
        b0   = {1'b0, a[2:0]} + {1'b0, b[2:0]} + 4'd2;
        b1_0 = {1'b0, a[5:3]} + {1'b0, b[5:3]};
        b1_1 = {1'b0, a[5:3]} + {1'b0, b[5:3]} + 4'd1;
        b2_0 = a[9:6] + b[9:6];
        b2_1 = a[9:6] + b[9:6] + 4'd1;
        c3   = b0[3];
        c6   = b1_0[3] | (c3 & b1_1[3]);
        csel_add10_c2 = $signed({(c6 ? b2_1 : b2_0), (c3 ? b1_1[2:0] : b1_0[2:0]), b0[2:0]});
    endfunction

    logic signed [9:0] x10, y10, nx10, ny10, x0, y0, x1, y1, x2, y2, x3, y3;
    logic [9:0] nx3_3, nx3_6, ny3_3, ny3_6;
    logic [9:0] xs_csa, xc_csa, ys_csa, yc_csa;
    logic signed [9:0] xc, yc;
    logic x_pos_ovf, x_neg_ovf, y_pos_ovf, y_neg_ovf;

    assign x10  = {{2{x_in[7]}}, x_in};
    assign y10  = {{2{y_in[7]}}, y_in};
    assign nx10 = csel10(~x10, 10'd0, 1'b1);
    assign ny10 = csel10(~y10, 10'd0, 1'b1);

    always_comb begin
        case (angle[4:3])
            2'b00: begin x0 =  x10; y0 =  y10; end
            2'b01: begin x0 = ny10; y0 =  x10; end
            2'b10: begin x0 = nx10; y0 = ny10; end
            default: begin x0 = y10; y0 = nx10; end
        endcase

        x1 = csel_addsub10(x0, y0 >>> 1,  angle[2]);
        y1 = csel_addsub10(y0, x0 >>> 1, ~angle[2]);

        x2 = csel_addsub10(x1, y1 >>> 2,  angle[1]);
        y2 = csel_addsub10(y1, x1 >>> 2, ~angle[1]);

        x3 = csel_addsub10(x2, y2 >>> 3,  angle[0]);
        y3 = csel_addsub10(y2, x2 >>> 3, ~angle[0]);

        // Exact shift-add gain compensation `1 - 1/8 - 1/64 = 0.859375` via 3:2 CSA + 3+3+4 CSel CPA!
        nx3_3  = ~(x3 >>> 3);
        nx3_6  = ~(x3 >>> 6);
        xs_csa = x3 ^ nx3_3 ^ nx3_6;
        xc_csa = {((x3[8:0] & nx3_3[8:0]) | (x3[8:0] & nx3_6[8:0]) | (nx3_3[8:0] & nx3_6[8:0])), 1'b0};
        xc     = csel_add10_c2(xs_csa, xc_csa);

        ny3_3  = ~(y3 >>> 3);
        ny3_6  = ~(y3 >>> 6);
        ys_csa = y3 ^ ny3_3 ^ ny3_6;
        yc_csa = {((y3[8:0] & ny3_3[8:0]) | (y3[8:0] & ny3_6[8:0]) | (ny3_3[8:0] & ny3_6[8:0])), 1'b0};
        yc     = csel_add10_c2(ys_csa, yc_csa);

        x_pos_ovf = ~xc[9] & (xc[8] | xc[7]);
        x_neg_ovf =  xc[9] & ~(xc[8] & xc[7]);
        x_out = x_pos_ovf ? 8'sd127 : (x_neg_ovf ? -8'sd128 : xc[7:0]);

        y_pos_ovf = ~yc[9] & (yc[8] | yc[7]);
        y_neg_ovf =  yc[9] & ~(yc[8] & yc[7]);
        y_out = y_pos_ovf ? 8'sd127 : (y_neg_ovf ? -8'sd128 : yc[7:0]);
    end
endmodule
