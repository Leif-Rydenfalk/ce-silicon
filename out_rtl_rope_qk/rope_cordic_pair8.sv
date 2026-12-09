// Zero-Multiplier 3-Stage Shift-Add CORDIC RoPE Unit (0 multipliers, 0 sin/cos LUT ROMs!)
module rope_cordic_pair8 (
    input  logic signed [7:0] x_in,
    input  logic signed [7:0] y_in,
    input  logic        [4:0] angle,
    output logic signed [7:0] x_out,
    output logic signed [7:0] y_out
);
    logic signed [9:0] x10, y10, x0, y0, x1, y1, x2, y2, x3, y3, xc, yc;
    assign x10 = {{2{x_in[7]}}, x_in};
    assign y10 = {{2{y_in[7]}}, y_in};

    always_comb begin
        case (angle[4:3])
            2'b00: begin x0 =  x10; y0 =  y10; end
            2'b01: begin x0 = -y10; y0 =  x10; end
            2'b10: begin x0 = -x10; y0 = -y10; end
            default: begin x0 = y10; y0 = -x10; end
        endcase

        if (angle[2]) begin
            x1 = x0 - (y0 >>> 1);
            y1 = y0 + (x0 >>> 1);
        end else begin
            x1 = x0 + (y0 >>> 1);
            y1 = y0 - (x0 >>> 1);
        end

        if (angle[1]) begin
            x2 = x1 - (y1 >>> 2);
            y2 = y1 + (x1 >>> 2);
        end else begin
            x2 = x1 + (y1 >>> 2);
            y2 = y1 - (x1 >>> 2);
        end

        if (angle[0]) begin
            x3 = x2 - (y2 >>> 3);
            y3 = y2 + (x2 >>> 3);
        end else begin
            x3 = x2 + (y2 >>> 3);
            y3 = y2 - (x2 >>> 3);
        end

        // Exact shift-add gain compensation `1 - 1/8 - 1/64 = 0.859375` (0.19% from exact 1/G_3!)
        xc = (x3 - (x3 >>> 3)) - (x3 >>> 6);
        yc = (y3 - (y3 >>> 3)) - (y3 >>> 6);

        if (xc > 10'sd127)       x_out = 8'sd127;
        else if (xc < -10'sd128) x_out = -8'sd128;
        else                     x_out = xc[7:0];

        if (yc > 10'sd127)       y_out = 8'sd127;
        else if (yc < -10'sd128) y_out = -8'sd128;
        else                     y_out = yc[7:0];
    end
endmodule
