// Zero-Multiplier, Zero-Divider, Zero-Sqrt 4-Channel L1 Shift Pre-Normalizer (0 DSP48E2!)
module l1_shift_norm4 (
    input  logic [31:0] x_flat,
    output logic [9:0]  l1_sum,
    output logic [31:0] y_flat
);
    logic signed [7:0] x [0:3];
    logic [8:0]        ax [0:3];

    function automatic logic signed [7:0] l1_lane_norm(
        input logic signed [7:0] xv,
        input logic [9:0]        den10
    );
        logic signed [15:0] x16, base, qtr, refv;
        logic [3:0] msb;
        logic half_bit;
        if (den10 == 10'd0) begin
            l1_lane_norm = 8'sd0;
        end else begin
            x16 = {xv[7], xv, 7'b0000000};
            if      (den10[9]) begin msb = 4'd9; half_bit = den10[8]; end
            else if (den10[8]) begin msb = 4'd8; half_bit = den10[7]; end
            else if (den10[7]) begin msb = 4'd7; half_bit = den10[6]; end
            else if (den10[6]) begin msb = 4'd6; half_bit = den10[5]; end
            else if (den10[5]) begin msb = 4'd5; half_bit = den10[4]; end
            else if (den10[4]) begin msb = 4'd4; half_bit = den10[3]; end
            else if (den10[3]) begin msb = 4'd3; half_bit = den10[2]; end
            else if (den10[2]) begin msb = 4'd2; half_bit = den10[1]; end
            else if (den10[1]) begin msb = 4'd1; half_bit = den10[0]; end
            else               begin msb = 4'd0; half_bit = 1'b0;     end
            base = x16 >>> msb;
            qtr  = half_bit ? (x16 >>> (msb + 4'd2)) : 16'sd0;
            refv = base - qtr;
            if (refv > 16'sd127)       l1_lane_norm = 8'sd127;
            else if (refv < -16'sd128) l1_lane_norm = -8'sd128;
            else                       l1_lane_norm = refv[7:0];
        end
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [8:0] x9;
            x[i]  = x_flat[i*8 +: 8];
            x9    = {x[i][7], x[i]};
            ax[i] = x[i][7] ? (-x9) : x9;
        end
        l1_sum = {1'b0, ax[0]} + {1'b0, ax[1]} + {1'b0, ax[2]} + {1'b0, ax[3]};
        for (int i = 0; i < 4; i = i + 1) begin
            y_flat[i*8 +: 8] = l1_lane_norm(x[i], l1_sum);
        end
    end
endmodule
