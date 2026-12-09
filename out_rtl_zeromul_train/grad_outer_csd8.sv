// Zero-Multiplier On-Chip Outer-Product Gradient Unit (v2: Direct Signed-CSD Single-Adder, 0 DSP48E2!)
module grad_outer_csd8 (
    input  logic signed [3:0] x4,
    input  logic signed [7:0] dy8,
    output logic signed [7:0] grad_delta
);
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [11:0] prod12;
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [11:0] d1, d2, d4, d8, nd1, nd2, nd4, nd8, a_term, b_term;

    assign d1  = {{4{dy8[7]}}, dy8};
    assign d2  = {{3{dy8[7]}}, dy8, 1'b0};
    assign d4  = {{2{dy8[7]}}, dy8, 2'b00};
    assign d8  = {dy8[7], dy8, 3'b000};
    assign nd1 = -d1;
    assign nd2 = nd1 <<< 1;
    assign nd4 = nd1 <<< 2;
    assign nd8 = nd1 <<< 3;

    // Direct signed 4-bit CSD decomposition: every x4 in [-8,+7] is a_term + b_term in ONE 12-bit adder!
    always_comb begin
        a_term = 12'sd0;
        b_term = 12'sd0;
        case (x4)
            4'sd1:  begin a_term = d1;  end
            4'sd2:  begin a_term = d2;  end
            4'sd3:  begin a_term = d4;  b_term = nd1; end
            4'sd4:  begin a_term = d4;  end
            4'sd5:  begin a_term = d4;  b_term = d1;  end
            4'sd6:  begin a_term = d8;  b_term = nd2; end
            4'sd7:  begin a_term = d8;  b_term = nd1; end
            -4'sd8: begin a_term = nd8; end
            -4'sd7: begin a_term = nd8; b_term = d1;  end
            -4'sd6: begin a_term = nd8; b_term = d2;  end
            -4'sd5: begin a_term = nd4; b_term = nd1; end
            -4'sd4: begin a_term = nd4; end
            -4'sd3: begin a_term = nd4; b_term = d1;  end
            -4'sd2: begin a_term = nd2; end
            -4'sd1: begin a_term = nd1; end
            default: begin a_term = 12'sd0; b_term = 12'sd0; end
        endcase
        prod12 = a_term + b_term;

        if (!prod12[11] && prod12[10])      grad_delta = 8'sd127;
        else if (prod12[11] && !prod12[10]) grad_delta = -8'sd128;
        else                                grad_delta = prod12[10:3];
    end
endmodule
