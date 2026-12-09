// Zero-Multiplier On-Chip Outer-Product Gradient Unit: sat_i8((x4 * dy8) >>> 3) (0 DSP48E2!)
module grad_outer_csd8 (
    input  logic signed [3:0] x4,
    input  logic signed [7:0] dy8,
    output logic signed [7:0] grad_delta
);
    logic        x_neg;
    logic [3:0]  abs_x;
    /* verilator lint_off UNUSEDSIGNAL */
    logic signed [11:0] prod12;
    /* verilator lint_on UNUSEDSIGNAL */
    logic signed [11:0] d1, d2, d4, d8, t1, t2, pos_p;
    logic        t2_sub;

    assign x_neg = x4[3];
    assign abs_x = x_neg ? (~x4 + 4'd1) : x4;
    assign d1 = {{4{dy8[7]}}, dy8};
    assign d2 = {{3{dy8[7]}}, dy8, 1'b0};
    assign d4 = {{2{dy8[7]}}, dy8, 2'b00};
    assign d8 = {dy8[7], dy8, 3'b000};

    always_comb begin
        t1 = 12'sd0; t2 = 12'sd0; t2_sub = 1'b0;
        case (abs_x)
            4'd1: begin t1 = d1; end
            4'd2: begin t1 = d2; end
            4'd3: begin t1 = d4; t2 = d1; t2_sub = 1'b1; end
            4'd4: begin t1 = d4; end
            4'd5: begin t1 = d4; t2 = d1; t2_sub = 1'b0; end
            4'd6: begin t1 = d8; t2 = d2; t2_sub = 1'b1; end
            4'd7: begin t1 = d8; t2 = d1; t2_sub = 1'b1; end
            4'd8: begin t1 = d8; end
            default: begin t1 = 12'sd0; end
        endcase
        pos_p  = t2_sub ? (t1 - t2) : (t1 + t2);
        prod12 = x_neg ? -pos_p : pos_p;

        if (!prod12[11] && prod12[10])      grad_delta = 8'sd127;
        else if (prod12[11] && !prod12[10]) grad_delta = -8'sd128;
        else                                grad_delta = prod12[10:3];
    end
endmodule
