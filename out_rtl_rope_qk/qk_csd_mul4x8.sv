// 100% Bit-Exact Zero-Multiplier 2-Term CSD Signed INT4 x INT8 Product (0 DSP48E2!)
module qk_csd_mul4x8 (
    input  logic signed [3:0]  q4,
    input  logic signed [7:0]  k8,
    output logic signed [11:0] prod12
);
    logic        q_neg;
    logic [3:0]  abs_q;
    logic signed [11:0] k1, k2, k4, k8s, t1, t2, pos_prod;
    logic        t2_sub;

    assign q_neg = q4[3];
    assign abs_q = q_neg ? (~q4 + 4'd1) : q4;
    assign k1  = {{4{k8[7]}}, k8};
    assign k2  = {{3{k8[7]}}, k8, 1'b0};
    assign k4  = {{2{k8[7]}}, k8, 2'b00};
    assign k8s = {k8[7], k8, 3'b000};

    always_comb begin
        t1 = 12'sd0;
        t2 = 12'sd0;
        t2_sub = 1'b0;
        case (abs_q)
            4'd1: begin t1 = k1;  end
            4'd2: begin t1 = k2;  end
            4'd3: begin t1 = k4;  t2 = k1; t2_sub = 1'b1; end
            4'd4: begin t1 = k4;  end
            4'd5: begin t1 = k4;  t2 = k1; t2_sub = 1'b0; end
            4'd6: begin t1 = k8s; t2 = k2; t2_sub = 1'b1; end
            4'd7: begin t1 = k8s; t2 = k1; t2_sub = 1'b1; end
            4'd8: begin t1 = k8s; end
            default: begin t1 = 12'sd0; end
        endcase
        pos_prod = t2_sub ? (t1 - t2) : (t1 + t2);
        prod12 = q_neg ? -pos_prod : pos_prod;
    end
endmodule
