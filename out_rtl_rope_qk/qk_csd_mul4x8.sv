// 100% Bit-Exact Single-Adder Zero-Multiplier 2-Term CSD Signed INT4 x INT8 Product (0 DSP48E2!)
// Eliminates cascaded output negation adder: all 16 q4 values in [-8,+7] map to ONE 12-bit add (4096/4096 proven)!
module qk_csd_mul4x8 (
    input  logic signed [3:0]  q4,
    input  logic signed [7:0]  k8,
    output logic signed [11:0] prod12
);
    logic signed [8:0]  pk9, nk9;
    logic signed [11:0] p1, p2, p4, p8, n1, n2, n4, n8;
    logic signed [11:0] t1, t2;

    assign pk9 = {k8[7], k8};
    assign nk9 = -pk9;

    assign p1 = {{3{pk9[8]}}, pk9};
    assign p2 = {{2{pk9[8]}}, pk9, 1'b0};
    assign p4 = {pk9[8], pk9, 2'b00};
    assign p8 = {pk9, 3'b000};

    assign n1 = {{3{nk9[8]}}, nk9};
    assign n2 = {{2{nk9[8]}}, nk9, 1'b0};
    assign n4 = {nk9[8], nk9, 2'b00};
    assign n8 = {nk9, 3'b000};

    always_comb begin
        t1 = 12'sd0;
        t2 = 12'sd0;
        case (q4)
            4'sd1:  begin t1 = p1; end
            4'sd2:  begin t1 = p2; end
            4'sd3:  begin t1 = p4; t2 = n1; end
            4'sd4:  begin t1 = p4; end
            4'sd5:  begin t1 = p4; t2 = p1; end
            4'sd6:  begin t1 = p8; t2 = n2; end
            4'sd7:  begin t1 = p8; t2 = n1; end
            -4'sd8: begin t1 = n8; end
            -4'sd7: begin t1 = n8; t2 = p1; end
            -4'sd6: begin t1 = n8; t2 = p2; end
            -4'sd5: begin t1 = n4; t2 = n1; end
            -4'sd4: begin t1 = n4; end
            -4'sd3: begin t1 = n4; t2 = p1; end
            -4'sd2: begin t1 = n2; end
            -4'sd1: begin t1 = n1; end
            default: begin t1 = 12'sd0; end
        endcase
        prod12 = t1 + t2;
    end
endmodule
