// Pure-RTL Zero-Multiplier Optimal 5-Comparator 4-Key Bitonic Sorting Network
module bitonic_sort4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] k0, k1, k2, k3,
    output logic [7:0] s0_q, s1_q, s2_q, s3_q
);
    logic [7:0] a0, a1, a2, a3, b0, b1, b2, b3, c1, c2;

    always_comb begin
        if (k0 <= k1) begin a0 = k0; a1 = k1; end else begin a0 = k1; a1 = k0; end
        if (k2 <= k3) begin a2 = k2; a3 = k3; end else begin a2 = k3; a3 = k2; end
        if (a0 <= a2) begin b0 = a0; b2 = a2; end else begin b0 = a2; b2 = a0; end
        if (a1 <= a3) begin b1 = a1; b3 = a3; end else begin b1 = a3; b3 = a1; end
        if (b1 <= b2) begin c1 = b1; c2 = b2; end else begin c1 = b2; c2 = b1; end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_q <= 8'd0; s1_q <= 8'd0; s2_q <= 8'd0; s3_q <= 8'd0;
        end else if (en) begin
            s0_q <= b0; s1_q <= c1; s2_q <= c2; s3_q <= b3;
        end
    end
endmodule
