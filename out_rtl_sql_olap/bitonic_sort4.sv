// Pure-RTL Zero-Multiplier 1-Level 6-Pair Parallel Rank-Sort4 Network v2 (replaces 3 serial comparator stages!)
module bitonic_sort4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] k0, k1, k2, k3,
    output logic [7:0] s0_q, s1_q, s2_q, s3_q
);
    // All 6 pairwise comparisons evaluated in parallel (1 comparator level!)
    wire le01 = (k0 <= k1);
    wire le02 = (k0 <= k2);
    wire le03 = (k0 <= k3);
    wire le12 = (k1 <= k2);
    wire le13 = (k1 <= k3);
    wire le23 = (k2 <= k3);

    // Strict total-order predecessor bits (a,b,c) for each key -> exact bijection {r0,r1,r2,r3}={0,1,2,3}
    wire a0 = ~le01, b0 = ~le02, c0 = ~le03;
    wire a1 =  le01, b1 = ~le12, c1 = ~le13;
    wire a2 =  le02, b2 =  le12, c2 = ~le23;
    wire a3 =  le03, b3 =  le13, c3 =  le23;

    // One-hot rank indicators r_i == 0, 1, 2, 3
    wire r0_0 = ~a0 & ~b0 & ~c0;
    wire r0_1 = (a0 & ~b0 & ~c0) | (~a0 & b0 & ~c0) | (~a0 & ~b0 & c0);
    wire r0_2 = (a0 &  b0 & ~c0) | ( a0 & ~b0 & c0) | (~a0 &  b0 & c0);
    wire r0_3 =  a0 &  b0 &  c0;

    wire r1_0 = ~a1 & ~b1 & ~c1;
    wire r1_1 = (a1 & ~b1 & ~c1) | (~a1 & b1 & ~c1) | (~a1 & ~b1 & c1);
    wire r1_2 = (a1 &  b1 & ~c1) | ( a1 & ~b1 & c1) | (~a1 &  b1 & c1);
    wire r1_3 =  a1 &  b1 &  c1;

    wire r2_0 = ~a2 & ~b2 & ~c2;
    wire r2_1 = (a2 & ~b2 & ~c2) | (~a2 & b2 & ~c2) | (~a2 & ~b2 & c2);
    wire r2_2 = (a2 &  b2 & ~c2) | ( a2 & ~b2 & c2) | (~a2 &  b2 & c2);
    wire r2_3 =  a2 &  b2 &  c2;

    wire r3_0 = ~a3 & ~b3 & ~c3;
    wire r3_1 = (a3 & ~b3 & ~c3) | (~a3 & b3 & ~c3) | (~a3 & ~b3 & c3);
    wire r3_2 = (a3 &  b3 & ~c3) | ( a3 & ~b3 & c3) | (~a3 &  b3 & c3);
    wire r3_3 =  a3 &  b3 &  c3;

    wire [7:0] s0_c = ({8{r0_0}} & k0) | ({8{r1_0}} & k1) | ({8{r2_0}} & k2) | ({8{r3_0}} & k3);
    wire [7:0] s1_c = ({8{r0_1}} & k0) | ({8{r1_1}} & k1) | ({8{r2_1}} & k2) | ({8{r3_1}} & k3);
    wire [7:0] s2_c = ({8{r0_2}} & k0) | ({8{r1_2}} & k1) | ({8{r2_2}} & k2) | ({8{r3_2}} & k3);
    wire [7:0] s3_c = ({8{r0_3}} & k0) | ({8{r1_3}} & k1) | ({8{r2_3}} & k2) | ({8{r3_3}} & k3);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s0_q <= 8'd0; s1_q <= 8'd0; s2_q <= 8'd0; s3_q <= 8'd0;
        end else if (en) begin
            s0_q <= s0_c; s1_q <= s1_c; s2_q <= s2_c; s3_q <= s3_c;
        end
    end
endmodule
