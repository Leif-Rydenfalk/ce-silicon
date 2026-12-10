// Pure-RTL Zero-Multiplier 4-Landmark ORB Binary Hamming Matcher + Lowe's Ratio Test v2
// Balanced 2x4-bit LUT popcount + 1-level 6-pair parallel Top-2 tournament (0 iverilog sorry!)
module orb_hamming_match4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic       bank_we,
    input  logic [1:0] bank_slot,
    input  logic [7:0] bank_desc,
    input  logic [7:0] query_desc,
    input  logic [2:0] ratio_margin,
    output logic [1:0] best_id_q,
    output logic [3:0] best1_dist_q,
    output logic [3:0] best2_dist_q,
    output logic       ratio_pass_q
);
    logic [7:0] bank [0:3];
    wire  [3:0] d [0:3];

    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : g_pop
            wire [7:0] x  = bank[k] ^ query_desc;
            // Balanced 2x4-bit exact LUT popcount
            wire p0a = x[0] ^ x[1]; wire g0a = x[0] & x[1];
            wire p1a = x[2] ^ x[3]; wire g1a = x[2] & x[3];
            wire [2:0] pa = {g0a & g1a, (g0a ^ g1a) | (p0a & p1a), p0a ^ p1a};

            wire p0b = x[4] ^ x[5]; wire g0b = x[4] & x[5];
            wire p1b = x[6] ^ x[7]; wire g1b = x[6] & x[7];
            wire [2:0] pb = {g0b & g1b, (g0b ^ g1b) | (p0b & p1b), p0b ^ p1b};

            assign d[k] = {1'b0, pa} + {1'b0, pb};
        end
    endgenerate

    // 1-level 6-pair parallel comparator matrix (strict lower-index tie-break: d[i] <= d[j])
    wire le01 = (d[0] <= d[1]);
    wire le02 = (d[0] <= d[2]);
    wire le03 = (d[0] <= d[3]);
    wire le12 = (d[1] <= d[2]);
    wire le13 = (d[1] <= d[3]);
    wire le23 = (d[2] <= d[3]);

    // Exact one-hot Top-1 winner
    wire w0 =  le01 &  le02 &  le03;
    wire w1 = ~le01 &  le12 &  le13;
    wire w2 = ~le02 & ~le12 &  le23;
    wire w3 = ~le03 & ~le13 & ~le23;

    wire [1:0] best_id_c = {(w2 | w3), (w1 | w3)};
    wire [3:0] best1_c   = ({4{w0}} & d[0]) | ({4{w1}} & d[1]) | ({4{w2}} & d[2]) | ({4{w3}} & d[3]);

    // Exact 3-way min of the remaining 3 elements (using the SAME 6 precomputed pair bits!)
    wire [3:0] r0_min = ( le12 &  le13) ? d[1] : ((~le12 &  le23) ? d[2] : d[3]); // when w0
    wire [3:0] r1_min = ( le02 &  le03) ? d[0] : ((~le02 &  le23) ? d[2] : d[3]); // when w1
    wire [3:0] r2_min = ( le01 &  le03) ? d[0] : ((~le01 &  le13) ? d[1] : d[3]); // when w2
    wire [3:0] r3_min = ( le01 &  le02) ? d[0] : ((~le01 &  le12) ? d[1] : d[2]); // when w3
    wire [3:0] best2_c = ({4{w0}} & r0_min) | ({4{w1}} & r1_min) | ({4{w2}} & r2_min) | ({4{w3}} & r3_min);

    wire ratio_c = ({1'b0, best1_c} + {2'd0, ratio_margin}) <= {1'b0, best2_c};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bank[0] <= 8'd0; bank[1] <= 8'd0; bank[2] <= 8'd0; bank[3] <= 8'd0;
            best_id_q    <= 2'd0;
            best1_dist_q <= 4'd0;
            best2_dist_q <= 4'd0;
            ratio_pass_q <= 1'b0;
        end else begin
            if (bank_we) bank[bank_slot] <= bank_desc;
            if (en) begin
                best_id_q    <= best_id_c;
                best1_dist_q <= best1_c;
                best2_dist_q <= best2_c;
                ratio_pass_q <= ratio_c;
            end
        end
    end
endmodule
