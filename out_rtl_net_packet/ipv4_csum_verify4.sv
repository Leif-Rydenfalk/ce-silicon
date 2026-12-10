// Pure-RTL Zero-Multiplier RFC 1071 Ones'-Complement IPv4/UDP Checksum Engine v2
// End-Around-Carry (EAC) 4:2 CSA + single speculative 4+4+4+4 Carry-Select EAC adder (replaces 4 serial 16-bit adders!)
module ipv4_csum_verify4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic [15:0] w0, w1, w2, w3,
    output logic [15:0] csum_q,
    output logic        hdr_valid_q
);
    // 4:2 End-Around-Carry CSA (bit-15 carry wraps directly to bit 0 mod 2^16-1!)
    wire [15:0] s1     = w0 ^ w1 ^ w2;
    wire [15:0] raw_c1 = (w0 & w1) | (w0 & w2) | (w1 & w2);
    wire [15:0] c1     = {raw_c1[14:0], raw_c1[15]};

    wire [15:0] s2     = s1 ^ c1 ^ w3;
    wire [15:0] raw_c2 = (s1 & c1) | (s1 & w3) | (c1 & w3);
    wire [15:0] c2     = {raw_c2[14:0], raw_c2[15]};

    // Single speculative 4+4+4+4 Carry-Select adder computing BOTH (s2+c2+0) and (s2+c2+1) in parallel!
    wire [4:0] b0_0 = {1'b0, s2[3:0]}   + {1'b0, c2[3:0]};
    wire [4:0] b0_1 = {1'b0, s2[3:0]}   + {1'b0, c2[3:0]}   + 5'd1;
    wire [4:0] b1_0 = {1'b0, s2[7:4]}   + {1'b0, c2[7:4]};
    wire [4:0] b1_1 = {1'b0, s2[7:4]}   + {1'b0, c2[7:4]}   + 5'd1;
    wire [4:0] b2_0 = {1'b0, s2[11:8]}  + {1'b0, c2[11:8]};
    wire [4:0] b2_1 = {1'b0, s2[11:8]}  + {1'b0, c2[11:8]}  + 5'd1;
    wire [4:0] b3_0 = {1'b0, s2[15:12]} + {1'b0, c2[15:12]};
    wire [4:0] b3_1 = {1'b0, s2[15:12]} + {1'b0, c2[15:12]} + 5'd1;

    // 2-level parallel carry chain for cin=0 (determines EAC wrap) and cin=1
    wire c4_0  = b0_0[4];
    wire c8_0  = c4_0  ? b1_1[4] : b1_0[4];
    wire c12_0 = c8_0  ? b2_1[4] : b2_0[4];
    wire eac   = c12_0 ? b3_1[4] : b3_0[4];

    wire c4_1  = b0_1[4];
    wire c8_1  = c4_1  ? b1_1[4] : b1_0[4];
    wire c12_1 = c8_1  ? b2_1[4] : b2_0[4];

    // Select final nibbles with EAC folded in O(1)!
    wire [3:0] n0 = eac ? b0_1[3:0] : b0_0[3:0];
    wire [3:0] n1 = (eac ? c4_1  : c4_0)  ? b1_1[3:0] : b1_0[3:0];
    wire [3:0] n2 = (eac ? c8_1  : c8_0)  ? b2_1[3:0] : b2_0[3:0];
    wire [3:0] n3 = (eac ? c12_1 : c12_0) ? b3_1[3:0] : b3_0[3:0];

    wire [15:0] tot   = {n3, n2, n1, n0};
    wire [15:0] csum  = ~tot;
    wire        valid = &tot;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            csum_q      <= 16'd0;
            hdr_valid_q <= 1'b0;
        end else if (en) begin
            csum_q      <= csum;
            hdr_valid_q <= valid;
        end
    end
endmodule
