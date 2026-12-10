// Pure-RTL Zero-Multiplier Illumination-Invariant 8-Bit BRIEF Descriptor Extractor v2
// Parallel dual-diff abs (borrow-shared with desc[0..1]) + 4+4 CSel sum9 + continuous assign (0 iverilog sorry!)
module brief_desc_gen8 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] pa0, pa1, pa2, pa3, pa4, pa5, pa6, pa7,
    input  logic [7:0] pb0, pb1, pb2, pb3, pb4, pb5, pb6, pb7,
    input  logic [7:0] contrast_thresh,
    output logic [7:0] desc_q,
    output logic       contrast_ok_q
);
    // Parallel signed/unsigned dual-diff for lanes 0 and 1 (carry-out = pa >= pb!)
    wire [8:0] sub0_ab = {1'b0, pa0} + {1'b0, ~pb0} + 9'd1;
    wire [7:0] sub0_ba = pb0 - pa0;
    wire       ge0     = sub0_ab[8];
    wire [7:0] d0      = ge0 ? sub0_ab[7:0] : sub0_ba;

    wire [8:0] sub1_ab = {1'b0, pa1} + {1'b0, ~pb1} + 9'd1;
    wire [7:0] sub1_ba = pb1 - pa1;
    wire       ge1     = sub1_ab[8];
    wire [7:0] d1      = ge1 ? sub1_ab[7:0] : sub1_ba;

    wire [7:0] desc_c = {
        (pa7 >= pb7), (pa6 >= pb6), (pa5 >= pb5), (pa4 >= pb4),
        (pa3 >= pb3), (pa2 >= pb2), ge1, ge0
    };

    // 4+4 CSel for sum9 = d0 + d1 (only sum9[8:1] needed)
    /* verilator lint_off UNUSEDSIGNAL */
    wire [4:0] s_lo = {1'b0, d0[3:0]} + {1'b0, d1[3:0]};
    /* verilator lint_on UNUSEDSIGNAL */
    wire [4:0] s_h0 = {1'b0, d0[7:4]} + {1'b0, d1[7:4]};
    wire [4:0] s_h1 = {1'b0, d0[7:4]} + {1'b0, d1[7:4]} + 5'd1;
    wire [7:0] avg8 = {(s_lo[4] ? s_h1 : s_h0), s_lo[3:1]};
    wire       cok_c = (avg8 >= contrast_thresh);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            desc_q        <= 8'd0;
            contrast_ok_q <= 1'b0;
        end else if (en) begin
            desc_q        <= desc_c;
            contrast_ok_q <= cok_c;
        end
    end
endmodule
