// Pure-RTL Zero-Multiplier Illumination-Invariant 8-Bit BRIEF Descriptor Extractor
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
    logic [7:0] desc_c;
    logic [7:0] d0, d1;
    /* verilator lint_off UNUSEDSIGNAL */
    logic [8:0] sum9;
    /* verilator lint_on UNUSEDSIGNAL */
    logic       cok_c;

    always_comb begin
        desc_c = {
            (pa7 >= pb7), (pa6 >= pb6), (pa5 >= pb5), (pa4 >= pb4),
            (pa3 >= pb3), (pa2 >= pb2), (pa1 >= pb1), (pa0 >= pb0)
        };
        d0    = (pa0 >= pb0) ? (pa0 - pb0) : (pb0 - pa0);
        d1    = (pa1 >= pb1) ? (pa1 - pb1) : (pb1 - pa1);
        sum9  = {1'b0, d0} + {1'b0, d1};
        cok_c = (sum9[8:1] >= contrast_thresh);
    end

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
