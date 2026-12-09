// Zero-Multiplier Hardware Greedy ArgMax & Shift-Temperature Token Sampler v3 (0 DSP48E2!)
// Split into Stage 1 (4x Shift-Jitter + 1-XOR SatAdd8) and Stage 2 (Single-Level 6-Pair Signed ArgMax)
module temp_jitter_sampler4 (
    input  logic [31:0] logits_flat,
    input  logic [1:0]  temp_sel,
    input  logic [15:0] rng16,
    output logic [1:0]  win_id,
    output logic signed [7:0] win_score
);
    logic [31:0] eff_flat;
    temp_jitter_s1 u_s1 (.logits_flat(logits_flat), .temp_sel(temp_sel), .rng16(rng16), .eff_flat(eff_flat));
    temp_jitter_s2 u_s2 (.eff_flat(eff_flat), .win_id(win_id), .win_score(win_score));
endmodule

/* verilator lint_off DECLFILENAME */
module temp_jitter_s1 (
    input  logic [31:0] logits_flat,
    input  logic [1:0]  temp_sel,
    input  logic [15:0] rng16,
    output logic [31:0] eff_flat
);
    function automatic logic signed [7:0] sat_add8(input logic signed [7:0] a, input logic signed [7:0] b);
        logic signed [8:0] s;
        s = {a[7], a} + {b[7], b};
        sat_add8 = (s[8] ^ s[7]) ? (s[8] ? -8'sd128 : 8'sd127) : s[7:0];
    endfunction

    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [7:0] lv, jit;
            logic signed [3:0] nib;
            lv  = logits_flat[i*8 +: 8];
            nib = rng16[i*4 +: 4];
            case (temp_sel)
                2'b00:   jit = 8'sd0;
                2'b01:   jit = {{4{nib[3]}}, nib};
                2'b10:   jit = {{3{nib[3]}}, nib, 1'b0};
                default: jit = {{2{nib[3]}}, nib, 2'b00};
            endcase
            eff_flat[i*8 +: 8] = sat_add8(lv, jit);
        end
    end
endmodule

// Single-level 6-pair parallel signed comparator tournament + 1-hot select!
module temp_jitter_s2 (
    input  logic [31:0]       eff_flat,
    output logic [1:0]        win_id,
    output logic signed [7:0] win_score
);
    logic signed [7:0] e0, e1, e2, e3;

    always_comb begin
        logic c01, c02, c03, c12, c13, c23;
        logic w0, w1, w2, w3;
        e0 = eff_flat[7:0];
        e1 = eff_flat[15:8];
        e2 = eff_flat[23:16];
        e3 = eff_flat[31:24];
        c01 = (e0 >= e1);
        c02 = (e0 >= e2);
        c03 = (e0 >= e3);
        c12 = (e1 >= e2);
        c13 = (e1 >= e3);
        c23 = (e2 >= e3);
        w0 =  c01 &  c02 &  c03;
        w1 = ~c01 &  c12 &  c13;
        w2 = ~c02 & ~c12 &  c23;
        w3 = ~c03 & ~c13 & ~c23;
        win_id    = {w2 | w3, w1 | w3};
        win_score = (w0 ? e0 : 8'sd0) | (w1 ? e1 : 8'sd0) | (w2 ? e2 : 8'sd0) | (w3 ? e3 : 8'sd0);
    end
endmodule
/* verilator lint_on DECLFILENAME */
