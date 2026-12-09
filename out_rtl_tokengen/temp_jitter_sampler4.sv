// Zero-Multiplier Hardware Greedy ArgMax & Shift-Temperature Token Sampler v2 (0 DSP48E2!)
// Split into Stage 1 (4x Shift-Jitter + SatAdd8) and Stage 2 (Balanced 4-Way Signed ArgMax)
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
        if (s > 9'sd127)       sat_add8 = 8'sd127;
        else if (s < -9'sd128) sat_add8 = -8'sd128;
        else                   sat_add8 = s[7:0];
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

module temp_jitter_s2 (
    input  logic [31:0]       eff_flat,
    output logic [1:0]        win_id,
    output logic signed [7:0] win_score
);
    logic signed [7:0] e0, e1, e2, e3;
    logic signed [7:0] sc01, sc23;
    logic [1:0]        id01, id23;

    always_comb begin
        e0 = eff_flat[7:0];
        e1 = eff_flat[15:8];
        e2 = eff_flat[23:16];
        e3 = eff_flat[31:24];
        if (e0 >= e1) begin sc01 = e0; id01 = 2'd0; end
        else          begin sc01 = e1; id01 = 2'd1; end

        if (e2 >= e3) begin sc23 = e2; id23 = 2'd2; end
        else          begin sc23 = e3; id23 = 2'd3; end

        if (sc01 >= sc23) begin win_score = sc01; win_id = id01; end
        else              begin win_score = sc23; win_id = id23; end
    end
endmodule
/* verilator lint_on DECLFILENAME */
