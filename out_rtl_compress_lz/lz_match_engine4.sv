// Pure-RTL Zero-Multiplier 4-Slot Parallel LZ77 Sliding-Window Matcher (0 DSP48E2)
module lz_match_engine4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        dict_we,
    input  logic [1:0]  dict_slot,
    input  logic [15:0] dict_sym,
    input  logic        dict_valid,
    input  logic [15:0] sym_in,
    output logic        match_hit_q,
    output logic [1:0]  match_dist_q,
    output logic [15:0] literal_sym_q
);
    logic [15:0] syms  [0:3];
    logic [3:0]  valid_b;
    logic [3:0]  m;
    logic        hit_c;
    logic [1:0]  dist_c;

    always_comb begin
        m[0] = valid_b[0] && (syms[0] == sym_in);
        m[1] = valid_b[1] && (syms[1] == sym_in);
        m[2] = valid_b[2] && (syms[2] == sym_in);
        m[3] = valid_b[3] && (syms[3] == sym_in);
        hit_c = |m;
        if (m[0])      dist_c = 2'd0;
        else if (m[1]) dist_c = 2'd1;
        else if (m[2]) dist_c = 2'd2;
        else if (m[3]) dist_c = 2'd3;
        else           dist_c = 2'd0;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_b       <= 4'd0;
            syms[0]       <= 16'd0; syms[1] <= 16'd0; syms[2] <= 16'd0; syms[3] <= 16'd0;
            match_hit_q   <= 1'b0;
            match_dist_q  <= 2'd0;
            literal_sym_q <= 16'd0;
        end else begin
            if (dict_we) begin
                syms[dict_slot]    <= dict_sym;
                valid_b[dict_slot] <= dict_valid;
            end
            if (en) begin
                match_hit_q   <= hit_c;
                match_dist_q  <= dist_c;
                literal_sym_q <= sym_in;
            end
        end
    end
endmodule
