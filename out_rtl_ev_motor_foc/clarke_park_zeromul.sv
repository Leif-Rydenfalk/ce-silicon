// Pure-RTL Zero-Multiplier 3-Phase Balanced Clarke + 8-Octant Rotor Park Transform
module clarke_park_zeromul (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic signed [7:0] ia, ib,
    input  logic        [2:0] oct,
    output logic signed [7:0] i_alpha_q, i_beta_q,
    output logic signed [7:0] id_q, iq_q
);
    function automatic logic signed [7:0] sat8(input logic signed [9:0] v);
        begin
            if (v > 10'sd127)       sat8 = 8'sd127;
            else if (v < -10'sd128) sat8 = -8'sd128;
            else                    sat8 = v[7:0];
        end
    endfunction

    function automatic logic signed [7:0] sneg8(input logic signed [7:0] v);
        begin
            sneg8 = sat8(-$signed({{2{v[7]}}, v}));
        end
    endfunction

    logic signed [9:0] sum_ab, ibeta10, sd, sq, d45_10, q45_10;
    logic signed [7:0] ibeta_c, d0, q0, d1, q1, id_c, iq_c;

    always_comb begin
        sum_ab  = $signed({{2{ia[7]}}, ia}) + $signed({{1{ib[7]}}, ib, 1'b0});
        ibeta10 = (sum_ab >>> 1) + (sum_ab >>> 4) + (sum_ab >>> 6);
        ibeta_c = sat8(ibeta10);

        sd     = $signed({{2{ia[7]}}, ia}) + $signed({{2{ibeta_c[7]}}, ibeta_c});
        sq     = $signed({{2{ibeta_c[7]}}, ibeta_c}) - $signed({{2{ia[7]}}, ia});
        d45_10 = (sd >>> 1) + (sd >>> 2) - (sd >>> 5);
        q45_10 = (sq >>> 1) + (sq >>> 2) - (sq >>> 5);

        d0 = oct[0] ? sat8(d45_10) : ia;
        q0 = oct[0] ? sat8(q45_10) : ibeta_c;

        d1 = oct[1] ? q0 : d0;
        q1 = oct[1] ? sneg8(d0) : q0;

        id_c = oct[2] ? sneg8(d1) : d1;
        iq_c = oct[2] ? sneg8(q1) : q1;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            i_alpha_q <= 8'sd0; i_beta_q <= 8'sd0;
            id_q      <= 8'sd0; iq_q     <= 8'sd0;
        end else if (en) begin
            i_alpha_q <= ia;
            i_beta_q  <= ibeta_c;
            id_q      <= id_c;
            iq_q      <= iq_c;
        end
    end
endmodule
