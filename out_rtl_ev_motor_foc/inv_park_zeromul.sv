// Pure-RTL Zero-Multiplier 8-Octant Inverse Park Transform (rotating d/q frame -> stationary alpha/beta frame).
// Exact inverse rotation of the forward Park stage in clarke_park_zeromul.sv, for theta = oct * 45 degrees:
//   alpha = d*cos(theta) - q*sin(theta)
//   beta  = d*sin(theta) + q*cos(theta)
// Rotations by 180 and 90 degrees are exact (negate / swap, saturating -128 -> +127);
// the 45 degree stage uses cos(45) = sin(45) ~ 23/32 = 1/2 + 1/4 - 1/32 = 0.71875 (true value 0.70711, +1.65 %).
// Purely combinational. Order is the reverse of the forward transform: undo 180, undo 90, undo 45.
module inv_park_zeromul (
    input  logic signed [7:0] d_in, q_in,
    input  logic        [2:0] oct,
    output logic signed [7:0] alpha_o, beta_o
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

    logic signed [9:0] sd, sq, a45_10, b45_10;
    logic signed [7:0] d1, q1, a1, b1;

    always_comb begin
        // undo the 180 degree stage
        d1 = oct[2] ? sneg8(d_in) : d_in;
        q1 = oct[2] ? sneg8(q_in) : q_in;
        // undo the 90 degree stage: (a, b) = (-q, d)
        a1 = oct[1] ? sneg8(q1) : d1;
        b1 = oct[1] ? d1        : q1;
        // undo the 45 degree stage: alpha = k (a - b), beta = k (a + b)
        sd     = $signed({{2{a1[7]}}, a1}) - $signed({{2{b1[7]}}, b1});
        sq     = $signed({{2{a1[7]}}, a1}) + $signed({{2{b1[7]}}, b1});
        a45_10 = (sd >>> 1) + (sd >>> 2) - (sd >>> 5);
        b45_10 = (sq >>> 1) + (sq >>> 2) - (sq >>> 5);
        alpha_o = oct[0] ? sat8(a45_10) : a1;
        beta_o  = oct[0] ? sat8(b45_10) : b1;
    end
endmodule
