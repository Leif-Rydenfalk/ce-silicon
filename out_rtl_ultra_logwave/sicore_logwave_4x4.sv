`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-LogWave v3 (4x4 LNS Multiplier-Free + 4+4+4+4 Prefix CSel 16-Bit Accumulator)
module sicore_logwave_4x4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        load_w,
    input  logic [79:0] w_in_flat,
    input  logic [19:0] act_west_flat,
    output logic [63:0] psum_south_flat,
    output logic [15:0] zero_skip_flags
);
    function automatic logic [15:0] csel_add16_cin(input logic [15:0] a, input logic [15:0] b, input logic cin);
        logic [4:0] n0, n1_0, n1_1, n2_0, n2_1;
        logic [3:0] n3_0, n3_1;
        logic c4, c8, c12;
        n0   = {1'b0, a[3:0]}   + {1'b0, b[3:0]}   + {4'd0, cin};
        n1_0 = {1'b0, a[7:4]}   + {1'b0, b[7:4]};
        n1_1 = {1'b0, a[7:4]}   + {1'b0, b[7:4]}   + 5'd1;
        n2_0 = {1'b0, a[11:8]}  + {1'b0, b[11:8]};
        n2_1 = {1'b0, a[11:8]}  + {1'b0, b[11:8]}  + 5'd1;
        n3_0 = a[15:12] + b[15:12];
        n3_1 = a[15:12] + b[15:12] + 4'd1;
        c4   = n0[4];
        c8   = n1_0[4] | (c4 & n1_1[4]);
        c12  = n2_0[4] | (c8 & n2_1[4]);
        csel_add16_cin = {(c12 ? n3_1 : n3_0), (c8 ? n2_1[3:0] : n2_0[3:0]), (c4 ? n1_1[3:0] : n1_0[3:0]), n0[3:0]};
    endfunction

    logic [4:0]  w_reg   [0:15];
    logic [4:0]  act_reg [0:15];
    logic [15:0] psm_reg [0:15];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : g_r
            for (c = 0; c < 4; c = c + 1) begin : g_c
                localparam int IDX = r * 4 + c;
                logic [4:0]  a_in;
                logic [15:0] p_in, mag16, b_op;
                logic        prod_nz, prod_neg, sub_cin;
                logic [3:0]  exp_sum;

                if (c == 0) begin : g_a0
                    assign a_in = act_west_flat[r*5 +: 5];
                end else begin : g_ac
                    assign a_in = act_reg[r*4 + (c - 1)];
                end
                if (r == 0) begin : g_p0
                    assign p_in = 16'd0;
                end else begin : g_pr
                    assign p_in = psm_reg[(r - 1)*4 + c];
                end

                assign prod_nz  = w_reg[IDX][4] && a_in[4];
                assign prod_neg = w_reg[IDX][3] ^ a_in[3];
                assign exp_sum  = {1'b0, w_reg[IDX][2:0]} + {1'b0, a_in[2:0]};
                assign mag16    = prod_nz ? (16'd1 << exp_sum) : 16'd0;
                assign sub_cin  = prod_nz & prod_neg;
                assign b_op     = mag16 ^ {16{sub_cin}};
                assign zero_skip_flags[IDX] = ~prod_nz;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 5'd0;
                        act_reg[IDX] <= 5'd0;
                        psm_reg[IDX] <= 16'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_in_flat[IDX*5 +: 5];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= csel_add16_cin(p_in, b_op, sub_cin);
                    end
                end
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : g_out
            assign psum_south_flat[c*16 +: 16] = psm_reg[12 + c];
        end
    endgenerate
endmodule
