`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-LogWave (4x4 LNS Multiplier-Free + Zero-Skip Array)
module sicore_logwave_4x4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        load_w,
    input  logic [79:0] w_in_flat,
    input  logic [19:0] act_west_flat,
    output logic [63:0] psum_south_flat,
    output logic [15:0] zero_skip_flags
);
    logic [4:0]  w_reg   [0:15];
    logic [4:0]  act_reg [0:15];
    logic [15:0] psm_reg [0:15];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : g_r
            for (c = 0; c < 4; c = c + 1) begin : g_c
                localparam int IDX = r * 4 + c;
                logic [4:0]  a_in;
                logic [15:0] p_in, mag16, term16;
                logic        prod_nz, prod_neg;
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
                assign term16   = prod_neg ? (~mag16 + 16'd1) : mag16;
                assign zero_skip_flags[IDX] = ~prod_nz;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 5'd0;
                        act_reg[IDX] <= 5'd0;
                        psm_reg[IDX] <= 16'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_in_flat[IDX*5 +: 5];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= p_in + term16;
                    end
                end
            end
        end
        for (c = 0; c < 4; c = c + 1) begin : g_out
            assign psum_south_flat[c*16 +: 16] = psm_reg[12 + c];
        end
    endgenerate
endmodule
