`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: SiCore-XnorPop (4x8 x 8-Wide XNOR-Popcount = 512 ops/cyc, 0 Multipliers!)
module sicore_xnorpop_4x8 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         load_w,
    input  logic [255:0] w_in_flat,
    input  logic [31:0]  act_west_flat,
    output logic [63:0]  psum_south_flat
);
    logic [7:0] w_reg   [0:31];
    logic [7:0] act_reg [0:31];
    logic [7:0] psm_reg [0:31];

    genvar r, c;
    generate
        for (r = 0; r < 4; r = r + 1) begin : g_r
            for (c = 0; c < 8; c = c + 1) begin : g_c
                localparam int IDX = r * 8 + c;
                logic [7:0] a_in, p_in, xnor_v, dot8;
                logic [3:0] pop4;

                if (c == 0) begin : g_a0
                    assign a_in = act_west_flat[r*8 +: 8];
                end else begin : g_ac
                    assign a_in = act_reg[r*8 + (c - 1)];
                end
                if (r == 0) begin : g_p0
                    assign p_in = 8'd0;
                end else begin : g_pr
                    assign p_in = psm_reg[(r - 1)*8 + c];
                end

                assign xnor_v = ~(w_reg[IDX] ^ a_in);
                assign pop4   = {3'b0, xnor_v[0]} + {3'b0, xnor_v[1]} + {3'b0, xnor_v[2]} + {3'b0, xnor_v[3]}
                              + {3'b0, xnor_v[4]} + {3'b0, xnor_v[5]} + {3'b0, xnor_v[6]} + {3'b0, xnor_v[7]};
                assign dot8   = {3'b0, pop4, 1'b0} - 8'd8;

                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        w_reg[IDX]   <= 8'd0;
                        act_reg[IDX] <= 8'd0;
                        psm_reg[IDX] <= 8'd0;
                    end else begin
                        if (load_w) w_reg[IDX] <= w_in_flat[IDX*8 +: 8];
                        act_reg[IDX] <= a_in;
                        psm_reg[IDX] <= p_in + dot8;
                    end
                end
            end
        end
        for (c = 0; c < 8; c = c + 1) begin : g_out
            assign psum_south_flat[c*8 +: 8] = psm_reg[24 + c];
        end
    endgenerate
endmodule
