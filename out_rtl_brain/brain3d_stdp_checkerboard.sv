`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: 3D Alternating Memory/Compute Checkerboard STDP Brain Core v2
// Parallel CSA + 4+4 CSel fused membrane integration & threshold comparator (zero serial comparator after v_sum!)
module brain3d_stdp_checkerboard (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        load_w,
    input  logic signed [3:0] w_init,
    input  logic        learn_en,
    input  logic signed [7:0] threshold,
    input  logic signed [3:0] tier0_stim,
    input  logic [7:0]  lesion_mask,     // 8 neuron tiles in 2x2x4 mini-column
    output logic [7:0]  neuron_spikes,
    output logic [31:0] syn_weights_flat // 8 x 4-bit plastic STDP weights
);
    logic [7:0] spk_reg;
    logic signed [3:0] w_reg [0:7];
    logic signed [7:0] v_reg [0:7];

    wire [7:0] neg_th_inv = ~threshold;
    wire       th_is_zero = ~(|threshold);
    wire       th_neg     = threshold[7];

    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : gen_syn
            logic pre_s, post_s, ltp, ltd;
            assign pre_s  = spk_reg[i];
            assign post_s = spk_reg[(i + 1) & 7];
            assign ltp    = learn_en && pre_s && post_s && (w_reg[i] != 4'sd7);
            assign ltd    = learn_en && !pre_s && post_s && (w_reg[i] != -4'sd7) && (w_reg[i] != -4'sd8);

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    w_reg[i] <= 4'sd0;
                end else if (load_w) begin
                    w_reg[i] <= w_init;
                end else if (ltp) begin
                    w_reg[i] <= w_reg[i] + 4'sd1;
                end else if (ltd) begin
                    w_reg[i] <= w_reg[i] - 4'sd1;
                end
            end
            assign syn_weights_flat[i*4 +: 4] = w_reg[i];
        end

        for (i = 0; i < 8; i = i + 1) begin : gen_neu
            logic [7:0] v_leak_u, syn_u, v_sum_u, v_clamped_u;
            logic       diff_sign, ge_th, fires;

            assign v_leak_u = {v_reg[i][7], v_reg[i][7:1]};
            assign syn_u    = spk_reg[(i + 7) & 7] ? {{4{w_reg[(i + 7) & 7][3]}}, w_reg[(i + 7) & 7]} : 8'd0;

            if (i < 2) begin : g_stim
                logic [7:0] stim_u, s1, c1, ds1, dc1;
                logic [4:0] vlo;
                logic [3:0] vhi0, vhi1;
                /* verilator lint_off UNUSEDSIGNAL */
                logic [4:0] dlo;
                logic [3:0] dhi0, dhi1;
                /* verilator lint_on UNUSEDSIGNAL */
                assign stim_u = {{4{tier0_stim[3]}}, tier0_stim};
                // 3:2 CSA for v_sum = v_leak + stim + syn
                assign s1   = v_leak_u ^ stim_u ^ syn_u;
                assign c1   = {((v_leak_u[6:0] & stim_u[6:0]) | (v_leak_u[6:0] & syn_u[6:0]) | (stim_u[6:0] & syn_u[6:0])), 1'b0};
                assign vlo  = {1'b0, s1[3:0]} + {1'b0, c1[3:0]};
                assign vhi0 = s1[7:4] + c1[7:4];
                assign vhi1 = s1[7:4] + c1[7:4] + 4'd1;
                assign v_sum_u = {(vlo[4] ? vhi1 : vhi0), vlo[3:0]};
                // Parallel 3:2 CSA for diff = s1 + c1 + ~threshold + 1
                assign ds1  = s1 ^ c1 ^ neg_th_inv;
                assign dc1  = {((s1[6:0] & c1[6:0]) | (s1[6:0] & neg_th_inv[6:0]) | (c1[6:0] & neg_th_inv[6:0])), 1'b1};
                assign dlo  = {1'b0, ds1[3:0]} + {1'b0, dc1[3:0]};
                assign dhi0 = ds1[7:4] + dc1[7:4];
                assign dhi1 = ds1[7:4] + dc1[7:4] + 4'd1;
                assign diff_sign = dlo[4] ? dhi1[3] : dhi0[3];
            end else begin : g_nostim
                logic [7:0] ds1, dc1;
                logic [4:0] vlo;
                logic [3:0] vhi0, vhi1;
                /* verilator lint_off UNUSEDSIGNAL */
                logic [4:0] dlo;
                logic [3:0] dhi0, dhi1;
                /* verilator lint_on UNUSEDSIGNAL */
                // 4+4 CSel for v_sum = v_leak + syn
                assign vlo  = {1'b0, v_leak_u[3:0]} + {1'b0, syn_u[3:0]};
                assign vhi0 = v_leak_u[7:4] + syn_u[7:4];
                assign vhi1 = v_leak_u[7:4] + syn_u[7:4] + 4'd1;
                assign v_sum_u = {(vlo[4] ? vhi1 : vhi0), vlo[3:0]};
                // Parallel 3:2 CSA for diff = v_leak + syn + ~threshold + 1
                assign ds1  = v_leak_u ^ syn_u ^ neg_th_inv;
                assign dc1  = {((v_leak_u[6:0] & syn_u[6:0]) | (v_leak_u[6:0] & neg_th_inv[6:0]) | (syn_u[6:0] & neg_th_inv[6:0])), 1'b1};
                assign dlo  = {1'b0, ds1[3:0]} + {1'b0, dc1[3:0]};
                assign dhi0 = ds1[7:4] + dc1[7:4];
                assign dhi1 = ds1[7:4] + dc1[7:4] + 4'd1;
                assign diff_sign = dlo[4] ? dhi1[3] : dhi0[3];
            end

            assign v_clamped_u = v_sum_u[7] ? 8'd0 : v_sum_u;
            assign ge_th       = th_neg | (v_sum_u[7] ? th_is_zero : ~diff_sign);
            assign fires       = ~lesion_mask[i] & ge_th;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    v_reg[i]   <= 8'sd0;
                    spk_reg[i] <= 1'b0;
                end else begin
                    spk_reg[i] <= fires;
                    v_reg[i]   <= fires ? 8'sd0 : $signed(v_clamped_u);
                end
            end
        end
    endgenerate
    assign neuron_spikes = spk_reg;
endmodule
