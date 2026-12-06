`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: 3D Alternating Memory/Compute Checkerboard STDP Brain Core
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
    // 2x2x4 = 16-tile 3D checkerboard column: 8 plastic STDP synapses + 8 6-way LIF neurons
    logic [7:0] spk_reg;
    logic signed [3:0] w_reg [0:7];
    logic signed [7:0] v_reg [0:7];

    genvar i;
    generate
        for (i = 0; i < 8; i = i + 1) begin : gen_syn
            logic pre_s, post_s, ltp, ltd;
            // Connect each synapse tile orthogonally between lower & upper cortical neurons
            assign pre_s  = spk_reg[i];
            assign post_s = spk_reg[(i + 1) & 7];
            assign ltp    = learn_en && pre_s && post_s && (w_reg[i] < 4'sd7);
            assign ltd    = learn_en && !pre_s && post_s && (w_reg[i] > -4'sd7);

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
            logic signed [7:0] stim, syn_in, v_leak, v_sum, v_clamped;
            logic fires;
            assign stim      = (i < 2) ? {{4{tier0_stim[3]}}, tier0_stim} : 8'sd0;
            assign syn_in    = spk_reg[(i + 7) & 7] ? {{4{w_reg[(i + 7) & 7][3]}}, w_reg[(i + 7) & 7]} : 8'sd0;
            assign v_leak    = v_reg[i] >>> 1;
            assign v_sum     = v_leak + stim + syn_in;
            assign v_clamped = v_sum[7] ? 8'sd0 : v_sum;
            assign fires     = !lesion_mask[i] && (v_clamped >= threshold);

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    v_reg[i]   <= 8'sd0;
                    spk_reg[i] <= 1'b0;
                end else begin
                    spk_reg[i] <= fires;
                    v_reg[i]   <= fires ? 8'sd0 : v_clamped;
                end
            end
        end
    endgenerate
    assign neuron_spikes = spk_reg;
endmodule
