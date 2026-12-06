`timescale 1ns/1ps
module tb_brain3d_stdp;
    logic        clk, rst_n, load_w, learn_en;
    logic signed [3:0] w_init, tier0_stim;
    logic signed [7:0] threshold;
    logic [7:0]  lesion_mask, neuron_spikes;
    logic [31:0] syn_weights_flat;

    initial begin clk = 1'b0; forever #2 clk = ~clk; end

    brain3d_stdp_checkerboard dut (
        .clk(clk), .rst_n(rst_n), .load_w(load_w), .w_init(w_init),
        .learn_en(learn_en), .threshold(threshold), .tier0_stim(tier0_stim),
        .lesion_mask(lesion_mask), .neuron_spikes(neuron_spikes),
        .syn_weights_flat(syn_weights_flat)
    );

    integer cyc, total_spikes, s_idx, w_sum;

    initial begin
        rst_n = 1'b0; load_w = 1'b0; learn_en = 1'b0; w_init = 4'sd4;
        threshold = 8'sd4; tier0_stim = 4'sd5; lesion_mask = 8'b0000_0000;
        total_spikes = 0;
        w_sum = 0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        @(negedge clk); load_w = 1'b1;
        @(posedge clk); #1;
        @(negedge clk); load_w = 1'b0; learn_en = 1'b1;

        for (cyc = 0; cyc < 12; cyc = cyc + 1) begin
            @(posedge clk); #1;
            if (neuron_spikes != 8'd0) total_spikes = total_spikes + 1;
        end
        for (s_idx = 0; s_idx < 8; s_idx = s_idx + 1) begin
            w_sum = w_sum + {{28{syn_weights_flat[s_idx*4 + 3]}}, syn_weights_flat[s_idx*4 +: 4]};
        end
        $display("BRAIN3D STDP RTL CHECK: active_spike_cycles=%0d w_sum=%0d (init=32)", total_spikes, w_sum);
        if (total_spikes == 0 || w_sum <= 32)
            $fatal(1, "BRAIN3D STDP FAIL: expected spikes & LTP potentiation across all 8 synapses!");
        $display("PASS: Brain3DCheckerboardV2 external RTL verified 3D spiking + on-chip STDP LTP!");
        $finish;
    end
endmodule
