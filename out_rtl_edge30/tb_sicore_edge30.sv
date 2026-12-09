`timescale 1ns/1ps
module tb_sicore_edge30;
    logic        clk;
    logic        rst_n;
    logic        load_w;
    logic [1:0]  w_row_sel;
    logic        w2_mode;
    logic        override_dense;
    logic [15:0] pe_dead_mask;
    logic [31:0] router_scores_flat;
    logic [7:0]  w_col_flat;
    logic [31:0] act_west_flat;
    logic        kv_we;
    logic [1:0]  kv_waddr;
    logic [7:0]  kv_wdata;
    logic [1:0]  kv_raddr_a;
    logic [1:0]  kv_raddr_b;
    logic [1:0]  top1_id;
    logic [1:0]  top2_id;
    logic [3:0]  expert_mask;
    logic [63:0] psum_south_flat;
    logic [7:0]  kv_rdata_a;
    logic [7:0]  kv_rdata_b;

    initial begin
        clk = 1'b0;
        forever #2 clk = ~clk;
    end

    sicore_edge30 dut (
        .clk                (clk),
        .rst_n              (rst_n),
        .en                 (1'b1),
        .load_w             (load_w),
        .w_row_sel          (w_row_sel),
        .w2_mode            (w2_mode),
        .override_dense     (override_dense),
        .pe_dead_mask       (pe_dead_mask),
        .router_scores_flat (router_scores_flat),
        .w_col_flat         (w_col_flat),
        .act_west_flat      (act_west_flat),
        .kv_we              (kv_we),
        .kv_waddr           (kv_waddr),
        .kv_wdata           (kv_wdata),
        .kv_raddr_a         (kv_raddr_a),
        .kv_raddr_b         (kv_raddr_b),
        .top1_id            (top1_id),
        .top2_id            (top2_id),
        .expert_mask        (expert_mask),
        .psum_south_flat    (psum_south_flat),
        .kv_rdata_a         (kv_rdata_a),
        .kv_rdata_b         (kv_rdata_b)
    );

    integer k;
    logic signed [15:0] col0, col1, col2, col3;

    initial begin
        rst_n = 1'b0; load_w = 1'b0; w_row_sel = 2'd0;
        w2_mode = 1'b1; override_dense = 1'b0; pe_dead_mask = 16'd0;
        // Scores: s0=-15, s1=+92, s2=+12, s3=+64 -> Top1=1, Top2=3, mask=4'b1010!
        router_scores_flat = {8'sd64, 8'sd12, 8'sd92, -8'sd15};
        w_col_flat = 8'd0; act_west_flat = 32'd0;
        kv_we = 1'b0; kv_waddr = 2'd0; kv_wdata = 8'd0;
        kv_raddr_a = 2'd1; kv_raddr_b = 2'd3;

        #5; rst_n = 1'b1; #2;

        // Write KV-cache slots 1=0x5A, 3=0xC3
        kv_we = 1'b1; kv_waddr = 2'd1; kv_wdata = 8'h5A; @(posedge clk); #1;
        kv_waddr = 2'd3; kv_wdata = 8'hC3; @(posedge clk); #1;
        kv_we = 1'b0;

        // Load W2A8 weights: all columns = +2 (2'b10) across all 4 rows!
        load_w = 1'b1;
        for (k = 0; k < 4; k = k + 1) begin
            w_row_sel = k[1:0];
            w_col_flat = {2'b10, 2'b10, 2'b10, 2'b10};
            @(posedge clk); #1;
        end
        load_w = 1'b0;

        // Stream skewed activations = +10 on every row for 1 token wave (dot product = 4 * 2 * 10 = +80 on active experts!)
        for (k = 0; k < 9; k = k + 1) begin
            act_west_flat[7:0]   = (k == 0) ? 8'sd10 : 8'sd0;
            act_west_flat[15:8]  = (k == 1) ? 8'sd10 : 8'sd0;
            act_west_flat[23:16] = (k == 2) ? 8'sd10 : 8'sd0;
            act_west_flat[31:24] = (k == 3) ? 8'sd10 : 8'sd0;
            @(posedge clk); #1;
            if (k == 3) col0 = $signed(psum_south_flat[15:0]);
            if (k == 4) col1 = $signed(psum_south_flat[31:16]);
            if (k == 5) col2 = $signed(psum_south_flat[47:32]);
            if (k == 6) col3 = $signed(psum_south_flat[63:48]);
        end

        if (top1_id !== 2'd1 || top2_id !== 2'd3 || expert_mask !== 4'b1010 ||
            kv_rdata_a !== 8'h5A || kv_rdata_b !== 8'hC3 ||
            col0 !== 16'sd0 || col1 !== 16'sd80 || col2 !== 16'sd0 || col3 !== 16'sd80) begin
            $display("FAIL: top1=%0d top2=%0d mask=%b kv=(%h,%h) cols=(%0d,%0d,%0d,%0d)",
                     top1_id, top2_id, expert_mask, kv_rdata_a, kv_rdata_b, col0, col1, col2, col3);
            $fatal(1);
        end
        $display("PASS: SiCore-Edge30 Top-2 Router (1,3 mask=1010) + KV-SRAM (5a,c3) + W2A8 Sparse MoE cols=(0,+80,0,+80)");
        $finish;
    end
endmodule
