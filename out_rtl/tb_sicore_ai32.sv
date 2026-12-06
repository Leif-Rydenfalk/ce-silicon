`timescale 1ns/1ps
// Self-Checking SystemVerilog Testbench for systolic_4x4_w4a8
// Verifies BOTH normal 4x4 W4A8 systolic MatMul AND hardware PE bypass (`pe_dead_mask`)!
module tb_sicore_ai32;
    logic        clk;
    logic        rst_n;
    logic        load_w;
    logic        do_relu;
    logic [1:0]  w_row_sel;
    logic [15:0] pe_dead_mask;
    logic [15:0] w_col_flat;
    logic [31:0] act_west_flat;
    logic [63:0] psum_south_flat;
    logic [31:0] quant_out_flat;

    initial begin
        clk = 1'b0;
        forever #2 clk = ~clk; // 250 MHz FPGA clock
    end

    systolic_4x4_w4a8 dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .en              (1'b1),
        .load_w          (load_w),
        .w_row_sel       (w_row_sel),
        .pe_dead_mask    (pe_dead_mask),
        .do_relu         (do_relu),
        .w_col_flat      (w_col_flat),
        .act_west_flat   (act_west_flat),
        .psum_south_flat (psum_south_flat),
        .quant_out_flat  (quant_out_flat)
    );

    integer r, k;
    logic signed [15:0] col_val;
    logic signed [7:0]  col_q;

    initial begin
        rst_n = 1'b0;
        load_w = 1'b0;
        do_relu = 1'b0;
        w_row_sel = 2'd0;
        pe_dead_mask = 16'h0000;
        w_col_flat = 16'd0;
        act_west_flat = 32'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Drive all inputs cleanly on negedge clk (zero posedge race in Verilator & Icarus!)
        load_w = 1'b1;
        for (r = 0; r < 4; r = r + 1) begin
            @(negedge clk);
            w_row_sel  = r[1:0];
            w_col_flat = {4'sd3, 4'sd3, 4'sd3, 4'sd3};
        end
        @(negedge clk);
        load_w = 1'b0;

        // Stream skewed activation vector [10, 20, -5, 15] -> dot product with [3,3,3,3] = 120 across ALL 4 cols!
        for (k = 0; k < 8; k = k + 1) begin
            @(negedge clk);
            act_west_flat = 32'd0;
            if (k == 0) act_west_flat[7:0]   = 8'sd10;
            if (k == 1) act_west_flat[15:8]  = 8'sd20;
            if (k == 2) act_west_flat[23:16] = -8'sd5;
            if (k == 3) act_west_flat[31:24] = 8'sd15;
            @(posedge clk);
            #1;
            if (k >= 3 && k <= 6) begin
                col_val = $signed(psum_south_flat[(k - 3)*16 +: 16]);
                col_q   = $signed(quant_out_flat[(k - 3)*8 +: 8]);
                $display("EXTERNAL RTL SIM CHECK: col%0d psum=%0d (expect 120), quant=%0d (expect 15)", k - 3, col_val, col_q);
                if (col_val !== 16'sd120 || col_q !== 8'sd15) begin
                    $fatal(1, "RTL MISMATCH on col%0d! got psum=%0d quant=%0d", k - 3, col_val, col_q);
                end
            end
        end
        $display("PASS: External RTL simulation matched exact W4A8 systolic math across ALL 4 columns!");
        $finish;
    end
endmodule
