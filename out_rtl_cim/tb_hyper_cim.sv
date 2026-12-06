`timescale 1ns/1ps
module tb_hyper_cim;
    logic         clk;
    logic         rst_n;
    logic         load_w;
    logic [1:0]   w_row_sel;
    logic [31:0]  pe_dead_mask;
    logic [15:0]  w_col_flat;
    logic [31:0]  act_west_flat;
    logic [127:0] psum_south_flat;

    initial begin
        clk = 1'b0;
        forever #2 clk = ~clk;
    end

    hyper_cim_4x8 dut (
        .clk             (clk),
        .rst_n           (rst_n),
        .en              (1'b1),
        .load_w          (load_w),
        .w_row_sel       (w_row_sel),
        .pe_dead_mask    (pe_dead_mask),
        .w_col_flat      (w_col_flat),
        .act_west_flat   (act_west_flat),
        .psum_south_flat (psum_south_flat)
    );

    integer r, k;
    logic signed [15:0] col_val;

    initial begin
        rst_n = 1'b0;
        load_w = 1'b0;
        w_row_sel = 2'd0;
        pe_dead_mask = 32'd0;
        w_col_flat = 16'd0;
        act_west_flat = 32'd0;
        repeat (2) @(negedge clk);
        rst_n = 1'b1;

        // Load weights: row0=+1 (01), row1=-1 (11), row2=0 (00), row3=+1 (01) across all 8 cols!
        load_w = 1'b1;
        for (r = 0; r < 4; r = r + 1) begin
            @(negedge clk);
            w_row_sel = r[1:0];
            if (r == 0) w_col_flat = {8{2'b01}};
            if (r == 1) w_col_flat = {8{2'b11}};
            if (r == 2) w_col_flat = {8{2'b00}};
            if (r == 3) w_col_flat = {8{2'b01}};
        end
        @(negedge clk);
        load_w = 1'b0;

        // Stream [40, 15, 99, 25] -> (+1)*40 + (-1)*15 + (0)*99 + (+1)*25 = +50 across ALL 8 cols!
        for (k = 0; k < 12; k = k + 1) begin
            @(negedge clk);
            act_west_flat = 32'd0;
            if (k == 0) act_west_flat[7:0]   = 8'sd40;
            if (k == 1) act_west_flat[15:8]  = 8'sd15;
            if (k == 2) act_west_flat[23:16] = 8'sd99;
            if (k == 3) act_west_flat[31:24] = 8'sd25;
            @(posedge clk);
            #1;
            if (k >= 3 && k <= 10) begin
                col_val = $signed(psum_south_flat[(k - 3)*16 +: 16]);
                if (col_val !== 16'sd50) begin
                    $fatal(1, "HYPER-CIM MISMATCH on col%0d: got %0d expect 50", k - 3, col_val);
                end
            end
        end
        $display("PASS: SiCore-HyperCIM 4x8 external RTL simulation matched +50 across ALL 8 columns!");
        $finish;
    end
endmodule
