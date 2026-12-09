`timescale 1ns/1ps
module tb_sicore_zeromul_train_tile;
    logic clk = 0, rst_n = 0, load_w = 0, bwd_mode = 0, update_en = 0, do_relu = 1;
    logic [1:0]  w_row_sel = 0;
    logic [31:0] x_in_flat = 0, dy_in_flat = 0, y_out_flat;
    logic [63:0] w_master_col_flat = 0, psum_south_flat;
    logic [7:0]  grad_00_q;
    logic [15:0] master_00_q;
    logic [1:0]  w_trit_00_q;

    sicore_zeromul_train_tile dut (.*);
    always #5 clk = ~clk;
    task automatic tick(); @(posedge clk); #1; endtask

    logic signed [15:0] fwd1, fwd2;

    initial begin
        rst_n = 0; tick();
        rst_n = 1;

        load_w = 1;
        w_row_sel = 2'd0; w_master_col_flat = {16'sd4050, 16'sd4050, 16'sd4050, 16'sd4050}; tick();
        w_row_sel = 2'd1; w_master_col_flat = {16'sd5000, 16'sd5000, 16'sd5000, 16'sd5000}; tick();
        w_row_sel = 2'd2; w_master_col_flat = {16'sd5000, 16'sd5000, 16'sd5000, 16'sd5000}; tick();
        w_row_sel = 2'd3; w_master_col_flat = {16'sd5000, 16'sd5000, 16'sd5000, 16'sd5000}; tick();
        load_w = 0;

        x_in_flat  = {8'sd64, 8'sd64, 8'sd64, 8'sd64};
        dy_in_flat = {8'sd40, 8'sd40, 8'sd40, 8'sd40};
        repeat (10) tick();
        fwd1 = $signed(psum_south_flat[15:0]);

        // 1-cycle on-chip CSD self-training step on Row 0!
        w_row_sel = 2'd0; bwd_mode = 1; update_en = 1; tick();
        bwd_mode = 0; update_en = 0;

        repeat (10) tick();
        fwd2 = $signed(psum_south_flat[15:0]);

        if (fwd1 !== 16'sd96 || $signed(grad_00_q) !== 8'sd10 ||
            $signed(master_00_q) !== 16'sd4130 || w_trit_00_q !== 2'b01 ||
            fwd2 !== 16'sd128 || $signed(y_out_flat[7:0]) !== 8'sd80) begin
            $display("FAIL: fwd1=%0d grad=%0d master=%0d trit=%b fwd2=%0d y0=%0d",
                fwd1, $signed(grad_00_q), $signed(master_00_q), w_trit_00_q, fwd2, $signed(y_out_flat[7:0]));
            $fatal(1);
        end
        $display("PASS: fwd1=%0d grad=%0d master=%0d trit=%b fwd2=%0d y_out=(%0d,%0d,%0d,%0d)",
            fwd1, $signed(grad_00_q), $signed(master_00_q), w_trit_00_q, fwd2,
            $signed(y_out_flat[7:0]), $signed(y_out_flat[15:8]),
            $signed(y_out_flat[23:16]), $signed(y_out_flat[31:24]));
        $finish;
    end
endmodule
