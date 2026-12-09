// Self-checking testbench for SiCore-Master16Train (Verilator & Icarus Verilog)
`timescale 1ns/1ps

module tb_sicore_master16_train;
    logic clk;
    logic rst_n;
    logic load_w;
    logic [1:0] w_row_sel;
    logic bwd_mode;
    logic update_en;
    logic [15:0] pe_dead_mask;
    logic [63:0] w_master_col_flat;
    logic [31:0] grad_delta_col_flat;
    logic [31:0] act_west_flat;
    logic [31:0] dy_west_flat;
    logic [63:0] psum_south_flat;
    logic [15:0] master_probe_00;
    logic [1:0]  trit_probe_00;

    wire signed [15:0] col0 = $signed(psum_south_flat[15:0]);
    wire signed [15:0] col1 = $signed(psum_south_flat[31:16]);
    wire signed [15:0] col2 = $signed(psum_south_flat[47:32]);
    wire signed [15:0] col3 = $signed(psum_south_flat[63:48]);
    wire signed [15:0] mp00 = $signed(master_probe_00);

    sicore_master16_train dut (
        .clk                 (clk),
        .rst_n               (rst_n),
        .load_w              (load_w),
        .w_row_sel           (w_row_sel),
        .bwd_mode            (bwd_mode),
        .update_en           (update_en),
        .pe_dead_mask        (pe_dead_mask),
        .w_master_col_flat   (w_master_col_flat),
        .grad_delta_col_flat (grad_delta_col_flat),
        .act_west_flat       (act_west_flat),
        .dy_west_flat        (dy_west_flat),
        .psum_south_flat     (psum_south_flat),
        .master_probe_00     (master_probe_00),
        .trit_probe_00       (trit_probe_00)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    task automatic tick();
        @(posedge clk);
        #1;
    endtask

    initial begin
        rst_n = 1'b0;
        load_w = 1'b0;
        w_row_sel = 2'd0;
        bwd_mode = 1'b0;
        update_en = 1'b0;
        pe_dead_mask = 16'h0000;
        w_master_col_flat = 64'd0;
        grad_delta_col_flat = 32'd0;
        act_west_flat = 32'd0;
        dy_west_flat = 32'd0;

        tick();
        rst_n = 1'b1;

        // Load Row 0 = +4090 (trit=0, 6 LSBs below +4096 threshold!), Rows 1..3 = +5000 (trit=+1)
        load_w = 1'b1;
        for (int r = 0; r < 4; r = r + 1) begin
            w_row_sel = r[1:0];
            if (r == 0)
                w_master_col_flat = {16'sd4090, 16'sd4090, 16'sd4090, 16'sd4090};
            else
                w_master_col_flat = {16'sd5000, 16'sd5000, 16'sd5000, 16'sd5000};
            tick();
        end
        load_w = 1'b0;

        if (mp00 !== 16'sd4090 || trit_probe_00 !== 2'b00) begin
            $fatal(1, "FAIL pre-update: master=%0d trit=%b", mp00, trit_probe_00);
        end

        // Apply in-cell +10 gradient update (<< 3 = +80) to Row 0 -> +4170 -> live STE trit flips 0 -> +1!
        w_row_sel = 2'd0;
        grad_delta_col_flat = {8'sd10, 8'sd10, 8'sd10, 8'sd10};
        update_en = 1'b1;
        tick();
        update_en = 1'b0;

        if (mp00 !== 16'sd4170 || trit_probe_00 !== 2'b01) begin
            $fatal(1, "FAIL post-update: master=%0d trit=%b", mp00, trit_probe_00);
        end

        // Stream constant activation +10 on all 4 rows -> all 4 rows have trit=+1 -> col sum = 40!
        act_west_flat = {8'sd10, 8'sd10, 8'sd10, 8'sd10};
        for (int cyc = 0; cyc < 8; cyc = cyc + 1) tick();

        if (col0 !== 16'sd40 || col1 !== 16'sd40 || col2 !== 16'sd40 || col3 !== 16'sd40) begin
            $fatal(1, "FAIL fwd MAC: col0..3=%0d %0d %0d %0d", col0, col1, col2, col3);
        end

        // Switch to backward mode (`bwd_mode = 1`) with dy = -7 -> col sum = -28!
        bwd_mode = 1'b1;
        dy_west_flat = {-8'sd7, -8'sd7, -8'sd7, -8'sd7};
        for (int cyc = 0; cyc < 8; cyc = cyc + 1) tick();

        if (col0 !== -16'sd28 || col1 !== -16'sd28 || col2 !== -16'sd28 || col3 !== -16'sd28) begin
            $fatal(1, "FAIL bwd MAC: col0..3=%0d %0d %0d %0d", col0, col1, col2, col3);
        end

        $display("PASS tb_sicore_master16_train: master=%0d trit=%b fwd=+40 bwd=-28",
                 mp00, trit_probe_00);
        $finish;
    end
endmodule
