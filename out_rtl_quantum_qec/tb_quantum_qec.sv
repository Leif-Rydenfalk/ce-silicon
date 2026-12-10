// Self-checking testbench for SiCore-QuantumQecTile
module tb_quantum_qec;
    logic clk, rst_n, en, q0_t_meas, q1_t_meas;
    logic [8:0] q0_data_x, q0_data_z, q1_data_x, q1_data_z;
    logic [3:0] q0_sz_r1, q0_sz_r2, q0_sx_r1, q0_sx_r2;
    logic [3:0] q1_sz_r1, q1_sz_r2, q1_sx_r1, q1_sx_r2;
    logic [3:0] q0_syn_z_q, q0_syn_x_q;
    logic [8:0] q0_corr_x_q, q0_corr_z_q, q1_corr_x_q, q1_corr_z_q;
    logic       q0_log_z_q, q0_s_ff_q, q1_merge_zz_q;

    sicore_quantum_qec_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0;
        q0_data_x = 9'b000000001; q0_data_z = 9'b000100000; q0_t_meas = 1'b1;
        q1_data_x = 9'b000010000; q1_data_z = 9'b000001000; q1_t_meas = 1'b0;
        q0_sz_r1 = 4'd0; q0_sz_r2 = 4'd0; q0_sx_r1 = 4'd0; q0_sx_r2 = 4'd0;
        q1_sz_r1 = 4'd0; q1_sz_r2 = 4'd0; q1_sx_r1 = 4'd0; q1_sx_r2 = 4'd0;
        @(posedge clk); rst_n = 1; en = 1;
        @(posedge clk); #1;
        if (q0_syn_z_q !== 4'b0001 || q0_syn_x_q !== 4'b1001) begin
            $display("FAIL C1: sz=%b sx=%b", q0_syn_z_q, q0_syn_x_q); $fatal(1);
        end
        q0_sz_r1 = 4'b0001; q0_sz_r2 = 4'b1110; // MAJ3 rejects corrupt r2!
        q0_sx_r1 = 4'b1001; q0_sx_r2 = 4'b0110;
        q1_sz_r1 = 4'b0011; q1_sz_r2 = 4'b1100;
        q1_sx_r1 = 4'b0110; q1_sx_r2 = 4'b1001;
        @(posedge clk); #1;
        if (q0_corr_x_q !== 9'b000000001 || q0_corr_z_q !== 9'b000100000 ||
            q1_corr_x_q !== 9'b000010000 || q1_corr_z_q !== 9'b000001000) begin
            $display("FAIL C2: q0=%b/%b q1=%b/%b", q0_corr_x_q, q0_corr_z_q, q1_corr_x_q, q1_corr_z_q); $fatal(1);
        end
        @(posedge clk); #1;
        if (q0_log_z_q !== 1'b1 || q0_s_ff_q !== 1'b0) begin
            $display("FAIL C3: lz=%b sff=%b", q0_log_z_q, q0_s_ff_q); $fatal(1);
        end
        q0_sz_r1 = 4'd0; q0_sz_r2 = 4'd0; q0_sx_r1 = 4'd0; q0_sx_r2 = 4'd0;
        q1_sz_r1 = 4'd0; q1_sz_r2 = 4'd0; q1_sx_r1 = 4'd0; q1_sx_r2 = 4'd0;
        @(posedge clk); #1;
        if (q1_merge_zz_q !== 1'b1) begin
            $display("FAIL C4: merge_zz=%b", q1_merge_zz_q); $fatal(1);
        end
        $display("PASS: SiCore-QuantumQecTile ([[9,1,3]] Stabilizer + MAJ3 MWPM + PauliFrame + LatticeSurgery ZZ PASS)!");
        $finish;
    end
endmodule
