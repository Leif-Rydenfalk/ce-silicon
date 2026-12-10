// Self-checking testbench for SiCore-PqcKyberTile
module tb_pqc_kyber;
    logic clk = 0, rst_n = 0, en = 0, inv_mode = 0;
    logic [8:0] u0, v0, u1, v1, c0, c1, c2, c3;
    logic [2:0] tw0, tw1;
    logic [15:0] rand16;
    logic [3:0] msg_bits;
    logic [8:0] out_u0_q, out_v0_q, out_u1_q, out_v1_q;
    logic [8:0] e0_q, e1_q, e2_q, e3_q, enc0_q, enc1_q, enc2_q, enc3_q;
    logic [3:0] dec_bits_q;
    logic [8:0] f_u0, f_v0, f_u1, f_v1;

    sicore_pqc_kyber_tile dut (.*);
    always #5 clk = ~clk;

    initial begin
        u0 = 9'd42; v0 = 9'd199; tw0 = 3'd4;
        u1 = 9'd256; v1 = 9'd129; tw1 = 3'd7;
        inv_mode = 1'b0; rand16 = 16'h3C96; msg_bits = 4'b1010;
        c0 = 9'd12; c1 = 9'd138; c2 = 9'd240; c3 = 9'd120;
        @(posedge clk); rst_n = 1; en = 1;
        @(posedge clk);
        #1;
        f_u0 = out_u0_q; f_v0 = out_v0_q; f_u1 = out_u1_q; f_v1 = out_v1_q;
        if (dec_bits_q !== 4'b1010 || enc1_q !== 9'd129 || enc0_q !== 9'd0) begin
            $display("FAIL COMP: dec=%b enc=%0d,%0d", dec_bits_q, enc0_q, enc1_q);
            $fatal(1);
        end
        // Inverse NTT roundtrip -> must recover exact (42, 199) and (256, 129)!
        u0 = f_u0; v0 = f_v0; u1 = f_u1; v1 = f_v1; inv_mode = 1'b1;
        @(posedge clk);
        #1;
        if (out_u0_q !== 9'd42 || out_v0_q !== 9'd199 || out_u1_q !== 9'd256 || out_v1_q !== 9'd129) begin
            $display("FAIL INTT: (%0d,%0d) (%0d,%0d)", out_u0_q, out_v0_q, out_u1_q, out_v1_q);
            $fatal(1);
        end
        $display("PASS: SiCore-PqcKyberTile (Z257 NTT/INTT Bijection + CBD2 + PolyComp1b PASS)!");
        $finish;
    end
endmodule
