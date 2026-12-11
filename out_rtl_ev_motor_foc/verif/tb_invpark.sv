// Exhaustive sweep of the inverse Park block: all 8 octants x all 256 x 256 (d,q) input pairs.
// Writes "oct d q alpha beta" per line; check_invpark.py compares with the independent model and float math.
module tb_invpark;
    logic signed [7:0] d_in, q_in, alpha_o, beta_o;
    logic        [2:0] oct;
    inv_park_zeromul dut (.*);
    integer fd, o, d, q;
    string fname;
    initial begin
        if (!$value$plusargs("log=%s", fname)) fname = "invpark.log";
        fd = $fopen(fname, "w");
        for (o = 0; o < 8; o = o + 1)
            for (d = -128; d < 128; d = d + 1)
                for (q = -128; q < 128; q = q + 1) begin
                    oct = o[2:0]; d_in = d[7:0]; q_in = q[7:0]; #1;
                    $fwrite(fd, "%0d %0d %0d %0d %0d\n", o, d, q, alpha_o, beta_o);
                end
        $fclose(fd);
        $display("invpark sweep done");
        $finish;
    end
endmodule
