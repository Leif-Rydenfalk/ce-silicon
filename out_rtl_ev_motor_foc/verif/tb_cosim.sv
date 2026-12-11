// Random + directed-mix stimulus for the whole tile. Writes one log line per clock; check_cosim.py replays the
// inputs through the independent python model and checks every output bit-exactly plus the safety properties.
// Run: vvp sim +log=<file> +seed=<n> +cycles=<n>
module tb_cosim;
    logic              clear_fault, clk, rst_n, en, reset_int, deadtime_blank, desat_trip_n, fault_trip_q;
    logic signed [7:0] ia, ib, id_ref, iq_ref, i_alpha_q, i_beta_q, id_q, iq_q, vd_q, vq_q;
    logic        [2:0] oct, gate_hi_q, gate_lo_q;
    logic        [7:0] pwm_cnt, i_max, duty_a_q, duty_b_q, duty_c_q;
    sicore_ev_motor_foc_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer fd, n, ncyc, seed, glitch, rst_len, mode;
    string  fname;
    logic [2:0]  ghi_g, glo_g;
    logic [7:0]  pc;
    integer r, stp;
    logic [2:0] hi_a, lo_a;
    logic       en_s;

    function automatic [7:0] rsmall(input integer span);
        integer t;
        begin
            t = $urandom_range(2*span, 0) - span;
            rsmall = t[7:0];
        end
    endfunction

    initial begin
        if (!$value$plusargs("log=%s", fname)) fname = "cosim.log";
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if (!$value$plusargs("cycles=%d", ncyc)) ncyc = 100000;
        r = $urandom(seed);
        fd = $fopen(fname, "w");
        rst_n = 0; en = 0; clear_fault = 0; reset_int = 1; deadtime_blank = 0; desat_trip_n = 1;
        ia = 0; ib = 0; id_ref = 0; iq_ref = 0; oct = 0; pwm_cnt = 0; i_max = 90; pc = 0; rst_len = 3; mode = 0;
        for (n = 0; n < ncyc; n = n + 1) begin
            @(posedge clk); #1;
            // ---- new inputs for this cycle ----
            if (n % 5000 == 0) mode = $urandom_range(3, 0);   // 0 quiet, 1 busy, 2 fault-heavy, 3 enable-chatter
            if (rst_len > 0) begin rst_len = rst_len - 1; if (rst_len == 0) rst_n = 1; end
            else if ($urandom_range(299, 0) == 0) begin rst_n = 0; rst_len = $urandom_range(3, 1); end
            if ($urandom_range(mode == 3 ? 2 : 24, 0) == 0) en = ~en;
            clear_fault = ($urandom_range(3, 0) == 0);
            if ($urandom_range(7, 0) == 0) oct = $urandom_range(7, 0);
            if ($urandom_range(15, 0) == 0) id_ref = rsmall(40);
            if ($urandom_range(15, 0) == 0) iq_ref = rsmall(100);
            reset_int = ($urandom_range(31, 0) == 0);
            stp = $urandom_range(20, 3); pc = pc + stp[7:0]; pwm_cnt = pc;
            if ($urandom_range(63, 0) == 0) i_max = $urandom_range(255, 0); else if ($urandom_range(63, 0) == 0) i_max = 90;
            if ($urandom_range(mode == 2 ? 9 : 99, 0) == 0) begin ia = $urandom_range(255, 0); ib = $urandom_range(255, 0); end
            else begin ia = rsmall(mode == 1 ? 60 : 35); ib = rsmall(mode == 1 ? 60 : 35); end
            desat_trip_n = !($urandom_range(mode == 2 ? 19 : 199, 0) == 0);
            deadtime_blank = ($urandom_range(63, 0) == 0);
            glitch = ($urandom_range(15, 0) == 0);
            #1;  // settle
            // sample A: inputs applied, registers stable (this is the cycle's value)
            $fwrite(fd, "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d ",
                    n, rst_n, en, clear_fault, ia, ib, oct, id_ref, iq_ref, reset_int, pwm_cnt, i_max,
                    deadtime_blank, desat_trip_n, glitch, 0);
            $fwrite(fd, "%0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d\n",
                    i_alpha_q, i_beta_q, id_q, iq_q, vd_q, vq_q, duty_a_q, duty_b_q, duty_c_q,
                    gate_hi_q, gate_lo_q, fault_trip_q, 0, 0);
            if (glitch) begin
                // mid-cycle disable: gates must drop immediately (no clock), then come back identical
                hi_a = gate_hi_q; lo_a = gate_lo_q; en_s = en;
                en = 1'b0; #2;
                ghi_g = gate_hi_q; glo_g = gate_lo_q;
                if (ghi_g !== 3'b000 || glo_g !== 3'b000) $display("GLITCH-FAIL cycle %0d: gates on while en=0 mid-cycle hi=%b lo=%b", n, ghi_g, glo_g);
                en = en_s; #2;
                if (gate_hi_q !== hi_a || gate_lo_q !== lo_a) $display("GLITCH-FAIL cycle %0d: gates changed after re-enable in same cycle", n);
            end
        end
        $fclose(fd);
        $display("cosim done: %0d cycles", ncyc);
        $finish;
    end
endmodule
