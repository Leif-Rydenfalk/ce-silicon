// Auto-generated self-checking testbench for SiCore-SecurityTeeTile (Verilator & Icarus Verilog)
module tb_sicore_security_tee_tile;
    logic        clk = 0, rst_n = 0, en = 0, loopback_en = 1;
    logic [15:0] pt_x = 16'h6574, pt_y = 16'h694C;
    logic [15:0] ext_ct_x = 16'd0, ext_ct_y = 16'd0;
    logic [15:0] k0 = 16'h1918, k1 = 16'h1110;
    logic        mac_clear = 0, mac_step = 0, verify_en = 0;
    logic [15:0] mac_key = 16'hCAFE, expected_tag = 16'd0;
    logic        cfg_we = 0, cfg_wperm = 0, req_valid = 0, req_is_write = 0;
    logic [1:0]  cfg_tenant = 2'd0, req_tenant = 2'd0;
    logic [7:0]  cfg_base = 8'h40, cfg_mask = 8'hF0, req_addr = 8'h45;

    logic [15:0] ct_x_q, ct_y_q, rec_x_q, rec_y_q, mac_tag_q;
    logic        mac_valid, tamper_alert, fw_allow, fw_viol_now, fw_viol_sticky_q;

    sicore_security_tee_tile dut (.*);

    task automatic tick;
        #5 clk = 1; #5 clk = 0;
    endtask

    initial begin
        rst_n = 0; tick(); rst_n = 1; en = 1;
        // 2 cycles encrypt
        tick(); tick(); #1;
        if (ct_x_q === pt_x && ct_y_q === pt_y) $fatal(1, "Ciphertext did not scramble!");
        // Step MAC while decrypting (2 cycles)
        mac_step = 1; tick(); mac_step = 0; tick(); #1;
        if (rec_x_q !== pt_x || rec_y_q !== pt_y)
            $fatal(1, "Speck-32 loopback fail: rec=(%h,%h) exp=(%h,%h)", rec_x_q, rec_y_q, pt_x, pt_y);

        // MAC authenticate + 1-bit tamper check
        expected_tag = mac_tag_q; verify_en = 1; #1;
        if (!mac_valid || tamper_alert) $fatal(1, "Valid MAC rejected!");
        expected_tag = mac_tag_q ^ 16'h0080; #1;
        if (mac_valid || !tamper_alert) $fatal(1, "1-bit DRAM tamper missed!");

        // 4-Tenant Firewall check: legal RO read -> illegal RO write
        cfg_we = 1; tick(); cfg_we = 0;
        req_valid = 1; req_is_write = 0; tick(); #1;
        if (!fw_allow || fw_viol_sticky_q) $fatal(1, "Legal RO read blocked!");
        req_is_write = 1; tick(); #1;
        if (fw_allow || !fw_viol_sticky_q) $fatal(1, "Illegal RO write not blocked!");

        $display("PASS: SiCore-SecurityTeeTile (Speck32 CT=%h:%h -> REC=%h:%h | MAC=%h Tamper=1 | FW=Isolated PASS)!",
                 ct_x_q, ct_y_q, rec_x_q, rec_y_q, mac_tag_q);
        $finish;
    end
endmodule
