// Self-checking testbench for SiCore-NetPacketTile
module tb_net_packet;
    logic clk, rst_n, en, rule_we, rule_valid, tb_init_en;
    logic [1:0]  rule_slot, rule_nhop;
    logic [15:0] rule_prefix, rule_mask, dst_ip, w0, w1, w2, w3;
    logic [7:0]  refill, burst_cap, pkt_len;
    logic        route_hit_q, hdr_valid_q, admit_q;
    logic [1:0]  next_hop_q, matched_rule_q;
    logic [15:0] csum_q;
    logic [7:0]  tokens_q;

    sicore_net_packet_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; rule_we = 0; rule_valid = 1; tb_init_en = 0;
        rule_slot = 0; rule_nhop = 0; rule_prefix = 0; rule_mask = 0; dst_ip = 16'h0A17;
        w0 = 16'h4500; w1 = 16'h003C; w2 = 16'h1C46; w3 = 16'h0000;
        refill = 8'd10; burst_cap = 8'd60; pkt_len = 8'd40;
        @(posedge clk); rst_n = 1; rule_we = 1;
        rule_slot = 0; rule_prefix = 16'h0A14; rule_mask = 16'hFFFF; rule_nhop = 2'd3; @(posedge clk);
        rule_slot = 1; rule_prefix = 16'h0A10; rule_mask = 16'hFFF0; rule_nhop = 2'd2; @(posedge clk);
        rule_slot = 2; rule_prefix = 16'h0A00; rule_mask = 16'hFF00; rule_nhop = 2'd1; @(posedge clk);
        rule_slot = 3; rule_prefix = 16'h0000; rule_mask = 16'h0000; rule_nhop = 2'd0; @(posedge clk);
        rule_we = 0; en = 1; tb_init_en = 1;
        @(posedge clk);
        #1;
        if (!route_hit_q || next_hop_q !== 2'd2 || matched_rule_q !== 2'd1 || csum_q !== 16'h9E7D || !admit_q || tokens_q !== 8'd60) begin
            $display("FAIL C1: hit=%0d nh=%0d r=%0d csum=%h adm=%0d tok=%0d", route_hit_q, next_hop_q, matched_rule_q, csum_q, admit_q, tokens_q);
            $fatal(1);
        end
        w3 = 16'h9E7D; tb_init_en = 0; pkt_len = 8'd40;
        @(posedge clk);
        #1;
        if (!hdr_valid_q || csum_q !== 16'h0000 || !admit_q || tokens_q !== 8'd20) begin
            $display("FAIL C2: hval=%0d csum=%h adm=%0d tok=%0d", hdr_valid_q, csum_q, admit_q, tokens_q);
            $fatal(1);
        end
        pkt_len = 8'd50;
        @(posedge clk);
        #1;
        if (admit_q !== 1'b0 || tokens_q !== 8'd30) begin
            $display("FAIL C3: adm=%0d tok=%0d", admit_q, tokens_q);
            $fatal(1);
        end
        $display("PASS: SiCore-NetPacketTile (TCAM rule=1 nh=2 + RFC1071 9E7D->OK + DDoS Drop@30 PASS)!");
        $finish;
    end
endmodule
