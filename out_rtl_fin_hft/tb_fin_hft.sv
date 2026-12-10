// Self-checking testbench for SiCore-FinHftTile
module tb_fin_hft;
    logic clk, rst_n, en, book_we, book_valid, is_sell, kill_n, ema_init_en;
    logic [1:0] book_slot, alpha_k;
    logic [15:0] book_price, bid_price, min_price, max_price, mid_price;
    logic [7:0] book_qty, bid_qty, max_order_qty, half_spread;
    logic signed [9:0] cur_pos;
    logic [8:0] max_pos;
    logic order_allow_q, match_valid_q;
    logic [2:0] reject_code_q;
    logic signed [9:0] next_pos_q;
    logic [1:0] best_slot_q;
    logic [15:0] exec_price_q, ema_q, quote_bid_q, quote_ask_q;
    logic [7:0] fill_qty_q, rem_qty_q;

    sicore_fin_hft_tile dut (.*);
    initial clk = 1'b0;
    always #5 clk = ~clk;

    initial begin
        rst_n = 0; en = 0; book_we = 0; book_valid = 1; is_sell = 0; kill_n = 1; ema_init_en = 0;
        book_slot = 0; alpha_k = 2'd1;
        book_price = 0; bid_price = 10030; min_price = 9900; max_price = 10200; mid_price = 10000;
        book_qty = 0; bid_qty = 45; max_order_qty = 100; half_spread = 5;
        cur_pos = 10'sd10; max_pos = 9'd200;
        @(posedge clk); rst_n = 1; book_we = 1;
        book_slot = 0; book_price = 10050; book_qty = 50; @(posedge clk);
        book_slot = 1; book_price = 10020; book_qty = 30; @(posedge clk);
        book_slot = 2; book_price = 10020; book_qty = 80; @(posedge clk);
        book_slot = 3; book_price = 10100; book_qty = 40; @(posedge clk);
        book_we = 0; en = 1; ema_init_en = 1;
        @(posedge clk);
        #1;
        if (!match_valid_q || best_slot_q !== 2'd1 || exec_price_q !== 16'd10020 ||
            fill_qty_q !== 8'd30 || rem_qty_q !== 8'd15 || !order_allow_q || next_pos_q !== 10'sd55 ||
            ema_q !== 16'd10000 || quote_bid_q !== 16'd9995 || quote_ask_q !== 16'd10005) begin
            $display("FAIL C1: mv=%0d slot=%0d ep=%0d f=%0d r=%0d allow=%0d pos=%0d ema=%0d",
                match_valid_q, best_slot_q, exec_price_q, fill_qty_q, rem_qty_q, order_allow_q, next_pos_q, ema_q);
            $fatal(1);
        end
        ema_init_en = 0; mid_price = 10040; kill_n = 0;
        @(posedge clk);
        #1;
        if (order_allow_q !== 1'b0 || reject_code_q !== 3'b100 || ema_q !== 16'd10010 ||
            quote_bid_q !== 16'd10005 || quote_ask_q !== 16'd10015) begin
            $display("FAIL C2: allow=%0d rc=%b ema=%0d q=%0d/%0d", order_allow_q, reject_code_q, ema_q, quote_bid_q, quote_ask_q);
            $fatal(1);
        end
        $display("PASS: SiCore-FinHftTile (LOB slot=1@10020 fill=30/15 + KillSwitch + EMA=10010 PASS)!");
        $finish;
    end
endmodule
