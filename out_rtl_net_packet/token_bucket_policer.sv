// Pure-RTL Zero-Multiplier Hardware QoS / DDoS Token-Bucket Rate Limiter
module token_bucket_policer (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic       tb_init_en,
    input  logic [7:0] refill,
    input  logic [7:0] burst_cap,
    input  logic [7:0] pkt_len,
    output logic       admit_q,
    output logic [7:0] tokens_q
);
    logic [8:0] sum9;
    logic [7:0] avail, tok_next;
    logic       can_admit, admit_c;

    always_comb begin
        sum9      = {1'b0, tokens_q} + {1'b0, refill};
        avail     = (sum9 >= {1'b0, burst_cap}) ? burst_cap : sum9[7:0];
        can_admit = (avail >= pkt_len);
        tok_next  = tb_init_en ? burst_cap : (can_admit ? (avail - pkt_len) : avail);
        admit_c   = tb_init_en | can_admit;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            admit_q  <= 1'b0;
            tokens_q <= 8'd0;
        end else if (en) begin
            admit_q  <= admit_c;
            tokens_q <= tok_next;
        end
    end
endmodule
