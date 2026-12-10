// Pure-RTL Zero-Multiplier Hardware QoS / DDoS Token-Bucket Rate Limiter v2
// Parallel speculative (tokens+refill-pkt_len) || (burst_cap-pkt_len) + 3:2 CSA!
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
    wire [8:0] sum9    = {1'b0, tokens_q} + {1'b0, refill};
    wire       use_cap = (sum9 >= {1'b0, burst_cap});

    // Speculative branch A: burst_cap - pkt_len (runs in parallel with sum9!)
    wire [8:0] cap_sub = {1'b0, burst_cap} + {1'b0, ~pkt_len} + 9'd1;
    wire       cap_ge  = cap_sub[8];

    // Speculative branch B: (tokens_q + refill) - pkt_len via 3:2 CSA
    wire [9:0] t10     = {2'b00, tokens_q};
    wire [9:0] r10     = {2'b00, refill};
    wire [9:0] p_inv10 = {2'b11, ~pkt_len};
    wire [9:0] s1      = t10 ^ r10 ^ p_inv10;
    wire [9:0] c1      = {((t10[8:0] & r10[8:0]) | (t10[8:0] & p_inv10[8:0]) | (r10[8:0] & p_inv10[8:0])), 1'b1};
    /* verilator lint_off UNUSEDSIGNAL */
    wire [9:0] sum_sub = s1 + c1;
    /* verilator lint_on UNUSEDSIGNAL */
    wire       sum_ge  = ~sum_sub[9];

    wire       can_admit = use_cap ? cap_ge : sum_ge;
    wire [7:0] avail     = use_cap ? burst_cap : sum9[7:0];
    wire [7:0] after_sub = use_cap ? cap_sub[7:0] : sum_sub[7:0];
    wire [7:0] tok_next  = tb_init_en ? burst_cap : (can_admit ? after_sub : avail);
    wire       admit_c   = tb_init_en | can_admit;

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
