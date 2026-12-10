// Pure-RTL Zero-Multiplier 4-Lane Masked SQL SUM/MAX/COUNT Streaming Aggregator
module group_by_agg4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [7:0] v0, v1, v2, v3,
    input  logic [3:0] mask,
    output logic [9:0] sum_q,
    output logic [7:0] max_q,
    output logic [2:0] cnt_q
);
    logic [7:0] g0, g1, g2, g3, m01, m23, mx_c;
    logic [9:0] sum_c;
    logic [2:0] cnt_c;

    always_comb begin
        g0    = mask[0] ? v0 : 8'd0;
        g1    = mask[1] ? v1 : 8'd0;
        g2    = mask[2] ? v2 : 8'd0;
        g3    = mask[3] ? v3 : 8'd0;
        sum_c = {2'd0, g0} + {2'd0, g1} + {2'd0, g2} + {2'd0, g3};
        m01   = (g0 >= g1) ? g0 : g1;
        m23   = (g2 >= g3) ? g2 : g3;
        mx_c  = (m01 >= m23) ? m01 : m23;
        cnt_c = {2'd0, mask[0]} + {2'd0, mask[1]} + {2'd0, mask[2]} + {2'd0, mask[3]};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sum_q <= 10'd0;
            max_q <= 8'd0;
            cnt_q <= 3'd0;
        end else if (en) begin
            sum_q <= sum_c;
            max_q <= mx_c;
            cnt_q <= cnt_c;
        end
    end
endmodule
