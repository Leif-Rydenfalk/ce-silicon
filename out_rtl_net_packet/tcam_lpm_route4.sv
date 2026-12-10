// Pure-RTL Zero-Multiplier 4-Rule Hardware TCAM Longest-Prefix-Match Router v2 (O(1) priority encoder, 0 DSP48E2)
module tcam_lpm_route4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        en,
    input  logic        rule_we,
    input  logic [1:0]  rule_slot,
    input  logic [15:0] rule_prefix,
    input  logic [15:0] rule_mask,
    input  logic [1:0]  rule_nhop,
    input  logic        rule_valid,
    input  logic [15:0] dst_ip,
    output logic        route_hit_q,
    output logic [1:0]  next_hop_q,
    output logic [1:0]  matched_rule_q
);
    logic [15:0] prefixes [0:3];
    logic [15:0] masks    [0:3];
    logic [1:0]  nhops    [0:3];
    logic [3:0]  valid_b;

    wire [3:0] m = {
        valid_b[3] & ~(|((dst_ip ^ prefixes[3]) & masks[3])),
        valid_b[2] & ~(|((dst_ip ^ prefixes[2]) & masks[2])),
        valid_b[1] & ~(|((dst_ip ^ prefixes[1]) & masks[1])),
        valid_b[0] & ~(|((dst_ip ^ prefixes[0]) & masks[0]))
    };
    wire       hit_c  = |m;
    wire       s0     = m[0];
    wire       s1     = ~m[0] & m[1];
    wire       s2     = ~m[0] & ~m[1] & m[2];
    wire       s3     = ~m[0] & ~m[1] & ~m[2] & m[3];
    wire [1:0] rule_c = {(s2 | s3), (s1 | s3)};
    wire [1:0] nh_c   = ({2{s0}} & nhops[0]) | ({2{s1}} & nhops[1]) | ({2{s2}} & nhops[2]) | ({2{s3}} & nhops[3]);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_b <= 4'd0;
            prefixes[0] <= 16'd0; prefixes[1] <= 16'd0; prefixes[2] <= 16'd0; prefixes[3] <= 16'd0;
            masks[0]    <= 16'd0; masks[1]    <= 16'd0; masks[2]    <= 16'd0; masks[3]    <= 16'd0;
            nhops[0]    <= 2'd0;  nhops[1]    <= 2'd0;  nhops[2]    <= 2'd0;  nhops[3]    <= 2'd0;
            route_hit_q    <= 1'b0;
            next_hop_q     <= 2'd0;
            matched_rule_q <= 2'd0;
        end else begin
            if (rule_we) begin
                prefixes[rule_slot] <= rule_prefix;
                masks[rule_slot]    <= rule_mask;
                nhops[rule_slot]    <= rule_nhop;
                valid_b[rule_slot]  <= rule_valid;
            end
            if (en) begin
                route_hit_q    <= hit_c;
                next_hop_q     <= nh_c;
                matched_rule_q <= rule_c;
            end
        end
    end
endmodule
