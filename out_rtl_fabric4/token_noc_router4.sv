// Zero-Multiplier 4-Port Wormhole Token-Stream NoC Router + SHARP In-Network All-Reduce (0 DSP48E2!)
module token_noc_router4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [3:0]  req,
    input  logic        reduce_en,
    input  logic [31:0] p0_flit,
    input  logic [31:0] p1_flit,
    input  logic [31:0] p2_flit,
    input  logic [31:0] p3_flit,
    input  logic [1:0]  dst0,
    input  logic [1:0]  dst1,
    input  logic [1:0]  dst2,
    input  logic [1:0]  dst3,
    output logic [3:0]  grant_q,
    output logic        valid_q,
    output logic [1:0]  dst_q,
    output logic [1:0]  prio_q,
    output logic [31:0] out_flit_q
);
    logic [3:0]  req_rot, g_rot, grant_c;
    logic [1:0]  grant_id_c, sel_dst_c;
    logic        any_grant_c;
    logic [31:0] sel_flit_c, red_flit_c, fin_flit_c;

    function automatic logic signed [7:0] sat_add8(
        input logic signed [7:0] a,
        input logic signed [7:0] b
    );
        logic signed [8:0] s;
        s = {a[7], a} + {b[7], b};
        if (s > 9'sd127)       sat_add8 = 8'sd127;
        else if (s < -9'sd128) sat_add8 = -8'sd128;
        else                   sat_add8 = s[7:0];
    endfunction

    always_comb begin
        // Rotate requests right by prio_q
        case (prio_q)
            2'd0: req_rot = req;
            2'd1: req_rot = {req[0], req[3:1]};
            2'd2: req_rot = {req[1:0], req[3:2]};
            default: req_rot = {req[2:0], req[3]};
        endcase

        // Strict 1-hot fixed-priority grant on rotated requests
        g_rot = 4'b0000;
        if (req_rot[0])      g_rot = 4'b0001;
        else if (req_rot[1]) g_rot = 4'b0010;
        else if (req_rot[2]) g_rot = 4'b0100;
        else if (req_rot[3]) g_rot = 4'b1000;

        // Rotate grants back left by prio_q
        case (prio_q)
            2'd0: grant_c = g_rot;
            2'd1: grant_c = {g_rot[2:0], g_rot[3]};
            2'd2: grant_c = {g_rot[1:0], g_rot[3:2]};
            default: grant_c = {g_rot[0], g_rot[3:1]};
        endcase

        grant_id_c  = {grant_c[2] | grant_c[3], grant_c[1] | grant_c[3]};
        any_grant_c = |req;

        case (grant_id_c)
            2'd0: begin sel_flit_c = p0_flit; sel_dst_c = dst0; end
            2'd1: begin sel_flit_c = p1_flit; sel_dst_c = dst1; end
            2'd2: begin sel_flit_c = p2_flit; sel_dst_c = dst2; end
            default: begin sel_flit_c = p3_flit; sel_dst_c = dst3; end
        endcase

        // Inline SHARP/SwarmX 4xINT8 Saturating Vector All-Reduce (`p0_flit + sel_flit_c`)
        for (int i = 0; i < 4; i = i + 1) begin
            red_flit_c[i*8 +: 8] = sat_add8(p0_flit[i*8 +: 8], sel_flit_c[i*8 +: 8]);
        end
        fin_flit_c = reduce_en ? red_flit_c : sel_flit_c;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            grant_q    <= 4'b0000;
            valid_q    <= 1'b0;
            dst_q      <= 2'd0;
            prio_q     <= 2'd0;
            out_flit_q <= 32'd0;
        end else begin
            grant_q    <= grant_c;
            valid_q    <= any_grant_c;
            dst_q      <= sel_dst_c;
            out_flit_q <= fin_flit_c;
            if (any_grant_c)
                prio_q <= grant_id_c + 2'd1;
        end
    end
endmodule
