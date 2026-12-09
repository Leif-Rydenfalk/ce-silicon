// Zero-Multiplier 4-Port Wormhole Token-Stream NoC Router + Speculative Parallel SHARP In-Network All-Reduce (v2, 0 DSP48E2!)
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
    logic [3:0]  grant_c;
    logic [1:0]  grant_id_c, sel_dst_c;
    logic        any_grant_c;
    logic [31:0] cand0_c, cand1_c, cand2_c, cand3_c, fin_flit_c;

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

    // Exact sat_add8(a, a) = sat8(a <<< 1) with ZERO adders!
    function automatic logic [31:0] sharp_dbl4x8(input logic [31:0] a);
        logic [31:0] r;
        for (int i = 0; i < 4; i = i + 1) begin
            logic [7:0] x;
            x = a[i*8 +: 8];
            if (!x[7] && x[6])      r[i*8 +: 8] = 8'h7F;
            else if (x[7] && !x[6]) r[i*8 +: 8] = 8'h80;
            else                    r[i*8 +: 8] = {x[6:0], 1'b0};
        end
        sharp_dbl4x8 = r;
    endfunction

    function automatic logic [31:0] sharp_add4x8(
        input logic [31:0] a,
        input logic [31:0] b
    );
        logic [31:0] r;
        for (int i = 0; i < 4; i = i + 1)
            r[i*8 +: 8] = sat_add8(a[i*8 +: 8], b[i*8 +: 8]);
        sharp_add4x8 = r;
    endfunction

    // 1. Speculative parallel SHARP 4xINT8 All-Reduce IN PARALLEL with arbitration!
    always_comb begin
        cand0_c = reduce_en ? sharp_dbl4x8(p0_flit)         : p0_flit;
        cand1_c = reduce_en ? sharp_add4x8(p0_flit, p1_flit): p1_flit;
        cand2_c = reduce_en ? sharp_add4x8(p0_flit, p2_flit): p2_flit;
        cand3_c = reduce_en ? sharp_add4x8(p0_flit, p3_flit): p3_flit;
    end

    // 2. Direct 4-case parallel round-robin arbiter (no rotate-right -> encode -> rotate-left chain!)
    always_comb begin
        logic [3:0] g_p0, g_p1, g_p2, g_p3;
        g_p0 = {req[3] & ~req[0] & ~req[1] & ~req[2],
                req[2] & ~req[0] & ~req[1],
                req[1] & ~req[0],
                req[0]};
        g_p1 = {req[3] & ~req[1] & ~req[2],
                req[2] & ~req[1],
                req[1],
                req[0] & ~req[1] & ~req[2] & ~req[3]};
        g_p2 = {req[3] & ~req[2],
                req[2],
                req[1] & ~req[2] & ~req[3] & ~req[0],
                req[0] & ~req[2] & ~req[3]};
        g_p3 = {req[3],
                req[2] & ~req[3] & ~req[0] & ~req[1],
                req[1] & ~req[3] & ~req[0],
                req[0] & ~req[3]};

        case (prio_q)
            2'd0:    grant_c = g_p0;
            2'd1:    grant_c = g_p1;
            2'd2:    grant_c = g_p2;
            default: grant_c = g_p3;
        endcase

        grant_id_c  = {grant_c[2] | grant_c[3], grant_c[1] | grant_c[3]};
        any_grant_c = |req;

        case (grant_id_c)
            2'd0:    begin fin_flit_c = cand0_c; sel_dst_c = dst0; end
            2'd1:    begin fin_flit_c = cand1_c; sel_dst_c = dst1; end
            2'd2:    begin fin_flit_c = cand2_c; sel_dst_c = dst2; end
            default: begin fin_flit_c = cand3_c; sel_dst_c = dst3; end
        endcase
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
