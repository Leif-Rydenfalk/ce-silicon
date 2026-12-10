// Pure-RTL Zero-Multiplier Early/Prompt/Late 8-Chip BPSK Gold-Code PRN Correlator + DLL
module prn_correlator8 (
    input  logic               clk,
    input  logic               rst_n,
    input  logic               en,
    input  logic signed  [7:0] rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7,
    input  logic         [7:0] prn_p, prn_e, prn_l,
    input  logic         [7:0] lock_thr,
    output logic signed [10:0] corr_p_q,
    output logic signed  [8:0] dll_err_q,
    output logic               lock_det_q
);
    function automatic logic signed [10:0] dot8(
        input logic signed [7:0] a0, a1, a2, a3, a4, a5, a6, a7,
        input logic        [7:0] p
    );
        logic signed [10:0] t0, t1, t2, t3, t4, t5, t6, t7;
        begin
            t0 = p[0] ? -{{3{a0[7]}}, a0} : {{3{a0[7]}}, a0};
            t1 = p[1] ? -{{3{a1[7]}}, a1} : {{3{a1[7]}}, a1};
            t2 = p[2] ? -{{3{a2[7]}}, a2} : {{3{a2[7]}}, a2};
            t3 = p[3] ? -{{3{a3[7]}}, a3} : {{3{a3[7]}}, a3};
            t4 = p[4] ? -{{3{a4[7]}}, a4} : {{3{a4[7]}}, a4};
            t5 = p[5] ? -{{3{a5[7]}}, a5} : {{3{a5[7]}}, a5};
            t6 = p[6] ? -{{3{a6[7]}}, a6} : {{3{a6[7]}}, a6};
            t7 = p[7] ? -{{3{a7[7]}}, a7} : {{3{a7[7]}}, a7};
            dot8 = t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7;
        end
    endfunction

    function automatic logic [7:0] abs11_sat8(input logic signed [10:0] v);
        logic [10:0] m;
        begin
            m = v[10] ? (-v) : v;
            abs11_sat8 = (|m[10:8]) ? 8'hFF : m[7:0];
        end
    endfunction

    logic signed [10:0] cp_c, ce_c, cl_c;
    logic         [7:0] ap_c, ae_c, al_c;
    logic signed  [8:0] dll_c;

    always_comb begin
        cp_c  = dot8(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, prn_p);
        ce_c  = dot8(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, prn_e);
        cl_c  = dot8(rx0, rx1, rx2, rx3, rx4, rx5, rx6, rx7, prn_l);
        ap_c  = abs11_sat8(cp_c);
        ae_c  = abs11_sat8(ce_c);
        al_c  = abs11_sat8(cl_c);
        dll_c = {1'b0, ae_c} - {1'b0, al_c};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            corr_p_q   <= 11'sd0;
            dll_err_q  <= 9'sd0;
            lock_det_q <= 1'b0;
        end else if (en) begin
            corr_p_q   <= cp_c;
            dll_err_q  <= dll_c;
            lock_det_q <= (ap_c >= lock_thr);
        end
    end
endmodule
