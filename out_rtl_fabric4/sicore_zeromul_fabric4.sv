// SiCore-ZeroMulFabric4 — 2x2 Torus Token-Stream NoC + SHARP All-Reduce + Global AutoReg Sync
// Zero Hardware Multipliers | 0 DSP48E2 | Verilator -Wall Clean | Sky130 & TSMC N3E Ready
module sicore_zeromul_fabric4 (
    input  logic         clk,
    input  logic         rst_n,
    input  logic [127:0] tile_in_flat,
    input  logic [7:0]   tile_dst_flat,
    input  logic [3:0]   tile_req,
    input  logic [3:0]   ring_fwd_en,
    input  logic [3:0]   diag_fwd_en,
    input  logic [31:0]  bcast_flit,
    input  logic [1:0]   bcast_dst,
    input  logic [3:0]   bcast_req,
    input  logic         all_reduce_en,
    input  logic         step_tok,
    input  logic [1:0]   win_tok_id,
    input  logic [1:0]   eos_id,
    output logic [3:0]   r_valid_q,
    output logic [7:0]   r_dst_flat,
    output logic [127:0] r_out_flat,
    output logic [3:0]   pos_q,
    output logic [3:0]   causal_mask,
    output logic         halted_q
);
    logic [31:0] r_out   [0:3];
    logic [1:0]  r_dst   [0:3];
    /* verilator lint_off UNUSEDSIGNAL */
    logic [3:0]  r_grant [0:3];
    logic [1:0]  r_prio  [0:3];
    /* verilator lint_on UNUSEDSIGNAL */

    genvar r;
    generate
        for (r = 0; r < 4; r = r + 1) begin : gen_noc
            localparam int PREV = (r + 3) % 4;
            localparam int DIAG = (r + 2) % 4;
            logic [3:0] req_vec;
            assign req_vec = {
                bcast_req[r],
                r_valid_q[DIAG] & diag_fwd_en[r],
                r_valid_q[PREV] & ring_fwd_en[r],
                tile_req[r]
            };

            token_noc_router4 u_rtr (
                .clk        (clk),
                .rst_n      (rst_n),
                .req        (req_vec),
                .reduce_en  (all_reduce_en),
                .p0_flit    (tile_in_flat[r*32 +: 32]),
                .p1_flit    (r_out[PREV]),
                .p2_flit    (r_out[DIAG]),
                .p3_flit    (bcast_flit),
                .dst0       (tile_dst_flat[r*2 +: 2]),
                .dst1       (r_dst[PREV]),
                .dst2       (r_dst[DIAG]),
                .dst3       (bcast_dst),
                .grant_q    (r_grant[r]),
                .valid_q    (r_valid_q[r]),
                .dst_q      (r_dst[r]),
                .prio_q     (r_prio[r]),
                .out_flit_q (r_out[r])
            );

            assign r_dst_flat[r*2 +: 2]   = r_dst[r];
            assign r_out_flat[r*32 +: 32] = r_out[r];
        end
    endgenerate

    // Global Autoregressive Position & Causal Mask Synchronizer
    assign causal_mask = {
        (pos_q >= 4'd3),
        (pos_q >= 4'd2),
        (pos_q >= 4'd1),
        1'b1
    };

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pos_q    <= 4'd0;
            halted_q <= 1'b0;
        end else if (step_tok && !halted_q) begin
            if (win_tok_id == eos_id)
                halted_q <= 1'b1;
            else
                pos_q <= pos_q + 4'd1;
        end
    end
endmodule
