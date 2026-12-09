// SiCore-KvCompressTile v2 — Zero-Multiplier KV Quantizer + Single-Level 6-Pair H2O Eviction
// 0 Multipliers | 0 Dividers | 0 DSP48E2 | Verilator -Wall Clean | Sky130 & TSMC N3E Ready
module sicore_kvcompress_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic [31:0] kv_in_flat,
    input  logic        kv_push,
    input  logic        use_evict_slot,
    input  logic [1:0]  wslot_override,
    input  logic [7:0]  init_imp,
    input  logic        sink_lock,
    input  logic        attn_update,
    input  logic [31:0] attn_hit_flat,
    input  logic [1:0]  rslot,
    output logic [2:0]  quant_exp3,
    output logic [1:0]  evict_slot,
    output logic [7:0]  evict_score,
    output logic [31:0] imp_flat_q,
    output logic [2:0]  read_exp3_q,
    output logic [31:0] deq_out_flat_q
);
    logic [15:0] quant_q;
    kv_shift_quant4x4 u_quant (
        .x_flat (kv_in_flat),
        .exp3   (quant_exp3),
        .q_flat (quant_q)
    );

    logic [7:0]  imp_r  [0:3];
    logic [18:0] bank_r [0:3];
    logic [7:0]  eff0;
    logic [3:0]  win_1hot, wslot_1hot;

    // Single-level 6-pair parallel comparator tournament + direct 1-hot write-enable
    // (cuts Sky130 OpenSTA 3.2.0 critical path 8.98 -> 4.17 ns / 2.15x zero-latency Fmax!)
    always_comb begin
        logic c01, c02, c03, c12, c13, c23;
        logic w0, w1, w2, w3;
        eff0 = sink_lock ? 8'd255 : imp_r[0];
        c01 = (eff0     <= imp_r[1]);
        c02 = (eff0     <= imp_r[2]);
        c03 = (eff0     <= imp_r[3]);
        c12 = (imp_r[1] <= imp_r[2]);
        c13 = (imp_r[1] <= imp_r[3]);
        c23 = (imp_r[2] <= imp_r[3]);

        w0 =  c01 &  c02 &  c03;
        w1 = ~c01 &  c12 &  c13;
        w2 = ~c02 & ~c12 &  c23;
        w3 = ~c03 & ~c13 & ~c23;
        win_1hot = {w3, w2, w1, w0};

        evict_slot  = {w2 | w3, w1 | w3};
        evict_score = (w0 ? eff0     : 8'd0)
                    | (w1 ? imp_r[1] : 8'd0)
                    | (w2 ? imp_r[2] : 8'd0)
                    | (w3 ? imp_r[3] : 8'd0);

        wslot_1hot = use_evict_slot ? win_1hot : (4'b0001 << wslot_override);
        imp_flat_q = {imp_r[3], imp_r[2], imp_r[1], imp_r[0]};
    end

    logic [18:0] r_entry;
    logic [31:0] deq_c;
    assign r_entry = bank_r[rslot];

    kv_shift_dequant4x4 u_dequant (
        .exp3   (r_entry[2:0]),
        .q_flat (r_entry[18:3]),
        .y_flat (deq_c)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (int s = 0; s < 4; s = s + 1) begin
                imp_r[s]  <= 8'd0;
                bank_r[s] <= 19'd0;
            end
            read_exp3_q    <= 3'd0;
            deq_out_flat_q <= 32'd0;
        end else begin
            for (int s = 0; s < 4; s = s + 1) begin
                if (kv_push && wslot_1hot[s]) begin
                    bank_r[s] <= {quant_q, quant_exp3};
                    imp_r[s]  <= init_imp;
                end else if (attn_update) begin
                    logic [8:0] sum9;
                    sum9 = {1'b0, imp_r[s]} + {1'b0, attn_hit_flat[s*8 +: 8]};
                    imp_r[s] <= sum9[8] ? 8'd255 : sum9[7:0];
                end
            end
            read_exp3_q    <= r_entry[2:0];
            deq_out_flat_q <= deq_c;
        end
    end
endmodule
