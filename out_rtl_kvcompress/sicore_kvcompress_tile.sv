// SiCore-KvCompressTile — Zero-Multiplier KV Quantizer + StreamingLLM Sink + H2O Eviction Bank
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
    logic [7:0]  eff0, sc01, sc23;
    logic [1:0]  id01, id23, wslot_eff;

    always_comb begin
        eff0 = sink_lock ? 8'd255 : imp_r[0];
        if (eff0 <= imp_r[1]) begin sc01 = eff0;     id01 = 2'd0; end
        else                  begin sc01 = imp_r[1]; id01 = 2'd1; end

        if (imp_r[2] <= imp_r[3]) begin sc23 = imp_r[2]; id23 = 2'd2; end
        else                      begin sc23 = imp_r[3]; id23 = 2'd3; end

        if (sc01 <= sc23) begin evict_score = sc01; evict_slot = id01; end
        else              begin evict_score = sc23; evict_slot = id23; end

        wslot_eff = use_evict_slot ? evict_slot : wslot_override;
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
                if (kv_push && (wslot_eff == s[1:0])) begin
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
