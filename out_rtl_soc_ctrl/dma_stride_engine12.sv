// Zero-Multiplier 12-Bit 2D Strided Tensor DMA Address Generator (0 DSP48E2!)
module dma_stride_engine12 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        start,
    input  logic [11:0] base_addr,
    input  logic [11:0] stride,
    input  logic [3:0]  burst_len,
    output logic [11:0] cur_addr_q,
    output logic [3:0]  rem_cnt_q,
    output logic        busy_q,
    output logic        done_pulse
);
    logic do_start, rem_le1;
    assign do_start   = start && !busy_q;
    assign rem_le1    = (rem_cnt_q <= 4'd1);
    assign done_pulse = (busy_q && rem_le1) || (do_start && (burst_len == 4'd0));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cur_addr_q <= 12'd0;
            rem_cnt_q  <= 4'd0;
            busy_q     <= 1'b0;
        end else if (do_start) begin
            cur_addr_q <= base_addr;
            rem_cnt_q  <= burst_len;
            busy_q     <= (burst_len != 4'd0);
        end else if (busy_q) begin
            cur_addr_q <= cur_addr_q + stride;
            rem_cnt_q  <= rem_le1 ? 4'd0 : (rem_cnt_q - 4'd1);
            busy_q     <= !rem_le1;
        end
    end
endmodule
