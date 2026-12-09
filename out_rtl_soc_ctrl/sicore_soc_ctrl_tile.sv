// SiCore-SoCCtrlTile — Autonomous Command FIFO + 2D Strided DMA + Fault-Tolerant 4-Tile Barrier
// 0 Multipliers | 0 Dividers | 0 DSP48E2 | Verilator -Wall Clean | Sky130 & TSMC N3E Ready
module sicore_soc_ctrl_tile (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        cmd_enq,
    input  logic        cmd_deq,
    input  logic [15:0] cmd_in,
    input  logic        dma_start,
    input  logic [11:0] dma_base,
    input  logic [11:0] dma_stride,
    input  logic [3:0]  dma_burst_len,
    input  logic [3:0]  tile_done,
    input  logic [3:0]  fault_mask,
    output logic [15:0] cmd_out,
    output logic [2:0]  cmd_count_q,
    output logic        cmd_full,
    output logic        cmd_empty,
    output logic [11:0] dma_cur_addr_q,
    output logic [3:0]  dma_rem_cnt_q,
    output logic        dma_busy_q,
    output logic        dma_done_pulse,
    output logic [3:0]  barrier_arrive_q,
    output logic        barrier_release
);
    cmd_queue_fifo4 u_fifo (
        .clk     (clk),
        .rst_n   (rst_n),
        .enq     (cmd_enq),
        .deq     (cmd_deq),
        .cmd_in  (cmd_in),
        .cmd_out (cmd_out),
        .count_q (cmd_count_q),
        .full    (cmd_full),
        .empty   (cmd_empty)
    );

    dma_stride_engine12 u_dma (
        .clk        (clk),
        .rst_n      (rst_n),
        .start      (dma_start),
        .base_addr  (dma_base),
        .stride     (dma_stride),
        .burst_len  (dma_burst_len),
        .cur_addr_q (dma_cur_addr_q),
        .rem_cnt_q  (dma_rem_cnt_q),
        .busy_q     (dma_busy_q),
        .done_pulse (dma_done_pulse)
    );

    tile_barrier_sync4 u_bar (
        .clk             (clk),
        .rst_n           (rst_n),
        .tile_done       (tile_done),
        .fault_mask      (fault_mask),
        .arrive_q        (barrier_arrive_q),
        .barrier_release (barrier_release)
    );
endmodule
