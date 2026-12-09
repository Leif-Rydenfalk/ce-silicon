#include "Vsicore_soc_ctrl_tile.h"
#include "verilated.h"
#include <iostream>

static inline void tick(Vsicore_soc_ctrl_tile* top) {
    top->clk = 0; top->eval();
    top->clk = 1; top->eval();
    top->clk = 0; top->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* top = new Vsicore_soc_ctrl_tile;
    top->rst_n = 0; top->cmd_enq = 0; top->cmd_deq = 0; top->dma_start = 0;
    top->cmd_in = 0; top->dma_base = 0; top->dma_stride = 0; top->dma_burst_len = 0;
    top->tile_done = 0; top->fault_mask = 0b1000;
    tick(top);
    top->rst_n = 1;

    top->cmd_in = 0xA55A; top->cmd_enq = 1; tick(top); top->cmd_enq = 0;
    if (top->cmd_out != 0xA55A || top->cmd_count_q != 1) { std::cerr << "FAIL fifo\n"; return 1; }
    top->cmd_deq = 1; tick(top); top->cmd_deq = 0;

    top->dma_base = 0x100; top->dma_stride = 0x20; top->dma_burst_len = 3;
    top->dma_start = 1; tick(top); top->dma_start = 0;
    uint16_t a0 = top->dma_cur_addr_q; tick(top);
    uint16_t a1 = top->dma_cur_addr_q; tick(top);
    uint16_t a2 = top->dma_cur_addr_q;
    if (a0 != 0x100 || a1 != 0x120 || a2 != 0x140 || !top->dma_done_pulse) { std::cerr << "FAIL dma\n"; return 1; }

    top->tile_done = 0b0011; tick(top);
    top->tile_done = 0b0100; top->eval();
    if (!top->barrier_release) { std::cerr << "FAIL barrier\n"; return 1; }
    tick(top); top->tile_done = 0; top->eval();
    if (top->barrier_arrive_q != 0) { std::cerr << "FAIL clear\n"; return 1; }

    std::cout << "PASS: Verilator C++ SiCore-SoCCtrlTile (FIFO=0xA55A | DMA 0x100/0x120/0x140 | Fault-Masked Barrier PASS)!\n";
    delete top;
    return 0;
}
