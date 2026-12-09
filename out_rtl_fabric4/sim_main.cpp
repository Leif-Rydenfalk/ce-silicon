#include "Vsicore_zeromul_fabric4.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>

static inline void tick(Vsicore_zeromul_fabric4* top) {
    top->clk = 0; top->eval();
    top->clk = 1; top->eval();
    top->clk = 0; top->eval();
}

static inline uint32_t pack4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t)(uint8_t)a
         | ((uint32_t)(uint8_t)b << 8)
         | ((uint32_t)(uint8_t)c << 16)
         | ((uint32_t)(uint8_t)d << 24);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* top = new Vsicore_zeromul_fabric4;

    top->rst_n = 0;
    for (int i = 0; i < 4; ++i) top->tile_in_flat[i] = 0;
    top->tile_dst_flat = 0;
    top->tile_req = 0; top->ring_fwd_en = 0; top->diag_fwd_en = 0; top->bcast_req = 0;
    top->bcast_flit = 0; top->bcast_dst = 0;
    top->all_reduce_en = 0; top->step_tok = 0; top->win_tok_id = 0; top->eos_id = 3;
    tick(top);
    top->rst_n = 1;

    uint32_t f0 = pack4(12, -24, 36, 100);
    top->tile_in_flat[0] = f0;
    top->tile_dst_flat = 2;
    top->tile_req = 0b0001;
    tick(top);
    top->tile_req = 0;
    if (top->r_out_flat[0] != f0) {
        std::cerr << "FAIL hop0\n"; return 1;
    }

    top->ring_fwd_en = 0b0010;
    top->diag_fwd_en = 0b0100;
    tick(top);
    top->ring_fwd_en = 0; top->diag_fwd_en = 0;
    if (top->r_out_flat[1] != f0 || top->r_out_flat[2] != f0) {
        std::cerr << "FAIL ring/diag\n"; return 1;
    }

    top->tile_in_flat[2] = pack4(8, 30, -16, 50);
    top->ring_fwd_en = 0b0100;
    top->all_reduce_en = 1;
    tick(top);
    top->ring_fwd_en = 0; top->all_reduce_en = 0;
    uint32_t exp_red = pack4(20, 6, 20, 127);
    if (top->r_out_flat[2] != exp_red) {
        std::cerr << "FAIL allreduce got=" << std::hex << top->r_out_flat[2] << "\n"; return 1;
    }

    top->step_tok = 1; top->win_tok_id = 2; tick(top);
    top->win_tok_id = 3; tick(top);
    top->step_tok = 0;
    if (top->pos_q != 1 || top->causal_mask != 0b0011 || top->halted_q != 1) {
        std::cerr << "FAIL autoreg\n"; return 1;
    }

    std::cout << "PASS: Verilator C++ SiCore-ZeroMulFabric4 (2x2 Torus + SHARP All-Reduce [20,6,20,127] + Global AutoReg HALT=1)!\n";
    delete top;
    return 0;
}
