#include "Vsicore_specdecode_tile.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>

static inline void tick(Vsicore_specdecode_tile* top) {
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
    auto* top = new Vsicore_specdecode_tile;
    top->rst_n = 0; top->strict_mode = 1; top->spec_step_en = 0; top->commit_en = 0;
    top->draft_tok_flat = 0; top->target_tok_flat = 0;
    top->draft_logit_flat = 0; top->target_logit_flat = 0;
    top->bonus_tok = 12; top->eos_tok = 15;
    tick(top);
    top->rst_n = 1;

    top->spec_step_en = 1;
    for (int i = 0; i < 4; ++i) tick(top);
    top->spec_step_en = 0;
    if (top->spec_pos_q != 4 || top->base_pos_q != 0) { std::cerr << "FAIL draft ptr\n"; return 1; }

    top->draft_tok_flat  = (10u << 12) | (7u << 8) | (6u << 4) | 3u;
    top->target_tok_flat = (10u << 12) | (9u << 8) | (6u << 4) | 3u;
    top->commit_en = 1;
    tick(top);
    top->commit_en = 0;
    if (top->accept_count_q != 2 || top->final_tok_q != 9 || top->base_pos_q != 3 || top->spec_pos_q != 3) {
        std::cerr << "FAIL round1\n"; return 1;
    }

    top->strict_mode = 0;
    top->draft_logit_flat  = pack4(-8, 8, 32, 0);
    top->target_logit_flat = pack4(-4, 12, 36, 4);
    top->bonus_tok = 15;
    top->commit_en = 1;
    tick(top);
    top->commit_en = 0;
    if (top->accept_count_q != 4 || top->base_pos_q != 8 || top->halted_q != 1) {
        std::cerr << "FAIL round2\n"; return 1;
    }

    std::cout << "PASS: Verilator C++ SiCore-SpecDecodeTile (Greedy Rollback 4->3 acc=2 fin=9 | Log2 All-4 +5->8 HALT=1)!\n";
    delete top;
    return 0;
}
