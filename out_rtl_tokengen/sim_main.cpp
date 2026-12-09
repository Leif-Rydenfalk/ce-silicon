#include "Vsicore_tokengen_tile.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>

static void tick(Vsicore_tokengen_tile* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->clk = 0; dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vsicore_tokengen_tile;
    dut->rst_n = 0; dut->load_w = 0; dut->w2_mode = 1; dut->step_tok = 0; dut->temp_sel = 0; dut->eos_id = 3;
    tick(dut);
    dut->rst_n = 1;

    dut->load_w = 1;
    dut->w_row_sel = 0; dut->w_in_col_flat = 0b00100111; tick(dut);
    dut->w_row_sel = 1; dut->w_in_col_flat = 0b00100000; tick(dut);
    dut->w_row_sel = 2; dut->w_in_col_flat = 0b10000000; tick(dut);
    dut->w_row_sel = 3; dut->w_in_col_flat = 0b10000000; tick(dut);
    dut->load_w = 0;

    dut->h_in_flat = 0x00004040u; // [64, 64, 0, 0]
    for (int i = 0; i < 10; ++i) tick(dut);
    dut->step_tok = 1; tick(dut); dut->step_tok = 0;
    uint8_t tok1 = dut->tok_id_q;
    uint8_t pos1 = dut->pos_q;
    uint8_t mask1 = dut->causal_mask;

    dut->h_in_flat = 0x40400000u; // [0, 0, 64, 64] -> <EOS>
    for (int i = 0; i < 10; ++i) tick(dut);
    dut->step_tok = 1; tick(dut); dut->step_tok = 0;

    bool ok = (tok1 == 2) && (pos1 == 1) && (mask1 == 0b0011) && (dut->tok_id_q == 3) && (dut->halted_q == 1);
    std::printf("%s: tok1=%u pos1=%u mask1=%u tok_eos=%u halted=%u rng=0x%04X\n",
        ok ? "PASS" : "FAIL", tok1, pos1, mask1, dut->tok_id_q, dut->halted_q, dut->rng16_q);
    delete dut;
    return ok ? 0 : 1;
}
