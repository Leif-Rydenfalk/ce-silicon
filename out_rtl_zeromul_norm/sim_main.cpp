#include "Vsicore_zeromul_norm_block.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>

static void tick(Vsicore_zeromul_norm_block* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->clk = 0; dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vsicore_zeromul_norm_block;
    dut->rst_n = 0; dut->load_w = 0; dut->w2_mode = 1; dut->override_dense = 0; dut->do_relu = 1;
    tick(dut);
    dut->rst_n = 1;

    dut->load_w = 1;
    dut->w_row_sel = 0; dut->w_in_col_flat = 0x55; tick(dut);
    dut->w_row_sel = 1; dut->w_in_col_flat = 0xAA; tick(dut);
    dut->w_row_sel = 2; dut->w_in_col_flat = 0x55; tick(dut);
    dut->w_row_sel = 3; dut->w_in_col_flat = 0x00; tick(dut);
    dut->load_w = 0;

    dut->x_in_flat = ((uint32_t)(uint8_t)64 << 24) | ((uint32_t)(uint8_t)(-64) << 16)
                   | ((uint32_t)(uint8_t)64 << 8) | (uint32_t)(uint8_t)64;
    dut->moe_scores_flat = ((uint32_t)(uint8_t)95 << 24) | ((uint32_t)(uint8_t)5 << 16)
                         | ((uint32_t)(uint8_t)80 << 8) | (uint32_t)(uint8_t)(-10);
    for (int i = 0; i < 14; ++i) tick(dut);

    int8_t y0 = (int8_t)(dut->y_res_flat & 0xFF);
    int8_t y1 = (int8_t)((dut->y_res_flat >> 8) & 0xFF);
    int8_t y2 = (int8_t)((dut->y_res_flat >> 16) & 0xFF);
    int8_t y3 = (int8_t)((dut->y_res_flat >> 24) & 0xFF);
    bool ok = (dut->l1_in_q == 256) && (dut->l1_out_q == 272) && (dut->expert_mask_q == 0b1010)
           && (y0 == 64) && (y1 == 72) && (y2 == -64) && (y3 == 72);
    std::printf("%s: l1_in=%u l1_out=%u mask=%u y_res=(%d,%d,%d,%d)\n",
        ok ? "PASS" : "FAIL", dut->l1_in_q, dut->l1_out_q, dut->expert_mask_q, y0, y1, y2, y3);
    delete dut;
    return ok ? 0 : 1;
}
