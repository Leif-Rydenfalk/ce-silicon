#include "Vsicore_zeromul_train_tile.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>

static void tick(Vsicore_zeromul_train_tile* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->clk = 0; dut->eval();
}

static uint64_t pack4_i16(int16_t v) {
    uint64_t u = (uint16_t)v;
    return u | (u << 16) | (u << 32) | (u << 48);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vsicore_zeromul_train_tile;
    dut->rst_n = 0; dut->load_w = 0; dut->bwd_mode = 0; dut->update_en = 0; dut->do_relu = 1;
    tick(dut);
    dut->rst_n = 1;

    dut->load_w = 1;
    dut->w_row_sel = 0; dut->w_master_col_flat = pack4_i16(4050); tick(dut);
    dut->w_row_sel = 1; dut->w_master_col_flat = pack4_i16(5000); tick(dut);
    dut->w_row_sel = 2; dut->w_master_col_flat = pack4_i16(5000); tick(dut);
    dut->w_row_sel = 3; dut->w_master_col_flat = pack4_i16(5000); tick(dut);
    dut->load_w = 0;

    dut->x_in_flat  = 0x40404040u; // [64, 64, 64, 64]
    dut->dy_in_flat = 0x28282828u; // [40, 40, 40, 40]
    for (int i = 0; i < 10; ++i) tick(dut);
    int16_t fwd1 = (int16_t)(dut->psum_south_flat & 0xFFFF);

    dut->w_row_sel = 0; dut->bwd_mode = 1; dut->update_en = 1; tick(dut);
    dut->bwd_mode = 0; dut->update_en = 0;
    for (int i = 0; i < 10; ++i) tick(dut);
    int16_t fwd2 = (int16_t)(dut->psum_south_flat & 0xFFFF);

    int8_t g00 = (int8_t)dut->grad_00_q;
    int16_t m00 = (int16_t)dut->master_00_q;
    int8_t y0 = (int8_t)(dut->y_out_flat & 0xFF);
    bool ok = (fwd1 == 96) && (g00 == 10) && (m00 == 4130) && (dut->w_trit_00_q == 1) && (fwd2 == 128) && (y0 == 80);
    std::printf("%s: fwd1=%d grad=%d master=%d trit=%u fwd2=%d y0=%d\n",
        ok ? "PASS" : "FAIL", fwd1, g00, m00, dut->w_trit_00_q, fwd2, y0);
    delete dut;
    return ok ? 0 : 1;
}
