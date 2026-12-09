#include "Vsicore_rope_qk_tile.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>

static void tick(Vsicore_rope_qk_tile* dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
    dut->clk = 0; dut->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vsicore_rope_qk_tile;
    dut->rst_n = 0; dut->k_we = 0; tick(dut);
    dut->rst_n = 1;

    dut->k_we = 1;
    dut->k_in_flat = (0u << 24) | (64u << 16) | (0u << 8) | 64u;
    dut->pos_k_lo = 0b00100; dut->pos_k_hi = 0b00100; dut->k_waddr = 0; tick(dut);
    dut->pos_k_lo = 0b00100; dut->pos_k_hi = 0b00100; dut->k_waddr = 1; tick(dut);
    dut->pos_k_lo = 0b10100; dut->pos_k_hi = 0b10100; dut->k_waddr = 2; tick(dut);
    dut->pos_k_lo = 0b00100; dut->pos_k_hi = 0b00100; dut->k_waddr = 3; tick(dut);
    dut->k_we = 0;

    dut->q_in_flat = (0u << 24) | (64u << 16) | (0u << 8) | 64u;
    dut->pos_q_lo = 0b00100; dut->pos_q_hi = 0b00100;
    dut->x_in_flat = ((uint32_t)(uint8_t)8 << 24) | ((uint32_t)(uint8_t)(-4) << 16)
                   | ((uint32_t)(uint8_t)10 << 8) | (uint32_t)(uint8_t)5;
    dut->causal_mask = 0b0111;

    int8_t vmat[16] = {10, 20, -99, 99, 4, 16, -99, 99, -12, 4, -99, 99, 20, 4, -99, 99};
    for (int w = 0; w < 4; ++w) {
        uint32_t word = 0;
        for (int b = 0; b < 4; ++b)
            word |= ((uint32_t)(uint8_t)vmat[w * 4 + b]) << (b * 8);
        dut->v_in_flat[w] = word;
    }

    for (int i = 0; i < 6; ++i) tick(dut);

    int8_t s0 = (int8_t)(dut->score_flat & 0xFF);
    int8_t s1 = (int8_t)((dut->score_flat >> 8) & 0xFF);
    int8_t s2 = (int8_t)((dut->score_flat >> 16) & 0xFF);
    int8_t s3 = (int8_t)((dut->score_flat >> 24) & 0xFF);
    int8_t h0 = (int8_t)(dut->h_attn_flat & 0xFF);
    int8_t h1 = (int8_t)((dut->h_attn_flat >> 8) & 0xFF);
    int8_t h2 = (int8_t)((dut->h_attn_flat >> 16) & 0xFF);
    int8_t h3 = (int8_t)((dut->h_attn_flat >> 24) & 0xFF);

    bool ok = (dut->p_sum_q == 256) && (h0 == 20) && (h1 == 20) && (h2 == -8) && (h3 == 20);
    std::printf("%s: p_sum=%u scores=(%d,%d,%d,%d) h_attn=(%d,%d,%d,%d)\n",
        ok ? "PASS" : "FAIL", dut->p_sum_q, s0, s1, s2, s3, h0, h1, h2, h3);
    delete dut;
    return ok ? 0 : 1;
}
