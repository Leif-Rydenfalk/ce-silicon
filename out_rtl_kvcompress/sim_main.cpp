#include "Vsicore_kvcompress_tile.h"
#include "verilated.h"
#include <cstdint>
#include <iostream>

static inline void tick(Vsicore_kvcompress_tile* top) {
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
    auto* top = new Vsicore_kvcompress_tile;
    top->rst_n = 0; top->kv_push = 0; top->use_evict_slot = 0; top->sink_lock = 1; top->attn_update = 0;
    top->kv_in_flat = 0; top->attn_hit_flat = 0; top->wslot_override = 0; top->rslot = 0; top->init_imp = 16;
    tick(top);
    top->rst_n = 1;

    uint32_t sink0 = pack4(112, -96, 64, -48);
    uint32_t v2new = pack4(96, -80, 48, -32);
    top->kv_push = 1; top->use_evict_slot = 0;
    top->wslot_override = 0; top->init_imp = 5;  top->kv_in_flat = sink0; tick(top);
    top->wslot_override = 1; top->init_imp = 40; top->kv_in_flat = pack4(24, -16, 12, -8); tick(top);
    top->wslot_override = 2; top->init_imp = 10; top->kv_in_flat = pack4(56, -48, 32, -16); tick(top);
    top->wslot_override = 3; top->init_imp = 80; top->kv_in_flat = pack4(12, -10, 6, -4); tick(top);
    top->kv_push = 0;

    top->use_evict_slot = 1; top->init_imp = 25; top->kv_in_flat = v2new; top->eval();
    if (top->evict_slot != 2) { std::cerr << "FAIL evict_slot\n"; return 1; }
    top->kv_push = 1; tick(top); top->kv_push = 0;

    top->rslot = 0; tick(top);
    if (top->deq_out_flat_q != sink0) { std::cerr << "FAIL sink0\n"; return 1; }
    top->rslot = 2; tick(top);
    if (top->deq_out_flat_q != v2new) { std::cerr << "FAIL slot2\n"; return 1; }

    std::cout << "PASS: Verilator C++ SiCore-KvCompressTile (Sink0 Protected + H2O Evict=2 + 4b Shift-Q/DQ Exact)!\n";
    delete top;
    return 0;
}
