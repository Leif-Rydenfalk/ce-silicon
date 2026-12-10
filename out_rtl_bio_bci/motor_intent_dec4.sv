// Pure-RTL Zero-Multiplier 4-Channel W2A1 2D Motor-Intent Velocity & Neural Click Decoder (v2)
// Zero-latency algebraic identities:
//   1) All W2A1 deltas are multiples of 16 ({-1,0,+1,+2}<<4): sum in 5-bit signed, zero low-4b logic!
//   2) Split 4+6 speculative CSA+CSel for vx - (vx>>>2) + (dvx_hi<<4), zero 10-bit sat8 comparators!
//   3) Direct 4-input popcount + 4+4 CSel saturating total_spikes counter
module motor_intent_dec4 (
    input  logic              clk,
    input  logic              rst_n,
    input  logic              en,
    input  logic        [3:0] spike_mask,
    input  logic        [1:0] wx0, wx1, wx2, wx3,
    input  logic        [1:0] wy0, wy1, wy2, wy3,
    input  logic        [2:0] click_thr,
    output logic signed [7:0] vx_q, vy_q,
    output logic              click_q,
    output logic        [7:0] total_spikes_q
);
    // W2A1 delta divided by 16: {-1, 0, +1, +2} in 3-bit signed
    function automatic logic signed [2:0] dec_w2_hi(input logic spk, input logic [1:0] w);
        begin
            // w=0 -> 000, w=1 -> 001 (+1), w=2 -> 111 (-1), w=3 -> 010 (+2)
            dec_w2_hi[2] = spk &  w[1] & (~w[0]);
            dec_w2_hi[1] = spk &  w[1];
            dec_w2_hi[0] = spk & (w[1] ^ w[0]);
        end
    endfunction

    // Leaky-integrate + scaled-16 delta + exact sat8 in parallel 4+6 split
    function automatic logic signed [7:0] leak_add_sat8(
        input logic signed [7:0] vq,
        input logic signed [4:0] dv_hi
    );
        logic [4:0] lo5;
        /* verilator lint_off UNUSEDSIGNAL */
        logic [5:0] a6, b6, c6, s6, m6, k6, hi0, hi1, hi;
        /* verilator lint_on UNUSEDSIGNAL */
        logic       ov_pos, ov_neg;
        begin
            lo5 = {1'b0, vq[3:0]} + {1'b0, ~vq[5:2]} + 5'd1;
            a6  = {{2{vq[7]}}, vq[7:4]};
            b6  = {{4{~vq[7]}}, ~vq[7:6]};
            c6  = {dv_hi[4], dv_hi};
            s6  = a6 ^ b6 ^ c6;
            m6  = (a6 & b6) | (b6 & c6) | (a6 & c6);
            k6  = {m6[4:0], 1'b0};
            hi0 = s6 + k6;
            hi1 = s6 + k6 + 6'd1;
            hi  = lo5[4] ? hi1 : hi0;
            ov_pos = (~hi[5]) & (hi[4] | hi[3]);
            ov_neg =   hi[5]  & (~(hi[4] & hi[3]));
            leak_add_sat8 = ov_pos ? 8'sd127 : (ov_neg ? -8'sd128 : {hi[3:0], lo5[3:0]});
        end
    endfunction

    wire signed [2:0] dx0 = dec_w2_hi(spike_mask[0], wx0);
    wire signed [2:0] dx1 = dec_w2_hi(spike_mask[1], wx1);
    wire signed [2:0] dx2 = dec_w2_hi(spike_mask[2], wx2);
    wire signed [2:0] dx3 = dec_w2_hi(spike_mask[3], wx3);
    wire signed [3:0] dx01 = {dx0[2], dx0} + {dx1[2], dx1};
    wire signed [3:0] dx23 = {dx2[2], dx2} + {dx3[2], dx3};
    wire signed [4:0] dvx_hi = {dx01[3], dx01} + {dx23[3], dx23};

    wire signed [2:0] dy0 = dec_w2_hi(spike_mask[0], wy0);
    wire signed [2:0] dy1 = dec_w2_hi(spike_mask[1], wy1);
    wire signed [2:0] dy2 = dec_w2_hi(spike_mask[2], wy2);
    wire signed [2:0] dy3 = dec_w2_hi(spike_mask[3], wy3);
    wire signed [3:0] dy01 = {dy0[2], dy0} + {dy1[2], dy1};
    wire signed [3:0] dy23 = {dy2[2], dy2} + {dy3[2], dy3};
    wire signed [4:0] dvy_hi = {dy01[3], dy01} + {dy23[3], dy23};

    wire signed [7:0] vx_next = leak_add_sat8(vx_q, dvx_hi);
    wire signed [7:0] vy_next = leak_add_sat8(vy_q, dvy_hi);

    wire p01_s = spike_mask[0] ^ spike_mask[1];
    wire p01_c = spike_mask[0] & spike_mask[1];
    wire p23_s = spike_mask[2] ^ spike_mask[3];
    wire p23_c = spike_mask[2] & spike_mask[3];
    wire [2:0] cnt_c = {
        (p01_c & p23_c),
        (p01_c ^ p23_c) ^ (p01_s & p23_s),
        (p01_s ^ p23_s)
    };

    wire [4:0] tot_lo = {1'b0, total_spikes_q[3:0]} + {2'b00, cnt_c};
    wire [4:0] tot_hi1 = {1'b0, total_spikes_q[7:4]} + 5'd1;
    wire       tot_ov = tot_lo[4] & tot_hi1[4];
    wire [7:0] tot_next = tot_ov ? 8'hFF : {(tot_lo[4] ? tot_hi1[3:0] : total_spikes_q[7:4]), tot_lo[3:0]};

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vx_q           <= 8'sd0;
            vy_q           <= 8'sd0;
            click_q        <= 1'b0;
            total_spikes_q <= 8'd0;
        end else if (en) begin
            vx_q           <= vx_next;
            vy_q           <= vy_next;
            click_q        <= (cnt_c >= click_thr);
            total_spikes_q <= tot_next;
        end
    end
endmodule
