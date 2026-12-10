// Pure-RTL Zero-Multiplier 4-Channel W2A1 2D Motor-Intent Velocity & Neural Click Decoder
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
    function automatic logic signed [9:0] dec_w2(input logic spk, input logic [1:0] w);
        begin
            if (!spk) dec_w2 = 10'sd0;
            else begin
                case (w)
                    2'd1:    dec_w2 = 10'sd16;
                    2'd2:    dec_w2 = -10'sd16;
                    2'd3:    dec_w2 = 10'sd32;
                    default: dec_w2 = 10'sd0;
                endcase
            end
        end
    endfunction

    function automatic logic signed [7:0] sat8(input logic signed [9:0] v);
        begin
            if (v > 10'sd127)       sat8 = 8'sd127;
            else if (v < -10'sd128) sat8 = -8'sd128;
            else                    sat8 = v[7:0];
        end
    endfunction

    logic signed [9:0] dvx, dvy, vx_n10, vy_n10;
    logic        [2:0] cnt_c;
    logic        [8:0] tot_sum;

    always_comb begin
        dvx    = dec_w2(spike_mask[0], wx0) + dec_w2(spike_mask[1], wx1)
               + dec_w2(spike_mask[2], wx2) + dec_w2(spike_mask[3], wx3);
        dvy    = dec_w2(spike_mask[0], wy0) + dec_w2(spike_mask[1], wy1)
               + dec_w2(spike_mask[2], wy2) + dec_w2(spike_mask[3], wy3);
        vx_n10 = {{2{vx_q[7]}}, vx_q} - {{4{vx_q[7]}}, vx_q[7:2]} + dvx;
        vy_n10 = {{2{vy_q[7]}}, vy_q} - {{4{vy_q[7]}}, vy_q[7:2]} + dvy;
        cnt_c  = {2'd0, spike_mask[0]} + {2'd0, spike_mask[1]}
               + {2'd0, spike_mask[2]} + {2'd0, spike_mask[3]};
        tot_sum = {1'b0, total_spikes_q} + {6'd0, cnt_c};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vx_q           <= 8'sd0;
            vy_q           <= 8'sd0;
            click_q        <= 1'b0;
            total_spikes_q <= 8'd0;
        end else if (en) begin
            vx_q           <= sat8(vx_n10);
            vy_q           <= sat8(vy_n10);
            click_q        <= (cnt_c >= click_thr);
            total_spikes_q <= tot_sum[8] ? 8'hFF : tot_sum[7:0];
        end
    end
endmodule
