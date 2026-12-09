// Zero-Multiplier 1-Stage Block-Floating-Point KV Dequantizer (4xINT4 + 3b exp -> 4xINT8, 0 DSP48E2!)
module kv_shift_dequant4x4 (
    input  logic [2:0]  exp3,
    input  logic [15:0] q_flat,
    output logic [31:0] y_flat
);
    always_comb begin
        for (int i = 0; i < 4; i = i + 1) begin
            logic signed [3:0] qv;
            logic signed [7:0] ext;
            logic [2:0] sh;
            qv  = q_flat[i*4 +: 4];
            ext = {{4{qv[3]}}, qv};
            sh  = (exp3 > 3'd4) ? 3'd4 : exp3;
            y_flat[i*8 +: 8] = ext <<< sh;
        end
    end
endmodule
