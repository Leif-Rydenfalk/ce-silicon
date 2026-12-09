// Fault-Tolerant 4-Chiplet Collective Barrier Synchronizer (Deadlock-Free, 0 DSP48E2!)
module tile_barrier_sync4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic [3:0] tile_done,
    input  logic [3:0] fault_mask,
    output logic [3:0] arrive_q,
    output logic       barrier_release
);
    logic [3:0] seen_c, eff_c;
    assign seen_c          = arrive_q | tile_done;
    assign eff_c           = seen_c | fault_mask;
    assign barrier_release = &eff_c;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            arrive_q <= 4'b0000;
        else
            arrive_q <= barrier_release ? 4'b0000 : seen_c;
    end
endmodule
