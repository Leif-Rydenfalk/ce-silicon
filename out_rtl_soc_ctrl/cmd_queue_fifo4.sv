// 4-Entry 16-Bit Circular Hardware Command-Descriptor FIFO (Overflow/Underflow Guarded, 0 DSP48E2!)
module cmd_queue_fifo4 (
    input  logic        clk,
    input  logic        rst_n,
    input  logic        enq,
    input  logic        deq,
    input  logic [15:0] cmd_in,
    output logic [15:0] cmd_out,
    output logic [2:0]  count_q,
    output logic        full,
    output logic        empty
);
    logic [15:0] mem [0:3];
    logic [1:0]  head_q, tail_q;
    logic        enq_ok, deq_ok;

    assign full    = count_q[2];
    assign empty   = (count_q == 3'd0);
    assign enq_ok  = enq && !full;
    assign deq_ok  = deq && !empty;
    assign cmd_out = mem[head_q];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            head_q  <= 2'd0;
            tail_q  <= 2'd0;
            count_q <= 3'd0;
            for (int i = 0; i < 4; i = i + 1) mem[i] <= 16'd0;
        end else begin
            if (enq_ok) begin
                mem[tail_q] <= cmd_in;
                tail_q      <= tail_q + 2'd1;
            end
            if (deq_ok) begin
                head_q <= head_q + 2'd1;
            end
            if (enq_ok && !deq_ok)
                count_q <= count_q + 3'd1;
            else if (deq_ok && !enq_ok)
                count_q <= count_q - 3'd1;
        end
    end
endmodule
