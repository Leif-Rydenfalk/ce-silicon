`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: Hardware ReLU + Arithmetic >>3 + Saturating INT8 Clamp
module relu_quant_sat (
    input  logic signed [15:0] acc16,
    input  logic               do_relu,
    output logic signed [7:0]  out8
);
    logic signed [15:0] shifted;
    always_comb begin
        shifted = acc16 >>> 3;
        if (do_relu && acc16[15]) begin
            out8 = 8'sd0;
        end else if (shifted > 16'sd127) begin
            out8 = 8'sd127;
        end else if (shifted < -16'sd128) begin
            out8 = -8'sd128;
        end else begin
            out8 = shifted[7:0];
        end
    end
endmodule
