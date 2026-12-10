// Pure-RTL Zero-Multiplier [[9,1,3]] Rotated Surface-Code Stabilizer Extractor (v2)
// Balanced 2-level XOR parity trees + continuous assign (0 iverilog sorry: lines)
module surface_stabilizer9 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [8:0] data_x,
    input  logic [8:0] data_z,
    input  logic [3:0] meas_err_z,
    input  logic [3:0] meas_err_x,
    output logic [3:0] syn_z_q,
    output logic [3:0] syn_x_q,
    output logic [3:0] defect_z_q,
    output logic [3:0] defect_x_q
);
    wire [3:0] sz_c = {
        (data_x[6] ^ data_x[7]) ^ meas_err_z[3],
        (data_x[1] ^ data_x[2]) ^ meas_err_z[2],
        ((data_x[4] ^ data_x[5]) ^ (data_x[7] ^ data_x[8])) ^ meas_err_z[1],
        ((data_x[0] ^ data_x[1]) ^ (data_x[3] ^ data_x[4])) ^ meas_err_z[0]
    };

    wire [3:0] sx_c = {
        (data_z[5] ^ data_z[8]) ^ meas_err_x[3],
        (data_z[0] ^ data_z[3]) ^ meas_err_x[2],
        ((data_z[3] ^ data_z[4]) ^ (data_z[6] ^ data_z[7])) ^ meas_err_x[1],
        ((data_z[1] ^ data_z[2]) ^ (data_z[4] ^ data_z[5])) ^ meas_err_x[0]
    };

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            syn_z_q    <= 4'd0;
            syn_x_q    <= 4'd0;
            defect_z_q <= 4'd0;
            defect_x_q <= 4'd0;
        end else if (en) begin
            defect_z_q <= sz_c ^ syn_z_q;
            defect_x_q <= sx_c ^ syn_x_q;
            syn_z_q    <= sz_c;
            syn_x_q    <= sx_c;
        end
    end
endmodule
