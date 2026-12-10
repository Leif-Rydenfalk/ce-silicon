// Pure-RTL Zero-Multiplier 3-Round MAJ3 + Exact [[9,1,3]] Minimum-Weight Surface-Code Decoder (v2)
// Minimized 2-level SOP equations for all 16 X- & Z-syndromes (replaces 16-entry case ROMs)
module mwpm_surface_dec9 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [3:0] syn_z_r0, syn_z_r1, syn_z_r2,
    input  logic [3:0] syn_x_r0, syn_x_r1, syn_x_r2,
    output logic [8:0] corr_x_q,
    output logic [8:0] corr_z_q,
    output logic       double_err_q
);
    wire [3:0] sz_f = (syn_z_r0 & syn_z_r1) | (syn_z_r1 & syn_z_r2) | (syn_z_r0 & syn_z_r2);
    wire [3:0] sx_f = (syn_x_r0 & syn_x_r1) | (syn_x_r1 & syn_x_r2) | (syn_x_r0 & syn_x_r2);

    wire z0 = sz_f[0], z1 = sz_f[1], z2 = sz_f[2], z3 = sz_f[3];
    wire z_edge = z3 | (~z1);
    wire [8:0] cx_c = {
        1'b0,
        z3 & z1,
        z3 & (~z1),
        (~z3) & z1 & (~z0),
        (~z3) & z1 & z0,
        1'b0,
        z2 & ((~z0) | ((~z3) & z1)),
        z2 & z0 & z_edge,
        (~z2) & z0 & z_edge
    };
    wire dbl_x = (z3 & (z2 | z0)) | (z2 & z1);

    wire x0 = sx_f[0], x1 = sx_f[1], x2 = sx_f[2], x3 = sx_f[3];
    wire x_edge = x2 | (~x1);
    wire [8:0] cz_c = {
        x3 & ((~x0) | ((~x2) & x1)),
        1'b0,
        (~x2) & x1 & (~x0),
        x3 & x0 & x_edge,
        (~x2) & x1 & x0,
        x2 & x1,
        1'b0,
        (~x3) & x0 & x_edge,
        x2 & (~x1)
    };
    wire dbl_z = (x3 & (x2 | x1)) | (x2 & x0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            corr_x_q     <= 9'd0;
            corr_z_q     <= 9'd0;
            double_err_q <= 1'b0;
        end else if (en) begin
            corr_x_q     <= cx_c;
            corr_z_q     <= cz_c;
            double_err_q <= dbl_x | dbl_z;
        end
    end
endmodule
