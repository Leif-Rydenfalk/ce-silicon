// Pure-RTL Zero-Multiplier 3-Round MAJ3 + Exact [[9,1,3]] Minimum-Weight Surface-Code Decoder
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
    logic [3:0] sz_f, sx_f;
    logic [8:0] cx_c, cz_c;
    logic       dbl_x, dbl_z;

    always_comb begin
        sz_f = (syn_z_r0 & syn_z_r1) | (syn_z_r1 & syn_z_r2) | (syn_z_r0 & syn_z_r2);
        sx_f = (syn_x_r0 & syn_x_r1) | (syn_x_r1 & syn_x_r2) | (syn_x_r0 & syn_x_r2);

        case (sz_f)
            4'd0:  begin cx_c = 9'b000000000; dbl_x = 1'b0; end
            4'd1:  begin cx_c = 9'b000000001; dbl_x = 1'b0; end
            4'd2:  begin cx_c = 9'b000100000; dbl_x = 1'b0; end
            4'd3:  begin cx_c = 9'b000010000; dbl_x = 1'b0; end
            4'd4:  begin cx_c = 9'b000000100; dbl_x = 1'b0; end
            4'd5:  begin cx_c = 9'b000000010; dbl_x = 1'b0; end
            4'd6:  begin cx_c = 9'b000100100; dbl_x = 1'b1; end
            4'd7:  begin cx_c = 9'b000010100; dbl_x = 1'b1; end
            4'd8:  begin cx_c = 9'b001000000; dbl_x = 1'b0; end
            4'd9:  begin cx_c = 9'b001000001; dbl_x = 1'b1; end
            4'd10: begin cx_c = 9'b010000000; dbl_x = 1'b0; end
            4'd11: begin cx_c = 9'b010000001; dbl_x = 1'b1; end
            4'd12: begin cx_c = 9'b001000100; dbl_x = 1'b1; end
            4'd13: begin cx_c = 9'b001000010; dbl_x = 1'b1; end
            4'd14: begin cx_c = 9'b010000100; dbl_x = 1'b1; end
            default: begin cx_c = 9'b010000010; dbl_x = 1'b1; end
        endcase

        case (sx_f)
            4'd0:  begin cz_c = 9'b000000000; dbl_z = 1'b0; end
            4'd1:  begin cz_c = 9'b000000010; dbl_z = 1'b0; end
            4'd2:  begin cz_c = 9'b001000000; dbl_z = 1'b0; end
            4'd3:  begin cz_c = 9'b000010000; dbl_z = 1'b0; end
            4'd4:  begin cz_c = 9'b000000001; dbl_z = 1'b0; end
            4'd5:  begin cz_c = 9'b000000011; dbl_z = 1'b1; end
            4'd6:  begin cz_c = 9'b000001000; dbl_z = 1'b0; end
            4'd7:  begin cz_c = 9'b000001010; dbl_z = 1'b1; end
            4'd8:  begin cz_c = 9'b100000000; dbl_z = 1'b0; end
            4'd9:  begin cz_c = 9'b000100000; dbl_z = 1'b0; end
            4'd10: begin cz_c = 9'b101000000; dbl_z = 1'b1; end
            4'd11: begin cz_c = 9'b100010000; dbl_z = 1'b1; end
            4'd12: begin cz_c = 9'b100000001; dbl_z = 1'b1; end
            4'd13: begin cz_c = 9'b000100001; dbl_z = 1'b1; end
            4'd14: begin cz_c = 9'b100001000; dbl_z = 1'b1; end
            default: begin cz_c = 9'b000101000; dbl_z = 1'b1; end
        endcase
    end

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
