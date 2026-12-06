`timescale 1ns/1ps
// Top-Level Synthesizable FPGA Wrapper: SiCore-AI32 (4x4 W4A8 MXU + AXI4 HBM/DDR Streamer)
module sicore_ai32_fpga_top (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         req_tile,
    input  logic [31:0]  tile_addr,
    input  logic [15:0]  pe_dead_mask,
    input  logic         do_relu,
    input  logic [31:0]  act_west_flat,
    // AXI4 External Memory (HBM2 / DDR4)
    output logic         m_axi_arvalid,
    input  logic         m_axi_arready,
    output logic [31:0]  m_axi_araddr,
    output logic [7:0]   m_axi_arlen,
    input  logic         m_axi_rvalid,
    output logic         m_axi_rready,
    input  logic [511:0] m_axi_rdata,
    input  logic         m_axi_rlast,
    // Outputs + Live Hardware Stall Telemetry
    output logic         stall_mem,
    output logic [63:0]  psum_south_flat,
    output logic [31:0]  quant_out_flat
);
    logic        tile_ready;
    logic [63:0] packed_w4;
    logic [1:0]  load_row;
    logic        loading;
    logic [15:0] w_col_flat;

    axi4_mem_burst_ctrl u_mem (
        .clk            (clk),
        .rst_n          (rst_n),
        .m_axi_arvalid  (m_axi_arvalid),
        .m_axi_arready  (m_axi_arready),
        .m_axi_araddr   (m_axi_araddr),
        .m_axi_arlen    (m_axi_arlen),
        .m_axi_rvalid   (m_axi_rvalid),
        .m_axi_rready   (m_axi_rready),
        .m_axi_rdata    (m_axi_rdata),
        .m_axi_rlast    (m_axi_rlast),
        .req_tile       (req_tile),
        .tile_addr      (tile_addr),
        .tile_ready     (tile_ready),
        .stall_mem      (stall_mem),
        .packed_w4_tile (packed_w4)
    );

    assign w_col_flat = packed_w4[load_row * 16 +: 16];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            loading  <= 1'b0;
            load_row <= 2'd0;
        end else if (tile_ready) begin
            loading  <= 1'b1;
            load_row <= 2'd0;
        end else if (loading) begin
            if (load_row == 2'd3) loading <= 1'b0;
            else load_row <= load_row + 2'd1;
        end
    end

    systolic_4x4_w4a8 u_mxu (
        .clk             (clk),
        .rst_n           (rst_n),
        .en              (!stall_mem),
        .load_w          (loading),
        .w_row_sel       (load_row),
        .pe_dead_mask    (pe_dead_mask),
        .do_relu         (do_relu),
        .w_col_flat      (w_col_flat),
        .act_west_flat   (act_west_flat),
        .psum_south_flat (psum_south_flat),
        .quant_out_flat  (quant_out_flat)
    );
endmodule
