`timescale 1ns/1ps
// Synthesizable IEEE-1800 SystemVerilog: AXI4 Read-Burst Weight Streamer + URAM Scratchpad
// Exposes real memory-pin stalls (`stall_mem`) to the systolic array when HBM2/DDR4 misses!
module axi4_mem_burst_ctrl #(
    parameter int AXI_DATA_W = 512,
    parameter int URAM_DEPTH = 4096
)(
    input  logic                  clk,
    input  logic                  rst_n,
    output logic                  m_axi_arvalid,
    input  logic                  m_axi_arready,
    output logic [31:0]           m_axi_araddr,
    output logic [7:0]            m_axi_arlen,
    input  logic                  m_axi_rvalid,
    output logic                  m_axi_rready,
    input  logic [AXI_DATA_W-1:0] m_axi_rdata,
    input  logic                  m_axi_rlast,
    input  logic                  req_tile,
    input  logic [31:0]           tile_addr,
    output logic                  tile_ready,
    output logic                  stall_mem,
    output logic [63:0]           packed_w4_tile
);
    (* ram_style = "block" *)
    logic [63:0] uram_weights [0:URAM_DEPTH-1];
    logic [11:0] uram_idx;
    logic [2:0]  axi_lane;
    logic [63:0] axi_word_sel;
    logic        uram_we;
    logic        uram_re;
    logic [63:0] uram_rdata;
    logic        busy;
    logic        uram_hit_d;

    assign uram_idx     = tile_addr[14:3];
    assign axi_lane     = tile_addr[5:3];
    assign axi_word_sel = m_axi_rdata[axi_lane * 64 +: 64];
    assign m_axi_rready = busy;
    assign stall_mem    = req_tile && !tile_ready;
    assign uram_we      = busy && m_axi_rvalid;
    assign uram_re      = req_tile && !busy && (tile_addr[31:15] == 17'd0);

    // Clean synchronous BRAM/URAM array (NO async reset so Yosys/Vivado infer real RAMB36E2!)
    always_ff @(posedge clk) begin
        if (uram_we) begin
            uram_weights[uram_idx] <= axi_word_sel;
        end
        if (uram_re) begin
            uram_rdata <= uram_weights[uram_idx];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy           <= 1'b0;
            m_axi_arvalid  <= 1'b0;
            m_axi_araddr   <= 32'd0;
            m_axi_arlen    <= 8'd7;
            tile_ready     <= 1'b0;
            uram_hit_d     <= 1'b0;
            packed_w4_tile <= 64'd0;
        end else begin
            tile_ready <= 1'b0;
            uram_hit_d <= 1'b0;
            if (uram_hit_d) begin
                packed_w4_tile <= uram_rdata;
                tile_ready     <= 1'b1;
            end else if (req_tile && !busy) begin
                if (tile_addr[31:15] == 17'd0) begin
                    uram_hit_d <= 1'b1;
                end else begin
                    m_axi_arvalid <= 1'b1;
                    m_axi_araddr  <= tile_addr;
                    busy          <= 1'b1;
                end
            end else if (busy) begin
                if (m_axi_arvalid && m_axi_arready) begin
                    m_axi_arvalid <= 1'b0;
                end
                if (m_axi_rvalid) begin
                    packed_w4_tile <= axi_word_sel;
                    if (m_axi_rlast) begin
                        busy       <= 1'b0;
                        tile_ready <= 1'b1;
                    end
                end
            end
        end
    end
endmodule
