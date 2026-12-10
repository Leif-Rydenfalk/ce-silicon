// Pure-RTL Zero-Multiplier 4-Landmark ORB Binary Hamming Matcher + Lowe's Ratio Test
module orb_hamming_match4 (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic       bank_we,
    input  logic [1:0] bank_slot,
    input  logic [7:0] bank_desc,
    input  logic [7:0] query_desc,
    input  logic [2:0] ratio_margin,
    output logic [1:0] best_id_q,
    output logic [3:0] best1_dist_q,
    output logic [3:0] best2_dist_q,
    output logic       ratio_pass_q
);
    logic [7:0] bank [0:3];
    logic [3:0] d0, d1, d2, d3;
    logic [1:0] w01_id, w23_id, best_id_c;
    logic [3:0] w01_d, l01_d, w23_d, l23_d, best1_c, best2_c;
    logic       ratio_c;

    function automatic logic [3:0] pop8(input logic [7:0] v);
        begin
            pop8 = {3'd0, v[0]} + {3'd0, v[1]} + {3'd0, v[2]} + {3'd0, v[3]}
                 + {3'd0, v[4]} + {3'd0, v[5]} + {3'd0, v[6]} + {3'd0, v[7]};
        end
    endfunction

    always_comb begin
        d0 = pop8(bank[0] ^ query_desc);
        d1 = pop8(bank[1] ^ query_desc);
        d2 = pop8(bank[2] ^ query_desc);
        d3 = pop8(bank[3] ^ query_desc);

        if (d0 <= d1) begin w01_id = 2'd0; w01_d = d0; l01_d = d1; end
        else          begin w01_id = 2'd1; w01_d = d1; l01_d = d0; end

        if (d2 <= d3) begin w23_id = 2'd2; w23_d = d2; l23_d = d3; end
        else          begin w23_id = 2'd3; w23_d = d3; l23_d = d2; end

        if (w01_d <= w23_d) begin
            best_id_c = w01_id;
            best1_c   = w01_d;
            best2_c   = (w23_d <= l01_d) ? w23_d : l01_d;
        end else begin
            best_id_c = w23_id;
            best1_c   = w23_d;
            best2_c   = (w01_d <= l23_d) ? w01_d : l23_d;
        end
        ratio_c = ({1'b0, best1_c} + {2'd0, ratio_margin}) <= {1'b0, best2_c};
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bank[0] <= 8'd0; bank[1] <= 8'd0; bank[2] <= 8'd0; bank[3] <= 8'd0;
            best_id_q    <= 2'd0;
            best1_dist_q <= 4'd0;
            best2_dist_q <= 4'd0;
            ratio_pass_q <= 1'b0;
        end else begin
            if (bank_we) bank[bank_slot] <= bank_desc;
            if (en) begin
                best_id_q    <= best_id_c;
                best1_dist_q <= best1_c;
                best2_dist_q <= best2_c;
                ratio_pass_q <= ratio_c;
            end
        end
    end
endmodule
