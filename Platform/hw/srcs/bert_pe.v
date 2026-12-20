`timescale 1ns / 1ps
// One output-stationary dot4 lane and its share of the tile's partial sums.
// Control tags from the sequencer follow the operand RAM and arithmetic stages.
module bert_pe (
  input wire clk_i, input wire [35:0] a_i, input wire [35:0] b_i,
  input wire [7:0] prior_addr_i, input wire [7:0] write_addr_i,
  input wire valid_i, input wire first_i, input wire last_i, input wire clear_i,
  input wire [7:0] result_addr_i, input wire result_read_i, output wire [31:0] result_o
);
  wire signed [17:0] products [0:3];
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_multiplier
      // Operand registers inside the DSP: the operand RAMs are far away.
      (* use_dsp = "yes" *) reg signed [17:0] product_q;
      reg signed [8:0] a_q, b_q;
      always @(posedge clk_i) begin
        a_q <= a_i[lane*9 +: 9];
        b_q <= b_i[lane*9 +: 9];
        product_q <= a_q * b_q;
      end
      assign products[lane] = product_q;
    end
  endgenerate
  reg signed [18:0] low_q, high_q;
  reg signed [19:0] dot_q;
  reg [31:0] acc_q, prior_q;
  (* ram_style = "block" *) reg [31:0] sums [0:255];
  wire [31:0] base = first_i ? (clear_i ? 32'd0 : prior_q) : acc_q;
  wire [31:0] next_sum = base + {{12{dot_q[19]}}, dot_q};
  always @(posedge clk_i) begin
    low_q <= products[0] + products[1];
    high_q <= products[2] + products[3];
    dot_q <= low_q + high_q;
    prior_q <= sums[result_read_i ? result_addr_i : prior_addr_i];
    if (valid_i) begin
      acc_q <= next_sum;
      if (last_i) sums[write_addr_i] <= next_sum;
    end
  end
  assign result_o = prior_q;
endmodule
