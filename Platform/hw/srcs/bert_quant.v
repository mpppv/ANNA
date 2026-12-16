`timescale 1ns / 1ps
// Scalar TFLM double-rounding path. (product + 2^30) >>> 31 also gives
// gemmlowp's truncation toward zero for its negative-product nudge.
module bert_quant #(parameter COL_W = 6) (
  input wire clk_i, input wire rst_ni, input wire valid_i, input wire [COL_W-1:0] col_i,
  input wire signed [31:0] sum_i, input wire signed [31:0] bias_i,
  input wire signed [31:0] multiplier_i, input wire signed [7:0] shift_i,
  input wire signed [8:0] offset_i, input wire signed [7:0] min_i, max_i,
  output wire valid_o, output wire [COL_W-1:0] col_o, output reg [7:0] value_o
);
  reg signed [31:0] acc_q, scaled_q, high_q, rounded_q;
  (* use_dsp = "yes" *) reg signed [63:0] product_q;
  reg overflow_q;
  reg [5:0] valid_q;
  reg [COL_W-1:0] col_q [0:5];
  wire [4:0] left_shift = shift_i[7] ? 5'd0 : shift_i[4:0];
  wire [4:0] right_shift = shift_i[7] ? -shift_i[4:0] : 5'd0;
  wire [31:0] mask = (32'd1 << right_shift) - 1'b1;
  wire [31:0] threshold = (mask >> 1) + {31'd0, high_q[31]};
  wire increment = ($unsigned(high_q) & mask) > threshold;
  wire signed [32:0] shifted = {rounded_q[31], rounded_q} +
                               {{24{offset_i[8]}}, offset_i};
  wire signed [63:0] nudged = product_q + 64'sd1073741824;
  integer stage;
  always @(posedge clk_i) begin
    acc_q <= sum_i + bias_i;
    scaled_q <= acc_q <<< left_shift;
    product_q <= scaled_q * multiplier_i;
    overflow_q <= scaled_q == 32'sh80000000 && multiplier_i == 32'sh80000000;
    high_q <= overflow_q ? 32'sh7fffffff : nudged[62:31];
    rounded_q <= (high_q >>> right_shift) + $signed({31'd0, increment});
    if (shifted < $signed({{25{min_i[7]}}, min_i})) value_o <= min_i;
    else if (shifted > $signed({{25{max_i[7]}}, max_i})) value_o <= max_i;
    else value_o <= shifted[7:0];
    col_q[0] <= col_i;
    for (stage = 1; stage < 6; stage = stage + 1) col_q[stage] <= col_q[stage-1];
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) valid_q <= 0;
    else valid_q <= {valid_q[4:0], valid_i};
  end
  assign col_o = col_q[5];
  assign valid_o = valid_q[5];
endmodule
