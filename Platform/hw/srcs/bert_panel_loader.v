`timescale 1ns / 1ps
module bert_panel_loader (
  input wire clk_i, input wire rst_ni, input wire start_i,
  input wire [31:0] a_base_i, b_base_i, input wire [15:0] stride_i,
  input wire [5:0] last_a_i, last_b_i,
  input wire signed [8:0] a_offset_i, b_offset_i,
  output wire request_o, output reg [31:0] addr_o,
  input wire done_i, input wire error_i, input wire word_valid_i,
  input wire [31:0] word_i, input wire [3:0] keep_i,
  output wire fill_o, output reg bank_b_o, output reg [5:0] row_o,
  output wire [35:0] data_o, output wire busy_o, output reg error_o
);
  localparam [1:0] Idle = 0, Request = 1, WaitRow = 2;
  reg [1:0] state_q, state_d;
  wire last_row = row_o == (bank_b_o ? last_b_i : last_a_i);
  wire signed [8:0] offset = bank_b_o ? b_offset_i : a_offset_i;
  assign busy_o = state_q != Idle;
  assign request_o = state_q == Request;
  assign fill_o = state_q == WaitRow && word_valid_i;
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_center
      wire signed [7:0] sample = word_i[lane*8 +: 8];
      wire signed [8:0] center = $signed({sample[7], sample}) + offset;
      assign data_o[lane*9 +: 9] = keep_i[lane] ? center : 9'd0;
    end
  endgenerate
  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (start_i) state_d = Request;
      Request: state_d = WaitRow;
      WaitRow: if (done_i) begin
        if (error_i || (bank_b_o && last_row)) state_d = Idle;
        else state_d = Request;
      end
      default: state_d = Idle;
    endcase
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q <= Idle;
      addr_o <= 0;
      bank_b_o <= 0;
      row_o <= 0;
      error_o <= 0;
    end else begin
      state_q <= state_d;
      if (start_i) begin
        addr_o <= a_base_i;
        row_o <= 0;
        bank_b_o <= 0;
        error_o <= 0;
      end else if (state_q == WaitRow && done_i) begin
        error_o <= error_i;
        if (last_row && !bank_b_o) begin
          addr_o <= b_base_i;
          row_o <= 0;
          bank_b_o <= 1;
        end else begin
          row_o <= row_o + 1'b1;
          addr_o <= addr_o + {16'd0, stride_i};
        end
      end
    end
  end
endmodule
