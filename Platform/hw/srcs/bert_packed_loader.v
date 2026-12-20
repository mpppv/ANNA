`timescale 1ns / 1ps
// Loads one chunk of both operand panels from memory that software has laid
// out in panel order: row r of the panel is the 64 bytes at base + 64 * r
// (up to 64 rows of A, up to 128 rows of B).
// A panel is therefore one contiguous read of rows * 16 words, issued as
// bursts of up to 256 beats (split at 4 KB boundaries). Bases are word
// aligned and every word is complete, so no byte enables are needed; bytes
// past the end of a row hold the operand's zero point and center to 0.
module bert_packed_loader (
  input wire clk_i, input wire rst_ni, input wire start_i,
  input wire [31:0] a_base_i, input wire [31:0] b_base_i,
  input wire [5:0] last_a_i, input wire [6:0] last_b_i,
  input wire signed [8:0] a_offset_i, input wire signed [8:0] b_offset_i,
  output wire fill_o, output wire bank_b_o, output wire [6:0] row_o,
  output wire [3:0] word_o, output wire [35:0] data_o,
  output wire busy_o, output reg error_o,
  output wire [31:0] araddr_o, output wire [7:0] arlen_o, output wire arvalid_o,
  input wire arready_i, input wire [31:0] rdata_i, input wire [1:0] rresp_i,
  input wire rvalid_i, input wire rlast_i, output wire rready_o
);
  localparam [1:0] Idle = 0, Address = 1, Data = 2;
  reg [1:0] state_q, state_d;
  reg bank_b_q;
  reg [31:0] addr_q, b_base_q;
  reg [11:0] words_q;
  reg [8:0] beats_q;
  reg [10:0] index_q;
  reg [6:0] last_b_q;
  wire [10:0] room = 11'd1024 - {1'b0, addr_q[11:2]};
  wire [10:0] limit = room < 11'd256 ? room : 11'd256;
  wire [8:0] burst = words_q < {1'b0, limit} ? words_q[8:0] : limit[8:0];
  wire take = state_q == Data && rvalid_i;
  wire signed [8:0] offset = bank_b_q ? b_offset_i : a_offset_i;
  assign busy_o = state_q != Idle;
  assign araddr_o = addr_q;
  assign arlen_o = burst[7:0] - 8'd1;
  assign arvalid_o = state_q == Address;
  assign rready_o = state_q == Data;
  assign fill_o = take;
  assign bank_b_o = bank_b_q;
  assign row_o = index_q[10:4];
  assign word_o = index_q[3:0];
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_center
      wire signed [7:0] sample = rdata_i[lane*8 +: 8];
      assign data_o[lane*9 +: 9] = $signed({sample[7], sample}) + offset;
    end
  endgenerate
  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (start_i) state_d = Address;
      Address: if (arready_i) state_d = Data;
      Data: if (take && beats_q == 1) begin
        if (words_q != 1 || !bank_b_q) state_d = Address;
        else state_d = Idle;
      end
      default: state_d = Idle;
    endcase
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q <= Idle;
      bank_b_q <= 0;
      addr_q <= 0;
      b_base_q <= 0;
      words_q <= 0;
      beats_q <= 0;
      index_q <= 0;
      last_b_q <= 0;
      error_o <= 0;
    end else begin
      state_q <= state_d;
      if (state_q == Idle && start_i) begin
        bank_b_q <= 0;
        addr_q <= a_base_i;
        b_base_q <= b_base_i;
        last_b_q <= last_b_i;
        words_q <= ({6'd0, last_a_i} + 12'd1) << 4;
        index_q <= 0;
        error_o <= 0;
      end
      if (arvalid_o && arready_i) beats_q <= burst;
      if (take) begin
        addr_q <= addr_q + 32'd4;
        index_q <= index_q + 1'b1;
        words_q <= words_q - 1'b1;
        beats_q <= beats_q - 1'b1;
        if (rresp_i[1] || rlast_i != (beats_q == 1)) error_o <= 1;
        if (beats_q == 1 && words_q == 1 && !bank_b_q) begin
          bank_b_q <= 1;
          addr_q <= b_base_q;
          words_q <= ({5'd0, last_b_q} + 12'd1) << 4;
          index_q <= 0;
        end
      end
    end
  end
endmodule
