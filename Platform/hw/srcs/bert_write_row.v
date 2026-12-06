`timescale 1ns / 1ps
// The producer keeps its 16-word row buffer stable through the final B response.
module bert_write_row (
  input wire clk_i, input wire rst_ni, input wire start_i,
  input wire [31:0] addr_i, input wire [6:0] bytes_i,
  output wire done_o, output reg error_o,
  output wire [3:0] index_o, input wire [31:0] current_i, input wire [31:0] previous_i,
  output wire [31:0] awaddr_o, output wire [7:0] awlen_o,
  output wire awvalid_o, input wire awready_i,
  output wire [31:0] wdata_o, output wire [3:0] wstrb_o,
  output wire wvalid_o, output wire wlast_o, input wire wready_i,
  input wire bvalid_i, input wire [1:0] bresp_i, output wire bready_o
);
  localparam [2:0] Idle = 0, Plan = 1, Send = 2, Response = 3, Done = 4;
  reg [2:0] state_q, state_d;
  reg [31:0] addr_q;
  reg [4:0] total_q, index_q, beats_q, len_q;
  reg [1:0] offset_q;
  reg [6:0] end_q;
  reg aw_pending_q;
  wire [4:0] room = 5'd16 - {1'b0, addr_q[5:2]};
  wire [4:0] count = total_q < room ? total_q : room;
  wire [7:0] span = {1'b0, bytes_i} + {6'b0, addr_i[1:0]};
  wire [7:0] rounded = span + 8'd3;
  wire [63:0] shifted = {current_i, previous_i} << {offset_q, 3'b000};
  wire take_w = wvalid_o && wready_i;
  assign wdata_o = shifted[63:32];
  assign index_o = index_q[3:0];
  assign awaddr_o = addr_q;
  assign awlen_o = {3'd0, len_q} - 8'd1;
  assign awvalid_o = state_q == Send && aw_pending_q;
  assign wvalid_o = state_q == Send && beats_q != 0;
  assign wlast_o = beats_q == 1;
  assign bready_o = state_q == Response;
  assign done_o = state_q == Done;
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_strobe
      wire [6:0] position = {index_q, 2'b00} + lane;
      assign wstrb_o[lane] = position >= {5'b0, offset_q} && position < end_q;
    end
  endgenerate
  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (start_i) state_d = Plan;
      Plan: state_d = Send;
      Send: if ((!aw_pending_q || awready_i) &&
                (beats_q == 0 || (beats_q == 1 && wready_i))) state_d = Response;
      Response: if (bvalid_i) state_d = total_q == 0 || bresp_i[1] ? Done : Plan;
      Done: state_d = Idle;
      default: state_d = Idle;
    endcase
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q <= Idle;
      addr_q <= 0;
      offset_q <= 0;
      end_q <= 0;
      total_q <= 0;
      index_q <= 0;
      len_q <= 0;
      beats_q <= 0;
      aw_pending_q <= 0;
      error_o <= 0;
    end else begin
      state_q <= state_d;
      if (state_q == Idle && start_i) begin
        addr_q <= {addr_i[31:2], 2'b00};
        offset_q <= addr_i[1:0];
        end_q <= span[6:0];
        total_q <= rounded[6:2];
        index_q <= 0;
        error_o <= 0;
      end
      if (state_q == Plan) begin
        beats_q <= count;
        len_q <= count;
        aw_pending_q <= 1;
      end
      if (awvalid_o && awready_i) aw_pending_q <= 0;
      if (take_w) begin
        beats_q <= beats_q - 1'b1;
        total_q <= total_q - 1'b1;
        index_q <= index_q + 1'b1;
      end
      if (state_q == Response && bvalid_i) begin
        addr_q <= addr_q + {25'd0, len_q, 2'b00};
        error_o <= bresp_i[1];
      end
    end
  end
endmodule
