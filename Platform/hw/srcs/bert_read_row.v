`timescale 1ns / 1ps
// Read 1..256 consecutive bytes from any address. Emit little-endian words
// starting at the requested byte, with byte enables on the final word.
module bert_read_row (
  input wire clk_i, input wire rst_ni, input wire start_i,
  input wire [31:0] addr_i, input wire [8:0] bytes_i,
  output wire done_o, output reg error_o,
  output wire word_valid_o, output wire [31:0] word_o,
  output wire [3:0] keep_o, output reg [5:0] index_o,
  output wire [31:0] araddr_o, output wire [7:0] arlen_o,
  output wire arvalid_o, input wire arready_i,
  input wire [31:0] rdata_i, input wire [1:0] rresp_i,
  input wire rvalid_i, input wire rlast_i, output wire rready_o
);
  localparam [2:0] Idle = 0, Address = 1, Receive = 2, Tail = 3, Drain = 4, Done = 5;
  reg [2:0] state_q, state_d;
  reg [31:0] addr_q, previous_q;
  reg [1:0] offset_q;
  reg [6:0] physical_q;
  reg [8:0] remaining_q;
  reg [4:0] beats_q;
  reg skip_q;
  wire [4:0] room = 5'd16 - {1'b0, addr_q[5:2]};
  wire [4:0] burst = physical_q < {2'b0, room} ? physical_q[4:0] : room;
  wire accept = state_q == Receive && rvalid_i;
  wire mismatch = rlast_i != (beats_q == 1);
  wire [9:0] span = {1'b0, bytes_i} + {8'd0, addr_i[1:0]} + 10'd3;
  wire [63:0] aligned = {rdata_i, previous_q} >> {offset_q, 3'b000};

  assign araddr_o = addr_q;
  assign arlen_o = {3'd0, burst} - 8'd1;
  assign arvalid_o = state_q == Address;
  assign rready_o = state_q == Receive || state_q == Drain;
  assign done_o = state_q == Done;
  assign word_valid_o = (accept && !skip_q) || state_q == Tail;
  assign word_o = offset_q == 0 ? rdata_i : aligned[31:0];
  assign keep_o = {remaining_q >= 4, remaining_q >= 3, remaining_q >= 2, remaining_q != 0};

  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (start_i) state_d = Address;
      Address: if (arready_i) state_d = Receive;
      Receive: if (accept) begin
        if (mismatch) state_d = rlast_i ? Done : Drain;
        else if (rlast_i) begin
          if (error_o || rresp_i[1]) state_d = Done;
          else if (physical_q != 1) state_d = Address;
          else if (skip_q || remaining_q > 4) state_d = Tail;
          else state_d = Done;
        end
      end
      Tail: state_d = Done;
      Drain: if (rvalid_i && rlast_i) state_d = Done;
      Done: state_d = Idle;
      default: state_d = Idle;
    endcase
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q <= Idle;
      addr_q <= 0;
      physical_q <= 0;
      remaining_q <= 0;
      offset_q <= 0;
      beats_q <= 0;
      skip_q <= 0;
      error_o <= 0;
      index_o <= 0;
    end else begin
      state_q <= state_d;
      if (state_q == Idle && start_i) begin
        addr_q <= {addr_i[31:2], 2'b00};
        offset_q <= addr_i[1:0];
        skip_q <= |addr_i[1:0];
        remaining_q <= bytes_i;
        physical_q <= span[8:2];
        error_o <= 0;
        index_o <= 0;
      end
      if (arvalid_o && arready_i) beats_q <= burst;
      if (accept) begin
        addr_q <= addr_q + 32'd4;
        beats_q <= beats_q - 1'b1;
        physical_q <= physical_q - 1'b1;
        skip_q <= 0;
        if (rresp_i[1] || mismatch) error_o <= 1;
      end
      if (word_valid_o) begin
        remaining_q <= remaining_q - 9'd4;
        index_o <= index_o + 1'b1;
      end
    end
  end
  always @(posedge clk_i) begin
    if (accept) previous_q <= rdata_i;
  end
endmodule
