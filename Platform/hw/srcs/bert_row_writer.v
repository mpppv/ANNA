`timescale 1ns / 1ps
// Writes `rows` rows of 1..128 bytes to memory from two row buffers, so that
// the producer can fill one while the other is being sent. Several bursts may
// be waiting for their write response; done_o comes after the last one.
//
// Producer: when slot_ready_o is high, pulse claim_i and fill slot
// fill_slot_o (32 words, address {slot, word}); pulse full_i with full_slot_i
// when its last word is in. Slots are sent in the order they were claimed.
//
// Row r goes to dst + r * stride, any alignment. With panel_out_i, bytes
// 64..127 go to the same place in the next 4 KB panel instead of following
// byte 63. Bursts never cross a 4 KB boundary.
module bert_row_writer (
  input wire clk_i, input wire rst_ni,
  input wire start_i, input wire abort_i,
  input wire [15:0] rows_i, input wire [7:0] bytes_i,
  input wire [31:0] dst_i, input wire [31:0] stride_i, input wire panel_out_i,
  output wire slot_ready_o, output wire fill_slot_o, input wire claim_i,
  input wire fill_i, input wire [5:0] fill_addr_i, input wire [31:0] fill_data_i,
  input wire full_i, input wire full_slot_i,
  output wire done_o, output reg error_o,
  output wire [31:0] awaddr_o, output wire [7:0] awlen_o,
  output wire awvalid_o, input wire awready_i,
  output wire [31:0] wdata_o, output wire [3:0] wstrb_o,
  output wire wvalid_o, output wire wlast_o, input wire wready_i,
  input wire bvalid_i, input wire [1:0] bresp_i, output wire bready_o
);
  localparam [2:0] Idle = 0, WaitRow = 1, Segment = 2, Burst = 3, Address = 4, Data = 5,
                   Drain = 6, Done = 7;
  reg [2:0] state_q, state_d;
  reg [31:0] memory [0:63];
  reg [1:0] claimed_q, full_q;       // per slot
  reg fill_slot_q, send_slot_q;
  reg [15:0] rows_q;
  reg [7:0] bytes_q;
  reg [31:0] row_q, stride_q, addr_q;
  reg panel_q, half_q;
  reg [1:0] offset_q;
  reg [5:0] total_q, index_q, beats_q, len_q;   // up to 33 beats per segment
  reg [7:0] end_q;
  reg [31:0] previous_q;
  reg [3:0] waiting_q;               // bursts without a response yet

  wire split = panel_q && bytes_q > 8'd64;
  wire [31:0] segment_addr = row_q + (half_q ? 32'd4096 : 32'd0);
  wire [7:0] segment_bytes = !split ? bytes_q : half_q ? bytes_q - 8'd64 : 8'd64;
  wire [7:0] span = segment_bytes + {6'd0, segment_addr[1:0]};
  wire [7:0] rounded = span + 8'd3;
  // Words up to the next 4 KB boundary.
  wire [10:0] room = 11'd1024 - {1'b0, addr_q[11:2]};
  wire [5:0] count = {5'd0, total_q} < room ? total_q : room[5:0];
  wire [4:0] word = {split ? half_q : index_q[4], index_q[3:0]};
  wire [31:0] current = memory[{send_slot_q, word}];
  wire [63:0] shifted = {current, previous_q} << {offset_q, 3'b000};
  wire take_aw = awvalid_o && awready_i;
  wire take_w = wvalid_o && wready_i;
  wire take_b = bvalid_i && bready_o;
  wire row_sent = state_q == Data && take_w && beats_q == 1 && total_q == 1 &&
                  !(split && !half_q);

  assign slot_ready_o = !claimed_q[fill_slot_q];
  assign fill_slot_o = fill_slot_q;
  assign awaddr_o = addr_q;
  assign awlen_o = {2'd0, len_q} - 8'd1;
  assign awvalid_o = state_q == Address;
  assign wvalid_o = state_q == Data;
  assign wlast_o = beats_q == 1;
  assign wdata_o = shifted[63:32];
  assign bready_o = waiting_q != 0;
  assign done_o = state_q == Done;
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_strobe
      wire [7:0] position = {index_q, 2'b00} + lane;
      assign wstrb_o[lane] = position >= {6'd0, offset_q} && position < end_q;
    end
  endgenerate

  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (start_i) state_d = WaitRow;
      WaitRow: if (rows_q == 0) state_d = Drain;
               else if (full_q[send_slot_q]) state_d = Segment;
      Segment: state_d = Burst;
      Burst: if (waiting_q != 4'd15) state_d = Address;
      Address: if (awready_i) state_d = Data;
      Data: if (take_w && beats_q == 1) begin
        if (total_q != 1) state_d = Burst;
        else if (split && !half_q) state_d = Segment;
        else state_d = WaitRow;
      end
      Drain: if (waiting_q == 0) state_d = Done;
      Done: state_d = Idle;
      default: state_d = Idle;
    endcase
  end
  always @(posedge clk_i) begin
    if (fill_i) memory[fill_addr_i] <= fill_data_i;
    if (take_w) previous_q <= current;
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q <= Idle;
      claimed_q <= 0;
      full_q <= 0;
      fill_slot_q <= 0;
      send_slot_q <= 0;
      rows_q <= 0;
      bytes_q <= 0;
      row_q <= 0;
      stride_q <= 0;
      addr_q <= 0;
      panel_q <= 0;
      half_q <= 0;
      offset_q <= 0;
      total_q <= 0;
      index_q <= 0;
      beats_q <= 0;
      len_q <= 0;
      end_q <= 0;
      waiting_q <= 0;
      error_o <= 0;
    end else begin
      state_q <= state_d;
      waiting_q <= waiting_q + {3'd0, take_aw} - {3'd0, take_b};
      if (take_b && bresp_i[1]) error_o <= 1;
      if (claim_i) begin
        claimed_q[fill_slot_q] <= 1;
        fill_slot_q <= !fill_slot_q;
      end
      if (full_i) full_q[full_slot_i] <= 1;
      if (state_q == Idle && start_i) begin
        claimed_q <= 0;
        full_q <= 0;
        fill_slot_q <= 0;
        send_slot_q <= 0;
        rows_q <= rows_i;
        bytes_q <= bytes_i;
        row_q <= dst_i;
        stride_q <= stride_i;
        panel_q <= panel_out_i;
        half_q <= 0;
        error_o <= 0;
      end
      if (state_q == Segment) begin
        addr_q <= {segment_addr[31:2], 2'b00};
        offset_q <= segment_addr[1:0];
        end_q <= span;
        total_q <= rounded[7:2];
        index_q <= 0;
      end
      if (state_q == Burst) begin
        beats_q <= count;
        len_q <= count;
      end
      if (take_w) begin
        addr_q <= addr_q + 32'd4;
        beats_q <= beats_q - 1'b1;
        total_q <= total_q - 1'b1;
        index_q <= index_q + 1'b1;
        if (beats_q == 1 && total_q == 1 && split) half_q <= !half_q;
      end
      if (row_sent) begin
        claimed_q[send_slot_q] <= 0;
        full_q[send_slot_q] <= 0;
        send_slot_q <= !send_slot_q;
        row_q <= row_q + stride_q;
        if (rows_q != 0) rows_q <= rows_q - 1'b1;   // 0 after an abort
      end
      // After a failed read no further rows will come.
      if (abort_i) rows_q <= 0;
    end
  end
endmodule
