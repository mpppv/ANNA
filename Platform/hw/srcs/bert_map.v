`timescale 1ns / 1ps
// Element-wise int8 engine: out[i] = requant(f(a[i], b[i])) for up to 1024
// bytes per run, with the same double-rounding requantization as bert_quant.
//   mode 0: lut_a[a] + lut_b[b]           (ADD / SUB with scaled-input tables)
//   mode 1: (a + a_offset) * (b + b_offset)                 (MUL)
//   mode 2: (lut_a[a] - lut_b[b]) ^ 2                       (SQUARED_DIFFERENCE)
// A is read from memory for every run. B is a constant byte or the block held
// in buf_b, which a load fills (so a per-column vector is loaded only once).
// A load fills lut_a, lut_b (256 words each) or buf_b. All addresses are word
// aligned; bursts are as long as the 4 KB boundary allows.
module bert_map (
  input wire clk_i, input wire rst_ni,
  input wire load_i, input wire [1:0] load_target_i, input wire run_i,
  input wire [31:0] src_i, input wire [31:0] dst_i, input wire [10:0] count_i,
  input wire [1:0] mode_i, input wire b_const_en_i, input wire [7:0] b_const_i,
  input wire signed [8:0] a_offset_i, input wire signed [8:0] b_offset_i,
  input wire signed [8:0] out_offset_i, input wire signed [31:0] multiplier_i,
  input wire signed [7:0] shift_i, input wire signed [7:0] min_i,
  input wire signed [7:0] max_i,
  output wire done_o, output reg error_o,
  // Sum of the bytes the last run produced (what a MEAN over them needs).
  output reg signed [18:0] sum_o,
  output wire [31:0] araddr_o, output wire [7:0] arlen_o, output wire arvalid_o,
  input wire arready_i, input wire [31:0] rdata_i, input wire [1:0] rresp_i,
  input wire rvalid_i, input wire rlast_i, output wire rready_o,
  output wire [31:0] awaddr_o, output wire [7:0] awlen_o, output wire awvalid_o,
  input wire awready_i, output wire [31:0] wdata_o, output wire [3:0] wstrb_o,
  output wire wvalid_o, output wire wlast_o, input wire wready_i,
  input wire bvalid_i, input wire [1:0] bresp_i, output wire bready_o
);
  localparam [3:0] Idle = 0, ReadAddress = 1, ReadData = 2, Compute = 3, Drain = 4,
                   WritePlan = 5, WriteSend = 6, WriteResponse = 7, Done = 8;
  localparam [1:0] LutA = 0, LutB = 1, BufB = 2, BufA = 3;
  reg [3:0] state_q, state_d;
  reg [1:0] target_q;
  reg run_q;
  reg [31:0] addr_q, dst_q;
  reg [10:0] count_q;
  reg [8:0] words_q, beats_q;
  reg [7:0] index_q;
  reg aw_pending_q;

  // Words up to the next 4 KB boundary; a transfer is at most 256 words.
  wire [10:0] room = 11'd1024 - {1'b0, addr_q[11:2]};
  wire [8:0] burst = {2'b0, words_q} < room ? words_q : room[8:0];
  wire [8:0] count_words = count_q[10:2] + {8'd0, |count_q[1:0]};

  (* ram_style = "block" *) reg [31:0] buf_a [0:255];
  (* ram_style = "block" *) reg [31:0] buf_b [0:255];
  reg [31:0] out_mem [0:255];

  wire take_r = state_q == ReadData && rvalid_i;
  wire take_w = wvalid_o && wready_i;
  assign araddr_o = addr_q;
  assign arlen_o = burst[7:0] - 8'd1;
  assign arvalid_o = state_q == ReadAddress;
  assign rready_o = state_q == ReadData;
  assign awaddr_o = addr_q;
  assign awlen_o = beats_q[7:0] - 8'd1;
  assign awvalid_o = state_q == WriteSend && aw_pending_q;
  assign wvalid_o = state_q == WriteSend && beats_q != 0 && !aw_pending_q;
  assign wlast_o = beats_q == 1;
  assign wdata_o = out_mem[index_q];
  wire [3:0] last_strobe = count_q[1:0] == 0 ? 4'b1111 :
                           count_q[1:0] == 1 ? 4'b0001 :
                           count_q[1:0] == 2 ? 4'b0011 : 4'b0111;
  assign wstrb_o = words_q == 1 ? last_strobe : 4'b1111;
  assign bready_o = state_q == WriteResponse;
  assign done_o = state_q == Done;

  // ---- compute pipeline: one word (four bytes, four lanes) per cycle --------
  // Each lane has its own copy of the two tables, so the four lookups of a
  // word happen in the same cycle.
  reg [8:0] issue_q;                 // word index
  reg [5:0] valid_q;
  reg [7:0] idx_q [0:5];             // word index through the pipeline
  reg [3:0] lanes_q [0:5];           // which bytes of the word are in range
  reg [31:0] a_word_q, b_word_q;
  wire issuing = state_q == Compute;
  wire [10:0] issue_byte = {issue_q, 2'b00};
  wire [3:0] issue_lanes = {issue_byte + 11'd3 < count_q, issue_byte + 11'd2 < count_q,
                            issue_byte + 11'd1 < count_q, issue_byte < count_q};
  wire [3:0] quant_valid;
  wire [7:0] quant_idx [0:3];
  wire [7:0] quant_byte [0:3];
  wire last_word = {1'b0, quant_idx[0]} + 9'd1 == count_words;
  wire signed [9:0] lane_sum =
      (quant_valid[0] ? $signed({{2{quant_byte[0][7]}}, quant_byte[0]}) : 10'sd0) +
      (quant_valid[1] ? $signed({{2{quant_byte[1][7]}}, quant_byte[1]}) : 10'sd0) +
      (quant_valid[2] ? $signed({{2{quant_byte[2][7]}}, quant_byte[2]}) : 10'sd0) +
      (quant_valid[3] ? $signed({{2{quant_byte[3][7]}}, quant_byte[3]}) : 10'sd0);
  integer stage;
  always @(posedge clk_i) begin
    if (take_r && target_q == BufA) buf_a[index_q] <= rdata_i;
    if (take_r && target_q == BufB) buf_b[index_q] <= rdata_i;
    // stage 0 -> 1: operand words
    a_word_q <= buf_a[issue_q[7:0]];
    b_word_q <= buf_b[issue_q[7:0]];
    idx_q[0] <= issue_q[7:0];
    lanes_q[0] <= issuing ? issue_lanes : 4'd0;
    for (stage = 1; stage < 5; stage = stage + 1) begin
      idx_q[stage] <= idx_q[stage-1];
      lanes_q[stage] <= lanes_q[stage-1];
    end
    // requantized bytes -> output words
    if (state_q == Idle && run_i) sum_o <= 0;
    else if (quant_valid[0]) sum_o <= sum_o + {{9{lane_sum[9]}}, lane_sum};
    if (quant_valid[0]) begin
      out_mem[quant_idx[0]] <= {quant_valid[3] ? quant_byte[3] : 8'd0,
                                quant_valid[2] ? quant_byte[2] : 8'd0,
                                quant_valid[1] ? quant_byte[1] : 8'd0,
                                quant_byte[0]};
    end
  end
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_lane
      (* ram_style = "block" *) reg [31:0] lut_a [0:255];
      (* ram_style = "block" *) reg [31:0] lut_b [0:255];
      reg [31:0] la_q, lb_q;
      reg signed [8:0] am_q, bm_q, am2_q, bm2_q;
      reg signed [31:0] sum_q, sum2_q, value_q;
      reg signed [17:0] diff_q;
      (* use_dsp = "yes" *) reg signed [35:0] product_q;
      wire [7:0] a_byte = a_word_q[lane*8 +: 8];
      wire [7:0] b_byte = b_const_en_i ? b_const_i : b_word_q[lane*8 +: 8];
      wire signed [17:0] mul_a = mode_i == 2'd1 ? {{9{am2_q[8]}}, am2_q} : diff_q;
      wire signed [17:0] mul_b = mode_i == 2'd1 ? {{9{bm2_q[8]}}, bm2_q} : diff_q;
      always @(posedge clk_i) begin
        if (take_r && target_q == LutA) lut_a[index_q] <= rdata_i;
        if (take_r && target_q == LutB) lut_b[index_q] <= rdata_i;
        // stage 1 -> 2: table lookups and offset operands
        la_q <= lut_a[a_byte];
        lb_q <= lut_b[b_byte];
        am_q <= $signed({a_byte[7], a_byte}) + a_offset_i;
        bm_q <= $signed({b_byte[7], b_byte}) + b_offset_i;
        // stage 2 -> 3
        sum_q <= la_q + lb_q;
        diff_q <= la_q[17:0] - lb_q[17:0];
        am2_q <= am_q;
        bm2_q <= bm_q;
        // stage 3 -> 4
        product_q <= mul_a * mul_b;
        sum2_q <= sum_q;
        // stage 4 -> 5
        value_q <= mode_i == 2'd0 ? sum2_q : product_q[31:0];
      end
      bert_quant #(.COL_W(8)) u_quant (
        .clk_i(clk_i), .rst_ni(rst_ni), .valid_i(valid_q[4] && lanes_q[4][lane]),
        .col_i(idx_q[4]), .sum_i(value_q), .bias_i(32'sd0),
        .multiplier_i(multiplier_i), .shift_i(shift_i), .offset_i(out_offset_i),
        .min_i(min_i), .max_i(max_i), .valid_o(quant_valid[lane]),
        .col_o(quant_idx[lane]), .value_o(quant_byte[lane])
      );
    end
  endgenerate

  // ---- control ------------------------------------------------------------
  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (load_i || run_i) state_d = ReadAddress;
      ReadAddress: if (arready_i) state_d = ReadData;
      ReadData: if (take_r && beats_q == 1) begin
        if (words_q != 1) state_d = ReadAddress;
        else state_d = run_q ? Compute : Done;
      end
      Compute: if (issue_q + 9'd1 == count_words) state_d = Drain;
      Drain: if (quant_valid[0] && last_word) state_d = WritePlan;
      WritePlan: state_d = WriteSend;
      WriteSend: if (!aw_pending_q && beats_q == 1 && wready_i) state_d = WriteResponse;
      WriteResponse: if (bvalid_i) state_d = words_q == 0 ? Done : WritePlan;
      Done: state_d = Idle;
      default: state_d = Idle;
    endcase
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q <= Idle;
      target_q <= 0;
      run_q <= 0;
      addr_q <= 0;
      dst_q <= 0;
      count_q <= 0;
      words_q <= 0;
      beats_q <= 0;
      index_q <= 0;
      aw_pending_q <= 0;
      issue_q <= 0;
      valid_q <= 0;
      error_o <= 0;
    end else begin
      state_q <= state_d;
      valid_q <= {valid_q[4:0], issuing};
      if (state_q == Idle && (load_i || run_i)) begin
        run_q <= run_i;
        target_q <= run_i ? BufA : load_target_i;
        addr_q <= src_i;
        dst_q <= dst_i;
        count_q <= count_i;
        words_q <= (!run_i && load_target_i != BufB) ? 9'd256 :
                   count_i[10:2] + {8'd0, |count_i[1:0]};
        index_q <= 0;
        issue_q <= 0;
        error_o <= 0;
      end
      if (arvalid_o && arready_i) beats_q <= burst;
      if (take_r) begin
        addr_q <= addr_q + 32'd4;
        index_q <= index_q + 1'b1;
        words_q <= words_q - 1'b1;
        beats_q <= beats_q - 1'b1;
        if (rresp_i[1] || rlast_i != (beats_q == 1)) error_o <= 1;
      end
      if (issuing) issue_q <= issue_q + 1'b1;
      if (state_q == Drain && quant_valid[0] && last_word) begin
        addr_q <= dst_q;
        words_q <= count_words;
        index_q <= 0;
      end
      if (state_q == WritePlan) begin
        beats_q <= burst;
        aw_pending_q <= 1;
      end
      if (awvalid_o && awready_i) aw_pending_q <= 0;
      if (take_w) begin
        addr_q <= addr_q + 32'd4;
        index_q <= index_q + 1'b1;
        words_q <= words_q - 1'b1;
        beats_q <= beats_q - 1'b1;
      end
      if (state_q == WriteResponse && bvalid_i && bresp_i[1]) error_o <= 1;
    end
  end
endmodule
