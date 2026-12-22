`timescale 1ns / 1ps
// Element-wise int8 engine: out[i] = requant(f(a[i], b[i])) for up to 1024
// bytes per run, with the same double-rounding requantization as bert_quant.
//   mode 0: lut_a[a] + lut_b[b]           (ADD / SUB with scaled-input tables)
//   mode 1: (a + a_offset) * (b + b_offset)                 (MUL)
//   mode 2: (lut_a[a] - lut_b[b]) ^ 2                       (SQUARED_DIFFERENCE)
// A is read from memory for every run. B is a constant byte or the block held
// in buf_b, which a load fills (so a per-column vector is loaded only once).
// A load fills lut_a, lut_b (256 words each) or buf_b. All addresses are word
// aligned. Each channel splits bursts at its own 4 KB boundary.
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
  localparam [1:0] ReadIdle = 0, ReadAddress = 1, ReadData = 2, ReadDone = 3;
  localparam [2:0] WriteIdle = 0, WritePlan = 1, WriteSend = 2,
                   WriteResponse = 3, WriteDone = 4;
  localparam [1:0] LutA = 0, LutB = 1, BufB = 2, StreamA = 3;
  // Accumulate up to 64 input bytes before the first write, then coalesce
  // stalled traffic. The tail never waits for a full group.
  localparam [8:0] WriteWatermark = 9'd16;

  reg [1:0] read_q, read_d, target_q;
  reg [2:0] write_q, write_d;
  reg run_q, defer_write_q;
  reg [10:0] count_q;
  reg [8:0] words_q;
  reg [31:0] rd_addr_q, wr_addr_q;
  // Additional beats after the current R or W beat, and the frozen AWLEN.
  reg [7:0] rd_left_q, wr_left_q, wr_len_q;
  reg aw_pending_q, wvalid_q;
  reg [31:0] wdata_q;

  // The full-run result RAM absorbs backpressure without stalling AXI reads.
  // Monotonic word counts need nine bits to distinguish 256 from zero.
  reg [8:0] received_q, produced_q, fetched_q;
  (* ram_style = "block" *) reg [31:0] buf_b [0:255];
  (* ram_style = "block" *) reg [31:0] out_mem [0:255];

  // ARLEN/AWLEN encode beats minus one. Both callers have 1..256 words
  // when a burst starts. The complement gives words left in the page minus one.
  function [7:0] burst_len;
    input [9:0] page_word;
    input [8:0] available;
    reg [9:0] page_len;
    reg [8:0] requested_len;
    begin
      page_len = ~page_word;
      requested_len = available - 9'd1;
      burst_len = {1'b0, requested_len} < page_len ? requested_len[7:0] : page_len[7:0];
    end
  endfunction

  wire start = read_q == ReadIdle && write_q == WriteIdle && (load_i || run_i);
  wire [29:0] dst_delta = wr_addr_q[31:2] - rd_addr_q[31:2];
  wire [8:0] count_words = count_i[10:2] + {8'd0, |count_i[1:0]};
  wire take_r = rvalid_i && rready_o;
  wire last_r = received_q + 9'd1 == words_q;
  assign araddr_o = rd_addr_q;
  assign arlen_o = burst_len(rd_addr_q[11:2], words_q - received_q);
  assign arvalid_o = read_q == ReadAddress;
  assign rready_o = read_q == ReadData;

  // Promise only words whose R handshakes have already happened. Even if
  // the slave stops reads until WLAST, those words will finish in the pipeline.
  // This also prevents in-place writes from overtaking their source reads.
  wire [8:0] buffered = received_q - fetched_q;
  wire [7:0] wr_len = burst_len(wr_addr_q[11:2], buffered);
  wire plan_write = write_q == WritePlan && produced_q != fetched_q &&
                    (received_q == words_q ||
                     (!defer_write_q && buffered >= WriteWatermark));
  wire take_w = wvalid_o && wready_i;
  wire take_b = bvalid_i && bready_o;
  // fetched_q includes the word held in the output register. Do not read
  // a just-written RAM location, or replace the register under backpressure.
  wire fetch = plan_write || (write_q == WriteSend && wr_left_q != 0 &&
                              fetched_q != produced_q && (!wvalid_q || wready_i));
  wire [3:0] last_strobe = count_q[1:0] == 0 ? 4'b1111 :
                           count_q[1:0] == 1 ? 4'b0001 :
                           count_q[1:0] == 2 ? 4'b0011 : 4'b0111;
  assign awaddr_o = wr_addr_q;
  assign awlen_o = wr_len_q;
  assign awvalid_o = aw_pending_q;
  assign wvalid_o = wvalid_q;
  assign wdata_o = wdata_q;
  assign wlast_o = wvalid_q && wr_left_q == 0;
  assign wstrb_o = fetched_q == words_q ? last_strobe : 4'b1111;
  assign bready_o = write_q == WriteResponse && !aw_pending_q;
  assign done_o = read_q == ReadDone || write_q == WriteDone;

  // ---- compute pipeline: one word (four bytes, four lanes) per cycle --------
  // Each lane has its own copy of the two tables, so the four lookups of a
  // word happen in the same cycle.
  reg [4:0] valid_q;
  reg [7:0] idx_q [0:4];             // word index through the pipeline
  reg [3:0] lanes_q [0:4];           // which bytes of the word are in range
  reg [31:0] a_word_q, b_word_q;
  // An accepted R beat is exactly one four-lane input. A bubble on R
  // inserts a bubble in the valid pipeline without replaying the last word.
  wire issuing = run_q && take_r;
  wire [3:0] quant_valid;
  wire [7:0] quant_idx [0:3];
  wire [7:0] quant_byte [0:3];
  wire signed [9:0] lane_sum =
      (quant_valid[0] ? $signed({{2{quant_byte[0][7]}}, quant_byte[0]}) : 10'sd0) +
      (quant_valid[1] ? $signed({{2{quant_byte[1][7]}}, quant_byte[1]}) : 10'sd0) +
      (quant_valid[2] ? $signed({{2{quant_byte[2][7]}}, quant_byte[2]}) : 10'sd0) +
      (quant_valid[3] ? $signed({{2{quant_byte[3][7]}}, quant_byte[3]}) : 10'sd0);
  integer stage;
  always @(posedge clk_i) begin
    if (take_r && target_q == BufB) buf_b[received_q[7:0]] <= rdata_i;
    // Stage 0 -> 1: stream A directly, aligned with the synchronous B read.
    if (issuing) begin
      a_word_q <= rdata_i;
      b_word_q <= buf_b[received_q[7:0]];
    end
    idx_q[0] <= received_q[7:0];
    lanes_q[0] <= last_r ? last_strobe : 4'b1111;
    for (stage = 1; stage < 5; stage = stage + 1) begin
      idx_q[stage] <= idx_q[stage-1];
      lanes_q[stage] <= lanes_q[stage-1];
    end
    // requantized bytes -> output words
    if (fetch) wdata_q <= out_mem[fetched_q[7:0]];
    if (start && run_i) sum_o <= 0;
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
        if (take_r && target_q == LutA) lut_a[received_q[7:0]] <= rdata_i;
        if (take_r && target_q == LutB) lut_b[received_q[7:0]] <= rdata_i;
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

  // ---- independent read and write controllers -----------------------------
  always @* begin
    read_d = read_q;
    case (read_q)
      ReadIdle: if (start) read_d = ReadAddress;
      ReadAddress: if (arready_i) read_d = ReadData;
      ReadData: if (take_r && rd_left_q == 0) begin
        if (!last_r) read_d = ReadAddress;
        else read_d = run_q ? ReadIdle : ReadDone;
      end
      ReadDone: read_d = ReadIdle;
      default: read_d = ReadIdle;
    endcase
  end

  always @* begin
    write_d = write_q;
    case (write_q)
      WriteIdle: if (start && run_i) write_d = WritePlan;
      WritePlan: if (plan_write) write_d = WriteSend;
      WriteSend: if (take_w && wlast_o) write_d = WriteResponse;
      WriteResponse: if (take_b) write_d = fetched_q == words_q ? WriteDone : WritePlan;
      WriteDone: write_d = WriteIdle;
      default: write_d = WriteIdle;
    endcase
  end

  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      read_q <= ReadIdle;
      write_q <= WriteIdle;
      target_q <= LutA;
      run_q <= 0;
      defer_write_q <= 0;
      count_q <= 0;
      words_q <= 0;
      rd_addr_q <= 0;
      wr_addr_q <= 0;
      rd_left_q <= 0;
      wr_left_q <= 0;
      wr_len_q <= 0;
      received_q <= 0;
      produced_q <= 0;
      fetched_q <= 0;
      aw_pending_q <= 0;
      wvalid_q <= 0;
      valid_q <= 0;
      error_o <= 0;
    end else begin
      read_q <= read_d;
      write_q <= write_d;
      valid_q <= {valid_q[3:0], issuing};
      if (start) begin
        run_q <= run_i;
        target_q <= run_i ? StreamA : load_target_i;
        count_q <= count_i;
        words_q <= (!run_i && load_target_i != BufB) ? 9'd256 : count_words;
        rd_addr_q <= src_i;
        wr_addr_q <= dst_i;
        received_q <= 0;
        produced_q <= 0;
        fetched_q <= 0;
        error_o <= 0;
      end
      if (arvalid_o && arready_i) begin
        rd_left_q <= arlen_o;
        // Use the registered base addresses on the first AR. Only a shifted
        // destination inside A needs to wait for the entire source snapshot.
        if (received_q == 0) begin
          defer_write_q <= dst_delta != 0 && dst_delta < {21'd0, words_q};
        end
      end
      if (take_r) begin
        rd_addr_q <= rd_addr_q + 32'd4;
        received_q <= received_q + 9'd1;
        if (rd_left_q != 0) rd_left_q <= rd_left_q - 8'd1;
        if (rresp_i[1] || rlast_i != (rd_left_q == 0)) error_o <= 1;
      end
      if (quant_valid[0]) produced_q <= produced_q + 9'd1;

      // AW and W handshakes are independent, including W before AW.
      if (plan_write) begin
        wr_len_q <= wr_len;
        // The first word enters the W register together with the AW request.
        wr_left_q <= wr_len;
        aw_pending_q <= 1;
      end else if (fetch) begin
        wr_left_q <= wr_left_q - 8'd1;
      end
      if (awvalid_o && awready_i) aw_pending_q <= 0;
      if (fetch) begin
        fetched_q <= fetched_q + 9'd1;
        wvalid_q <= 1;
      end else if (take_w) begin
        wvalid_q <= 0;
      end
      if (take_b) begin
        wr_addr_q <= wr_addr_q + {22'd0, wr_len_q, 2'b00} + 32'd4;
        if (bresp_i[1]) error_o <= 1;
      end
    end
  end
endmodule
