`timescale 1ns / 1ps
// CPU and AXI names are fixed by the platform block design.
module NPU (
    input clk,
    input rst_n,
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg  [31:0] NPU_out,
    input             NPU_start,
    output reg         NPU_done,
    input [ 3:0] funct3_i,
    input [31:0] funct7_i,
    output wire [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output wire M_AXI_AWVALID,
    input M_AXI_AWREADY,
    output wire [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output wire M_AXI_WLAST,
    output wire M_AXI_WVALID,
    input M_AXI_WREADY,
    input [1:0] M_AXI_BRESP,
    input M_AXI_BVALID,
    output M_AXI_BREADY,
    output wire [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output wire M_AXI_ARVALID,
    input M_AXI_ARREADY,
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
  localparam [4:0] Idle = 0, BiasStart = 1, BiasWait = 2, LoadFirst = 3, WaitFirst = 4,
                   Compute = 5, Overlap = 6, Join = 7, ReadSums = 8, QuantDrain = 9,
                   WriteStart = 10, WriteWait = 11, CopyStart = 12, CopyWait = 13,
                   Finish = 14, MapWait = 15;
  reg [4:0] state_q, state_d;
  reg [31:0] a_q, b_q, c_q, bias_q, dst_stride_q;
  reg [15:0] depth_q;
  reg signed [8:0] a_offset_q, b_offset_q, out_offset_q;
  reg signed [31:0] multiplier_q;
  reg signed [7:0] shift_q, min_q, max_q;
  reg [5:0] last_m_q, out_row_q;
  reg [6:0] last_n_q;                // up to 128 columns per tile
  reg [4:0] out_word_q;              // four result columns per cycle
  // Rows longer than 64 bytes are written in two halves. The second half goes
  // right behind the first, or, with panel output, into the next 4 KB panel.
  reg half_q, panel_out_q;
  reg [15:0] k_q, load_k_q;
  reg page_q, load_page_q, copy_q;
  reg [31:0] dst_addr_q, copy_src_q, copy_stride_q;
  reg [15:0] copy_rows_q;
  reg [6:0] load_bytes_q;
  wire [15:0] remaining = depth_q - k_q;
  wire has_next = remaining > 16'd64;
  wire [6:0] compute_bytes = has_next ? 7'd64 : remaining[6:0];
  wire [6:0] rounded_bytes = compute_bytes + 7'd3;
  wire [7:0] row_bytes = {1'b0, last_n_q} + 8'd1;
  wire [6:0] half_bytes = !half_q && last_n_q[6] ? 7'd64 : {1'b0, last_n_q[5:0]} + 7'd1;
  wire [31:0] half_offset = !half_q ? 32'd0 : panel_out_q ? 32'd4096 : 32'd64;
  // 10 = matrix tile whose operands are packed panels (bert_packed_loader).
  reg panels_q;
  wire packed_cmd = funct3_i == 4'd6 && funct7_i == 32'd10;
  // Packed tiles have up to 128 columns, the others up to 64.
  wire valid_shape = rs1_i >= 1 && rs1_i <= 64 && rs2_i >= 1 &&
                     rs2_i <= (packed_cmd ? 32'd128 : 32'd64) && depth_q != 0 &&
                     (panel_out_q ? dst_stride_q >= 64 : dst_stride_q >= rs2_i);
  wire valid_packed = a_q[1:0] == 0 && b_q[1:0] == 0;
  wire matrix_cmd = funct3_i == 4'd6 &&
                    (funct7_i == 32'd5 || (packed_cmd && valid_packed));
  wire copy_cmd = funct3_i == 4'd6 && funct7_i == 32'd6;
  wire valid_copy = rs1_i != 0 && rs1_i <= 65535;
  wire accepted = state_q == Idle && NPU_start;
  // Element-wise engine (bert_map): 7 = setup, 8 = load a table or the B
  // block, 9 = run one block. Pointers must be word aligned.
  reg [10:0] map_count_q;
  reg [1:0] map_mode_q;
  reg map_b_const_en_q;
  reg [7:0] map_b_const_q;
  wire map_load_cmd = funct3_i == 4'd6 && funct7_i == 32'd8;
  wire map_run_cmd = funct3_i == 4'd6 && funct7_i == 32'd9;
  wire map_valid = map_count_q != 0 && map_count_q <= 11'd1024 && rs1_i[1:0] == 0 &&
                   (map_load_cmd ? rs2_i < 3 : rs2_i[1:0] == 0);
  wire map_start = accepted && (map_load_cmd || map_run_cmd) && map_valid;
  wire map_done, map_error;
  wire signed [18:0] map_sum;
  wire map_sel = state_q == MapWait;
  wire [31:0] pk_araddr;
  wire [7:0] pk_arlen;
  wire pk_arvalid, pk_rready, pk_busy;
  wire [31:0] rd_araddr, wr_awaddr, wr_wdata, map_araddr, map_awaddr, map_wdata;
  wire [7:0] rd_arlen, wr_awlen, map_arlen, map_awlen;
  wire [3:0] wr_wstrb, map_wstrb;
  wire rd_arvalid, rd_rready, wr_awvalid, wr_wvalid, wr_wlast, wr_bready;
  wire map_arvalid, map_rready, map_awvalid, map_wvalid, map_wlast, map_bready;
  assign M_AXI_ARADDR = map_sel ? map_araddr : pk_busy ? pk_araddr : rd_araddr;
  assign M_AXI_ARLEN = map_sel ? map_arlen : pk_busy ? pk_arlen : rd_arlen;
  assign M_AXI_ARVALID = map_sel ? map_arvalid : pk_busy ? pk_arvalid : rd_arvalid;
  assign M_AXI_RREADY = map_sel ? map_rready : pk_busy ? pk_rready : rd_rready;
  assign M_AXI_AWADDR = map_sel ? map_awaddr : wr_awaddr;
  assign M_AXI_AWLEN = map_sel ? map_awlen : wr_awlen;
  assign M_AXI_AWVALID = map_sel ? map_awvalid : wr_awvalid;
  assign M_AXI_WDATA = map_sel ? map_wdata : wr_wdata;
  assign M_AXI_WSTRB = map_sel ? map_wstrb : wr_wstrb;
  assign M_AXI_WVALID = map_sel ? map_wvalid : wr_wvalid;
  assign M_AXI_WLAST = map_sel ? map_wlast : wr_wlast;
  assign M_AXI_BREADY = map_sel ? map_bready : wr_bready;
  wire rd_done, rd_error, rd_valid, ld_request, row_busy, row_error;
  wire [31:0] rd_word, ld_addr;
  wire [3:0] rd_keep;
  wire [6:0] rd_idx;
  wire [5:0] row_row;
  wire row_bank_b, row_fill;
  wire [35:0] row_centered;
  wire pk_fill, pk_bank_b, pk_error;
  wire [6:0] pk_row;
  wire [3:0] pk_word;
  wire [35:0] pk_centered;
  wire ld_busy = panels_q ? pk_busy : row_busy;
  wire ld_error = panels_q ? pk_error : row_error;
  wire ld_fill = panels_q ? pk_fill : row_fill;
  wire ld_bank_b = panels_q ? pk_bank_b : row_bank_b;
  wire [6:0] ld_row = panels_q ? pk_row : {1'b0, row_row};
  wire [3:0] ld_word = panels_q ? pk_word : rd_idx[3:0];
  wire [35:0] centered = panels_q ? pk_centered : row_centered;
  wire load_start = state_q == LoadFirst || (state_q == Overlap && has_next);

  wire array_busy;
  wire [127:0] result;
  wire [3:0] wr_index;
  wire wr_done, wr_error;
  wire [3:0] quant_valid;
  wire [4:0] quant_word [0:3];
  wire [31:0] quant_bytes;
  reg [3:0] result_valid_q;
  reg [4:0] result_word_q;
  reg [31:0] output_mem [0:31];
  wire [4:0] last_word = last_n_q[6:2];
  wire [3:0] prev_index = wr_index - 1'b1;

  assign M_AXI_AWSIZE = 3'd2;
  assign M_AXI_ARSIZE = 3'd2;
  assign M_AXI_AWBURST = 2'b01;
  assign M_AXI_ARBURST = 2'b01;
  assign M_AXI_AWLOCK = 0;
  assign M_AXI_ARLOCK = 0;
  assign M_AXI_AWCACHE = 4'b0011;
  assign M_AXI_ARCACHE = 4'b0011;
  assign M_AXI_AWPROT = 0;
  assign M_AXI_ARPROT = 0;
  assign M_AXI_AWQOS = 0;
  assign M_AXI_ARQOS = 0;
  assign M_AXI_AWUSER = 0;
  assign M_AXI_ARUSER = 0;

  wire reading_bias = state_q == BiasStart || state_q == BiasWait;
  wire [9:0] read_bytes = reading_bias ? {row_bytes, 2'b00} :
                          copy_q ? 10'd64 : {3'd0, load_bytes_q};
  bert_read_row u_read (
    .clk_i(clk), .rst_ni(rst_n),
    .start_i(ld_request || state_q == BiasStart || state_q == CopyStart),
    .addr_i(reading_bias ? bias_q : copy_q ? copy_src_q : ld_addr),
    .bytes_i(read_bytes), .done_o(rd_done), .error_o(rd_error),
    .word_valid_o(rd_valid), .word_o(rd_word), .keep_o(rd_keep), .index_o(rd_idx),
    .araddr_o(rd_araddr), .arlen_o(rd_arlen), .arvalid_o(rd_arvalid),
    .arready_i(M_AXI_ARREADY && !map_sel && !pk_busy), .rdata_i(M_AXI_RDATA), .rresp_i(M_AXI_RRESP),
    .rvalid_i(M_AXI_RVALID && !map_sel && !pk_busy), .rlast_i(M_AXI_RLAST), .rready_o(rd_rready)
  );
  bert_panel_loader u_loader (
    .clk_i(clk), .rst_ni(rst_n), .start_i(load_start && !panels_q),
    .a_base_i(a_q + {16'd0, load_k_q}), .b_base_i(b_q + {16'd0, load_k_q}),
    .stride_i(depth_q), .last_a_i(last_m_q), .last_b_i(last_n_q[5:0]),
    .a_offset_i(a_offset_q), .b_offset_i(b_offset_q), .request_o(ld_request),
    .addr_o(ld_addr), .done_i(rd_done), .error_i(rd_error), .word_valid_i(rd_valid),
    .word_i(rd_word), .keep_i(rd_keep), .fill_o(row_fill), .bank_b_o(row_bank_b),
    .row_o(row_row), .data_o(row_centered), .busy_o(row_busy), .error_o(row_error)
  );
  bert_packed_loader u_packed (
    .clk_i(clk), .rst_ni(rst_n), .start_i(load_start && panels_q),
    .a_base_i(a_q + {10'd0, load_k_q[15:6], 12'd0}),
    .b_base_i(b_q + {9'd0, load_k_q[15:6], 13'd0}),
    .last_a_i(last_m_q), .last_b_i(last_n_q),
    .a_offset_i(a_offset_q), .b_offset_i(b_offset_q),
    .fill_o(pk_fill), .bank_b_o(pk_bank_b), .row_o(pk_row), .word_o(pk_word),
    .data_o(pk_centered), .busy_o(pk_busy), .error_o(pk_error),
    .araddr_o(pk_araddr), .arlen_o(pk_arlen), .arvalid_o(pk_arvalid),
    .arready_i(M_AXI_ARREADY && pk_busy), .rdata_i(M_AXI_RDATA), .rresp_i(M_AXI_RRESP),
    .rvalid_i(M_AXI_RVALID && pk_busy), .rlast_i(M_AXI_RLAST), .rready_o(pk_rready)
  );
  bert_array u_array (
    .clk_i(clk), .rst_ni(rst_n), .fill_i(ld_fill), .fill_b_i(ld_bank_b),
    .fill_page_i(load_page_q), .fill_row_i(ld_row), .fill_word_i(ld_word),
    .data_i(centered), .start_i(state_q == Compute), .page_i(page_q),
    .clear_i(k_q == 0), .words_i(rounded_bytes[6:2]),
    .last_rm_i(last_m_q[5:2]), .last_cn_i(last_n_q[6:3]), .busy_o(array_busy),
    .result_read_i(state_q == ReadSums), .result_row_i(out_row_q),
    .result_word_i(out_word_q), .result_o(result)
  );
  genvar lane;
  generate
    for (lane = 0; lane < 4; lane = lane + 1) begin : gen_quant
      reg [31:0] bias_mem [0:31];
      reg [31:0] bias_data_q;
      always @(posedge clk) begin
        if (state_q == BiasWait && rd_valid && rd_idx[1:0] == lane)
          bias_mem[rd_idx[6:2]] <= rd_word;
        bias_data_q <= bias_mem[out_word_q];
      end
      bert_quant #(.COL_W(5)) u_quant (
        .clk_i(clk), .rst_ni(rst_n), .valid_i(result_valid_q[lane]), .col_i(result_word_q),
        .sum_i(result[lane*32 +: 32]), .bias_i(bias_q == 0 ? 32'd0 : bias_data_q),
        .multiplier_i(multiplier_q), .shift_i(shift_q), .offset_i(out_offset_q),
        .min_i(min_q), .max_i(max_q), .valid_o(quant_valid[lane]),
        .col_o(quant_word[lane]), .value_o(quant_bytes[lane*8 +: 8])
      );
    end
  endgenerate
  bert_write_row u_write (
    .clk_i(clk), .rst_ni(rst_n), .start_i(state_q == WriteStart), .addr_i(dst_addr_q + half_offset),
    .bytes_i(copy_q ? 7'd64 : half_bytes), .done_o(wr_done), .error_o(wr_error),
    .index_o(wr_index), .current_i(output_mem[{half_q, wr_index}]),
    .previous_i(output_mem[{half_q, prev_index}]),
    .awaddr_o(wr_awaddr), .awlen_o(wr_awlen), .awvalid_o(wr_awvalid),
    .awready_i(M_AXI_AWREADY && !map_sel), .wdata_o(wr_wdata), .wstrb_o(wr_wstrb),
    .wvalid_o(wr_wvalid), .wlast_o(wr_wlast), .wready_i(M_AXI_WREADY && !map_sel),
    .bvalid_i(M_AXI_BVALID && !map_sel), .bresp_i(M_AXI_BRESP), .bready_o(wr_bready)
  );
  bert_map u_map (
    .clk_i(clk), .rst_ni(rst_n), .load_i(map_start && map_load_cmd),
    .load_target_i(rs2_i[1:0]), .run_i(map_start && map_run_cmd),
    .src_i(rs1_i), .dst_i(rs2_i), .count_i(map_count_q), .mode_i(map_mode_q),
    .b_const_en_i(map_b_const_en_q), .b_const_i(map_b_const_q),
    .a_offset_i(a_offset_q), .b_offset_i(b_offset_q), .out_offset_i(out_offset_q),
    .multiplier_i(multiplier_q), .shift_i(shift_q), .min_i(min_q), .max_i(max_q),
    .done_o(map_done), .error_o(map_error), .sum_o(map_sum),
    .araddr_o(map_araddr), .arlen_o(map_arlen), .arvalid_o(map_arvalid),
    .arready_i(M_AXI_ARREADY && map_sel), .rdata_i(M_AXI_RDATA), .rresp_i(M_AXI_RRESP),
    .rvalid_i(M_AXI_RVALID && map_sel), .rlast_i(M_AXI_RLAST), .rready_o(map_rready),
    .awaddr_o(map_awaddr), .awlen_o(map_awlen), .awvalid_o(map_awvalid),
    .awready_i(M_AXI_AWREADY && map_sel), .wdata_o(map_wdata), .wstrb_o(map_wstrb),
    .wvalid_o(map_wvalid), .wlast_o(map_wlast), .wready_i(M_AXI_WREADY && map_sel),
    .bvalid_i(M_AXI_BVALID && map_sel), .bresp_i(M_AXI_BRESP), .bready_o(map_bready)
  );

  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (NPU_start) begin
        if (matrix_cmd && valid_shape) state_d = bias_q != 0 ? BiasStart : LoadFirst;
        else if (copy_cmd && valid_copy) state_d = CopyStart;
        else if (map_start) state_d = MapWait;
        else state_d = Finish;
      end
      MapWait: if (map_done) state_d = Finish;
      BiasStart: state_d = BiasWait;
      BiasWait: if (rd_done) state_d = rd_error ? Finish : LoadFirst;
      LoadFirst: state_d = WaitFirst;
      WaitFirst: if (!ld_busy) state_d = ld_error ? Finish : Compute;
      Compute: state_d = Overlap;
      Overlap: state_d = Join;
      Join: if (!array_busy && !ld_busy) begin
        if (ld_error) state_d = Finish;
        else state_d = has_next ? Compute : ReadSums;
      end
      ReadSums: if (out_word_q == last_word) state_d = QuantDrain;
      QuantDrain: if (quant_valid[0] && quant_word[0] == last_word) state_d = WriteStart;
      WriteStart: state_d = WriteWait;
      WriteWait: if (wr_done) begin
        if (wr_error) state_d = Finish;
        else if (copy_q) state_d = copy_rows_q == 1 ? Finish : CopyStart;
        else if (!half_q && last_n_q[6]) state_d = WriteStart;
        else state_d = out_row_q == last_m_q ? Finish : ReadSums;
      end
      CopyStart: state_d = CopyWait;
      CopyWait: if (rd_done) state_d = rd_error ? Finish : WriteStart;
      Finish: state_d = Idle;
      default: state_d = Idle;
    endcase
  end

  always @(posedge clk) begin
    result_word_q <= out_word_q;
    // Bytes past the last column are never written to memory (strobes).
    if (state_q == CopyWait && rd_valid) output_mem[{1'b0, rd_idx[3:0]}] <= rd_word;
    else if (quant_valid[0]) output_mem[quant_word[0]] <= quant_bytes;
  end
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q <= Idle;
      NPU_done <= 0;
      NPU_out <= 0;
      result_valid_q <= 0;
      a_q <= 0;
      b_q <= 0;
      c_q <= 0;
      bias_q <= 0;
      dst_stride_q <= 0;
      depth_q <= 0;
      a_offset_q <= 0;
      b_offset_q <= 0;
      out_offset_q <= 0;
      multiplier_q <= 0;
      shift_q <= 0;
      min_q <= 0;
      max_q <= 0;
      last_m_q <= 0;
      last_n_q <= 0;
      out_row_q <= 0;
      out_word_q <= 0;
      half_q <= 0;
      panel_out_q <= 0;
      k_q <= 0;
      load_k_q <= 0;
      load_page_q <= 0;
      load_bytes_q <= 0;
      page_q <= 0;
      copy_q <= 0;
      dst_addr_q <= 0;
      copy_src_q <= 0;
      copy_stride_q <= 0;
      copy_rows_q <= 0;
      panels_q <= 0;
      map_count_q <= 0;
      map_mode_q <= 0;
      map_b_const_en_q <= 0;
      map_b_const_q <= 0;
    end else begin
      state_q <= state_d;
      NPU_done <= state_q == Finish;
      result_valid_q <= state_q != ReadSums ? 4'd0 :
                        out_word_q != last_word ? 4'b1111 :
                        {&last_n_q[1:0], last_n_q[1], |last_n_q[1:0], 1'b1};
      if (accepted) begin
        NPU_out <= 0;
        if (funct3_i == 0) NPU_out <= rs1_i + rs2_i + funct7_i;
        else if (funct3_i == 6) begin
          case (funct7_i)
            0: begin
              a_q <= rs1_i;
              b_q <= rs2_i;
            end
            1: begin
              c_q <= rs1_i;
              bias_q <= rs2_i;
            end
            2: begin
              depth_q <= rs1_i[15:0];
              panel_out_q <= rs1_i[16];
              dst_stride_q <= rs2_i;
            end
            3: begin
              a_offset_q <= rs1_i[8:0];
              b_offset_q <= rs1_i[24:16];
              multiplier_q <= rs2_i;
            end
            4: begin
              shift_q <= rs1_i[7:0];
              out_offset_q <= rs1_i[24:16];
              min_q <= rs2_i[7:0];
              max_q <= rs2_i[23:16];
            end
            5, 10: begin
              if (!valid_shape || (packed_cmd && !valid_packed)) NPU_out <= 1;
              panels_q <= packed_cmd;
              last_m_q <= rs1_i[5:0] - 1'b1;
              last_n_q <= rs2_i[6:0] - 1'b1;
              copy_q <= 0;
              page_q <= 0;
              k_q <= 0;
              load_k_q <= 0;
              load_page_q <= 0;
              load_bytes_q <= depth_q > 64 ? 7'd64 : depth_q[6:0];
              dst_addr_q <= c_q;
              out_row_q <= 0;
              out_word_q <= 0;
              half_q <= 0;
            end
            6: begin
              if (!valid_copy) NPU_out <= 1;
              copy_q <= 1;
              half_q <= 0;
              copy_src_q <= a_q;
              dst_addr_q <= b_q;
              copy_rows_q <= rs1_i[15:0];
              copy_stride_q <= rs2_i;
            end
            7: begin
              map_count_q <= rs1_i[10:0];
              map_mode_q <= rs1_i[17:16];
              map_b_const_en_q <= rs1_i[18];
              map_b_const_q <= rs1_i[31:24];
            end
            8, 9: if (!map_valid) NPU_out <= 1;
            11: NPU_out <= {{13{map_sum[18]}}, map_sum};
            default: NPU_out <= 1;
          endcase
        end else NPU_out <= 1;
      end
      if (state_q == MapWait && map_done && map_error) NPU_out <= 4;
      if (state_q == Compute && has_next) begin
        load_k_q <= k_q + 16'd64;
        load_page_q <= !page_q;
        load_bytes_q <= remaining >= 128 ? 7'd64 : remaining[6:0] - 7'd64;
      end
      if (state_q == Join && !array_busy && !ld_busy && has_next) begin
        k_q <= load_k_q;
        page_q <= load_page_q;
      end
      if (state_q == ReadSums) out_word_q <= out_word_q + 1'b1;
      if (state_q == WriteWait && wr_done && !copy_q && !half_q && last_n_q[6]) half_q <= 1;
      else if (state_q == WriteWait && wr_done) begin
        half_q <= 0;
        out_word_q <= 0;
        out_row_q <= out_row_q + 1'b1;
        if (copy_q) begin
          dst_addr_q <= dst_addr_q + 32'd64;
          copy_src_q <= copy_src_q + copy_stride_q;
          copy_rows_q <= copy_rows_q - 1'b1;
        end else dst_addr_q <= dst_addr_q + dst_stride_q;
      end
      if (((state_q == BiasWait || state_q == CopyWait) && rd_done && rd_error) ||
          ((state_q == WaitFirst || state_q == Join) && !ld_busy && ld_error)) NPU_out <= 2;
      if (state_q == WriteWait && wr_done && wr_error) NPU_out <= 3;
    end
  end
endmodule
