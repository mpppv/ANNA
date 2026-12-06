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
                   Finish = 14;
  reg [4:0] state_q, state_d;
  reg [31:0] a_q, b_q, c_q, bias_q, dst_stride_q;
  reg [15:0] depth_q;
  reg signed [8:0] a_offset_q, b_offset_q, out_offset_q;
  reg signed [31:0] multiplier_q;
  reg signed [7:0] shift_q, min_q, max_q;
  reg [5:0] last_m_q, last_n_q, out_row_q, out_col_q;
  reg [15:0] k_q, load_k_q;
  reg page_q, load_page_q, copy_q;
  reg [31:0] dst_addr_q, copy_src_q, copy_stride_q;
  reg [15:0] copy_rows_q;
  reg [6:0] load_bytes_q;
  wire [15:0] remaining = depth_q - k_q;
  wire has_next = remaining > 16'd64;
  wire [6:0] compute_bytes = has_next ? 7'd64 : remaining[6:0];
  wire [6:0] rounded_bytes = compute_bytes + 7'd3;
  wire [6:0] row_bytes = {1'b0, last_n_q} + 7'd1;
  wire valid_shape = rs1_i >= 1 && rs1_i <= 64 && rs2_i >= 1 && rs2_i <= 64 &&
                     depth_q != 0 && dst_stride_q >= rs2_i;
  wire matrix_cmd = funct3_i == 4'd6 && funct7_i == 32'd5;
  wire copy_cmd = funct3_i == 4'd6 && funct7_i == 32'd6;
  wire valid_copy = rs1_i != 0 && rs1_i <= 65535;
  wire accepted = state_q == Idle && NPU_start;
  wire rd_done, rd_error, rd_valid, ld_request, ld_busy, ld_error;
  wire [31:0] rd_word, ld_addr;
  wire [3:0] rd_keep;
  wire [5:0] rd_idx, ld_row;
  wire ld_bank_b, ld_fill;
  wire [35:0] centered;
  wire array_busy;
  wire [31:0] result;
  wire [3:0] wr_index;
  wire wr_done, wr_error;
  wire quant_valid;
  wire [5:0] quant_col;
  wire [7:0] quant_byte;
  reg result_valid_q;
  reg [5:0] result_col_q;
  reg [31:0] bias_mem [0:63];
  reg [31:0] bias_data_q;
  reg [23:0] packed_q;
  reg [31:0] output_mem [0:15];
  wire [31:0] packed_word = {quant_byte, packed_q};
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
  wire [8:0] read_bytes = reading_bias ? {row_bytes, 2'b00} :
                          copy_q ? 9'd64 : {2'd0, load_bytes_q};
  bert_read_row u_read (
    .clk_i(clk), .rst_ni(rst_n),
    .start_i(ld_request || state_q == BiasStart || state_q == CopyStart),
    .addr_i(reading_bias ? bias_q : copy_q ? copy_src_q : ld_addr),
    .bytes_i(read_bytes), .done_o(rd_done), .error_o(rd_error),
    .word_valid_o(rd_valid), .word_o(rd_word), .keep_o(rd_keep), .index_o(rd_idx),
    .araddr_o(M_AXI_ARADDR), .arlen_o(M_AXI_ARLEN), .arvalid_o(M_AXI_ARVALID),
    .arready_i(M_AXI_ARREADY), .rdata_i(M_AXI_RDATA), .rresp_i(M_AXI_RRESP),
    .rvalid_i(M_AXI_RVALID), .rlast_i(M_AXI_RLAST), .rready_o(M_AXI_RREADY)
  );
  bert_panel_loader u_loader (
    .clk_i(clk), .rst_ni(rst_n), .start_i(state_q == LoadFirst || (state_q == Overlap && has_next)),
    .a_base_i(a_q + {16'd0, load_k_q}), .b_base_i(b_q + {16'd0, load_k_q}),
    .stride_i(depth_q), .last_a_i(last_m_q), .last_b_i(last_n_q),
    .a_offset_i(a_offset_q), .b_offset_i(b_offset_q), .request_o(ld_request),
    .addr_o(ld_addr), .done_i(rd_done), .error_i(rd_error), .word_valid_i(rd_valid),
    .word_i(rd_word), .keep_i(rd_keep), .fill_o(ld_fill), .bank_b_o(ld_bank_b),
    .row_o(ld_row), .data_o(centered), .busy_o(ld_busy), .error_o(ld_error)
  );
  bert_array u_array (
    .clk_i(clk), .rst_ni(rst_n), .fill_i(ld_fill), .fill_b_i(ld_bank_b),
    .fill_page_i(load_page_q), .fill_row_i(ld_row), .fill_word_i(rd_idx[3:0]),
    .data_i(centered), .start_i(state_q == Compute), .page_i(page_q),
    .clear_i(k_q == 0), .words_i(rounded_bytes[6:2]),
    .last_rm_i(last_m_q[5:2]), .last_cn_i(last_n_q[5:2]), .busy_o(array_busy),
    .result_read_i(state_q == ReadSums), .result_row_i(out_row_q),
    .result_col_i(out_col_q), .result_o(result)
  );
  bert_quant u_quant (
    .clk_i(clk), .rst_ni(rst_n), .valid_i(result_valid_q), .col_i(result_col_q),
    .sum_i(result), .bias_i(bias_q == 0 ? 32'd0 : bias_data_q),
    .multiplier_i(multiplier_q), .shift_i(shift_q), .offset_i(out_offset_q),
    .min_i(min_q), .max_i(max_q), .valid_o(quant_valid), .col_o(quant_col), .value_o(quant_byte)
  );
  bert_write_row u_write (
    .clk_i(clk), .rst_ni(rst_n), .start_i(state_q == WriteStart), .addr_i(dst_addr_q),
    .bytes_i(copy_q ? 7'd64 : row_bytes), .done_o(wr_done), .error_o(wr_error),
    .index_o(wr_index), .current_i(output_mem[wr_index]), .previous_i(output_mem[prev_index]),
    .awaddr_o(M_AXI_AWADDR), .awlen_o(M_AXI_AWLEN), .awvalid_o(M_AXI_AWVALID),
    .awready_i(M_AXI_AWREADY), .wdata_o(M_AXI_WDATA), .wstrb_o(M_AXI_WSTRB),
    .wvalid_o(M_AXI_WVALID), .wlast_o(M_AXI_WLAST), .wready_i(M_AXI_WREADY),
    .bvalid_i(M_AXI_BVALID), .bresp_i(M_AXI_BRESP), .bready_o(M_AXI_BREADY)
  );

  always @* begin
    state_d = state_q;
    case (state_q)
      Idle: if (NPU_start) begin
        if (matrix_cmd && valid_shape) state_d = bias_q != 0 ? BiasStart : LoadFirst;
        else if (copy_cmd && valid_copy) state_d = CopyStart;
        else state_d = Finish;
      end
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
      ReadSums: if (out_col_q == last_n_q) state_d = QuantDrain;
      QuantDrain: if (quant_valid && quant_col == last_n_q) state_d = WriteStart;
      WriteStart: state_d = WriteWait;
      WriteWait: if (wr_done) begin
        if (wr_error) state_d = Finish;
        else if (copy_q) state_d = copy_rows_q == 1 ? Finish : CopyStart;
        else state_d = out_row_q == last_m_q ? Finish : ReadSums;
      end
      CopyStart: state_d = CopyWait;
      CopyWait: if (rd_done) state_d = rd_error ? Finish : WriteStart;
      Finish: state_d = Idle;
      default: state_d = Idle;
    endcase
  end

  always @(posedge clk) begin
    if (state_q == BiasWait && rd_valid) bias_mem[rd_idx] <= rd_word;
    bias_data_q <= bias_mem[out_col_q];
    result_col_q <= out_col_q;
    if (state_q == CopyWait && rd_valid) output_mem[rd_idx[3:0]] <= rd_word;
    if (quant_valid) begin
      case (quant_col[1:0])
        2'd0: packed_q[7:0] <= quant_byte;
        2'd1: packed_q[15:8] <= quant_byte;
        2'd2: packed_q[23:16] <= quant_byte;
        default: ;
      endcase
      if (quant_col[1:0] == 3) output_mem[quant_col[5:2]] <= packed_word;
      else if (quant_col == last_n_q) begin
        case (quant_col[1:0])
          2'd0: output_mem[quant_col[5:2]] <= {24'd0, quant_byte};
          2'd1: output_mem[quant_col[5:2]] <= {16'd0, quant_byte, packed_q[7:0]};
          default: output_mem[quant_col[5:2]] <= {8'd0, quant_byte, packed_q[15:0]};
        endcase
      end
    end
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
      out_col_q <= 0;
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
    end else begin
      state_q <= state_d;
      NPU_done <= state_q == Finish;
      result_valid_q <= state_q == ReadSums;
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
            5: begin
              if (!valid_shape) NPU_out <= 1;
              last_m_q <= rs1_i[5:0] - 1'b1;
              last_n_q <= rs2_i[5:0] - 1'b1;
              copy_q <= 0;
              page_q <= 0;
              k_q <= 0;
              load_k_q <= 0;
              load_page_q <= 0;
              load_bytes_q <= depth_q > 64 ? 7'd64 : depth_q[6:0];
              dst_addr_q <= c_q;
              out_row_q <= 0;
              out_col_q <= 0;
            end
            6: begin
              if (!valid_copy) NPU_out <= 1;
              copy_q <= 1;
              copy_src_q <= a_q;
              dst_addr_q <= b_q;
              copy_rows_q <= rs1_i[15:0];
              copy_stride_q <= rs2_i;
            end
            default: NPU_out <= 1;
          endcase
        end else NPU_out <= 1;
      end
      if (state_q == Compute && has_next) begin
        load_k_q <= k_q + 16'd64;
        load_page_q <= !page_q;
        load_bytes_q <= remaining >= 128 ? 7'd64 : remaining[6:0] - 7'd64;
      end
      if (state_q == Join && !array_busy && !ld_busy && has_next) begin
        k_q <= load_k_q;
        page_q <= load_page_q;
      end
      if (state_q == ReadSums) out_col_q <= out_col_q + 1'b1;
      if (state_q == WriteWait && wr_done) begin
        out_col_q <= 0;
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
