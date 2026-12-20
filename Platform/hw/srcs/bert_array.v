`timescale 1ns / 1ps
module bert_array (
  input wire clk_i, input wire rst_ni,
  input wire fill_i, input wire fill_b_i, input wire fill_page_i,
  input wire [6:0] fill_row_i, input wire [3:0] fill_word_i, input wire [35:0] data_i,
  input wire start_i, input wire page_i, input wire clear_i, input wire [4:0] words_i,
  input wire [3:0] last_rm_i, input wire [3:0] last_cn_i, output wire busy_o,
  // Results are read a word of four columns at a time: 4 * result_word_i + 0..3.
  input wire result_read_i, input wire [5:0] result_row_i, input wire [4:0] result_word_i,
  output wire [127:0] result_o
);
  reg issue_q;
  reg [3:0] rm_q, cn_q, word_q;
  reg [4:0] valid_q, first_q, last_q;
  reg [7:0] tag_q [0:4];
  wire final_word = {1'b0, word_q} + 5'd1 == words_i;
  wire [35:0] a_word [0:3];
  wire [35:0] b_word [0:7];
  wire [31:0] result [0:31];
  reg [2:0] result_bank_q;           // PE row, half of the PE columns
  assign busy_o = issue_q || |valid_q;
  assign result_o = {result[{result_bank_q, 2'd3}], result[{result_bank_q, 2'd2}],
                     result[{result_bank_q, 2'd1}], result[{result_bank_q, 2'd0}]};
  genvar bank, row, col;
  generate
    // A: 64 rows in 4 banks of 16. B: 128 columns in 8 banks of 16.
    for (bank = 0; bank < 4; bank = bank + 1) begin : gen_a_bank
      (* ram_style = "block" *) reg [35:0] a_mem [0:511];
      reg [35:0] a_q;
      always @(posedge clk_i) begin
        if (fill_i && !fill_b_i && fill_row_i[1:0] == bank)
          a_mem[{fill_page_i, fill_row_i[5:2], fill_word_i}] <= data_i;
        a_q <= a_mem[{page_i, rm_q, word_q}];
      end
      assign a_word[bank] = a_q;
    end
    for (bank = 0; bank < 8; bank = bank + 1) begin : gen_b_bank
      (* ram_style = "block" *) reg [35:0] b_mem [0:511];
      reg [35:0] b_q;
      always @(posedge clk_i) begin
        if (fill_i && fill_b_i && fill_row_i[2:0] == bank)
          b_mem[{fill_page_i, fill_row_i[6:3], fill_word_i}] <= data_i;
        b_q <= b_mem[{page_i, cn_q, word_q}];
      end
      assign b_word[bank] = b_q;
    end
    for (row = 0; row < 4; row = row + 1) begin : gen_pe_row
      for (col = 0; col < 8; col = col + 1) begin : gen_pe_col
        bert_pe u_pe (
          .clk_i(clk_i), .a_i(a_word[row]), .b_i(b_word[col]),
          .prior_addr_i(tag_q[3]), .write_addr_i(tag_q[4]), .valid_i(valid_q[4]),
          .first_i(first_q[4]), .last_i(last_q[4]), .clear_i(clear_i),
          .result_addr_i({result_row_i[5:2], result_word_i[4:1]}),
          .result_read_i(result_read_i), .result_o(result[row*8+col])
        );
      end
    end
  endgenerate
  always @(posedge clk_i) begin
    result_bank_q <= {result_row_i[1:0], result_word_i[0]};
    tag_q[0] <= {rm_q, cn_q};
    tag_q[1] <= tag_q[0];
    tag_q[2] <= tag_q[1];
    tag_q[3] <= tag_q[2];
    tag_q[4] <= tag_q[3];
  end
  always @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      issue_q <= 0;
      valid_q <= 0;
      first_q <= 0;
      last_q <= 0;
      word_q <= 0;
      rm_q <= 0;
      cn_q <= 0;
    end else begin
      valid_q <= {valid_q[3:0], issue_q};
      first_q <= {first_q[3:0], word_q == 0};
      last_q <= {last_q[3:0], final_word};
      if (start_i) begin
        issue_q <= 1;
        word_q <= 0;
        rm_q <= 0;
        cn_q <= 0;
      end else if (issue_q) begin
        word_q <= word_q + 1'b1;
        if (final_word) begin
          word_q <= 0;
          cn_q <= cn_q + 1'b1;
          if (cn_q == last_cn_i) begin
            cn_q <= 0;
            rm_q <= rm_q + 1'b1;
            if (rm_q == last_rm_i) issue_q <= 0;
          end
        end
      end
    end
  end
endmodule
