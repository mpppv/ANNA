`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:57:22 PM
// Design Name: 
// Module Name: data_block32B
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module data_block32B(
    input clk,
    input cpu_wr,
    input mem_wr,
    input [3:0]mask,
    input [8:0]index,
    input [2:0]word_offset, 
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
    output [31:0]cpu_data_o,
    output [255:0]mem_data_o
    );
    
    // The late way hit feeds just one register per way. Commit the
    // saved transaction on the next edge, but expose its bytes now.
    // No reset input: start empty like the RAM, and let outstanding
    // writes drain even if the CPU resets.
    reg store_q = 1'b0;
    reg fill_q = 1'b0;
    reg [8:0] index_q;
    reg [2:0] offset_q;
    reg [3:0] mask_q;
    reg [31:0] store_data_q;
    reg [255:0] line_q;
    always @(posedge clk) begin
        store_q <= cpu_wr;
        fill_q <= mem_wr;
        index_q <= index;
        offset_q <= word_offset;
        mask_q <= mask;
        store_data_q <= cpu_data_i;
        line_q <= mem_data_i;
    end

    wire [31:0] word_o [0:7];
    genvar j, k;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            wire [3:0] byte_we = store_q ? ((offset_q == j) ? mask_q : 4'b0)
                                        : {4{fill_q}};
            wire [31:0] bank_data = store_q ? store_data_q : line_q[j*32 +: 32];
            wire [31:0] read_data;
            // SDPBRAMD already forwards the previous transaction when
            // its physical write and this read target the same index.
            SDPBRAMD #(.ADDR_WIDTH(9)) b (
                .clk(clk), .we(byte_we), .waddr(index_q), .din(bank_data),
                .raddr(index), .dout(read_data)
            );

            // The newest transaction always targets this read's index.
            // Forward only its enabled bytes, including on eviction reads.
            for (k = 0; k < 4; k = k + 1) begin : bypass
                assign word_o[j][k*8 +: 8] = byte_we[k] ? bank_data[k*8 +: 8]
                                                        : read_data[k*8 +: 8];
            end
        end
    endgenerate

    // read policy //
    assign cpu_data_o = word_o[word_offset];
    assign mem_data_o = {word_o[7],word_o[6],word_o[5],word_o[4],word_o[3],word_o[2],word_o[1],word_o[0]};
    
    
endmodule