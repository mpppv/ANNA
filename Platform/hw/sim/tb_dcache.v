`timescale 1ns / 1ps
// Unit test of dcache_pro.v: random loads, stores, cbo.flush and fence.i from
// the CPU side against a reference memory. Right after a fence.i the "DMA"
// rewrites random lines of memory behind the cache, as the NPU does, and the
// CPU must see the new data. Addresses are dense in a few tags per set, so
// that hits, evictions and dirty lines are all frequent.
module tb_dcache;
  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;
  reg [31:0] addr = 0, wdata = 0;
  reg [3:0] mask = 0;
  reg wr = 0, rd = 0, flush = 0, clean_all = 0;
  wire [31:0] rdata, mem_addr;
  wire rdy, vld, clean_done, hit, rm_vld, wm_vld;
  wire [1:0] exc;
  wire [255:0] wm_data;
  reg rm_rdy = 0, rm_success = 0, rm_complete = 0, wm_rdy = 0, wm_success = 0, wm_complete = 0;
  reg [255:0] rm_data = 0;
  dcache_pro dut (
    .clk(clk), .rst_n(rst_n), .cpu_daddr_i(addr), .cpu_data_i(wdata), .mask_i(mask),
    .cpu_req_wr(wr), .cpu_req_rd(rd), .cpu_data_o(rdata), .dcache_rdy_o(rdy),
    .dcache_data_vld_o(vld), .d_exception(exc), .hit_o(hit),
    .invalidate_i(1'b0), .flush_i(flush), .writeback_i(1'b0), .clean_all_i(clean_all),
    .clean_done_o(clean_done), .mem_addr(mem_addr), .rm_rdy(rm_rdy), .rm_data(rm_data),
    .rm_success(rm_success), .rm_complete(rm_complete), .rm_vld(rm_vld), .wm_rdy(wm_rdy),
    .wm_data(wm_data), .wm_vld(wm_vld), .wm_success(wm_success), .wm_complete(wm_complete));

  localparam Lines = 4096;                  // 128 KB: four tags for each set
  reg [255:0] memory [0:Lines-1];
  reg [255:0] expected [0:Lines-1];         // what the CPU must observe
  integer seed, i, k, n, errors = 0, loads = 0, stores = 0, fences = 0, dma = 0;
  integer fence_cycles = 0, t0, line, word, steps;
  reg [255:0] v;
  reg [255:0] wm_hold; reg [31:0] a_hold;

  // Memory: accepts a request, answers a few cycles later.
  initial forever begin
    @(negedge clk);
    if (rm_vld) begin
      a_hold = mem_addr; rm_rdy = 1; @(negedge clk); rm_rdy = 0;
      repeat ($unsigned($random(seed)) % 4) @(negedge clk);
      rm_data = memory[a_hold[31:5] % Lines]; rm_complete = 1; rm_success = 1;
      @(negedge clk); rm_complete = 0; rm_success = 0; rm_data = {8{32'hdeadbeef}};
    end else if (wm_vld) begin
      a_hold = mem_addr; wm_hold = wm_data; wm_rdy = 1; @(negedge clk); wm_rdy = 0;
      repeat ($unsigned($random(seed)) % 4) @(negedge clk);
      memory[a_hold[31:5] % Lines] = wm_hold; wm_complete = 1; wm_success = 1;
      @(negedge clk); wm_complete = 0; wm_success = 0;
    end
  end

  task wait_ready; begin n = 0; while (!rdy && n < 5000) begin @(negedge clk); n = n + 1; end end endtask
  task access(input is_write, input is_flush);
    begin
      wait_ready;
      wr = is_write; rd = !is_write && !is_flush; flush = is_flush;
      @(negedge clk); n = 0;
      // The request is latched when it leaves idle; the address stays put.
      if (!vld) begin wr = 0; rd = 0; flush = 0; end
      while (!vld && n < 5000) begin @(negedge clk); n = n + 1; end
      if (!vld) begin $display("ERROR access timed out"); errors = errors + 1; end
      wr = 0; rd = 0; flush = 0;
    end
  endtask
  task pick; begin
    // Mostly a small working set, sometimes anywhere.
    line = ($random(seed) & 3) ? ($unsigned($random(seed)) % 48) * 64 + ($unsigned($random(seed)) % 8)
                               : $unsigned($random(seed));
    line = $unsigned(line) % Lines; word = $unsigned($random(seed)) % 8;
    addr = 32'h6000_0000 + line * 32 + word * 4;
  end endtask

  initial begin
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("steps=%d", steps)) steps = 60000;
    for (i = 0; i < Lines; i = i + 1) begin
      for (k = 0; k < 8; k = k + 1) v[k*32 +: 32] = $random(seed);
      memory[i] = v; expected[i] = v;
    end
    repeat (3) @(negedge clk); rst_n = 1; repeat (2) @(negedge clk);
    for (i = 0; i < steps; i = i + 1) begin
      case ($unsigned($random(seed)) % 400)
        0: begin
          wait_ready; clean_all = 1; t0 = $time; n = 0;
          while (!clean_done && n < 50000) begin @(negedge clk); n = n + 1; end
          clean_all = 0; fences = fences + 1; fence_cycles = fence_cycles + ($time - t0) / 10;
          @(negedge clk);
          for (k = 0; k < Lines; k = k + 1) if (memory[k] !== expected[k]) begin
            if (errors < 5) $display("ERROR line %0d not written back by fence.i", k);
            errors = errors + 1;
          end
          if (!$test$plusargs("nodma")) repeat ($unsigned($random(seed)) % 200) begin
            pick;
            for (k = 0; k < 8; k = k + 1) v[k*32 +: 32] = $random(seed);
            memory[line] = v; expected[line] = v; dma = dma + 1;
          end
        end
        1, 2, 3: begin pick; access(0, 1); end
        default: begin
          pick;
          if ($random(seed) & 1) begin
            wdata = $random(seed); mask = $random(seed); access(1, 0); stores = stores + 1;
            for (k = 0; k < 4; k = k + 1) if (mask[k]) expected[line][word*32 + k*8 +: 8] = wdata[k*8 +: 8];
          end else begin
            access(0, 0); loads = loads + 1;
            if (rdata !== expected[line][word*32 +: 32]) begin
              if (errors < 5) $display("ERROR load %h: got %h expected %h", addr, rdata, expected[line][word*32 +: 32]);
              errors = errors + 1;
            end
          end
        end
      endcase
    end
    $display("DONE errors=%0d loads=%0d stores=%0d fences=%0d dma lines=%0d cycles per fence=%0d",
             errors, loads, stores, fences, dma, fences ? fence_cycles / fences : 0);
    $finish;
  end
endmodule
