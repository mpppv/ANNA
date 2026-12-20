`timescale 1ns / 1ps
// Drives NPU.v with a command list against an AXI memory model with random
// latency, then dumps the memory for comparison with gen_vectors.py's result.
module tb_npu;
  parameter MEM_WORDS = 65536;           // 256 KB at 0x60000000
  integer MAX_LATENCY = 6;
  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  reg [31:0] rs1, rs2, funct7;
  reg [3:0] funct3;
  reg start;
  wire [31:0] npu_out;
  wire done;
  wire [31:0] awaddr, wdata, araddr;
  wire [7:0] awlen, arlen;
  wire [3:0] wstrb;
  wire awvalid, wvalid, wlast, bready, arvalid, rready;
  reg awready, wready, bvalid, arready, rvalid, rlast;
  reg [31:0] rdata;

  NPU dut (
    .clk(clk), .rst_n(rst_n), .rs1_i(rs1), .rs2_i(rs2), .NPU_out(npu_out),
    .NPU_start(start), .NPU_done(done), .funct3_i(funct3), .funct7_i(funct7),
    .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen), .M_AXI_AWVALID(awvalid),
    .M_AXI_AWREADY(awready), .M_AXI_WDATA(wdata), .M_AXI_WSTRB(wstrb),
    .M_AXI_WLAST(wlast), .M_AXI_WVALID(wvalid), .M_AXI_WREADY(wready),
    .M_AXI_BRESP(2'b00), .M_AXI_BVALID(bvalid), .M_AXI_BREADY(bready),
    .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARVALID(arvalid),
    .M_AXI_ARREADY(arready), .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata),
    .M_AXI_RRESP(2'b00), .M_AXI_RLAST(rlast), .M_AXI_RVALID(rvalid),
    .M_AXI_RREADY(rready)
  );

  reg [31:0] mem [0:MEM_WORDS-1];
  integer errors = 0;
  integer seed = 1;
  integer bursts_r = 0, bursts_w = 0, beats_r = 0, beats_w = 0;

  function [31:0] index(input [31:0] addr);
    index = (addr - 32'h6000_0000) >> 2;
  endfunction
  task check_burst(input [31:0] addr, input [7:0] len);
    begin
      if (addr[1:0] != 0) begin $display("ERROR unaligned burst %h", addr); errors = errors + 1; end
      if (addr[31:12] != ((addr + {22'd0, len, 2'b00}) >> 12)) begin
        $display("ERROR burst crosses 4K: %h len %0d", addr, len); errors = errors + 1;
      end
      if (index(addr) + len >= MEM_WORDS) begin $display("ERROR burst outside memory %h", addr); errors = errors + 1; end
    end
  endtask

  // ---- read channel ----
  reg [31:0] r_addr; reg [8:0] r_left; integer r_wait;
  initial begin arready = 0; rvalid = 0; rlast = 0; rdata = 0; r_left = 0; r_wait = 0; end
  always @(posedge clk) begin
    arready <= 0;
    if (r_left == 0 && !rvalid) begin
      if (arvalid && !arready && ($random(seed) & 1)) begin
        arready <= 1;
        r_addr <= araddr; r_left <= arlen + 9'd1;
        r_wait <= $unsigned($random(seed)) % (MAX_LATENCY + 1);
        check_burst(araddr, arlen);
        bursts_r = bursts_r + 1;
      end
    end else begin
      if (rvalid && rready) begin
        rvalid <= 0; rlast <= 0; beats_r = beats_r + 1;
      end
      if ((!rvalid || rready) && r_left != 0) begin
        if (r_wait != 0) r_wait <= r_wait - 1;
        else if (($unsigned($random(seed)) % 8) != 0) begin
          rvalid <= 1; rdata <= mem[index(r_addr)]; rlast <= r_left == 1;
          r_addr <= r_addr + 4; r_left <= r_left - 1;
        end
      end
    end
  end

  // ---- write channel: up to four bursts may be waiting for their response ----
  reg [31:0] w_addr; reg [8:0] w_left; reg w_active;
  integer lane, b_waiting, b_delay, max_waiting;
  initial begin
    awready = 0; wready = 0; bvalid = 0; w_active = 0; w_left = 0;
    b_waiting = 0; b_delay = 0; max_waiting = 0;
  end
  always @(posedge clk) begin
    awready <= 0;
    wready <= 0;
    if (wvalid && wready && !w_active) begin $display("ERROR W data without an accepted AW"); errors = errors + 1; end
    if (!w_active) begin
      if (awvalid && !awready && b_waiting < 4 && ($random(seed) & 1)) begin
        awready <= 1; w_active <= 1; w_addr <= awaddr; w_left <= awlen + 9'd1;
        check_burst(awaddr, awlen);
        bursts_w = bursts_w + 1;
      end
    end else begin
      if (w_left != 0 && !wready && ($unsigned($random(seed)) % 4) != 0) wready <= 1;
      if (wvalid && wready) begin
        for (lane = 0; lane < 4; lane = lane + 1)
          if (wstrb[lane]) mem[index(w_addr)][lane*8 +: 8] <= wdata[lane*8 +: 8];
        if (wlast != (w_left == 1)) begin $display("ERROR wlast mismatch"); errors = errors + 1; end
        w_addr <= w_addr + 4; w_left <= w_left - 1; beats_w = beats_w + 1;
        wready <= 0;
        if (w_left == 1) begin
          w_active <= 0;
          if (b_waiting == 0) b_delay = $unsigned($random(seed)) % (MAX_LATENCY + 1);
          b_waiting = b_waiting + 1;
          if (b_waiting > max_waiting) max_waiting = b_waiting;
        end
      end
    end
    // Responses in order, each after a random delay.
    if (bvalid && bready) begin
      bvalid <= 0;
      b_waiting = b_waiting - 1;
      b_delay = $unsigned($random(seed)) % (MAX_LATENCY + 1);
    end else if (!bvalid && b_waiting != 0) begin
      if (b_delay != 0) b_delay = b_delay - 1;
      else bvalid <= 1;
    end
  end
  // The NPU must not report completion while writes are still under way.
  always @(posedge clk) if (done && (b_waiting != 0 || w_active)) begin
    $display("ERROR done with %0d writes outstanding", b_waiting); errors = errors + 1;
  end

  // ---- command driver ----
  integer fd, code, n_cmds, timeout;
  reg [31:0] c_f7, c_rs1, c_rs2, c_expect;
  reg [1023:0] dir;
  initial begin
    if (!$value$plusargs("dir=%s", dir)) dir = ".";
    if (!$value$plusargs("seed=%d", seed)) seed = 1;
    if (!$value$plusargs("latency=%d", MAX_LATENCY)) MAX_LATENCY = 6;
    $readmemh({dir, "/mem_init.hex"}, mem);
    start = 0; rs1 = 0; rs2 = 0; funct3 = 0; funct7 = 0;
    repeat (4) @(posedge clk);
    rst_n = 1;
    repeat (2) @(posedge clk);
    fd = $fopen({dir, "/commands.txt"}, "r");
    n_cmds = 0;
    while (!$feof(fd)) begin
      code = $fscanf(fd, "%h %h %h %h\n", c_f7, c_rs1, c_rs2, c_expect);
      if (code == 4) begin
        @(negedge clk);
        funct3 = 6; funct7 = c_f7; rs1 = c_rs1; rs2 = c_rs2; start = 1;
        @(negedge clk);
        start = 0;
        timeout = 0;
        while (!done && timeout < 2000000) begin @(posedge clk); timeout = timeout + 1; end
        if (!done) begin $display("ERROR timeout on command %0d (f7=%0d)", n_cmds, c_f7); errors = errors + 1; $finish; end
        @(negedge clk);
        if (npu_out !== c_expect) begin
          $display("ERROR command %0d (f7=%0d): status %0d, expected %0d", n_cmds, c_f7, npu_out, c_expect);
          errors = errors + 1;
        end
        n_cmds = n_cmds + 1;
      end
    end
    $fclose(fd);
    repeat (4) @(posedge clk);
    $writememh({dir, "/mem_out.hex"}, mem);
    $display("DONE commands=%0d errors=%0d maxwait=%0d read bursts=%0d beats=%0d write bursts=%0d beats=%0d time=%0t",
             n_cmds, errors, max_waiting, bursts_r, beats_r, bursts_w, beats_w, $time);
    $finish;
  end
endmodule
