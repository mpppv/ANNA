// Minimal RV32IM instruction-level emulator for the ANNA platform firmware.
//  - DDR at 0x60000000 (256MB), UART-lite at 0x40005000
//  - mcycle/mcycleh return the retired-instruction count (NOT real cycles)
//  - CUSTOM-0 (opcode 0x0B) runs a behavioural model of the BERT NPU
//  - optional per-PC histogram for profiling (see prof.py)
// usage: rvemu main.bin [uart-input] [hist-out]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define BASE 0x60000000u
#define MEMSZ 0x10000000u
#define TEXT_WORDS 0x80000u
static uint8_t* mem;
static uint32_t x[32], pc;
static uint64_t icount;
static const char* input = "";
static uint32_t* hist;
static int idle_reads;
static const char* hist_path;
static uint64_t npu_macs, npu_tiles, npu_chunks, npu_cmds, npu_copy_rows, npu_rows_out;
static uint64_t n_load, n_store, n_mul, n_div, n_branch;

static void die(const char* m) {
  fflush(stdout);
  fprintf(stderr, "\n[emu] %s at pc=%08x icount=%llu\n", m, pc, (unsigned long long)icount);
  exit(2);
}
static inline uint8_t* P(uint32_t a, uint32_t n) {
  uint32_t o = a - BASE;
  if (o > MEMSZ - n) { fprintf(stderr, "[emu] bad addr %08x\n", a); die("mem fault"); }
  return mem + o;
}
static void finish(void) {
  fflush(stdout);
  fprintf(stderr, "\n[emu] instructions=%llu load=%llu store=%llu mul=%llu div=%llu branch=%llu\n",
          (unsigned long long)icount, (unsigned long long)n_load, (unsigned long long)n_store,
          (unsigned long long)n_mul, (unsigned long long)n_div, (unsigned long long)n_branch);
  fprintf(stderr, "[emu] npu cmds=%llu tiles=%llu chunks=%llu macs=%llu rows_out=%llu copy_rows=%llu\n",
          (unsigned long long)npu_cmds, (unsigned long long)npu_tiles, (unsigned long long)npu_chunks,
          (unsigned long long)npu_macs, (unsigned long long)npu_rows_out, (unsigned long long)npu_copy_rows);
  if (hist_path) {
    FILE* f = fopen(hist_path, "w");
    for (uint32_t i = 0; i < TEXT_WORDS; i++)
      if (hist[i]) fprintf(f, "%08x %u\n", BASE + i * 4, hist[i]);
    fclose(f);
  }
  exit(0);
}
static uint32_t mmio_read(uint32_t a) {
  if (a == 0x40005000u) return *input ? (uint8_t)*input++ : 0;
  if (a == 0x40005008u) {
    if (*input) return 1;
    if (++idle_reads > 200000) finish();  // waiting for input that will never come
    return 0;
  }
  return 0;
}
static void mmio_write(uint32_t a, uint32_t v) {
  if (a == 0x40005004u) { putchar(v & 0xff); idle_reads = 0; }
}
static inline uint32_t ld32(uint32_t a) {
  if (a < BASE) return mmio_read(a);
  uint32_t v; memcpy(&v, P(a, 4), 4); return v;
}
static inline void st32(uint32_t a, uint32_t v) {
  if (a < BASE) { mmio_write(a, v); return; }
  memcpy(P(a, 4), &v, 4);
}

// ---------------- NPU behavioural model (mirrors hw/srcs/NPU.v) ----------------
static struct {
  uint32_t a, b, c, bias, depth, dst_stride;
  int32_t a_off, b_off, mult, shift, out_off, min, max;
} npu;
static int32_t sext(uint32_t v, int bits) { return (int32_t)(v << (32 - bits)) >> (32 - bits); }
static int32_t mbqm(int32_t v, int32_t mult, int shift) {
  int left = shift > 0 ? shift : 0, right = shift > 0 ? 0 : -shift;
  int32_t s = (int32_t)((uint32_t)v << left), hi;
  if (s == INT32_MIN && mult == INT32_MIN) hi = INT32_MAX;
  else {
    int64_t p = (int64_t)s * mult;
    int64_t nudge = p >= 0 ? (1 << 30) : (1 - (1 << 30));
    hi = (int32_t)((p + nudge) / (1ll << 31));
  }
  if (right == 0) return hi;
  int32_t mask = (int32_t)((1u << right) - 1);
  return (hi >> right) + ((hi & mask) > (mask >> 1) + (hi < 0 ? 1 : 0) ? 1 : 0);
}
static uint32_t npu_cmd(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2) {
  npu_cmds++;
  if (f3 == 0) return rs1 + rs2 + f7;
  if (f3 != 6) return 1;
  switch (f7) {
    case 0: npu.a = rs1; npu.b = rs2; return 0;
    case 1: npu.c = rs1; npu.bias = rs2; return 0;
    case 2: npu.depth = rs1 & 0xffff; npu.dst_stride = rs2; return 0;
    case 3: npu.a_off = sext(rs1 & 0x1ff, 9); npu.b_off = sext((rs1 >> 16) & 0x1ff, 9);
            npu.mult = (int32_t)rs2; return 0;
    case 4: npu.shift = sext(rs1 & 0xff, 8); npu.out_off = sext((rs1 >> 16) & 0x1ff, 9);
            npu.min = sext(rs2 & 0xff, 8); npu.max = sext((rs2 >> 16) & 0xff, 8); return 0;
    case 5: {
      uint32_t rows = rs1, cols = rs2, depth = npu.depth;
      if (rows < 1 || rows > 64 || cols < 1 || cols > 64 || depth == 0 || npu.dst_stride < cols) return 1;
      npu_tiles++; npu_chunks += (depth + 63) / 64; npu_rows_out += rows;
      npu_macs += (uint64_t)rows * cols * depth;
      for (uint32_t i = 0; i < rows; i++) {
        const int8_t* a = (const int8_t*)P(npu.a + i * depth, depth);
        uint8_t* out = P(npu.c + i * npu.dst_stride, cols);
        for (uint32_t j = 0; j < cols; j++) {
          const int8_t* b = (const int8_t*)P(npu.b + j * depth, depth);
          int32_t acc = 0;
          for (uint32_t k = 0; k < depth; k++) acc += (a[k] + npu.a_off) * (b[k] + npu.b_off);
          if (npu.bias) acc += (int32_t)ld32(npu.bias + 4 * j);
          int32_t v = mbqm(acc, npu.mult, npu.shift) + npu.out_off;
          if (v < npu.min) v = npu.min;
          if (v > npu.max) v = npu.max;
          out[j] = (uint8_t)v;
        }
      }
      return 0;
    }
    case 6: {
      uint32_t rows = rs1, stride = rs2;
      if (rows == 0 || rows > 65535) return 1;
      npu_copy_rows += rows;
      for (uint32_t r = 0; r < rows; r++) memmove(P(npu.b + r * 64, 64), P(npu.a + r * stride, 64), 64);
      return 0;
    }
    default: return 1;
  }
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: rvemu main.bin [uart-input] [hist-out]\n"); return 1; }
  if (argc > 2) input = argv[2];
  if (argc > 3) hist_path = argv[3];
  mem = mmap(0, MEMSZ, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  hist = calloc(TEXT_WORDS, 4);
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror("open"); return 1; }
  size_t n = fread(mem, 1, MEMSZ, f);
  fclose(f);
  fprintf(stderr, "[emu] loaded %zu bytes\n", n);
  pc = BASE;
  for (;;) {
    uint32_t off = pc - BASE;
    if (off >= MEMSZ - 4) die("pc out of range");
    uint32_t in; memcpy(&in, mem + off, 4);
    if ((off >> 2) < TEXT_WORDS && hist[off >> 2] != UINT32_MAX) hist[off >> 2]++;
    icount++;
    uint32_t op = in & 0x7f, rd = (in >> 7) & 31, f3 = (in >> 12) & 7, rs1 = (in >> 15) & 31,
             rs2 = (in >> 20) & 31, f7 = in >> 25;
    uint32_t a = x[rs1], b = x[rs2], npc = pc + 4, r = 0;
    int wr = 1;
    switch (op) {
      case 0x37: r = in & 0xfffff000; break;
      case 0x17: r = pc + (in & 0xfffff000); break;
      case 0x6f: {
        int32_t imm = ((int32_t)(in & 0x80000000) >> 11) | (in & 0xff000) | ((in >> 9) & 0x800) | ((in >> 20) & 0x7fe);
        r = npc; npc = pc + imm; break; }
      case 0x67: r = npc; npc = (a + ((int32_t)in >> 20)) & ~1u; break;
      case 0x63: {
        int32_t imm = ((int32_t)(in & 0x80000000) >> 19) | ((in << 4) & 0x800) | ((in >> 20) & 0x7e0) | ((in >> 7) & 0x1e);
        int t = 0;
        n_branch++;
        switch (f3) {
          case 0: t = a == b; break; case 1: t = a != b; break;
          case 4: t = (int32_t)a < (int32_t)b; break; case 5: t = (int32_t)a >= (int32_t)b; break;
          case 6: t = a < b; break; case 7: t = a >= b; break; default: die("bad branch");
        }
        if (t) npc = pc + imm;
        wr = 0; break; }
      case 0x03: {
        uint32_t ad = a + ((int32_t)in >> 20);
        n_load++;
        switch (f3) {
          case 0: r = ad < BASE ? mmio_read(ad) : (uint32_t)(int32_t)(int8_t)*P(ad, 1); break;
          case 4: r = ad < BASE ? mmio_read(ad) : *P(ad, 1); break;
          case 1: { int16_t v; memcpy(&v, P(ad, 2), 2); r = (uint32_t)(int32_t)v; break; }
          case 5: { uint16_t v; memcpy(&v, P(ad, 2), 2); r = v; break; }
          case 2: r = ld32(ad); break;
          default: die("bad load");
        }
        break; }
      case 0x23: {
        uint32_t ad = a + (((int32_t)(in & 0xfe000000) >> 20) | ((in >> 7) & 31));
        n_store++;
        switch (f3) {
          case 0: if (ad < BASE) mmio_write(ad, b); else *P(ad, 1) = (uint8_t)b; break;
          case 1: { uint16_t v = (uint16_t)b; memcpy(P(ad, 2), &v, 2); break; }
          case 2: st32(ad, b); break;
          default: die("bad store");
        }
        wr = 0; break; }
      case 0x13: {
        int32_t imm = (int32_t)in >> 20; uint32_t sh = rs2;
        switch (f3) {
          case 0: r = a + imm; break; case 2: r = (int32_t)a < imm; break; case 3: r = a < (uint32_t)imm; break;
          case 4: r = a ^ imm; break; case 6: r = a | imm; break; case 7: r = a & imm; break;
          case 1: r = a << sh; break;
          case 5: r = (in >> 30) & 1 ? (uint32_t)((int32_t)a >> sh) : a >> sh; break;
        }
        break; }
      case 0x33:
        if (f7 == 1) {
          switch (f3) {
            case 0: r = a * b; n_mul++; break;
            case 1: r = (uint32_t)(((int64_t)(int32_t)a * (int64_t)(int32_t)b) >> 32); n_mul++; break;
            case 2: r = (uint32_t)(((int64_t)(int32_t)a * (uint64_t)b) >> 32); n_mul++; break;
            case 3: r = (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32); n_mul++; break;
            case 4: n_div++; r = b == 0 ? ~0u : ((int32_t)a == INT32_MIN && (int32_t)b == -1) ? a : (uint32_t)((int32_t)a / (int32_t)b); break;
            case 5: n_div++; r = b == 0 ? ~0u : a / b; break;
            case 6: n_div++; r = b == 0 ? a : ((int32_t)a == INT32_MIN && (int32_t)b == -1) ? 0 : (uint32_t)((int32_t)a % (int32_t)b); break;
            case 7: n_div++; r = b == 0 ? a : a % b; break;
          }
        } else {
          switch (f3) {
            case 0: r = f7 ? a - b : a + b; break; case 1: r = a << (b & 31); break;
            case 2: r = (int32_t)a < (int32_t)b; break; case 3: r = a < b; break;
            case 4: r = a ^ b; break; case 5: r = f7 ? (uint32_t)((int32_t)a >> (b & 31)) : a >> (b & 31); break;
            case 6: r = a | b; break; case 7: r = a & b; break;
          }
        }
        break;
      case 0x0f: wr = 0; break;  // fence / fence.i / cbo.*
      case 0x0b: r = npu_cmd(f3, f7, a, b); break;
      case 0x73: {
        uint32_t csr = in >> 20;
        if (f3 == 0) { if (csr <= 1) die("ebreak/ecall"); wr = 0; break; }
        if (csr == 0xB00 || csr == 0xC00) r = (uint32_t)icount;
        else if (csr == 0xB80 || csr == 0xC80) r = (uint32_t)(icount >> 32);
        break; }
      default:
        fprintf(stderr, "[emu] insn %08x\n", in);
        die("illegal instruction");
    }
    if (wr && rd) x[rd] = r;
    pc = npc;
  }
}
