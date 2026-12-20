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
static uint8_t* shadow;         // 1 bit per byte: initialized (in the image or stored to)
static int track_uninit;        // RVEMU_UNINIT=1: report loads of never-written bytes
static uint32_t uninit_pcs[64], uninit_addrs[64], uninit_counts[64];
static int n_uninit_pcs;
static inline void mark(uint32_t a, uint32_t n) {
  if (!track_uninit) return;
  for (uint32_t i = 0; i < n; i++) { uint32_t o = a - BASE + i; shadow[o >> 3] |= 1u << (o & 7); }
}
static inline void check(uint32_t a, uint32_t n) {
  if (!track_uninit || a < BASE) return;
  for (uint32_t i = 0; i < n; i++) {
    uint32_t o = a - BASE + i;
    if (!(shadow[o >> 3] & (1u << (o & 7)))) {
      int k;
      for (k = 0; k < n_uninit_pcs; k++) if (uninit_pcs[k] == pc) { uninit_counts[k]++; return; }
      if (n_uninit_pcs < 64) { uninit_pcs[k] = pc; uninit_addrs[k] = a; uninit_counts[k] = 1; n_uninit_pcs++; }
      return;
    }
  }
}
static uint64_t icount;
static const char* input = "";
static uint32_t* hist;
static int idle_reads;
static const char* hist_path;
static uint64_t npu_macs, npu_tiles, npu_chunks, npu_cmds, npu_copy_rows, npu_rows_out;
static uint64_t n_load, n_store, n_mul, n_div, n_branch;
static uint64_t map_runs, map_bytes, map_loads, npu_packed_tiles;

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
// The platform's CPU does not handle misaligned accesses: report the first few.
static uint64_t n_misaligned;
static void misaligned(uint32_t addr) {
  if (n_misaligned++ < 5) {
    fflush(stdout);
    fprintf(stderr, "\n[emu] MISALIGNED access to %08x at pc=%08x\n", addr, pc);
  }
}
static void finish(void) {
  fflush(stdout);
  fprintf(stderr, "\n[emu] instructions=%llu load=%llu store=%llu mul=%llu div=%llu branch=%llu\n",
          (unsigned long long)icount, (unsigned long long)n_load, (unsigned long long)n_store,
          (unsigned long long)n_mul, (unsigned long long)n_div, (unsigned long long)n_branch);
  if (n_misaligned) fprintf(stderr, "[emu] MISALIGNED accesses: %llu\n", (unsigned long long)n_misaligned);
  fprintf(stderr, "[emu] npu cmds=%llu tiles=%llu chunks=%llu macs=%llu rows_out=%llu copy_rows=%llu\n",
          (unsigned long long)npu_cmds, (unsigned long long)npu_tiles, (unsigned long long)npu_chunks,
          (unsigned long long)npu_macs, (unsigned long long)npu_rows_out, (unsigned long long)npu_copy_rows);
  fprintf(stderr, "[emu] map loads=%llu runs=%llu bytes=%llu packed tiles=%llu\n", (unsigned long long)map_loads,
          (unsigned long long)map_runs, (unsigned long long)map_bytes, (unsigned long long)npu_packed_tiles);
  for (int k = 0; k < n_uninit_pcs; k++)
    fprintf(stderr, "[emu] UNINIT load pc=%08x first addr=%08x count=%u\n", uninit_pcs[k], uninit_addrs[k], uninit_counts[k]);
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
  uint32_t a, b, c, bias, depth, dst_stride, panel_out;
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
// Element-wise engine (hw/srcs/bert_map.v).
static struct {
  uint32_t count, mode, b_const_en;
  int8_t b_const;
  int32_t lut[2][256];
  int8_t buf_b[1024];
  int32_t sum;
} map;

static uint32_t npu_cmd(uint32_t f3, uint32_t f7, uint32_t rs1, uint32_t rs2) {
  npu_cmds++;
  if (f3 == 0) return rs1 + rs2 + f7;
  if (f3 != 6) return 1;
  switch (f7) {
    case 0: npu.a = rs1; npu.b = rs2; return 0;
    case 1: npu.c = rs1; npu.bias = rs2; return 0;
    case 2: npu.depth = rs1 & 0xffff; npu.panel_out = (rs1 >> 16) & 1; npu.dst_stride = rs2; return 0;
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
          mark(npu.c + i * npu.dst_stride + j, 1);
        }
      }
      return 0;
    }
    case 6: {
      uint32_t rows = rs1, stride = rs2;
      if (rows == 0 || rows > 65535) return 1;
      npu_copy_rows += rows;
      for (uint32_t r = 0; r < rows; r++) { memmove(P(npu.b + r * 64, 64), P(npu.a + r * stride, 64), 64); mark(npu.b + r * 64, 64); }
      return 0;
    }
    case 10: {
      // Matrix tile from packed panels: a/b point at [chunk][row][64 bytes],
      // 64 rows to a panel for a and 128 for b.
      uint32_t rows = rs1, cols = rs2, depth = npu.depth;
      if (rows < 1 || rows > 64 || cols < 1 || cols > 128 || depth == 0 ||
          npu.dst_stride < (npu.panel_out ? 64 : cols) || (npu.a & 3) || (npu.b & 3)) return 1;
      uint32_t chunks = (depth + 63) / 64;
      npu_tiles++; npu_chunks += chunks; npu_rows_out += rows; npu_packed_tiles++;
      npu_macs += (uint64_t)rows * cols * depth;
      for (uint32_t i = 0; i < rows; i++) {
        for (uint32_t j = 0; j < cols; j++) {
          uint32_t where = npu.c + i * npu.dst_stride + j + (npu.panel_out && j >= 64 ? 4096 - 64 : 0);
          int32_t acc = 0;
          for (uint32_t k = 0; k < chunks; k++) {
            // The array always consumes whole words of the last chunk.
            uint32_t bytes = k + 1 < chunks ? 64 : ((depth - 64 * k + 3) & ~3u);
            const int8_t* a = (const int8_t*)P(npu.a + k * 4096 + i * 64, 64);
            const int8_t* b = (const int8_t*)P(npu.b + k * 8192 + j * 64, 64);
            for (uint32_t t = 0; t < bytes; t++) acc += (a[t] + npu.a_off) * (b[t] + npu.b_off);
          }
          if (npu.bias) acc += (int32_t)ld32(npu.bias + 4 * j);
          int32_t v = mbqm(acc, npu.mult, npu.shift) + npu.out_off;
          if (v < npu.min) v = npu.min;
          if (v > npu.max) v = npu.max;
          *P(where, 1) = (uint8_t)v;
          mark(where, 1);
        }
      }
      return 0;
    }
    case 7:
      map.count = rs1 & 0x7ff; map.mode = (rs1 >> 16) & 3; map.b_const_en = (rs1 >> 18) & 1;
      map.b_const = (int8_t)(rs1 >> 24);
      return 0;
    case 8: {
      if (map.count == 0 || map.count > 1024 || (rs1 & 3) || rs2 >= 3) return 1;
      map_loads++;
      if (rs2 < 2) for (int i = 0; i < 256; i++) map.lut[rs2][i] = (int32_t)ld32(rs1 + 4 * i);
      else memcpy(map.buf_b, P(rs1, (map.count + 3) & ~3u), (map.count + 3) & ~3u);
      return 0;
    }
    case 9: {
      if (map.count == 0 || map.count > 1024 || (rs1 & 3) || (rs2 & 3)) return 1;
      map_runs++; map_bytes += map.count;
      int8_t out[1024];
      const int8_t* a = (const int8_t*)P(rs1, map.count);
      for (uint32_t i = 0; i < map.count; i++) {
        int8_t b = map.b_const_en ? map.b_const : map.buf_b[i];
        int32_t v;
        if (map.mode == 0) v = (int32_t)((uint32_t)map.lut[0][(uint8_t)a[i]] + (uint32_t)map.lut[1][(uint8_t)b]);
        else if (map.mode == 1) v = (a[i] + npu.a_off) * (b + npu.b_off);
        else {
          int32_t d = sext((uint32_t)(map.lut[0][(uint8_t)a[i]] - map.lut[1][(uint8_t)b]) & 0x3ffff, 18);
          v = (int32_t)((uint32_t)d * (uint32_t)d);
        }
        v = mbqm(v, npu.mult, npu.shift) + npu.out_off;
        if (v < npu.min) v = npu.min;
        if (v > npu.max) v = npu.max;
        out[i] = (int8_t)v;
      }
      memcpy(P(rs2, map.count), out, map.count);
      mark(rs2, map.count);
      map.sum = 0;
      for (uint32_t i = 0; i < map.count; i++) map.sum += out[i];
      return 0;
    }
    case 11: return (uint32_t)map.sum;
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
  // Real DDR is not zero at power-up: fill everything the image does not cover
  // with a pattern so that code relying on uncleared memory misbehaves here too.
  for (size_t i = (n + 3) & ~(size_t)3; i < MEMSZ; i += 4) {
    uint32_t junk = getenv("RVEMU_JUNK") ? (uint32_t)strtoul(getenv("RVEMU_JUNK"), 0, 0)
                                         : 0xa5c3f00du ^ (uint32_t)(i * 2654435761u);
    memcpy(mem + i, &junk, 4);
  }
  fprintf(stderr, "[emu] loaded %zu bytes\n", n);
  track_uninit = getenv("RVEMU_UNINIT") != 0;
  if (track_uninit) {
    shadow = calloc(MEMSZ / 8, 1);
    for (size_t i = 0; i < n; i++) shadow[i >> 3] |= 1u << (i & 7);
  }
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
          case 0: check(ad, 1); r = ad < BASE ? mmio_read(ad) : (uint32_t)(int32_t)(int8_t)*P(ad, 1); break;
          case 4: check(ad, 1); r = ad < BASE ? mmio_read(ad) : *P(ad, 1); break;
          case 1: { int16_t v; check(ad, 2); if (ad & 1) misaligned(ad); memcpy(&v, P(ad, 2), 2); r = (uint32_t)(int32_t)v; break; }
          case 5: { uint16_t v; check(ad, 2); if (ad & 1) misaligned(ad); memcpy(&v, P(ad, 2), 2); r = v; break; }
          case 2: check(ad, 4); if (ad & 3) misaligned(ad); r = ld32(ad); break;
          default: die("bad load");
        }
        break; }
      case 0x23: {
        uint32_t ad = a + (((int32_t)(in & 0xfe000000) >> 20) | ((in >> 7) & 31));
        n_store++;
        switch (f3) {
          case 0: if (ad < BASE) mmio_write(ad, b); else { *P(ad, 1) = (uint8_t)b; mark(ad, 1); } break;
          case 1: { uint16_t v = (uint16_t)b; if (ad & 1) misaligned(ad); memcpy(P(ad, 2), &v, 2); mark(ad, 2); break; }
          case 2: if (ad & 3) misaligned(ad); st32(ad, b); if (ad >= BASE) mark(ad, 4); break;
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
