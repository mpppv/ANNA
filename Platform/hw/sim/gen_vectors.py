#!/usr/bin/env python3
"""Random NPU command sequences with a bit-exact reference model.
  gen_vectors.py gen <dir> <seed>   write mem_init.hex, commands.txt, mem_expect.hex
  gen_vectors.py check <dir>        compare mem_out.hex with mem_expect.hex
"""
import random, struct, sys

BASE = 0x60000000
MEM_BYTES = 256 * 1024

def s32(v):
    v &= 0xffffffff
    return v - (1 << 32) if v & 0x80000000 else v
def s8(v):
    v &= 0xff
    return v - 256 if v & 0x80 else v

def mbqm(x, mult, shift):
    """TFLM MultiplyByQuantizedMultiplier (double rounding)."""
    left = shift if shift > 0 else 0
    right = -shift if shift < 0 else 0
    x = s32(x << left)
    if x == -(1 << 31) and mult == -(1 << 31):
        high = (1 << 31) - 1
    else:
        high = (x * mult + (1 << 30)) >> 31
    if right == 0:
        return high
    mask = (1 << right) - 1
    return (high >> right) + (1 if (high & mask) > (mask >> 1) + (1 if high < 0 else 0) else 0)

class Model:
    def __init__(self, rnd):
        self.mem = bytearray(rnd.getrandbits(8) for _ in range(MEM_BYTES))
        self.cmds = []
        self.a = self.b = self.c = self.bias = 0
        self.depth = self.stride = 0
        self.a_off = self.b_off = self.mult = self.shift = self.out_off = 0
        self.lo, self.hi = -128, 127
        self.count = self.mode = self.b_const_en = self.b_const = 0
        self.lut = [[0] * 256, [0] * 256]
        self.buf_b = [0] * 1024
    def byte(self, addr): return s8(self.mem[addr - BASE])
    def word(self, addr): return struct.unpack_from('<i', self.mem, addr - BASE)[0]
    def cmd(self, f7, rs1, rs2, expect=0):
        self.cmds.append((f7, rs1 & 0xffffffff, rs2 & 0xffffffff, expect))
    def requant(self, v):
        out = mbqm(s32(v), self.mult, self.shift) + self.out_off
        return max(self.lo, min(self.hi, out))
    # ---- commands ----
    def set_quant(self, a_off, b_off, mult, shift, out_off, lo, hi):
        self.a_off, self.b_off, self.mult, self.shift = a_off, b_off, mult, shift
        self.out_off, self.lo, self.hi = out_off, lo, hi
        self.cmd(3, ((b_off & 0xffff) << 16) | (a_off & 0xffff), mult)
        self.cmd(4, ((out_off & 0xffff) << 16) | (shift & 0xffff), ((hi & 0xffff) << 16) | (lo & 0xffff))
    def matrix(self, a, b, c, bias, depth, stride, rows, cols):
        self.cmd(0, a, b); self.cmd(1, c, bias); self.cmd(2, depth, stride); self.cmd(5, rows, cols)
        out = {}
        for m in range(rows):
            for n in range(cols):
                acc = sum((self.byte(a + m * depth + k) + self.a_off) * (self.byte(b + n * depth + k) + self.b_off)
                          for k in range(depth))
                if bias: acc += self.word(bias + 4 * n)
                out[c + m * stride + n] = self.requant(acc)
        for addr, v in out.items(): self.mem[addr - BASE] = v & 0xff
    def packed_matrix(self, a, b, c, bias, depth, stride, rows, cols, panel_out=False):
        """Tile from packed panels (A 4 KB, B 8 KB per chunk); mirrors the
        hardware: whole words of the last chunk. With panel_out, columns 64..127
        go to the next 4 KB panel."""
        self.cmd(0, a, b); self.cmd(1, c, bias)
        self.cmd(2, depth | (int(panel_out) << 16), stride); self.cmd(10, rows, cols)
        chunks = (depth + 63) // 64
        out = {}
        for m in range(rows):
            for n in range(cols):
                acc = 0
                for k in range(chunks):
                    nbytes = 64 if k + 1 < chunks else (depth - 64 * k + 3) // 4 * 4
                    acc += sum((self.byte(a + k * 4096 + m * 64 + t) + self.a_off) *
                               (self.byte(b + k * 8192 + n * 64 + t) + self.b_off) for t in range(nbytes))
                if bias: acc += self.word(bias + 4 * n)
                where = m * stride + n + (4096 - 64 if panel_out and n >= 64 else 0)
                out[c + where] = self.requant(acc)
        for addr, v in out.items(): self.mem[addr - BASE] = v & 0xff
    def copy(self, src, dst, rows, stride):
        self.cmd(0, src, dst); self.cmd(6, rows, stride)
        for r in range(rows):
            self.mem[dst - BASE + r * 64: dst - BASE + r * 64 + 64] = \
                bytes(self.mem[src - BASE + r * stride: src - BASE + r * stride + 64])
    def map_setup(self, count, mode, b_const=None):
        self.count, self.mode = count, mode
        self.b_const_en = b_const is not None
        self.b_const = b_const or 0
        self.cmd(7, ((self.b_const & 0xff) << 24) | (int(self.b_const_en) << 18) | (mode << 16) | count, 0)
    def map_load(self, ptr, target):
        self.cmd(8, ptr, target)
        if target < 2:
            self.lut[target] = [self.word(ptr + 4 * i) for i in range(256)]
        else:
            words = (self.count + 3) // 4
            self.buf_b[:words * 4] = [self.byte(ptr + i) for i in range(words * 4)]
    def map_run(self, src, dst):
        self.cmd(9, src, dst)
        out = []
        for i in range(self.count):
            a = self.byte(src + i)
            b = s8(self.b_const) if self.b_const_en else self.buf_b[i]
            if self.mode == 0:
                v = self.lut[0][a & 0xff] + self.lut[1][b & 0xff]
            elif self.mode == 1:
                v = (a + self.a_off) * (b + self.b_off)
            else:
                d = self.lut[0][a & 0xff] - self.lut[1][b & 0xff]
                v = d * d
            out.append(self.requant(v))
        for i, v in enumerate(out): self.mem[dst - BASE + i] = v & 0xff
        self.cmd(11, 0, 0, sum(out) & 0xffffffff)

def generate(directory, seed):
    rnd = random.Random(seed)
    m = Model(rnd)
    # Regions (all inside the 256 KB memory)
    def region(size, align=4):
        return BASE + rnd.randrange(0, (MEM_BYTES - size - 64) // align) * align
    def write_words(addr, values):
        for i, v in enumerate(values): struct.pack_into('<i', m.mem, addr - BASE + 4 * i, v)
    init_tables = []
    def rand_quant():
        mult = rnd.choice([1 << 30, (1 << 31) - 1, rnd.randrange(1 << 30, 1 << 31), rnd.randrange(1 << 30, 1 << 31)])
        return mult
    plan = []
    n_ops = 30
    # Tables must be in memory before the run; lay them out first.
    table_addrs = []
    for t in range(6):
        addr = BASE + 0x30000 + t * 0x400 + (0xc00 if t % 2 else 0)   # some straddle 4 KB
        table_addrs.append(addr)
    for t, addr in enumerate(table_addrs):
        if t < 4:    # ADD-style scaled inputs (about 2^28) or small values
            vals = [rnd.randrange(-(1 << 27), 1 << 27) for _ in range(256)]
        else:        # SQUARED_DIFFERENCE-style: |v| <= 32640
            vals = [rnd.randrange(-32640, 32641) for _ in range(256)]
        write_words(addr, vals)
    init = bytes(m.mem)

    data_lo, data_hi = 0x0, 0x2f000
    def data(size, align=4):
        return BASE + data_lo + rnd.randrange(0, (data_hi - data_lo - size) // align) * align
    # Legacy regression: a few matrix tiles and a copy.
    for _ in range(3):
        rows, cols = rnd.randint(1, 20), rnd.randint(1, 20)
        depth = rnd.choice([1, 7, 64, 65, 130])
        m.set_quant(rnd.randint(-128, 128), rnd.randint(-128, 128), rand_quant(), rnd.randint(-12, 2),
                    rnd.randint(-128, 127), -128, 127)
        a = data(rows * depth, 1); b = data(cols * depth, 1)
        stride = cols + rnd.randint(0, 9)
        c = BASE + 0x38000 + rnd.randrange(0, 0x1000)
        bias = data(cols * 4) if rnd.random() < 0.5 else 0
        m.matrix(a, b, c, bias, depth, stride, rows, cols)
    m.copy(data(64 * 3 + 200, 1), BASE + 0x3a000 + rnd.randrange(0, 64), 3, 100)
    for _ in range(4):                             # longer copies, 4 KB crossings
        rows, stride = rnd.randint(1, 70), rnd.choice([64, 64, 125, 512, rnd.randint(64, 600)])
        m.copy(data(rows * stride + 64, rnd.choice([1, 4])),
               BASE + 0x38000 + rnd.randrange(0, 0x1000), rows, stride)
    # Packed-panel tiles: operands are whatever random bytes sit at the panel
    # addresses (4 KB aligned or merely word aligned), one or several chunks.
    for case in range(8):
        rows = rnd.choice([1, 3, 17, 61, 64])
        cols = rnd.choice([1, 2, 30, 64, 65, 100, 125, 128, 128, rnd.randint(1, 128)])
        depth = rnd.choice([1, 5, 64, 65, 128, 190, 256])
        chunks = (depth + 63) // 64
        m.set_quant(rnd.randint(-128, 128), rnd.randint(-128, 128), rand_quant(), rnd.randint(-14, 0),
                    rnd.randint(-128, 127), -128, 127)
        if case % 2 == 0:
            a = BASE + rnd.randrange(0, 4) * 0x1000
            b = BASE + 0x10000 + rnd.randrange(0, 4) * 0x1000
        else:
            a = BASE + rnd.randrange(0, 0x3000 // 4) * 4
            b = BASE + 0x10000 + rnd.randrange(0, 0x3000 // 4) * 4
        stride = cols + rnd.randint(0, 9)
        c = BASE + 0x38000 + rnd.randrange(0, 0x1000)
        bias = data(cols * 4) if rnd.random() < 0.5 else 0
        panel_out = rnd.random() < 0.4
        if panel_out: stride = 64
        m.packed_matrix(a, b, c, bias, depth, stride, rows, cols, panel_out)
        # A legacy tile right after, to check the two loaders hand over cleanly.
        if case % 3 == 0:
            m.matrix(data(5 * 70, 1), data(6 * 70, 1), BASE + 0x39800, 0, 70, 6, 5, 6)
    m.cmd(2, 64, 256)
    m.cmd(5, 64, 65, 1)                            # too wide for an unpacked tile
    m.cmd(10, 64, 129, 1)                          # too wide for a packed one
    m.cmd(0, BASE + 1, BASE); m.cmd(10, 1, 1, 1)   # misaligned packed operand is rejected
    # Element-wise engine.
    counts = [1, 2, 3, 4, 5, 63, 64, 512, 1023, 1024, 500, 125, 1000, 7]
    for op in range(n_ops):
        mode = rnd.choice([0, 0, 1, 2])
        count = counts[op] if op < len(counts) else rnd.randint(1, 1024)
        if mode == 2:
            shift = rnd.randint(-22, -8)
            la, lb = table_addrs[4], table_addrs[5]
        else:
            shift = rnd.randint(-21, -12) if mode == 0 else rnd.randint(-14, 3)
            la, lb = rnd.sample(table_addrs[:4], 2)
        lo, hi = (-128, 127) if rnd.random() < 0.7 else (rnd.randint(-128, 0), rnd.randint(0, 127))
        m.set_quant(rnd.randint(-127, 128), rnd.randint(-127, 128), rand_quant(), shift,
                    rnd.randint(-128, 127), lo, hi)
        b_kind = rnd.choice(['const', 'block', 'block', 'held'])
        m.map_setup(count, mode, rnd.randint(-128, 127) if b_kind == 'const' else None)
        if mode != 1:
            m.map_load(la, 0); m.map_load(lb, 1)
        # Source near a 4 KB boundary now and then.
        def near_boundary(size):
            if rnd.random() < 0.4:
                page = rnd.randrange(1, 0x2e) * 0x1000
                return BASE + page - rnd.choice([4, 8, 64, 256, 1000]) // 4 * 4
            return data(size)
        if b_kind != 'const':
            m.map_load(near_boundary(1024), 2)
        runs = 3 if b_kind == 'held' else 1
        for _ in range(runs):
            dst = BASE + 0x3b000 + rnd.randrange(0, 0x4000 // 4) * 4
            m.map_run(near_boundary(1024), dst)
    # Rejected commands leave memory alone.
    m.cmd(9, BASE + 2, BASE, 1)
    m.cmd(8, BASE, 3, 1)

    with open(directory + '/mem_init.hex', 'w') as f:
        for i in range(0, MEM_BYTES, 4): f.write('%08x\n' % struct.unpack_from('<I', init, i)[0])
    with open(directory + '/mem_expect.hex', 'w') as f:
        for i in range(0, MEM_BYTES, 4): f.write('%08x\n' % struct.unpack_from('<I', m.mem, i)[0])
    with open(directory + '/commands.txt', 'w') as f:
        for c in m.cmds: f.write('%x %x %x %x\n' % c)
    print('generated %d commands' % len(m.cmds))

def check(directory):
    def load(name):
        return [l.strip() for l in open(directory + '/' + name) if l.strip() and not l.startswith('//')]
    out, exp = load('mem_out.hex'), load('mem_expect.hex')
    bad = [i for i in range(len(exp)) if out[i].lower() != exp[i].lower()]
    print('memory words differing: %d' % len(bad))
    for i in bad[:8]: print('  %08x: got %s expected %s' % (BASE + 4 * i, out[i], exp[i]))
    return 1 if bad else 0

if __name__ == '__main__':
    if sys.argv[1] == 'gen': generate(sys.argv[2], int(sys.argv[3]))
    else: sys.exit(check(sys.argv[2]))
