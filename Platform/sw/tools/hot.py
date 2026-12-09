# usage: hot.py main.elf hist <symbol-substring> [min-count] -- annotated hot instructions
import subprocess, sys
elf, hist, key = sys.argv[1], sys.argv[2], sys.argv[3]
thresh = int(sys.argv[4]) if len(sys.argv) > 4 else 1000000
h = {}
for l in open(hist):
    a, n = l.split(); h[int(a, 16)] = int(n)
syms = []
for l in subprocess.run(['riscv64-unknown-elf-nm', '-C', '-n', elf], capture_output=True, text=True).stdout.splitlines():
    p = l.split(None, 2)
    if len(p) == 3 and p[1] in 'tTwW': syms.append((int(p[0], 16), p[2]))
for i, (a, nm) in enumerate(syms):
    if key in nm:
        end = syms[i + 1][0]
        out = subprocess.run(['riscv64-unknown-elf-objdump', '-d', '--no-show-raw-insn', '--start-address=%d' % a,
                              '--stop-address=%d' % end, elf], capture_output=True, text=True).stdout
        print('==', nm[:100])
        for l in out.splitlines():
            try: ad = int(l.split(':')[0], 16)
            except ValueError: continue
            c = h.get(ad, 0)
            if c >= thresh: print('%10d %s' % (c, l.strip()[:70]))
        break
