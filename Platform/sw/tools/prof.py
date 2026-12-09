# usage: prof.py main.elf hist [top] -- per-function instruction counts
import sys, subprocess, bisect, collections
elf, hist = sys.argv[1], sys.argv[2]
top = int(sys.argv[3]) if len(sys.argv) > 3 else 25
syms = []
for l in subprocess.run(['riscv64-unknown-elf-nm', '-C', '-n', elf], capture_output=True, text=True).stdout.splitlines():
    p = l.split(None, 2)
    if len(p) == 3 and p[1] in 'tTwW': syms.append((int(p[0], 16), p[2]))
addrs = [a for a, _ in syms]
c = collections.Counter(); tot = 0
for l in open(hist):
    a, n = l.split(); a = int(a, 16); n = int(n)
    i = bisect.bisect_right(addrs, a) - 1
    c[syms[i][1] if i >= 0 else '?'] += n; tot += n
print('total', tot)
for k, v in c.most_common(top): print('%6.2f%% %12d %s' % (100 * v / tot, v, k[:110]))
