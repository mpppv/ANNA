import random, sys
seed = int(sys.argv[1]); random.seed(seed)
T = 125
def sample(kind):
    n = {0: 1, 1: 125, 2: random.randint(2, 124), 3: random.randint(40, 110), 4: 0}[kind]
    ids = [101] + [random.randint(1000, 30521) for _ in range(T - 1)]
    if kind in (0, 2, 3):
        ids = ids[:n] + [0] * (T - n)
    mask = [1] * n + [0] * (T - n)
    if kind == 4:   # arbitrary (non-prefix) mask and no padding ids
        mask = [random.randint(0, 1) for _ in range(T)]
    if seed % 2 and kind == 1:   # extreme ids
        ids = [random.choice([0, 30521, 1, 102]) for _ in range(T)]
    return ids, mask
S = [sample(k) for k in range(5)]
def arr(name, ctype, rows, fmt):
    print('const %s %s[5][%d] = {' % (ctype, name, len(rows[0])))
    for r in rows: print('    {' + ', '.join(fmt(v) for v in r) + '},')
    print('};')
print('#ifndef PUBLIC_TESTBENCH_H\n#define PUBLIC_TESTBENCH_H\n#include <stdint.h>\n#define PUBLIC_TEST_COUNT 5')
arr('public_input_ids', 'int32_t', [s[0] for s in S], str)
arr('public_attention_mask', 'int32_t', [s[1] for s in S], str)
arr('public_golden_output', 'float', [[0.0, 0.0]] * 5, lambda v: '0.0f')
print('#endif')
