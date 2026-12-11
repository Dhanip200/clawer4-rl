"""Which kinds of ground change when the terrain seed changes? (held-out test, step 1a)"""
import sys
sys.path.insert(0, "rl")          # so Python can find terrain.py
import numpy as np
from terrain import build, KINDS, CELLS

H0, starts0, size0 = build(seed=0)    # the training ground
H1, starts1, size1 = build(seed=1)    # a new ground

for k in range(len(KINDS)):
    rows = slice(k * CELLS, (k + 1) * CELLS)          # this kind's strip of the map
    same = np.array_equal(H0[rows], H1[rows])         # True if exactly identical
    print(KINDS[k], "same?", same)
