"""Sandbox-safe datagen template for SASS-BENCH-017-warp-special.

Placeholders {SEED}, {N}, {MIN_VAL}, {MAX_VAL} are substituted by the
convert pipeline with variant-specific values at generation time.

Output: {{"data": [int, ...]}} — N int32 values.
"""
import json
import random

rng = random.Random({SEED})
data = [rng.randint({MIN_VAL}, {MAX_VAL}) for _ in range({N})]
print(json.dumps({{"data": data}}))
