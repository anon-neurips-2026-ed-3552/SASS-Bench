import json
import random

rng = random.Random({SEED})
data = [rng.randint({MIN_VAL}, {MAX_VAL}) for _ in range({N})]
print(json.dumps({{"data": data}}))
