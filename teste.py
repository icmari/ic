import numpy as np
import os
from PIL import Image
from collections import Counter

from config import MASK_IDX_DIR as MASK_DIR

counter = Counter()

for f in os.listdir(MASK_DIR):
    m = np.array(Image.open(os.path.join(MASK_DIR, f)))
    counter.update(m.flatten().tolist())

total = sum(counter.values())
for k in sorted(counter):
    print(f"Classe {k}: {counter[k]/total:.4%}")