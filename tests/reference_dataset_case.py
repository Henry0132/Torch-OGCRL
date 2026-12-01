"""Separate JAX process for optional dataset comparison."""
import pickle
import sys

import numpy as np
from utils.datasets import Dataset, GCDataset, HGCDataset

with open(sys.argv[1],"rb") as f:
    cases=pickle.load(f)
results=[]
for raw,cfg in cases:
    flat={**cfg["agent"],**cfg["dataset"]}
    cls=HGCDataset if flat["type"]=="hgc" else GCDataset
    data=cls(Dataset.create(**raw),flat)
    np.random.seed(11)
    results.append(([data.sample(8,evaluation=bool(i%2)) for i in range(4)], np.random.rand(5)))
with open(sys.argv[2],"wb") as f:
    pickle.dump(results,f)
