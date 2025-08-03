import math
import numpy as np
from collections import Counter
import pandas as pd

np.random.seed(42)
num_samples = 100
num_features = 4

data = np.random.randint(0, 5, size=(num_samples, num_features))
df = pd.DataFrame(data, columns=[f'feature_{i}' for i in range(num_features)])


# Shannon entropy function
def shannon_entropy(column_data):
    count = Counter(column_data)
    total = sum(count.values())
    entropy = 0.0
    for value in count.values():
        probability = value / total
        entropy -= probability * math.log2(probability)
    return entropy

for col in df.columns:
    entropy = shannon_entropy(df[col])
    print(f'Shannon Entropy of {col}: {entropy:.4f}')
