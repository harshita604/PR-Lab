import math
from sklearn import datasets
import numpy as np
from collections import Counter
import pandas as pd

data= datasets.load_iris()
df= pd.DataFrame(data=data.data, columns= data.feature_names)
df['target']= data.target

def shannon_entropy(data):
    count= Counter(data)
    total= sum(count.values())
    entropy= 0.0
    for value in count.values():
        probability= value/total
        entropy-= probability * math.log2(probability)
    return entropy

print(f"The available columns are: {df.columns}")
column= input('Enter column name')
column= column.lower()

if column in df.columns:
    entropy= shannon_entropy(df[column])
    print(f'Entropy is {entropy}')

else:
    print('Column not found')