import re
import numpy as np
import datasets
import pandas as pd

data= datasets.load_dataset('imdb')
df= pd.DataFrame(data['train'])
df['label']= df['label'].map({1:'positive', 0:'negative'})

def match_pattern(df, column, pattern):
    pattern=  re.escape(pattern.lower())
    matches= []
    for value in df[column]:
        if re.search(pattern, str(value).lower()):
            matches.append(value)
    return pd.DataFrame(matches, columns= [column])

print(f"The available columns are: {list(df.columns)}")
print(df)

while True:
    column= input("Enter column name")
    text= input('Enter pattern name')
    results= match_pattern(df, column, text)
    if  results.empty:
        print("No matches found")

    else:
        print(f"{len(results)} matches found")
        print(results)
    again= input("Would you like to use the program again: (yes/no)").strip().lower()
    if again!= 'yes':
        print("Thank you for using the program")
        break


