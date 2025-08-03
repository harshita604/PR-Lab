# Gaussian NB on IMDB reviews csv dataset

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

df= pd.read_csv(r"C:\Users\Harshita\Downloads\Train.csv")

df= df.dropna()

df['label']= df['label'].map({1:'positive', 0:'negative'})

X_train, X_test, y_train, y_test= train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

vectorizer= TfidfVectorizer(stop_words='english', max_features= 1000)
X_train_tfidf= vectorizer.fit_transform(X_train)
X_test_tfidf= vectorizer.transform(X_test)

model= MultinomialNB()
model.fit(X_train_tfidf, y_train)

y_pred= model.predict(X_test_tfidf)

accuracy= accuracy_score(y_test, y_pred)
cr= classification_report(y_test, y_pred)
print(accuracy)
print(cr)


# If you need to create a dataset:
# data = {
#     'review': [
#         "I loved this movie, it was fantastic!",
#         "Absolutely terrible. Waste of time.",
#         "What a great experience, loved every part.",
#         "Horrible acting and boring plot.",
#         "A masterpiece! Best movie ever.",
#         "Worst film I've seen in years.",
#         "Enjoyable, fun, and well-directed.",
#         "Not good. I fell asleep halfway."
#     ],
#     'sentiment': ['positive', 'negative', 'positive', 'negative', 'positive', 'negative', 'positive', 'negative']
# }

# df = pd.DataFrame(data)
