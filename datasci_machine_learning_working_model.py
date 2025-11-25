import argparse
import string
import pandas as pd
import numpy as np
import re
import os
from collections import Counter
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.utils import shuffle
from sklearn.decomposition import TruncatedSVD
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import SGDClassifier
import joblib

import warnings
warnings.filterwarnings("ignore")

#Upload File
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

fake_path = os.path.join(BASE_DIR, "Fake (cleaned).csv")
true_path = os.path.join(BASE_DIR, "True (cleaned).csv")
fakeData = pd.read_csv(fake_path)
trueData = pd.read_csv(true_path)

#Labeling Fake as 0 and True as 1
fakeData["label"] = 0 #fake
trueData["label"] = 1 #true
#Dropping date column
fakeData = fakeData.drop("date", axis=1)
trueData = trueData.drop("date", axis=1)
#Dropping subject
fakeData = fakeData.drop("subject", axis=1)
trueData = trueData.drop("subject", axis=1)

#combining the two datasets together
data = pd.concat([fakeData, trueData], axis=0)
def clean_text(text):
    if pd.isna(text):
        return ""

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Split into words, remove stopwords, short words, and possessives (words ending in 's')
    words = text.split()
    words = [word for word in words if word not in stopwords and len(word) > 2 and not word.endswith('s')]

    return " ".join(words)

stopwords = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
    'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'will', 'with',
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
    'yourself', 'yourselves', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
    'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom',
    'this', 'these', 'those', 'am', 'been', 'being', 'have', 'had', 'having', 'do',
    'does', 'did', 'doing', 'would', 'should', 'could', 'ought', 'can', 'may', 'might',
    'must', 'shall', 'but', 'if', 'or', 'because', 'until', 'while',
    'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after',
    'above', 'below', 'up', 'down', 'out', 'off', 'over', 'under', 'again', 'further',
    'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'both',
    'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 'just', 'now',
    'one', 'were', 'get', 'even', 'also', 'like'
}

# Clean title and text separately
data["clean_title"] = data["title"].apply(clean_text)
data["clean_text"] = data["text"].apply(clean_text)
data["content"] = (data["title"] + " " + data["text"]).str.lower() #making it all lowercase


data["content"] = (
    data["content"]
      #Getting rid of obvious tells based off of bias introduced by the data entered
      .str.replace(r"\b\(reuters\)\b", " ", regex=True)
      .str.replace(r"\breuters\b", " ", regex=True)
      .str.replace(r"\b(associated press|ap|afp|upi|cnn|bbc|cbc|fox|nbc|abc|bloomberg|guardian|nyt|politico|washington post|new york times|the guardian)\b", " ", regex=True)
      .str.replace(r"^[A-Z\s]+\s*\(reuters\)\s*-\s*", " ", regex=True)
      .str.replace(r"\(reporting by.*?\)", " ", regex=True)
      .str.replace(r"\(editing by.*?\)", " ", regex=True)
      .str.replace(r"\(additional reporting by.*?\)", " ", regex=True)
      .str.replace(r"\(writing by.*?\)", " ", regex=True)
      .str.replace(r"\(compiled by.*?\)", " ", regex=True)
      .str.replace(r"\(edited by.*?\)", " ", regex=True)
      .str.replace(r"\b(politicsnews|worldnews|usnews|businessnews|technews)\b", " ", regex=True)
      .str.replace(r"\s+", " ", regex=True)
      .str.strip()
)



data = shuffle(data,random_state=42).reset_index(drop=True)

#making sure everything is still even
print (data["label"].value_counts())
data.head()

x_train, x_test, y_train, y_test = train_test_split(
    data["content"], data["label"],
    test_size=0.2, random_state=42, stratify=data["label"] #random_state is just to keep the seed consistent to keep the results the same across the board
)

NBpipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)), #takes out common english words that dont add meaning (like the, and, is, ect.), df=0.7 also takes out words that are used over 70% of the time, as they're too common and therfore isnt useful to filtering between articles
    ("nb", MultinomialNB())
])
LRpipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)), #takes out common english words that dont add meaning (like the, and, is, ect.), df=0.7 also takes out words that are used over 70% of the time, as they're too common and therfore isnt useful to filtering between articles
    ("lr", LogisticRegression(max_iter=300, n_jobs=-1))
])

LGBMpipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)), #takes out common english words that dont add meaning (like the, and, is, ect.), df=0.7 also takes out words that are used over 70% of the time, as they're too common and therfore isnt useful to filtering between articles
    ("lgbm", lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, num_leaves=16, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=0.8, random_state=42))
])

#XGBpipe = Pipeline([
#    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)), #takes out common english words that dont add meaning (like the, and, is, ect.), df=0.7 also takes out words that are used over 70% of the time, as they're too common and therfore isnt useful to filtering between articles
#    ("xgb", xgb.XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0, n_jobs=-1, random_state=42, objective="binary:logistic"))
#])

SGDpipe = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english", max_df=0.7)),
    ("sgd", SGDClassifier(loss="log_loss", max_iter=100, n_jobs=-1, random_state=42))
])

##Putting the top words through the NB pipeline
tfidf_vec = NBpipe.named_steps["tfidf"]
analyzer = tfidf_vec.build_analyzer()

def corpus_counter(texts):
    c = Counter()
    for doc in texts:
        c.update(analyzer(doc))
    return c

fake_texts = data.loc[data["label"] == 0, "content"]
true_texts = data.loc[data["label"] == 1, "content"]

fake_counter = corpus_counter(fake_texts)
true_counter = corpus_counter(true_texts)
combined_counter = fake_counter + true_counter

TOP_N = 20
fake_top_words = [w for w, _ in fake_counter.most_common(TOP_N)]
true_top_words = [w for w, _ in true_counter.most_common(TOP_N)]
combined_top_words = [w for w, _ in combined_counter.most_common(TOP_N)]

top_word_stats = {
    "fake_top_words": fake_top_words,
    "true_top_words": true_top_words,
    "combined_top_words": combined_top_words,
}


NBpipe.fit(x_train, y_train) #The model is now trained and prepared for unseen data
LRpipe.fit(x_train, y_train) #The model is now trained and prepared for unseen data
LGBMpipe.fit(x_train, y_train)
#XGBpipe.fit(x_train, y_train)
SGDpipe.fit(x_train,y_train)


#Prediction and accuracy showing, confusion matrix is:
#TP, FP
#FN, TN
SGD_predict = SGDpipe.predict(x_test)
print("Accuracy: ", accuracy_score(y_test, SGD_predict))
print("\nConfusion SGDClassifier: \n",confusion_matrix(y_test, SGD_predict))
print("\nClassification Report: \n", classification_report(y_test, SGD_predict))

NB_predict = NBpipe.predict(x_test)
print("Accuracy: ", accuracy_score(y_test, NB_predict))
print("\nConfusion Matrix Naive Bayes: \n",confusion_matrix(y_test, NB_predict))
print("\nClassification Report: \n", classification_report(y_test, NB_predict))

LR_predict = LRpipe.predict(x_test)
print("Accuracy: ", accuracy_score(y_test, LR_predict))
print("\nConfusion Matrix Logistical Regression: \n",confusion_matrix(y_test, LR_predict))
print("\nClassification Report: \n", classification_report(y_test, LR_predict))

LGBM_predict = LGBMpipe.predict(x_test)
print("Accuracy: ", accuracy_score(y_test, LGBM_predict))
print("\nConfusion Light Gradient Boosting: \n",confusion_matrix(y_test, LGBM_predict))
print("\nClassification Report: \n", classification_report(y_test, LGBM_predict))

#XGB_predict = XGBpipe.predict(x_test)
#print("Accuracy: ", accuracy_score(y_test, XGB_predict))
#print("\nConfusion Extreme Gradient Boosting: \n",confusion_matrix(y_test, XGB_predict))
#print("\nClassification Report: \n", classification_report(y_test, XGB_predict))


joblib.dump(NBpipe, os.path.join(BASE_DIR,"NBpipe.pkl"))
joblib.dump(LRpipe, os.path.join(BASE_DIR,"LRpipe.pkl"))
joblib.dump(LGBMpipe, os.path.join(BASE_DIR,"LGBMpipe.pkl"))
#joblib.dump(XGBpipe, "XGBpipe.pkl")
joblib.dump(SGDpipe, os.path.join(BASE_DIR,"SGDpipe.pkl"))
joblib.dump(top_word_stats, os.path.join(BASE_DIR, "top_words.pkl"))