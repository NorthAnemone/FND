import argparse
import string
import pandas as pd
import numpy as np
import re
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
import os
import streamlit as st
from newspaper import Article, Config
import scipy.sparse as sp


def show_top_word_overlap(content,top_n=20):
  analyzer = LRpipe.named_steps["tfidf"].build_analyzer()
  tokens = analyzer(content)
  token_counts = Counter(tokens)

  def build_df(words):
      counts = [token_counts[w] for w in words]
      return pd.DataFrame({"word": words, "count": counts}).set_index("word")

  st.subheader("Top 20 words from TRUE dataset")
  st.bar_chart(build_df(TRUE_TOP_WORDS))

  st.subheader("Top 20 words from FAKE dataset")
  st.bar_chart(build_df(FAKE_TOP_WORDS))

  st.subheader("Top 20 words from COMBINED dataset")
  st.bar_chart(build_df(COMBINED_TOP_WORDS))


def explain_with_lr(content, top_k=10):
    vec = LRpipe.named_steps["tfidf"]
    clf = LRpipe.named_steps["lr"]

    X = vec.transform([content]) # tf-idf vector for this article
    feature_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0] #binary clasification

    #gets weight of each value
    x_arr = X.toarray()[0]
    contrib = x_arr * coefs

    #filter out 0's
    nonzero_idx = np.where(x_arr != 0)[0]
    contrib_nz = contrib[nonzero_idx]
    features_nz = feature_names[nonzero_idx]

    #Sort by contribution
    sorted_idx = np.argsort(contrib_nz)

    #top values pushing towards true
    top_pos_idx = sorted_idx[-top_k:][::-1]
    #top values pushing towards false
    top_neg_idx = sorted_idx[:top_k]

    pos_words = pd.DataFrame({
        "word": features_nz[top_pos_idx],
        "contribution": contrib_nz[top_pos_idx]
    }).set_index("word")

    neg_words = pd.DataFrame({
        "word": features_nz[top_neg_idx],
        "contribution": contrib_nz[top_neg_idx]
    }).set_index("word")

    st.subheader("Logistic Regression Words pushing towards TRUE")
    st.bar_chart(pos_words)

    st.subheader("Logistic RegressionWords pushing towards FAKE")
    st.bar_chart(neg_words)

def explain_with_NB(content, top_k=10):
    vec = NBpipe.named_steps["tfidf"]
    clf = NBpipe.named_steps["nb"]  #MultinomialNB

    #tf-idf vector for this article
    X = vec.transform([content])
    feature_names = np.array(vec.get_feature_names_out())

    #log P(word | class)
    log_prob = clf.feature_log_prob_   #shape: (2, n_features) for classes [0, 1]

    #difference in log probs #determins which prob to send it to
    delta = log_prob[1] - log_prob[0]

    x_arr = X.toarray()[0]     
    contrib = x_arr * delta           
    #consider only words that actually appear
    nonzero_idx = np.where(x_arr != 0)[0]
    contrib_nz = contrib[nonzero_idx]
    features_nz = feature_names[nonzero_idx]

    #sort them based on how much they contribute
    sorted_idx = np.argsort(contrib_nz)

    #top trie
    top_pos_idx = sorted_idx[-top_k:][::-1]
    #top false
    top_neg_idx = sorted_idx[:top_k]

    pos_words = pd.DataFrame({
        "word": features_nz[top_pos_idx],
        "contribution": contrib_nz[top_pos_idx]
    }).set_index("word")

    neg_words = pd.DataFrame({
        "word": features_nz[top_neg_idx],
        "contribution": contrib_nz[top_neg_idx]
    }).set_index("word")

    st.subheader("Naive Bayes words pushing towards TRUE")
    st.bar_chart(pos_words)

    st.subheader("Naive Bayes words pushing towards FAKE")
    st.bar_chart(neg_words)


def explain_with_lgbm(content, top_k=10):
    #st.write(" entered explain_with_lgbm")

    vec = LGBMpipe.named_steps["tfidf"]
    clf = LGBMpipe.named_steps["lgbm"]

    X = vec.transform([content])
    feature_names = np.array(vec.get_feature_names_out())
    #st.write(f" X type={type(X)}, shape={getattr(X, 'shape', None)}")
    #st.write(f"feature_names len={len(feature_names)}")

    # Get contributions
    raw = clf.predict(X, pred_contrib=True)
    #st.write(f"raw type={type(raw)}, shape={getattr(raw, 'shape', None)}")

    # Handle sparse outputs
    if sp.issparse(raw):
        #st.write(" raw is sparse, converting with .toarray()")
        contrib_arr = raw.toarray()
    else:
        contrib_arr = np.asarray(raw)

   #st.write(f"contrib_arr ndim={contrib_arr.ndim}, shape={getattr(contrib_arr, 'shape', None)}")

    # Now contrib_arr should be 1D or 2D
    if contrib_arr.ndim == 2:
        contrib_all = contrib_arr[0]
    elif contrib_arr.ndim == 1:
        contrib_all = contrib_arr
    else:
        #st.error(f"Unexpected contrib_arr ndim: {contrib_arr.ndim}")
        return  # this will at least show an error in the UI

    #st.write(f"contrib_all len={len(contrib_all)}")

    # Drop bias term if present
    if len(contrib_all) == len(feature_names) + 1:
        #st.write(" detected bias term, dropping last element")
        contrib = contrib_all[:-1]
    else:
        contrib = contrib_all

    # Align lengths
    n = min(len(contrib), len(feature_names))
    #st.write(f"aligned length n={n}")

    if n == 0:
        #st.warning("No contribution data available")
        return

    contrib = contrib[:n]
    feature_names = feature_names[:n]

    # Sorting
    sorted_idx = np.argsort(contrib)

    top_k = min(top_k, n)  # avoid weirdness if top_k > n
    #st.write(f"using top_k={top_k}")

    # Top positive
    top_pos_idx = sorted_idx[-top_k:][::-1]
    # Top negative
    top_neg_idx = sorted_idx[:top_k]

    pos_words = pd.DataFrame({
        "word": feature_names[top_pos_idx],
        "contribution": contrib[top_pos_idx]
    }).set_index("word")

    neg_words = pd.DataFrame({
        "word": feature_names[top_neg_idx],
        "contribution": contrib[top_neg_idx]
    }).set_index("word")

    #st.write("pos_words head", pos_words.head())
    #st.write("neg_words head", neg_words.head())

    st.subheader("LightGBM words pushing towards TRUE")
    st.bar_chart(pos_words)

    st.subheader("LightGBM words pushing towards FAKE")
    st.bar_chart(neg_words)


def explain_with_sgd(content, top_k=10):
    """
    Show which words in this article had the biggest influence
    on the SGDClassifier (logistic loss) prediction (True vs Fake).
    """
    vec = SGDpipe.named_steps["tfidf"]
    clf = SGDpipe.named_steps["sgd"]
    X = vec.transform([content])
    feature_names = np.array(vec.get_feature_names_out())

    #binary, 0v1
    coefs = clf.coef_[0]

    x_arr = X.toarray()[0]
    contrib = x_arr * coefs

    #only words that appear
    nonzero_idx = np.where(x_arr != 0)[0]

    contrib_nz = contrib[nonzero_idx]
    features_nz = feature_names[nonzero_idx]

    #sorting
    sorted_idx = np.argsort(contrib_nz)

    #top true
    top_pos_idx = sorted_idx[-top_k:][::-1]
    #top negative
    top_neg_idx = sorted_idx[:top_k]

    pos_words = pd.DataFrame({
        "word": features_nz[top_pos_idx],
        "contribution": contrib_nz[top_pos_idx]
    }).set_index("word")

    neg_words = pd.DataFrame({
        "word": features_nz[top_neg_idx],
        "contribution": contrib_nz[top_neg_idx]
    }).set_index("word")

    st.subheader("SGDClassifier words pushing towards TRUE (real)")
    st.bar_chart(pos_words)

    st.subheader("SGDClassifier words pushing towards FAKE")
    st.bar_chart(neg_words)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

#machine learning uploades
NBpipe = joblib.load(os.path.join(BASE_DIR,"NBpipe.pkl"))
LRpipe = joblib.load(os.path.join(BASE_DIR,"LRpipe.pkl"))
LGBMpipe = joblib.load(os.path.join(BASE_DIR,"LGBMpipe.pkl"))
#XGBpipe = joblib.load(os.path.join(BASE_DIR,"XGBpipe.pkl"))
SGDpipe = joblib.load(os.path.join(BASE_DIR,"SGDpipe.pkl"))

#top word loader

top_word_stats = joblib.load(os.path.join(BASE_DIR, "top_words.pkl"))
FAKE_TOP_WORDS = top_word_stats["fake_top_words"]
TRUE_TOP_WORDS = top_word_stats["true_top_words"]
COMBINED_TOP_WORDS = top_word_stats["combined_top_words"]


# --- Streamlit UI ---
st.title('Fake News Detector')

if "title" not in st.session_state:
    st.session_state.title = ""
if "text" not in st.session_state:
    st.session_state.text = ""
   
mode = st.radio(
   "Choose input method:",
   ["Enter Title + Text", "Enter URL"],
)



#TITLE+TEXT
if mode =="Enter Title + Text":
  title = st.text_input("Enter Title: ", value=st.session_state.title, key="manual_title")
  text = st.text_area("Enter Text: ", value=st.session_state.text, key="manual_text")
  st.session_state.title = title or ""
  st.session_state.text = text or ""


elif mode =="Enter URL":
  url = st.text_input("Enter URL:")

  if st.button("Extract Article"):
    if url.strip() !="":
      try:
        newspaper_config = Config()
        newspaper_config.memoize_articles = False

        art = Article(url)
        art.download()
        art.parse()
        st.session_state.title = art.title or ""
        st.session_state.text = art.text or ""

        st.success("Article extracted successfully!")
        st.write(f"Title: {st.session_state.title}")
        st.write(f"Text Preview (first 500 chars): {st.session_state.text[:500]}")
      except Exception:
        st.error(f"This article is blocked for extraction, try other mode!")


if st.button("Run Prediction"):
  title= st.session_state.title
  text = st.session_state.text
  if (title.strip() == "" and text.strip() == ""):
    st.error("please enter content or extract from URL!")
  else:
    content = (title + " " + text).lower()
    content = content.translate(str.maketrans("", "", string.punctuation))

    # Predict
    NBpred = NBpipe.predict([content])[0]
    NBproba = NBpipe.predict_proba([content])[0]

    LRpred = LRpipe.predict([content])[0]
    LRproba = LRpipe.predict_proba([content])[0]
    
    LGBMpred = LGBMpipe.predict([content])[0]
    LGBMproba = LGBMpipe.predict_proba([content])[0]

    #XGBpred = XGBpipe.predict([content])[0]
    #XGBproba = XGBpipe.predict_proba([content])[0]

    SGDpred = SGDpipe.predict([content])[0]
    SGDproba = SGDpipe.predict_proba([content])[0]
    st.session_state.NBpred = NBpred
    st.session_state.NBproba = NBproba
    st.session_state.LRpred = LRpred
    st.session_state.LRproba = LRproba
    st.session_state.LGBMpred = LGBMpred
    st.session_state.LGBMproba = LGBMproba
    #st.session_state.XGBpred = XGBpred
    #st.session_state.XGBproba = XGBproba
    st.session_state.SGDpred = SGDpred
    st.session_state.SGDproba = SGDproba


    if NBpred==1:
      NBpred=1.5 #as tie breaker

    count=NBpred+LRpred+LGBMpred+SGDpred
    if count>2:
      st.success(f"Final Prediction: True")
    else:
      st.error(f"Final Prediction: False")

if st.button("Compare to Top words:"):
  if "NBpred" not in st.session_state:
    st.error("Run a prediction first!")
  else:
    title = st.session_state.title
    text = st.session_state.text
    content = (title + " " + text).lower()
    content = content.translate(str.maketrans("", "", string.punctuation))
    show_top_word_overlap(content)
if st.button("See model info:"):
  if "NBpred" not in st.session_state:
    st.error("Run a prediction first!")
  else:
    NBpred = st.session_state.NBpred 
    NBproba = st.session_state.NBproba 
    LRpred = st.session_state.LRpred 
    LRproba = st.session_state.LRproba 
    LGBMpred = st.session_state.LGBMpred
    LGBMproba = st.session_state.LGBMproba
    #XGBpred = st.session_state.XGBpred
    #XGBproba = st.session_state.XGBproba
    SGDpred = st.session_state.SGDpred
    SGDproba = st.session_state.SGDproba
    title = st.session_state.title
    text = st.session_state.text
    content = (title + " " + text).lower()
    content = content.translate(str.maketrans("", "", string.punctuation))

    st.subheader ("Model Predictions")
    st.write("Naive Bayes")
    if NBpred==0:
      st.write("Prediction: Fake!")
    else:
      st.write("Prediction: True!")
    st.write("Probabilities :", NBproba)

    explain_with_NB(content)


    st.write("Logistic Regression")
    if LRpred==0:
      st.write("Prediction: Fake!")
    else:
      st.write("Prediction: True!")
    st.write("Probabilities :", LRproba)
    
    explain_with_lr(content)

    st.write("Light Gradient Boosting")
    if LGBMpred==0:
      st.write("Prediction: Fake!")
    else:
      st.write("Prediction: True!")
    st.write("Probabilities :", LGBMproba)

    explain_with_lgbm(content)

    #st.write("Extreme Gradient Boosting")
    #if XGBpred==0:
    #  st.write("Prediction: Fake!")
    #else:
    #  st.write("Prediction: True!")
    #st.write("Probabilities:", XGBproba) *#

    st.write("SGDClassifier")
    if SGDpred==0:
      st.write("Prediction: Fake!")
    else:
      st.write("Prediction: True!")
    st.write("Probabilities:", SGDproba)

    explain_with_sgd(content)