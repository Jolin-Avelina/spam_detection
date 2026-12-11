import streamlit as st
# import pandas as pd
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import load_npz
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay,
                             roc_auc_score, roc_curve, classification_report)
import time
# import time

# 'Starting a long computation...'

# # Add a placeholder
# latest_iteration = st.empty()
# bar = st.progress(0)

# for i in range(100):
#   # Update the progress bar with each iteration.
#   latest_iteration.text(f'Iteration {i+1}')
#   bar.progress(i + 1)
#   time.sleep(0.1)

# '...and now we\'re done!'
# #title

def extract(sampletext):
    loaded_bundle = joblib.load("train_test_output/best_spam_svm_bundle.pkl")
    vec = loaded_bundle["vectorizer"]
    clf = loaded_bundle["model"]
    X_sample = vec.transform(sampletext)
    preds = clf.predict(X_sample)
    scores = clf.decision_function(X_sample)

    
    for text, pred, score in zip(sampletext, preds, scores):
        st.write(f"[{pred.upper()} | skor={score:+.3f}] {text}\n")
        st.write(f"Prediksi kita email ini paling {pred}. ")


#form
with st.form('email',clear_on_submit=False):
    st.write("Mohon ketik email Anda di textbox di bawah!")
    emailUser=st.text_area('Input email di sini!')

    # Every form must have a submit button.
    submitted = st.form_submit_button("Submit")
    if submitted:
        # prg = st.progress(0)

        # for i in range(100):
        #     time.sleep(0.01)
        #     prg.progress(i+1)
        extract([emailUser])


#textbox

#button

#results
