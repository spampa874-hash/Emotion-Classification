#region 1. IMPORT LIBRARIES

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import string

from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from imblearn.over_sampling import RandomOverSampler

import joblib
#endregion


#region 2. LOAD DATASET

df = pd.read_csv(
    "ML.py/emotion.csv",
    sep=';',
    header=None,
    names=['text', 'emotion']
)
df = df.drop_duplicates()

#endregion


#region 3. EXPLORATORY DATA ANALYSIS

sns.countplot(data=df, x='emotion')
plt.title("Emotion Distribution")
# plt.show()

#endregion

#region 4. TRAIN-TEST SPLIT

x = df['text']
y = df['emotion']

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#endregion


#region 5. TEXT PREPROCESSING

stop_words = set(stopwords.words('english'))
stop_words.difference_update({'not', 'no', 'never'})


def preprocess_text(txt):

    text = txt.lower()

    def remove_punctuation(txt):
        return txt.translate(str.maketrans('', '', string.punctuation))
    text = remove_punctuation(text)

    def remove_digit(txt):
        new_text = ""
        for t in txt:
            if not t.isdigit():
                new_text += t
        return new_text
    text = remove_digit(text)

    def remove_non_ascii(txt):
        new_text = ""
        for t in txt:
            if t.isascii():
                new_text += t
        return new_text
    text = remove_non_ascii(text)

    def remove_stopWords(txt):
        words = txt.split()
        cleaned_txt = []

        for word in words:
            if word not in stop_words:
                cleaned_txt.append(word)

        return " ".join(cleaned_txt)
    text = remove_stopWords(text)

    return text

def preprocess_documents(texts):
    return pd.Series(texts).apply(preprocess_text)


x_train_clean = x_train.apply(preprocess_text)
x_test_clean = x_test.apply(preprocess_text)

#endregion


#region 6. FEATURE EXTRACTION — MANUAL VECTORIZATION

# CountVectorizer

vectorizer_count = CountVectorizer()

x_train_countvectorized = vectorizer_count.fit_transform(x_train_clean)
x_test_countvectorized = vectorizer_count.transform(x_test_clean)

sparsity = 1 - (
    x_train_countvectorized.nnz /
    (x_train_countvectorized.shape[0] * x_train_countvectorized.shape[1])
)

# TF-IDF

vectorizer_tfidf = TfidfVectorizer()

x_train_tfidfvectorized = vectorizer_tfidf.fit_transform(x_train_clean)
x_test_tfidfvectorized = vectorizer_tfidf.transform(x_test_clean)

#endregion


#region 7. MODEL EVALUATION

def model_evaluation(model_name, y_test, pred):
    accuracy = accuracy_score(y_test, pred)
    cl_report = classification_report(
        y_test,
        pred,
        output_dict=True,
        zero_division=0
    )
    con_matrix = confusion_matrix(y_test, pred)
    return model_name, accuracy, cl_report, con_matrix

#endregion


#region 8. NAIVE BAYES — ORIGINAL DATA

nb_model = MultinomialNB()

# CountVectorizer

nb_model.fit(x_train_countvectorized, y_train)
pred_count = nb_model.predict(x_test_countvectorized)
result_count = model_evaluation(
    "CountVectorizer",
    y_test,
    pred_count
)

# TF-IDF

nb_model.fit(x_train_tfidfvectorized, y_train)
pred_tfidf = nb_model.predict(x_test_tfidfvectorized)
result_tfidf = model_evaluation(
    "TF-IDF",
    y_test,
    pred_tfidf
)

#endregion


#region 9. NAIVE BAYES — RANDOM OVERSAMPLING

rm_sampler = RandomOverSampler(random_state=42)

# Resampling CountVectorizer data

x_train_resampled_count, y_train_resampled_count = rm_sampler.fit_resample(
    x_train_countvectorized,
    y_train
)

# Resampling TF-IDF data

x_train_resampled_tfidf, y_train_resampled_tfidf = rm_sampler.fit_resample(
    x_train_tfidfvectorized,
    y_train
)

# CountVectorizer + Oversampling

nb_model.fit(x_train_resampled_count,y_train_resampled_count)
pred_count_sampled = nb_model.predict(x_test_countvectorized)

result_count_sampled = model_evaluation(
    "Sampled CountVectorizer",
    y_test,
    pred_count_sampled
)

# TF-IDF + Oversampling

nb_model.fit(x_train_resampled_tfidf,y_train_resampled_tfidf)
pred_tfidf_sampled = nb_model.predict(x_test_tfidfvectorized)

result_tfidf_sampled = model_evaluation(
    "Sampled TF-IDF",
    y_test,
    pred_tfidf_sampled
)

#endregion


#region 10. SVM — PIPELINE + GRIDSEARCHCV

tfidf_svc_pipeline = Pipeline([
    ('Preprocess',FunctionTransformer(preprocess_documents, validate=False)),
    ('Vectorizer', TfidfVectorizer()),
    ('SVC', LinearSVC(random_state=42, max_iter=50000))
])

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
param_grid = {
    'SVC__C': [0.01, 0.1, 1, 10, 100],
    'SVC__class_weight': [None, 'balanced']
}
tfidf_grid = GridSearchCV(
    estimator=tfidf_svc_pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1
)

# Pass RAW text here
tfidf_grid.fit(x_train, y_train)
best_tfidf_svm = tfidf_grid.best_estimator_
best_tfidf_pred = best_tfidf_svm.predict(x_test)

result_best_tfidf = model_evaluation(
    'Best TF-IDF SVM',
    y_test,
    best_tfidf_pred
)
# print(result_best_tfidf)
#endregion

comparison = []
results = [result_count,result_tfidf,result_count_sampled,result_tfidf_sampled,result_best_tfidf]
for result in results:
    model_name=result[0]
    accuray=result[1]
    macro_f1=result[2]['macro avg']['f1-score']
    weighted_f1=result[2]['weighted avg']['f1-score']
    comparison.append({
        'Model Name':model_name,
        'Accuracy' :accuray,
        "Macro F1": macro_f1,
        "Weighted F1" : weighted_f1
    })
comparison = pd.DataFrame(comparison)
# print(comparison)

final_model = best_tfidf_svm

joblib.dump(final_model,'Emotion-classification.pkl')
loaded_model = joblib.load('Emotion-classification.pkl')

new_text = ["I am feeling extremely happy today"]
prediction = loaded_model.predict(new_text)
print(prediction)