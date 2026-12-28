# Emotion Classification Using NLP

## 1. Project Overview

This project focuses on classifying text into six different emotions using Natural Language Processing (NLP) and Machine Learning.

The objective is to compare different text vectorization techniques and classification algorithms to identify the best-performing model.

## 2. Dataset

The dataset contains 16,000 text samples belonging to six emotion categories.

The dataset contains the following classes:

- Joy
- Sadness
- Anger
- Fear
- Love
- Surprise

One duplicate record was removed before training.
The dataset has 15,999 records after removing one duplicate.
The dataset is imbalanced, with Joy being the most frequent class and Surprise being the least frequent.

## 3. Text Preprocessing

The following preprocessing steps were applied:

- Lowercasing
- Punctuation removal
- Digit removal
- Non-ASCII character removal
- Stopword removal

Negation words such as "not", "no", and "never" were retained because they can affect the meaning and emotion of a sentence.

## 4. Feature Extraction

Two text vectorization techniques were explored:

- CountVectorizer
- TF-IDF Vectorizer

## 5. Models and Experiments

The following experiments were conducted:

### Naive Bayes

- CountVectorizer + Multinomial Naive Bayes
- TF-IDF + Multinomial Naive Bayes
- Random Oversampling + CountVectorizer + Multinomial Naive Bayes
- Random Oversampling + TF-IDF + Multinomial Naive Bayes

### Support Vector Machine

- TF-IDF Vectorizer + Linear Support Vector Classifier (LinearSVC)
- Hyperparameter tuning using GridSearchCV
- Stratified 5-Fold Cross-Validation
- Macro F1-score used as the optimization metric

The preprocessing and vectorization steps were integrated into a Pipeline to prevent data leakage during cross-validation.

## 6. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

The test set contains 3,200 samples.
Macro F1-score was used as an important comparison metric because the dataset is imbalanced.

### Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| CountVectorizer + NB | 77.94% | 62.97% |
| TF-IDF + NB | 66.84% | 41.58% |
| Oversampled CountVectorizer + NB | 79.31% | 74.12% |
| Oversampled TF-IDF + NB | 80.16% | 75.14% |
| TF-IDF + LinearSVC | 88.97% | 86.00% |

## 7. Final Model

The best-performing model was the TF-IDF + LinearSVC pipeline.

- Accuracy: 88.97%
- Macro F1-score: 86.00%
- Weighted F1-score: 89.06%

GridSearchCV selected the hyperparameters based on macro F1-score.

The complete fitted pipeline, including preprocessing, TF-IDF vectorization, and the trained classifier, was saved using Joblib.

## 8. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Imbalanced-learn
- Joblib

## 9. Limitations

- The model was evaluated on a single stratified train-test split.
- The dataset contains class imbalance.
- Some emotions, particularly Surprise and Love, are more difficult to classify accurately.
- The model may not generalize equally well to text from different sources or writing styles.

## 10. Future Improvements

- Experiment with advanced NLP techniques.
- Explore word embeddings.
- Experiment with deep learning models.
- Evaluate performance on additional datasets.
