import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

STOP_WORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
    'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 'herself',
    'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be',
    'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an',
    'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by',
    'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before',
    'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
    'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
    'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can',
    'will', 'just', 'don', 'should', 'now', 'subject'
}


def preprocess_text(text: str) -> str:
    cleaned = re.sub(r'[^a-zA-Z\s]', ' ', str(text)).lower()
    tokens = [w for w in cleaned.split() if w not in STOP_WORDS and len(w) > 2]
    return ' '.join(tokens)


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.log_prior_spam = 0.0
        self.log_prior_ham = 0.0
        self.log_likelihood_spam = None
        self.log_likelihood_ham = None

    def fit(self, X, y):
        y = np.asarray(y)
        spam_mask = (y == 1)
        ham_mask = (y == 0)

        self.log_prior_spam = np.log(spam_mask.mean())
        self.log_prior_ham = np.log(ham_mask.mean())

        vocab_size = X.shape[1]
        spam_counts = np.asarray(X[spam_mask].sum(axis=0)).ravel()
        ham_counts = np.asarray(X[ham_mask].sum(axis=0)).ravel()

        self.log_likelihood_spam = np.log(
            (spam_counts + self.alpha) / (spam_counts.sum() + self.alpha * vocab_size)
        )
        self.log_likelihood_ham = np.log(
            (ham_counts + self.alpha) / (ham_counts.sum() + self.alpha * vocab_size)
        )
        return self

    def predict(self, X):
        score_spam = self.log_prior_spam + X.dot(self.log_likelihood_spam)
        score_ham = self.log_prior_ham + X.dot(self.log_likelihood_ham)
        return (score_spam > score_ham).astype(int)


def evaluate(data_path: str = 'data/emails.csv', n_runs: int = 10, alpha: float = 1.0):
    df = pd.read_csv(data_path)
    df['cleaned_text'] = df['text'].apply(preprocess_text)

    accs, precs, recs, f1s = [], [], [], []
    agg_cm = np.zeros((2, 2), dtype=int)

    for seed in range(n_runs):
        X_train_txt, X_test_txt, y_train, y_test = train_test_split(
            df['cleaned_text'],
            df['spam'].values,
            test_size=0.1,
            random_state=seed,
            stratify=df['spam'].values
        )
        vectorizer = CountVectorizer(binary=False)
        X_train = vectorizer.fit_transform(X_train_txt)
        X_test = vectorizer.transform(X_test_txt)

        clf = MultinomialNaiveBayes(alpha=alpha).fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        accs.append(accuracy_score(y_test, y_pred))
        precs.append(precision_score(y_test, y_pred))
        recs.append(recall_score(y_test, y_pred))
        f1s.append(f1_score(y_test, y_pred))
        agg_cm += confusion_matrix(y_test, y_pred)

    print(f"Results over {n_runs} stratified 90/10 runs:")
    print(f"Accuracy:  {np.mean(accs):.4f} +/- {np.std(accs):.4f}")
    print(f"Precision: {np.mean(precs):.4f} +/- {np.std(precs):.4f}")
    print(f"Recall:    {np.mean(recs):.4f} +/- {np.std(recs):.4f}")
    print(f"F1-Score:  {np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

    os.makedirs('results', exist_ok=True)
    plt.figure(figsize=(6, 5), dpi=180)
    sns.heatmap(
        agg_cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Not Spam (Ham)', 'Spam'],
        yticklabels=['Not Spam (Ham)', 'Spam'],
        cbar=False,
        annot_kws={"size": 13, "weight": "bold"}
    )
    plt.xlabel('Predicted Label', fontsize=11, fontweight='bold')
    plt.ylabel('True Label', fontsize=11, fontweight='bold')
    plt.title(f'Aggregated Confusion Matrix ({n_runs} Stratified 90/10 Runs)', fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig('results/confusion_matrix.png', dpi=180)
    plt.close()


if __name__ == '__main__':
    evaluate()
