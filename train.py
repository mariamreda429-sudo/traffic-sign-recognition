"""Train KNN, SVM, Naive Bayes and K-means, evaluate them and save everything."""
import argparse
import os

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, adjusted_rand_score,
                             classification_report, normalized_mutual_info_score,
                             precision_recall_fscore_support, silhouette_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import build_features, load_tables, unzip_all


def make_pipe(model):
    # scaler and PCA are fitted on training data only (no data leakage)
    return Pipeline([('scaler', StandardScaler()),
                     ('pca', PCA(n_components=100, random_state=42)),
                     ('clf', model)])


def train_classifiers(X_train, y_train, groups, X_test, y_test):
    size = min(8000, len(X_train))
    idx = np.random.RandomState(42).choice(len(X_train), size, replace=False)
    cv = StratifiedGroupKFold(n_splits=3)
    experiments = {
        'KNN': (KNeighborsClassifier(),
                {'clf__n_neighbors': [3, 5, 7], 'clf__weights': ['uniform', 'distance']}),
        'SVM': (SVC(cache_size=1000), {'clf__C': [1, 10], 'clf__gamma': ['scale']}),
        'NaiveBayes': (GaussianNB(), {'clf__var_smoothing': [1e-9, 1e-6, 1e-3]}),
    }
    results = {}
    for name, (model, params) in experiments.items():
        search = GridSearchCV(make_pipe(model), params, cv=cv, n_jobs=-1)
        search.fit(X_train[idx], y_train[idx], groups=groups[idx])
        print(name, '| best:', search.best_params_, '| CV:', round(search.best_score_, 4))
        best = search.best_estimator_.fit(X_train, y_train)
        pred = best.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(y_test, pred, average='macro', zero_division=0)
        results[name] = {'CV': search.best_score_, 'Accuracy': accuracy_score(y_test, pred),
                         'Precision': p, 'Recall': r, 'F1': f1}
        joblib.dump(best, f'models/{name}.joblib')
        ConfusionMatrixDisplay.from_predictions(y_test, pred, include_values=False,
                                                normalize='true', ax=plt.subplots(figsize=(16, 16))[1])
        plt.savefig(f'results/confusion_{name}.png', dpi=150, bbox_inches='tight')
        plt.close()
        with open(f'results/report_{name}.txt', 'w') as f:
            f.write(classification_report(y_test, pred, digits=3, zero_division=0))
    table = pd.DataFrame(results).T.round(3).reset_index(names='Model')
    table.to_csv('results/comparison.csv', index=False)
    print(table)


def train_kmeans(X_train, y_train, X_test, y_test, k=43):
    kmeans = make_pipe(KMeans(n_clusters=k, n_init=10, random_state=42))
    kmeans.fit(X_train)
    train_c, test_c = kmeans.predict(X_train), kmeans.predict(X_test)
    cluster_map = {c: int(np.bincount(y_train[train_c == c], minlength=k).argmax())
                   for c in range(k)}
    mapped = np.array([cluster_map[c] for c in test_c])
    Z = kmeans[:-1].transform(X_test)
    scores = {'Silhouette': silhouette_score(Z, test_c, sample_size=min(5000, len(Z)), random_state=42),
              'ARI': adjusted_rand_score(y_test, test_c),
              'NMI': normalized_mutual_info_score(y_test, test_c),
              'Mapped accuracy': (mapped == y_test).mean()}
    pd.DataFrame([scores]).to_csv('results/kmeans.csv', index=False)
    print(scores)
    joblib.dump((kmeans, cluster_map), 'models/kmeans.joblib')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='folder with the GTSRB zips and Ground_Truth')
    parser.add_argument('--work', default='gtsrb_data', help='folder to unzip into')
    args = parser.parse_args()
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    unzip_all(args.data, args.work)
    train_df, test_df = load_tables(args.data, args.work)
    X_train, y_train, groups = build_features(train_df)
    X_test, y_test, _ = build_features(test_df)
    train_classifiers(X_train, y_train, groups, X_test, y_test)
    train_kmeans(X_train, y_train, X_test, y_test)
