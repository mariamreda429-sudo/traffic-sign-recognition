# Traffic Sign Recognition (GTSRB)

Pattern Recognition course project (PR-2026).

A recognition system for German traffic signs (43 classes) built with classical pattern recognition algorithms: KNN, SVM, Naive Bayes and K-means, with an interactive Gradio dashboard.

## Dataset
GTSRB (German Traffic Sign Recognition Benchmark): 39,209 training images and 12,630 test images (official split), 43 classes. No corrupted images were found.

## Pipeline
1. Preprocessing: resize to 32x32, CLAHE contrast enhancement
2. Features: HOG (shape) + HSV color histogram (1,812 features per image)
3. StandardScaler and PCA (100 components), fitted on training data only
4. Classification: KNN, SVM (RBF) and Gaussian Naive Bayes. Hyperparameters are chosen with grouped 3-fold cross-validation (frames of the same physical sign stay in the same fold, so there is no data leakage)
5. Clustering: K-means with 43 clusters
6. Evaluation on the official test set: Accuracy, Precision, Recall, F1, Confusion Matrix
7. Gradio dashboard

## Results (official test set)
| Model | CV accuracy | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| SVM | 0.858 | 0.895 | 0.887 | 0.849 | 0.863 |
| Naive Bayes | 0.779 | 0.817 | 0.800 | 0.773 | 0.782 |
| KNN | 0.728 | 0.766 | 0.752 | 0.726 | 0.735 |

K-means (43 clusters): Silhouette 0.047, ARI 0.276, NMI 0.576, mapped accuracy 0.477.

Weakest classes for SVM (F1): Pedestrians 0.524, Ice/Snow 0.566, Speed 20 0.621, Slippery road 0.667, Traffic signals 0.682.

## Dashboard features
- Single image prediction with SVM, KNN, Naive Bayes and the K-means cluster
- Batch upload of many images with CSV export
- Warning when the models disagree
- Model comparison tab

## Files
- `Traffic_Sign_Recognition.ipynb`: the full project as a notebook (run in Google Colab)
- `features.py`, `data.py`, `train.py`, `app.py`: the same pipeline as Python modules

## Run
    pip install -r requirements.txt
    python train.py --data /path/to/pattern_project
    python app.py

The data folder holds the GTSRB zip files and `Ground_Truth/GT-final_test.csv`.

## Team contributions
| Name | ID | Contribution |
|---|---|---|
|  |  |  |
