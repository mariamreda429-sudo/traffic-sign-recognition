"""Gradio dashboard. Run train.py first."""
import os

import cv2
import gradio as gr
import joblib
import pandas as pd

from features import extract_features

NAMES = """Speed 20|Speed 30|Speed 50|Speed 60|Speed 70|Speed 80|End speed 80|Speed 100|Speed 120|No passing|No passing (trucks)|Right of way|Priority road|Yield|Stop|No vehicles|No trucks|No entry|General caution|Curve left|Curve right|Double curve|Bumpy road|Slippery road|Road narrows|Road work|Traffic signals|Pedestrians|Children|Bicycles|Ice/Snow|Wild animals|End all limits|Turn right|Turn left|Ahead only|Straight or right|Straight or left|Keep right|Keep left|Roundabout|End no passing|End no passing (trucks)""".split('|')

svm = joblib.load('models/SVM.joblib')
knn = joblib.load('models/KNN.joblib')
nb = joblib.load('models/NaiveBayes.joblib')
kmeans, cluster_map = joblib.load('models/kmeans.joblib')
comparison = pd.read_csv('results/comparison.csv')


def analyze(bgr):
    x = extract_features(bgr).reshape(1, -1)
    s, k, c = int(svm.predict(x)[0]), int(knn.predict(x)[0]), int(kmeans.predict(x)[0])
    n = int(nb.predict(x)[0])
    return {'SVM': NAMES[s], 'KNN': NAMES[k], 'Naive Bayes': NAMES[n],
            'Cluster': f'{c} (mostly: {NAMES[cluster_map[c]]})',
            'Status': 'OK' if s == k == n else 'Check: models disagree'}


def single(img):
    if img is None:
        return 'Upload an image first'
    result = analyze(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return '\n'.join(f'{key}: {value}' for key, value in result.items())


def batch(files):
    rows = []
    for f in files or []:
        img = cv2.imread(f)
        if img is not None:
            rows.append({'File': os.path.basename(f), **analyze(img)})
    if not rows:
        return None, None
    out = pd.DataFrame(rows)
    out.to_csv('predictions.csv', index=False)
    return out, 'predictions.csv'


with gr.Blocks(title='Traffic Sign Recognition') as app:
    gr.Markdown('# Traffic Sign Recognition')
    with gr.Tab('Single image'):
        inp = gr.Image(type='numpy', image_mode='RGB')
        out = gr.Textbox(label='Result', lines=5)
        gr.Button('Predict').click(single, inp, out)
    with gr.Tab('Batch'):
        files = gr.File(file_count='multiple', type='filepath')
        table = gr.Dataframe()
        csv = gr.File(label='Download CSV')
        gr.Button('Predict all').click(batch, files, [table, csv])
    with gr.Tab('Model comparison'):
        gr.Dataframe(comparison)

if __name__ == '__main__':
    app.launch(share=True)
