"""Unzip GTSRB, build train/test tables and feature matrices."""
import glob
import os
import zipfile

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from features import extract_features


def unzip_all(src, dst):
    for z in glob.glob(f'{src}/*.zip'):
        name = os.path.splitext(os.path.basename(z))[0]
        print('Unzipping:', name)
        with zipfile.ZipFile(z) as f:
            f.extractall(f'{dst}/{name}')


def find_train(root):
    """Training images live in folders named by class id; file prefix = track id."""
    rows = []
    for p in glob.glob(f'{root}/**/*.ppm', recursive=True):
        folder = os.path.basename(os.path.dirname(p))
        if folder.isdigit():
            track = os.path.basename(p).split('_')[0]
            rows.append((p, int(folder), f'{folder}_{track}'))
    return pd.DataFrame(rows, columns=['path', 'label', 'group'])


def load_tables(src, dst):
    train_df = find_train(dst)
    if train_df.empty:
        train_df = find_train(f'{src}/Training')
    images = {os.path.basename(p): p
              for p in glob.glob(f'{dst}/**/*.ppm', recursive=True)
              if not os.path.basename(os.path.dirname(p)).isdigit()}
    gt = pd.read_csv(f'{src}/Ground_Truth/GT-final_test.csv', sep=';')
    gt['path'] = gt['Filename'].map(images)
    test_df = gt.dropna(subset=['path']).rename(columns={'ClassId': 'label'})
    return train_df, test_df[['path', 'label']]


def build_features(df):
    X, y, groups, bad = [], [], [], 0
    for row in tqdm(df.itertuples(), total=len(df)):
        img = cv2.imread(row.path)
        if img is None:  # data cleaning: skip corrupted files
            bad += 1
            continue
        X.append(extract_features(img))
        y.append(row.label)
        groups.append(getattr(row, 'group', ''))
    print('Corrupted images:', bad)
    return np.array(X), np.array(y), np.array(groups)
