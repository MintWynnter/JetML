import json

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix
from tensorflow.python.keras.regularizers import l1

from configGen import configGen
from modelCreation import loadModel
from organizeData import getData, splitData

np.set_printoptions(threshold=np.inf)
seeds = [42]
lrs = [0.00001, 0.001, 0.1]
regs = [None, l1(0.01)]
opts = ["sgd", "adam"]
scalers = [False, True]
configurations = configGen(seeds, lrs, opts, regs, scalers)
data, X, y = getData()
d = {"model": [], "acc": [], "error rate": [], "true": []}
for i, config in enumerate(configurations):
    print(f"model {i}")
    d["model"].append(i)
    _, X_test, _, y_test, le = splitData(X, y, config["scaler"], config["seed"])
    model = loadModel(f"model{i}/model.keras")
    y_keras = model.predict(X_test, batch_size=1024, verbose=0)
    acc = accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_keras, axis=1))
    print(f"Accuracy: {acc}")
    d["acc"].append(acc)

    cm = confusion_matrix(np.argmax(y_test, axis=1), np.argmax(y_keras, axis=1))
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    class_names = ['g', 'q', 't', 'w', 'z']
    target_class = 1
    filtered_cm = np.zeros_like(cm)
    filtered_cm[:, target_class] = cm[:, target_class]
    off_diag = filtered_cm.copy()
    np.fill_diagonal(off_diag, 0)
    top_n = 1
    flat_indices = np.argsort(off_diag.ravel())[::-1][:top_n]
    row_indices, col_indices = np.unravel_index(flat_indices, off_diag.shape)
    for r, c in zip(row_indices, col_indices):
        count = off_diag[r, c]
        if count > 0:
            print(f"True: {class_names[r]} | Predicted: {class_names[c]} -> {count} error rate")
        d["error rate"].append(count)
        d["true"].append(class_names[r])


    confidence = {name: [] for name in class_names}
    max_cols = np.argmax(y_keras, axis=1)
    max_vals = y_keras[np.arange(y_keras.shape[0]), max_cols]

    for col_idx, val in zip(max_cols, max_vals):
        confidence[class_names[col_idx]].append(val)
    avgConf = {name: float(np.mean(confidence[name])) for name in class_names}
    with open(f"model{i}/confidence.json", "w") as f:
        json.dump(avgConf, f, indent=4)

errors = pd.DataFrame(d)
print(errors)
errors[errors['acc'] >= errors['acc'].quantile(0.75)].plot.bar(x="true", y="error rate", title='Top 25% q Error Rates')
plt.savefig('Top 25 q Error Rates.png')
plt.show(block=False)

