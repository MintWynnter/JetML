from crossVal import crossVal
from organizeData import getData, viewData, splitData
from modelCreation import createModel, trainModel, saveModel
from plotting import plot_confusion_matrix, plot_model_history, make_roc
from sklearn.metrics import accuracy_score, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
from configGen import configGen
from tensorflow.keras.regularizers import l1
import tensorflow as tf
import os

k = 5
seeds = [42]
lrs = [0.00001, 0.001, 0.1]
regs = [None, l1(0.01)]
opts = ["sgd", "adam"]
scalers = [False, True]
configurations = configGen(seeds, lrs, opts, regs, scalers)

data, X, y = getData()
viewData(data, X, y)

for i, config in enumerate(configurations):
    print(config)
    os.makedirs(f"model{i}", exist_ok=True)
    np.random.seed(config["seed"])
    tf.random.set_seed(config["seed"])
    X_train, X_test, y_train, y_test, le = splitData(X, y, config["scaler"], config["seed"])

    acc, std, foldScores = crossVal(config, X_train, y_train, le, k, i)

    model = createModel(f"model{i}", config["opt"], config["reg"])
    model, history = trainModel(model, config["lr"], X_train, y_train)

    plot_model_history(history, f"model{i}/history")

    y_keras = model.predict(X_test, batch_size=1024, verbose=0)
    print(f"Accuracy: {accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_keras, axis=1))}")

    plt.figure(figsize=(5, 5))
    plot_confusion_matrix(y_test, y_keras, classes=le.classes_, normalize=True, title=f"model{i}/Confusion matrix, model{i}")

    plt.figure(figsize=(5, 5))
    make_roc(y_test, y_keras, le.classes_, title=f"model{i}/Receiver Operating Characteristic (ROC), model{i}")

    saveModel(model)
    with open(f"model{i}/config.txt", "w") as f:
        f.write(f"Accuracy (one model): {accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_keras, axis=1))}\n")
        f.write(f"Mean Accuracy in k Folds Cross Validation: {acc}\n")
        f.write(f"Standard Deviation of Accuracy in k Folds Cross Validation: {std}\n")
        f.write(f"k Fold Scores: {foldScores}\n")
        f.write("\n\n")
        for key, value in config.items():
            f.write(f"{key}: {value}\n")

