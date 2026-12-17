from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.utils import to_categorical


def getData():
    data = fetch_openml("hls4ml_lhc_jets_hlf", parser="auto")
    X, y = data["data"], data["target"]
    return data, X, y

def viewData(data, X, y):
    print(f"Feature names: {data['feature_names']}")
    print(f"Target names: {y.dtype.categories.to_list()}")
    print(f"Shapes: {X.shape}, {y.shape}")
    print(f"Inputs: {X}")
    print(f"Targets: {y}")
    fig, axs = plt.subplots(4, 4, figsize=(40, 40))

    for ix, ax in enumerate(axs.reshape(-1)):
        feat = data["feature_names"][ix]
        bins = np.linspace(np.min(X[:][feat]), np.max(X[:][feat]), 20)
        for c in y.dtype.categories:
            ax.hist(X[y == c][feat], bins=bins, histtype="step", label=c, lw=2)
        ax.set_xlabel(feat, fontsize=20)
        ax.set_ylabel("Jets", fontsize=20)
        ax.tick_params(axis="both", which="major", labelsize=20)
        ax.legend(fontsize=20, loc="best")
    plt.tight_layout()
    plt.show(block=False)
    plt.savefig("data.png")

def splitData(X, y, s, seed):
    le = LabelEncoder()
    y_onehot = le.fit_transform(y)
    y_onehot = to_categorical(y_onehot, 5)
    X_train, X_test, y_train, y_test = train_test_split(X, y_onehot, test_size=0.2, random_state=seed)
    if s:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, le
