import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from modelCreation import createModel, trainModel, createSingle


def crossVal(config, X, y, le, k, i):
    kf = StratifiedKFold(n_splits=k, shuffle=True, random_state=config["seed"])
    fold_scores = []
    y_decoded = np.argmax(y, axis=-1)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_decoded), 1):
        print(f"--- Training Fold {fold}/{k} ---")

        try:
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        except:
            X_train, X_val = X[train_idx], X[val_idx]
        try:
            y_train, y_val = y[train_idx], y[val_idx]
        except:
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        if config["scaler"]:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)

        model = createModel(f"model{i}", config["opt"], config["reg"])
        #model = createSingle(f"model{i}", config["opt"], config["reg"])

        class_weight = {
            0: 1.0 / (0.25 * 2),
            1: 1.0 / (0.75 * 2)
        }
        class_weight = None
        model, history = trainModel(model, config["lr"], X_train, y_train, classWeight=class_weight)

        loss, acc, *_ = model.evaluate(X_val, y_val, verbose=0)
        print(f"Fold {fold} Validation Accuracy: {acc:.4f}")
        fold_scores.append(acc)

        tf.keras.backend.clear_session()

    acc = np.mean(fold_scores)
    std = np.std(fold_scores)
    print(f"\nMean Accuracy: {acc:.4f} (+/- {std:.4f})")
    return acc, std, fold_scores
