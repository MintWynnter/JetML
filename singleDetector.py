import os
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.preprocessing import StandardScaler

from modelCreation import saveModel, trainModel, createSingle
from organizeData import getData, splitData

data, X, y = getData()

s = True
seed = 42
X_train, X_val, y_train_full, y_val_full, le = splitData(X, y, s, seed)


class_names = ['g', 'q', 't', 'w', 'z']

for i, target_val in enumerate(class_names):
    os.makedirs(f"model{target_val}", exist_ok=True)
    y_train = np.apply_along_axis(lambda row: int(row[i]), axis=1, arr=y_train_full).reshape(-1, 1)
    y_val = np.apply_along_axis(lambda row: int(row[i]), axis=1, arr=y_val_full).reshape(-1, 1)
    print(len(y_val))
    print(np.sum(y_val == 1))

    col_idx = 0
    target_ratio = 0.75

    target_idx = np.where(y_train[:, col_idx] == 1)[0]
    other_idx = np.where(y_train[:, col_idx] != 1)[0]

    n_keep_other = int(round(len(target_idx) * (1 - target_ratio) / target_ratio))

    rng = np.random.default_rng(seed=seed)
    kept_other_idx = rng.choice(other_idx, size=n_keep_other, replace=False)

    final_idx = np.sort(np.concatenate([target_idx, kept_other_idx]))
    rebalanced_y = y_train[final_idx]
    rebalanced_X = X_train[final_idx]
    print(rebalanced_y)

    scaler = StandardScaler()
    rebalanced_X = scaler.fit_transform(rebalanced_X)
    X_val = scaler.transform(X_val)

    model = createSingle(f"model{target_val}", "adam", None)

    class_weight = {
        0: 1.0 / (0.25 * 2),
        1: 1.0 / (0.75 * 2)
    }

    model, history = trainModel(model, 0.003, rebalanced_X, rebalanced_y, classWeight=class_weight)

    y_keras = model.predict(X_val, batch_size=1024, verbose=0)
    print(y_keras)
    y_pred = (y_keras >= 0.5).astype(int)
    print(f"Accuracy: {accuracy_score(y_val, y_pred)}")

    class_names = [f'not {target_val}', f'{target_val}']

    disp = ConfusionMatrixDisplay.from_predictions(
        y_val,
        y_pred,
        normalize="true",
        display_labels=class_names,
        cmap=plt.cm.Blues
    )

    plt.title(f"model {target_val} Confusion Matrix")
    plt.savefig(f"model{target_val}/model {target_val} Confusion Matrix.png")
    plt.show(block=False)

    RocCurveDisplay.from_predictions(
        y_val,
        y_keras,
        name=f"model{target_val}",
        plot_chance_level=True,  # Adds the diagonal dashed random-guess line
    )

    plt.title(f"model {target_val} ROC Curve")
    plt.grid(alpha=0.3)
    plt.savefig(f"model{target_val}/model {target_val} ROC Curve.png")
    plt.show(block=False)

    saveModel(model)
