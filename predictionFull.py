import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

from modelCreation import loadModel
from organizeData import getData, splitData



def fullPred(classModel, binModels, X_test):
    y_class = classModel.predict(X_test, batch_size=1024, verbose=0)
    ind = np.argmax(y_class, axis=1)
    final_preds = np.argsort(y_class, axis=1)[:, -2]

    models = {
        0: binModels[0],
        1: binModels[1],
        2: binModels[2],
        3: binModels[3],
        4: binModels[4]
    }

    for mask_num, model in models.items():
        mask = (ind == mask_num)

        if np.any(mask):
            cond = .5
            preds = model.predict(X_test[mask], verbose=0).squeeze()
            preds = (preds >= cond).astype(int)
            is_one = (preds == 1)
            target_indices = np.where(mask)[0][is_one]
            final_preds[target_indices] = mask_num

    return final_preds

seed = 42

class_names = ['g', 'q', 't', 'w', 'z']

data, X, y = getData()
_, X_test, _, y_test, le = splitData(X, y, True, seed)
modelg = loadModel(f"modelg/model.keras")
modelq = loadModel(f"modelq/model.keras")
modelt = loadModel(f"modelt/model.keras")
modelw = loadModel(f"modelw/model.keras")
modelz = loadModel(f"modelz/model.keras")
modelClass = loadModel(f"model24/model.keras")

preds = fullPred(modelClass, [modelg, modelq, modelt, modelw, modelz], X_test)

print(f"Accuracy: {accuracy_score(np.argmax(y_test, axis=1), preds)}")

disp = ConfusionMatrixDisplay.from_predictions(
    np.argmax(y_test, axis=1),
    preds,
    normalize="true",
    display_labels=class_names,
    cmap=plt.cm.Blues
)

plt.title(f"Confusion Matrix")
plt.savefig(f"fullModel2/Confusion Matrix.png")
plt.show(block=False)
