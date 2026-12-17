import json
import pandas as pd
from matplotlib import pyplot as plt

rows = []
confRows = []

for i in range(24):
    with open(f"model{i}/config.txt", "r") as f:
        lines = f.readlines()
        d = {
            "model number": i,
            "Learning Rate": lines[7].split(" ")[-1].strip(),
            "Optimizer": lines[8].split(" ")[-1].strip(),
            "Regularizer": "None" if lines[9].split(" ")[-1].strip() == "None" else "L1",
            "Scaler": "No" if lines[10].split(" ")[-1].strip() == "False" else "Yes",
            "Validation Accuracy": float(lines[1].split(" ")[-1].strip()),
            "Validation STD": float(lines[2].split(" ")[-1].strip()),
        }
        with open(f"model{i}/confidence.json", "r", encoding="utf-8") as file:
            confData = json.load(file)
            confData["Validation Accuracy"] = float(lines[1].split(" ")[-1].strip())
            confRows.append(confData)
        rows.append(d)

data = pd.DataFrame(rows)
confidence = pd.DataFrame(confRows)

byScaler = data.pivot(index='Scaler', columns=["Learning Rate", "Optimizer", "Regularizer"], values='Validation Accuracy')
byReg = data.pivot(index='Regularizer', columns=["Learning Rate", "Optimizer", "Scaler"], values='Validation Accuracy')
byLr = data.pivot(index='Learning Rate', columns=["Scaler", "Optimizer", "Regularizer"], values='Validation Accuracy')
byOpt = data.pivot(index='Optimizer', columns=["Learning Rate", "Scaler", "Regularizer"], values='Validation Accuracy')

# Plot grouped bars
ax = byScaler.plot.bar(title='Validation Accuracy Grouped by Scaler', rot=0, legend=False)
plt.savefig("Validation Accuracy Grouped by Scaler.png")
plt.show(block=False)

ax = byReg.plot.bar(title='Validation Accuracy Grouped by Regularizer', rot=0, legend=False)
plt.savefig('Validation Accuracy Grouped by Regularizer.png')
plt.show(block=False)

ax = byLr.plot.bar(title='Validation Accuracy Grouped by Learning Rate', rot=0, legend=False)
plt.savefig('Validation Accuracy Grouped by Learning Rate.png')
plt.show(block=False)

ax = byOpt.plot.bar(title='Validation Accuracy Grouped by Optimizer', rot=0, legend=False)
plt.savefig('Validation Accuracy Grouped by Optimizer.png')
plt.show(block=False)

sortedData = data.sort_values(by='Validation Accuracy')


confidence[confidence['Validation Accuracy'] >= confidence['Validation Accuracy'].quantile(0.75)].T.plot.bar(title='Top 25% Confidence by Class', legend=False)
plt.savefig('Top 25 Confidence by Class.png')
plt.show(block=False)


