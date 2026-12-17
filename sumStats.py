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
            "lr": lines[7].split(" ")[-1].strip(),
            "opt": lines[8].split(" ")[-1].strip(),
            "reg": "None" if lines[9].split(" ")[-1].strip() == "None" else "L1",
            "scaler": "No" if lines[10].split(" ")[-1].strip() == "False" else "Yes",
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

byScaler = data.pivot(index='scaler', columns=["lr", "opt", "reg"], values='Validation Accuracy')
byReg = data.pivot(index='reg', columns=["lr", "opt", "scaler"], values='Validation Accuracy')
byLr = data.pivot(index='lr', columns=["scaler", "opt", "reg"], values='Validation Accuracy')
byOpt = data.pivot(index='opt', columns=["lr", "scaler", "reg"], values='Validation Accuracy')

# Plot grouped bars
ax = byScaler.plot.bar(title='Validation Accuracy Grouped by Scaler', rot=0)
plt.savefig("Validation Accuracy Grouped by Scaler.png")
plt.show(block=False)

ax = byReg.plot.bar(title='Validation Accuracy Grouped by Regularizer', rot=0)
plt.savefig('Validation Accuracy Grouped by Regularizer.png')
plt.show(block=False)

ax = byLr.plot.bar(title='Validation Accuracy Grouped by Learning Rate', rot=0)
plt.savefig('Validation Accuracy Grouped by Learning Rate.png')
plt.show(block=False)

ax = byOpt.plot.bar(title='Validation Accuracy Grouped by Optimizer', rot=0)
plt.savefig('Validation Accuracy Grouped by Optimizer.png')
plt.show(block=False)

sortedData = data.sort_values(by='Validation Accuracy')


confidence[confidence['Validation Accuracy'] >= confidence['Validation Accuracy'].quantile(0.75)].T.plot.bar(title='Top 25% Confidence by Class')
plt.savefig('Top 25 Confidence by Class.png')
plt.show(block=False)


