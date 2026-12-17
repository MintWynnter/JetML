# README
## Files
* categoricalClassifier.py
*   contains code for making a categorical classifier
* configGen.py
*   contains code to generate configuration files for making a model
* crossVal.py
*   contains code to do a cross-validation of a model
* modelCreation.py
*   contains code that allows the making, training, saving, and loading of models
* organizeData.py
*   contains code to download, view, and split data
* plotting.py
*   contains code to plot loss, ROC, and confusion matrices
* predict.py
*   contains code to run predictions on a premade model
* predictionFull.py
*   contains code to run predictions on the full model
* singleDetector.py
*   contains code to make a binary classifier
* sumStats.py
*   contains code to gather summary statistics
## How to use
After ensuring all required libraries are installed, the variables at the top of categoricalClassifier.py can be modified to allow for whatever configurations you want to generate models with. All combinations of the hyperparameters will be generated, and all models will be generated, cross-validated, and saved. Running singleDetector.py in a similar way will generate the binary classifiers. Then, predictionFull.py can be run to run the entire model.
