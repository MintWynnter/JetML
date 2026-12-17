import keras
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Activation, BatchNormalization
from tensorflow.keras.regularizers import l1
from tensorflow.keras.optimizers import Adam

def createModel(name, optimizer, reg):
    model = Sequential(name=name)
    model.add(Dense(64, input_shape=(16,), name="fc1", kernel_regularizer=reg))
    model.add(Activation(activation="relu", name="relu1"))
    model.add(Dense(32, name="fc2"))
    model.add(Activation(activation="relu", name="relu2"))
    model.add(Dense(32, name="fc3"))
    model.add(Activation(activation="relu", name="relu3"))
    model.add(Dense(5, name="fc4"))
    model.add(Activation(activation="softmax", name="softmax"))
    model.summary()
    model.compile(optimizer=optimizer, loss=["categorical_crossentropy"], metrics=[keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc')])
    return model

def createSingle(name, optimizer, reg):
    model = Sequential(name=name)
    model.add(Dense(64, input_shape=(16,), name="fc1", kernel_regularizer=reg))
    model.add(Activation(activation="relu", name="relu1"))
    model.add(Dense(32, name="fc2"))
    model.add(Activation(activation="relu", name="relu2"))
    model.add(Dense(1, name="fc3"))
    model.add(Activation(activation="sigmoid", name="sigmoid"))
    model.summary()
    model.compile(optimizer=optimizer, loss=["binary_crossentropy"], metrics=["accuracy"])
    return model

def trainModel(model, lr, X_train, y_train, classWeight=None):
    model.optimizer.learning_rate.assign(lr)
    if classWeight is not None:
        history = model.fit(X_train, y_train, batch_size=1024, epochs=50, validation_split=0.25, shuffle=True,
                            verbose=0, class_weight=classWeight)
    else:
        history = model.fit(X_train, y_train, batch_size=1024, epochs=50, validation_split=0.25, shuffle=True,
                            verbose=0)
    return model, history

def saveModel(model):
    model.save(f"{model.name}/model.keras")

def loadModel(file):
    return load_model(file)
