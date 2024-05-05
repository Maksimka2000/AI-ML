
import pandas as pd
import numpy as np
import keras
import matplotlib.pyplot as plt
from keras.models import Model
from keras.layers import Input, Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from keras.src.layers import BatchNormalization
from keras.utils import plot_model
from keras.datasets import fashion_mnist
# Visualisation
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from tensorflow.image import resize_with_pad

import seaborn as sns
import tensorflow as tf
from keras import datasets, layers, models
from keras.utils import plot_model, to_categorical
from keras.callbacks import EarlyStopping
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from sklearn.metrics import confusion_matrix, classification_report
import itertools
import os
from keras.datasets import cifar10





# Load data
(x_train, y_train), (x_test, y_test) = cifar10.load_data()


# Definition of class labels
labels = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]
# Data preprocessing
# Convert to float32, models often perform better with numerical data in float form.
# Normalize data to range [0, 1]
# Reshape data for CNN input (add channel dimension)
# Reshape and resize
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)
x_train = resize_with_pad(x_train, 32, 32)
x_test = resize_with_pad(x_test, 32, 32)
x_train = np.repeat(x_train, 3, axis=-1)
x_test = np.repeat(x_test, 3, axis=-1)

# Normalize pixel values
x_train = x_train.astype('float32') / 255
x_test = x_test.astype('float32') / 255


# Convert labels to categories
# One-hot encoding on the training label set
# Convert class labels into binary form as vectors of zeros and ones
# 3 -> [0. 0. 0. 1. 0. 0. 0. 0. 0. 0.]
num_classes = 10
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

# Define model using Functional API
# Conv2D(number of filters,...)
inputs = Input(shape=(32, 32, 3))
x = Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_uniform')(inputs)
x = BatchNormalization()(x)
x = Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Dropout(0.3)(x)

x = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Dropout(0.3)(x)

x = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = MaxPooling2D((2, 2))(x)
x = Flatten()(x)
x = Dense(128, activation='relu', kernel_initializer='he_uniform')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
outputs = Dense(10, activation='softmax')(x)
model = Model(inputs=inputs, outputs=outputs)

# Compile the model
# 'categorical_crossentropy' average of the logarithm of predicted probabilities for the true class
# Adam Optimizer utilizes adaptive moment estimation to efficiently adjust model weights during training
optimizer = Adam(learning_rate=0.005)
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
# batch_size number of training samples used for one weight update of the model during one training iteration
history = model.fit(x_train, y_train, batch_size=1000, epochs=30, verbose='auto', validation_data=(x_test, y_test))


# Creating a plot with history
df = pd.DataFrame(history.history)
ax = df.plot()
# Save the plot to a file
fig = ax.get_figure()
fig.savefig('history_plot.png')
# Model evaluation
loss, accuracy = model.evaluate(x_test, y_test, verbose='auto')
print('Test loss:', loss)
print('Test accuracy:', accuracy)


# Exporting CNN model
model.save("my_model_fashion_mnist.keras")

# Model visualization
model.summary()
plot_model(model, to_file='model_plot.png', show_shapes=True, show_layer_names=True)





# Displaying misclassified examples
predictions = np.argmax(model.predict(x_test), axis=1);
y_test_flat = np.argmax(y_test, axis=1);
incorrect_indices = np.nonzero(predictions != y_test_flat)[0]

for i in range(5):
    idx = incorrect_indices[i]
    print("Misclassified example number", i+1)
    plt.imshow(x_test[idx].reshape(28, 28), cmap='gray')
    plt.xlabel(f"True label:  {labels[y_test_flat[idx]]}, Predicted label:  {labels[predictions[idx]]}")
    plt.show()



# Creating a confusion matrix
cm = confusion_matrix(y_test_flat, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)

# Creating the plot
fig, ax = plt.subplots(figsize=(10, 10))
disp = disp.plot(xticks_rotation='vertical', ax=ax, cmap='summer')

# Save the plot to a file
plt.savefig('confusion_matrix.png')
plt.show()

