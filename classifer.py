from tensorflow.keras.layers import  Flatten, Reshape
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from tensorflow.keras import layers
from keras.layers import Embedding, Conv1D, MaxPooling1D, Dense
from keras.layers import Dense, Dropout, Flatten
from confusion_mat import *
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, Activation, Add, AveragePooling1D, Flatten, Dense
from keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
import pandas as pd
from tensorflow.keras.layers import Input, Conv1D, BatchNormalization, Activation, AveragePooling1D, Flatten, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout



def basic_block(x, filters):
    """
    A basic block for ResNet with skip connection.
    """
    shortcut = x

    x = Conv1D(filters, kernel_size=3, padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    x = Conv1D(filters, kernel_size=3, padding='same')(x)
    x = BatchNormalization()(x)

    # Add the shortcut
    x = layers.add([x, shortcut])
    x = Activation('relu')(x)

    return x


def resnet(X_train, Y_train, X_test, Y_test):
    """
    ResNet model for numerical data
    """
    # Convert DataFrame to NumPy arrays if needed
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values

    # Reshaping data if needed
    if len(X_train.shape) == 2:
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    inputs = Input(shape=X_train.shape[1:])

    # Initial convolutional layer
    x = Conv1D(64, kernel_size=3, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    # Stack of residual blocks
    x = basic_block(x, filters=64)
    x = basic_block(x, filters=64)

    # Average pooling and flatten
    x = AveragePooling1D(pool_size=2)(x)
    x = Flatten()(x)

    # Output layer
    outputs = Dense(19, activation='softmax')(x)  # Adjust activation based on task (softmax for classification)

    model = Model(inputs=inputs, outputs=outputs)

    # Compile the model
    model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(), metrics=['accuracy'])

    # Train the model
    model.fit(X_train, Y_train, epochs=100, batch_size=86, validation_data=(X_test, Y_test), verbose=1)

    # Make predictions
    y_pred = np.argmax(model.predict(X_test), axis=1)
    y_pred = y_pred.astype(int)
    Y_test = Y_test.astype(int)
    cm=multi_confu_matrix(Y_test, y_pred)

    return y_pred, cm # Assuming multi_confu_matrix is defined elsewhere


def SVM(X_train, Y_train, X_test, Y_test):
    # Convert NumPy arrays to pandas DataFrames
    if isinstance(X_train, np.ndarray):
        X_train = pd.DataFrame(X_train)
    if isinstance(X_test, np.ndarray):
        X_test = pd.DataFrame(X_test)

    # Convert column names to string type
    X_train.columns = X_train.columns.astype(str)
    X_test.columns = X_test.columns.astype(str)

    # Drop columns with all NaN values
    X_train = X_train.dropna(axis=1, how='all')
    X_test = X_test.dropna(axis=1, how='all')

    # Handle missing values by imputing with the mean
    imputer = SimpleImputer(strategy='mean')
    X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
    X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

    # Convert to NumPy arrays for SVM
    X_train = X_train.to_numpy()
    X_test = X_test.to_numpy()

    # Ensure Y_train is a writable array
    if isinstance(Y_train, pd.Series) or isinstance(Y_train, pd.DataFrame):
        Y_train = Y_train.to_numpy().ravel()  # Flatten to 1D

    Y_train = Y_train.copy()  # Ensure it's writable

    # Initialize SVM classifier
    svm_classifier = SVC(kernel='rbf', gamma='scale', probability=True, random_state=3)

    # Train the classifier
    svm_classifier.fit(X_train, Y_train)

    # Predict on the test set
    y_predict = svm_classifier.predict(X_test)

    # Calculate confusion matrix
    y_pred = y_predict.astype(int)
    Y_test = Y_test.astype(int)
    conf_matrix = multi_confu_matrix(Y_test, y_pred)

    return y_predict, conf_matrix

def vgg_net(X_train, y_train, X_test, y_test):
    # Convert DataFrames to numpy arrays if necessary
    X_train = X_train.values if isinstance(X_train, pd.DataFrame) else X_train
    X_test = X_test.values if isinstance(X_test, pd.DataFrame) else X_test

    # Ensure the data is in the correct shape
    # If the data is 2D, we need to reshape it to (samples, height, width, channels)
    if len(X_train.shape) == 2:
        X_train_scaled = X_train.reshape(X_train.shape[0], X_train.shape[1], 1, 1)
        X_test_scaled = X_test.reshape(X_test.shape[0], X_test.shape[1], 1, 1)

    # Define the neural network architecture (VGG-like)
    input_shape = (X_train_scaled.shape[1], X_train_scaled.shape[2], X_train_scaled.shape[3])

    # Define input layer
    input_layer = Input(shape=input_shape)

    # Block 1
    x = Conv2D(64, (3, 3), activation='relu', padding='same', name='block1_conv1')(input_layer)
    x = Conv2D(64, (3, 3), activation='relu', padding='same', name='block1_conv2')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block1_pool')(x)

    # Block 2
    x = Conv2D(128, (3, 3), activation='relu', padding='same', name='block2_conv1')(x)
    x = Conv2D(128, (3, 3), activation='relu', padding='same', name='block2_conv2')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block2_pool')(x)

    # Block 3
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv1')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv2')(x)
    x = Conv2D(256, (3, 3), activation='relu', padding='same', name='block3_conv3')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block3_pool')(x)

    # Block 4
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block4_conv1')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block4_conv2')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block4_conv3')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block4_pool')(x)

    # Block 5
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block5_conv1')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block5_conv2')(x)
    x = Conv2D(512, (3, 3), activation='relu', padding='same', name='block5_conv3')(x)
    x = MaxPooling2D((2, 2), strides=(2, 2), padding='same', name='block5_pool')(x)

    # Flatten the feature map
    x = Flatten(name='flatten')(x)

    # Fully Connected layers
    x = Dense(4096, activation='relu', name='fc1')(x)
    x = Dense(4096, activation='relu', name='fc2')(x)
    output_layer = Dense(len(np.unique(y_train)), activation='softmax', name='output')(x)

    # Create the model
    model = Model(inputs=input_layer, outputs=output_layer)

    # Compile the model
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='sparse_categorical_crossentropy', metrics=['accuracy'])


    # Train the model
    model.fit(X_train_scaled, y_train, epochs=100, batch_size=128, validation_split=0.1, verbose=1)

    # Predict labels for the test set
    y_pred = model.predict(X_test_scaled)

    # Convert the predicted probabilities to class labels
    y_pred_labels = np.argmax(y_pred, axis=1)
    y_pred = y_pred_labels.astype(int)
    y_test = y_test.astype(int)
    # Compute confusion matrix
    confusion_mat = confu_matrix(y_test, y_pred)

    return y_pred, confusion_mat




def Dcnn(X_train, Y_train, X_test, Y_test):
    # Convert DataFrames to NumPy arrays
    X_train = X_train.to_numpy()
    X_test = X_test.to_numpy()

    # Print the shape of the datasets
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)

    # Reshape to match expected input shape for CNN (height, width, channels)
    height, width = X_train.shape[1], 1  # Adjust based on your input feature size
    X_train = X_train.reshape((X_train.shape[0], height, width))
    X_test = X_test.reshape((X_test.shape[0], height, width))

    model = Sequential()
    # Add Convolutional layers
    model.add(Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=(height, width)))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Dropout(0.2))
    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(16, activation='softmax'))

    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    # Train the model and get training history
    history = model.fit(X_train, Y_train, epochs=100, batch_size=8, validation_data=(X_test, Y_test), verbose=1)

    y_predict = np.argmax(model.predict(X_test), axis=1)
    Y_test = Y_test.astype(int)
    y_pred = y_predict.astype(int)
    cm=multi_confu_matrix(Y_test, y_pred)

    return y_predict, cm




# Define the Tent chaotic function for dropout adaptation
def tent_chaotic(dropout_rate):
    if dropout_rate < 0.7:
        return dropout_rate / 0.7
    else:
        adapted_rate = (10 / 3) * (1 - dropout_rate)
        # Ensure the adapted rate is clamped between 0 and 0.99
        return max(0.0, min(adapted_rate, 0.99))  # Clamp to [0, 0.99]


# Define the RNN model
def IRNN(x_train, y_train, x_test, y_test):
    # Standardize the input features
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    # Reshape data for RNN input
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], 1)
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], 1)

    # Create a Sequential model
    model = Sequential()
    initial_dropout_rate = 0.7

    # RNN layer with dropout
    model.add(SimpleRNN(64, activation='relu', input_shape=(x_train.shape[1], 1)))

    # Apply dropout using the Tent chaotic function
    dropout_rate = tent_chaotic(initial_dropout_rate)
    model.add(Dropout(dropout_rate))  # Add dropout layer

    # Output layer
    model.add(Dense(2, activation='softmax'))

    # Compile the model
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    # Train the model
    model.fit(x_train, y_train, epochs=100, batch_size=16, validation_split=0.2, verbose=1)

    # Make predictions on the test data
    y_pred = np.argmax(model.predict(x_test), axis=1)
    y_test = y_test.astype(int)
    y_pred = y_pred.astype(int)
    # Compute confusion matrix
    cm = multi_confu_matrix(y_test, y_pred)


    return y_pred, cm
