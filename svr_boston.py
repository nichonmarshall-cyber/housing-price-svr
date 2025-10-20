"""
M5 Assignment – Estimating Housing Prices using Support Vector Machine
Author: Nicholas Marshall
Description:
This program uses Support Vector Regression (SVR) with a linear kernel to estimate housing prices
based on the Boston Housing dataset. The dataset is imported from its original source and shuffled
to avoid bias. The model is evaluated using regression metrics (MSE, EVS) and classification metrics
(confusion matrix, classification report) after binarizing prices based on a threshold of 25.0.
"""
# --- Import required packages ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.utils import shuffle
from sklearn.svm import SVR
from sklearn.metrics import(confusion_matrix, classification_report, mean_squared_error,explained_variance_score)
from sklearn.model_selection import train_test_split

#--- Load and prepare dataset---
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2,2]

#--- Shuffle the data to remove any order bias. ---
X, y = shuffle(data, target, random_state=7 )

X_train,X_test,y_train,y_test = train_test_split(X, y, test_size= 0.2, random_state=7)

# --- Create and train the Support Vector Regressor ---
sv_regressor = SVR(kernel='linear')
sv_regressor.fit(X_train, y_train)

# --- Predict housing prices using the trained model ---
y_test_pred = sv_regressor.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_test_pred))
print("Explained Variance Score:", explained_variance_score(y_test,y_test_pred))

# Houses priced >= 25.0 are considered “high value” (1), otherwise “low value” (0)
threshold = 25.0
y_pred_label = (y_test_pred >= threshold).astype(int)
y_test_label = (y_test >= threshold).astype(int)

#---Generate and display confusion matrix---
confusion_mat = confusion_matrix(y_test_label, y_pred_label)
print("Confusion Matrix:\n", confusion_mat)

plt.imshow(confusion_mat, interpolation='nearest', cmap=plt.cm.gray)
plt.title('Confusion matrix')
plt.colorbar()
ticks = np.arange(2)
plt.xticks(ticks, ticks)
plt.yticks(ticks, ticks)
plt.ylabel('True labels')
plt.xlabel('Predicted labels')
plt.show()

#--- Print classification report --- 
print("\nClassification Report:\n", classification_report(y_test_label, y_pred_label))