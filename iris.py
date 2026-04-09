# 🌸 Iris Flower Classification - CodeAlpha Task 1

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 2: Load dataset
iris = load_iris()

# Step 3: Convert to DataFrame
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("✅ Dataset Loaded Successfully!\n")
print(df.head())

# Step 4: Define features (X) and target (y)
X = df.drop('target', axis=1)
y = df['target']

# Step 5: Split data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Create model
model = RandomForestClassifier()

# Step 7: Train model
model.fit(X_train, y_train)

# Step 8: Predict
y_pred = model.predict(X_test)

# Step 9: Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\n🎯 Accuracy:", accuracy)

# Step 10: Detailed report
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# Step 11: Visualization
plt.scatter(df.iloc[:, 0], df.iloc[:, 1], c=df['target'])
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Iris Flower Classification Visualization")
plt.show()