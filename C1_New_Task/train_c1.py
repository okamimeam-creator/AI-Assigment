import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Paths
base_dir = os.path.abspath(os.path.dirname(__file__))
data_path = os.path.join(base_dir, 'data', 'data.csv')
model_dir = os.path.join(base_dir, 'model')
fig_dir = os.path.join(base_dir, 'figures')

# Ensure directories exist
os.makedirs(model_dir, exist_ok=True)
os.makedirs(fig_dir, exist_ok=True)

# Load data
df = pd.read_csv(data_path)
X = df[['feature1', 'feature2']]
y = df['label']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
model_path = os.path.join(model_dir, 'C1_model.pkl')
joblib.dump(model, model_path)
print('Model saved to', model_path)

# Predict & evaluate (optional)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
print('Accuracy:', acc)
print(report)

# Save figure
fig_path = os.path.join(fig_dir, 'fig1_scatter.png')
plt.figure(figsize=(6,4))
plt.scatter(df['feature1'], df['feature2'], c=df['label'], cmap='bwr', edgecolor='k')
plt.xlabel('feature1')
plt.ylabel('feature2')
plt.title('Feature scatter colored by label')
plt.savefig(fig_path)
plt.close()
print('Figure saved to', fig_path)
