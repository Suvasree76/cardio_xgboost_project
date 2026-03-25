from sklearn.metrics import accuracy_score, classification_report
import joblib

from data_preprocessing import load_and_preprocess
from sklearn.model_selection import train_test_split

# load data
X, y = load_and_preprocess("data/cardio_train.csv")

# split same way
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# load trained model
model = joblib.load("models/xgboost_model.pkl")

# prediction
y_pred = model.predict(X_test)

# accuracy
print("Accuracy:", accuracy_score(y_test, y_pred) * 100)

# detailed report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n", cm)

plt.imshow(cm, interpolation='nearest')
plt.title("Confusion Matrix")
plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()