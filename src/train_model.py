from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import joblib

from data_preprocessing import load_and_preprocess
# load data
X, y = load_and_preprocess("data/cardio_train.csv")

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model
model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# training
model.fit(X_train, y_train)

# save model
joblib.dump(model, "models/xgboost_model.pkl")

print("Model trained and saved!")