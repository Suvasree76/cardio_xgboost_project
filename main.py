from src.data_preprocessing import load_and_preprocess

X, y = load_and_preprocess("data/cardio_train.csv")

print(X.head())
print(y.head())