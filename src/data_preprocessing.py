import pandas as pd

def load_and_preprocess(path):
    # dataset load
    df = pd.read_csv(path, sep=';')

    # age ko days se years me convert
    df['age'] = df['age'] / 365

    # features aur target alag
    X = df.drop('cardio', axis=1)
    y = df['cardio']

    return X, y