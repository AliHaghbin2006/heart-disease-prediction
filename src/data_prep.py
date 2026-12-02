"""جدا کردن train/test و استانداردسازی."""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import TEST_SIZE, RANDOM_STATE


def split_and_scale(df):
    X = df.drop(columns="disease")
    y = df["disease"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(X_train.shape, X_test.shape)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)   # فقط روی train fit می‌شود
    X_test_s = scaler.transform(X_test)
    return X, X_train, X_test, X_train_s, X_test_s, y_train, y_test
