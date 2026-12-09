import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score

from ml.data import process_data


def train_model(X_train, y_train):
    """Fit and return a random forest classifier."""
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    return model.fit(X_train, y_train)


def compute_model_metrics(y, preds):
    """Return precision, recall, and F1 for the positive class."""
    precision = precision_score(y, preds, zero_division=0)
    recall = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    return precision, recall, f1


def inference(model, X):
    """Return the model's predictions for the processed features."""
    return model.predict(X)


def save_model(model, path):
    """Save a trained model or fitted encoder to a pickle file."""
    with open(path, "wb") as file:
        pickle.dump(model, file)


def load_model(path):
    """Load a saved model or fitted encoder from a pickle file."""
    with open(path, "rb") as file:
        return pickle.load(file)


def performance_on_categorical_slice(
    data, column_name, slice_value, categorical_features, label, encoder, lb, model
):
    """Return precision, recall, and F1 for one category in the evaluation data."""
    slice_data = data.loc[data[column_name] == slice_value]
    X_slice, y_slice, _, _ = process_data(
        slice_data,
        categorical_features=categorical_features,
        label=label,
        training=False,
        encoder=encoder,
        lb=lb,
    )
    preds = inference(model, X_slice)
    return compute_model_metrics(y_slice, preds)
