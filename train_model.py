from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

# DO NOT MODIFY
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def main():
    """Train and evaluate the Census salary classifier."""
    project_path = Path(__file__).resolve().parent
    data = pd.read_csv(project_path / "data" / "census.csv")

    train, test = train_test_split(
        data,
        test_size=0.20,
        random_state=42,
        stratify=data["salary"],
    )

    X_train, y_train, encoder, lb = process_data(
        train,
        categorical_features=cat_features,
        label="salary",
        training=True,
    )

    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model = train_model(X_train, y_train)

    model_dir = project_path / "model"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "model.pkl"
    save_model(model, model_path)
    save_model(encoder, model_dir / "encoder.pkl")
    save_model(lb, model_dir / "label_binarizer.pkl")

    model = load_model(model_path)
    preds = inference(model, X_test)
    precision, recall, f1 = compute_model_metrics(y_test, preds)
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")

    slice_path = project_path / "slice_output.txt"

    with slice_path.open("w", encoding="utf-8") as report:
        for column in cat_features:
            for value in sorted(test[column].unique()):
                count = test[column].eq(value).sum()
                precision, recall, f1 = performance_on_categorical_slice(
                    data=test,
                    column_name=column,
                    slice_value=value,
                    categorical_features=cat_features,
                    label="salary",
                    encoder=encoder,
                    lb=lb,
                    model=model,
                )
                print(f"{column}: {value}, Count: {count:,}", file=report)
                print(
                    f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}",
                    file=report,
                )


if __name__ == "__main__":
    main()
