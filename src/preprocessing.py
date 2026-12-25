"""Feature preparation and train/validation/test splitting."""
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

TARGET = "Class"

def split_data(df, test_size=0.20, validation_size=0.20, random_state=42):
    """Create stratified train, validation and test partitions.

    validation_size is the fraction of the remaining development set.
    The test set is held back until final evaluation.
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev,
        y_dev,
        test_size=validation_size,
        stratify=y_dev,
        random_state=random_state,
    )
    return X_train, X_valid, X_test, y_train, y_valid, y_test

def make_preprocessor(feature_names):
    """Scale Time and Amount; retain PCA-transformed V features as supplied."""
    scale_columns = [c for c in ["Time", "Amount"] if c in feature_names]
    passthrough_columns = [c for c in feature_names if c not in scale_columns]

    transformers = []
    if scale_columns:
        transformers.append(("scale", StandardScaler(), scale_columns))
    if passthrough_columns:
        transformers.append(("keep", "passthrough", passthrough_columns))

    return ColumnTransformer(transformers=transformers, remainder="drop")

def make_pipeline(model, feature_names):
    """Bundle preprocessing and estimator to prevent train/predict mismatch."""
    return Pipeline([
        ("preprocessor", make_preprocessor(feature_names)),
        ("classifier", model),
    ])
