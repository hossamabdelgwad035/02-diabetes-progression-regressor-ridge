
import numpy as np
import pandas as pd

from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    KFold
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Load dataset
dataset = load_diabetes(as_frame=True)

X = dataset.data
y = dataset.target


# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Dataset information
print("=" * 60)
print("DIABETES PROGRESSION REGRESSOR - MODEL EVALUATION")
print("=" * 60)

print(f"Total samples: {len(X)}")
print(f"Number of features: {X.shape[1]}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# Alpha values to evaluate
alpha_values = [0.0, 0.1, 1.0, 10.0]

results = []


# Cross-validation configuration
cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Train and evaluate models
for alpha in alpha_values:

    model = Ridge(alpha=alpha)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="r2"
    )

    results.append({
        "Alpha": alpha,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "Test R2": r2,
        "CV Mean R2": cv_scores.mean(),
        "CV Std": cv_scores.std()
    })

    print("\n" + "-" * 60)
    print(f"Alpha: {alpha}")
    print("-" * 60)

    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"Test R2: {r2:.4f}")

    print(f"CV Scores: {np.round(cv_scores, 4)}")
    print(f"CV Mean R2: {cv_scores.mean():.4f}")
    print(f"CV Std: {cv_scores.std():.4f}")


# Display comparison table
results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(results_df.round(4).to_string(index=False))


# Select best alpha based on training cross-validation
best_model = results_df.loc[
    results_df["CV Mean R2"].idxmax()
]

print("\n" + "=" * 60)
print("BEST ALPHA BASED ON CROSS-VALIDATION")
print("=" * 60)

print(f"Best Alpha: {best_model['Alpha']}")
print(f"CV Mean R2: {best_model['CV Mean R2']:.4f}")
print(f"Test R2: {best_model['Test R2']:.4f}")
print(f"Test RMSE: {best_model['RMSE']:.4f}")
