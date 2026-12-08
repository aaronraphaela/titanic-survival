"""Week 1 Titanic data cleaning and optional baseline classification project."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")  # Allows saving charts in terminals and headless environments.
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load a CSV and validate that it resembles the Titanic training dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Download Kaggle's Titanic train.csv and place it in the data/ folder. "
            "See data/README.md."
        )

    df = pd.read_csv(csv_path)
    required = {"Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "This does not look like the expected Titanic training CSV. "
            f"Missing columns: {', '.join(sorted(missing))}"
        )
    return df


def explore_dataset(df: pd.DataFrame) -> None:
    """Print the basic Pandas exploration requested in the assignment."""
    print("\n--- First five rows ---")
    print(df.head())
    print("\n--- Dataset information ---")
    df.info()
    print("\n--- Descriptive statistics ---")
    print(df.describe(include="all").T)
    print("\n--- Missing values ---")
    print(df.isnull().sum().sort_values(ascending=False))


def create_visualizations(df: pd.DataFrame, output_dir: Path) -> None:
    """Save age distribution and, if possible, survival-by-sex charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    if "Age" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.histplot(data=df, x="Age", bins=30, kde=True, ax=ax)
        ax.set_title("Titanic Passenger Age Distribution")
        ax.set_xlabel("Age")
        ax.set_ylabel("Number of passengers")
        fig.tight_layout()
        fig.savefig(output_dir / "age_distribution.png", dpi=150)
        plt.close(fig)

    if {"Sex", "Survived"}.issubset(df.columns):
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.countplot(data=df, x="Sex", hue="Survived", ax=ax)
        ax.set_title("Survival Count by Sex")
        ax.set_xlabel("Sex")
        ax.set_ylabel("Number of passengers")
        ax.legend(title="Survived", labels=["No", "Yes"])
        fig.tight_layout()
        fig.savefig(output_dir / "survival_by_sex.png", dpi=150)
        plt.close(fig)


def extract_title(name: str) -> str:
    """Extract a passenger title from the Name field."""
    if not isinstance(name, str) or "," not in name or "." not in name:
        return "Unknown"
    title = name.split(",", maxsplit=1)[1].split(".", maxsplit=1)[0].strip()
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    return title if title in common_titles else "Other"


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values, encode categories, and create simple features."""
    cleaned = df.copy()

    # Numeric imputation: median is less affected by extreme values than mean.
    for column in ("Age", "Fare"):
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    # Categorical imputation using the most frequent Embarked value.
    if "Embarked" in cleaned.columns and cleaned["Embarked"].isna().any():
        mode_values = cleaned["Embarked"].mode(dropna=True)
        fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
        cleaned["Embarked"] = cleaned["Embarked"].fillna(fill_value)

    # Encode Sex as a binary numeric feature.
    if "Sex" in cleaned.columns:
        cleaned["Sex"] = (
            cleaned["Sex"].astype(str).str.lower().map({"female": 0, "male": 1})
        )

    # One-hot encode Embarked, retaining a consistent set of columns.
    if "Embarked" in cleaned.columns:
        embarked = pd.get_dummies(
            cleaned["Embarked"], prefix="Embarked", dtype=int
        )
        for category in ("C", "Q", "S"):
            column = f"Embarked_{category}"
            if column not in embarked.columns:
                embarked[column] = 0
        cleaned = pd.concat([cleaned.drop(columns=["Embarked"]), embarked], axis=1)

    # Simple features derived from the supplied passenger fields.
    if {"SibSp", "Parch"}.issubset(cleaned.columns):
        cleaned["FamilySize"] = cleaned["SibSp"] + cleaned["Parch"] + 1
        cleaned["IsAlone"] = (cleaned["FamilySize"] == 1).astype(int)

    if "Name" in cleaned.columns:
        cleaned["Title"] = df["Name"].apply(extract_title)
        cleaned = pd.get_dummies(cleaned, columns=["Title"], prefix="Title", dtype=int)

    # These high-cardinality/free-text fields are not used in this beginner baseline.
    drop_columns = [c for c in ("Cabin", "Ticket", "Name") if c in cleaned.columns]
    cleaned = cleaned.drop(columns=drop_columns)

    # Ensure missing numeric values are not silently left in the exported data.
    for column in cleaned.select_dtypes(include="number").columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    return cleaned


def train_baseline_model(cleaned: pd.DataFrame, output_dir: Path) -> None:
    """Train and evaluate a simple Random Forest baseline, if requested."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split

    if "Survived" not in cleaned.columns:
        raise ValueError("The input dataset must contain the Survived target column.")

    model_data = cleaned.dropna(subset=["Survived"]).copy()
    y = model_data.pop("Survived").astype(int)
    X = model_data.drop(columns=["PassengerId"], errors="ignore")

    # Model inputs must be numeric. This dataset's engineered features are numeric.
    X = X.select_dtypes(include="number").fillna(0)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "model_metrics.txt"
    metrics_path.write_text(
        f"Baseline Random Forest\nAccuracy: {accuracy:.4f}\n\n"
        f"Classification report:\n{report}\n"
        f"Confusion matrix:\n{matrix}\n",
        encoding="utf-8",
    )
    print(f"\nBaseline test accuracy: {accuracy:.4f}")
    print(f"Detailed metrics saved to: {metrics_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Clean the Kaggle Titanic dataset and optionally train a baseline model."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "train.csv",
        help="Path to Kaggle Titanic train.csv (default: data/train.csv)",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Train and evaluate an optional Random Forest baseline classifier.",
    )
    args = parser.parse_args()

    input_path = args.input if args.input.is_absolute() else Path.cwd() / args.input
    output_dir = PROJECT_ROOT / "outputs"

    try:
        df = load_dataset(input_path)
        explore_dataset(df)
        create_visualizations(df, output_dir)
        cleaned = clean_dataset(df)

        output_dir.mkdir(parents=True, exist_ok=True)
        output_csv = output_dir / "titanic_cleaned.csv"
        cleaned.to_csv(output_csv, index=False)

        print(f"\nCleaned dataset saved to: {output_csv}")
        print(f"Cleaned dataset shape: {cleaned.shape}")
        print("\nRemaining missing values:")
        print(cleaned.isnull().sum()[cleaned.isnull().sum() > 0])

        if args.train_model:
            train_baseline_model(cleaned, output_dir)

        print("\nProject completed successfully.")
        return 0

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
