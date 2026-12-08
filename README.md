# Titanic Survival Prediction – Week 1 Internship Project

A beginner-friendly Machine Learning & AI internship project focused on **data exploration, data cleaning, categorical encoding, visualization, and preparing a dataset for prediction**.

## Project requirements covered

- Load the Titanic CSV dataset with Pandas.
- Inspect the dataset using `head()`, `info()`, `describe()`, and missing-value counts.
- Impute missing `Age` and `Fare` values with the median, and `Embarked` with the mode.
- Encode `Sex` and `Embarked`.
- Create an age-distribution visualization.
- Perform basic feature engineering.
- Export the cleaned dataset to `outputs/titanic_cleaned.csv`.
- Optionally train and evaluate a baseline survival classifier.

## 1. Project structure

```text
titanic-survival-week1/
├── data/
│   └── README.md
├── outputs/
│   └── .gitkeep
├── src/
│   └── titanic_cleaning.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Get the dataset

The source materials specify the **Titanic Dataset (Kaggle)** but do not include the actual Titanic CSV file.

1. Open the [Kaggle Titanic competition data page](https://www.kaggle.com/competitions/titanic/data).
2. Sign in to Kaggle and accept the competition rules if prompted.
3. Download the data and extract `train.csv`.
4. Place `train.csv` inside this project's `data/` folder.

The expected path is `data/train.csv`. Do not upload private credentials or Kaggle API tokens to GitHub.

## 3. Install and run

Use Python 3.9 or newer.

```bash
python -m venv .venv
```

Activate the environment:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Run the project from the repository root:

```bash
python src/titanic_cleaning.py --input data/train.csv
```

To also train and evaluate a baseline model:

```bash
python src/titanic_cleaning.py --input data/train.csv --train-model
```

If your CSV is stored elsewhere, pass its path after `--input`.

## 4. Output files

After running, the program creates:

- `outputs/titanic_cleaned.csv` – cleaned and encoded dataset.
- `outputs/age_distribution.png` – age distribution before imputation.
- `outputs/survival_by_sex.png` – survival count by sex, when `Survived` is present.
- `outputs/model_metrics.txt` – baseline model metrics, only with `--train-model`.

## 5. Cleaning decisions

| Column | Treatment |
|---|---|
| `Age` | Fill missing values with median |
| `Fare` | Fill missing values with median |
| `Embarked` | Fill missing values with most frequent value |
| `Sex` | Encode as `female = 0`, `male = 1` |
| `Embarked` | One-hot encode as `Embarked_C`, `Embarked_Q`, `Embarked_S` |
| `Name` | Extract `Title`, then remove original text column |
| `SibSp`, `Parch` | Combine into `FamilySize`; create `IsAlone` |
| `Cabin`, `Ticket` | Drop in this introductory version because they are not used by the baseline workflow |

The script checks which columns exist before applying transformations, so it can report a clear error if the input file is not the expected Titanic training dataset.

## 6. GitHub upload

1. Create a new public or private repository on GitHub, for example `titanic-survival-week1`.
2. Extract this project ZIP.
3. Open a terminal in the extracted project folder.
4. Run:

```bash
git init
git add .
git commit -m "Add Week 1 Titanic data cleaning project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/titanic-survival-week1.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use your actual repository URL.

You can also upload the extracted files through GitHub's **Add file → Upload files** option.

## 7. Before submitting

- Run the script successfully on the Kaggle `train.csv`.
- Confirm the cleaned CSV and charts are created in `outputs/`.
- Update this README with your name or internship details if your mentor requires them.
- Push the project to GitHub.
- Copy the repository URL and paste it into the Skill Nexis Week 1 assignment submission box.

## Learning note

This is an educational baseline project. The optional classifier is included to demonstrate a simple end-to-end workflow; the primary Week 1 deliverable is data cleaning and preprocessing.
