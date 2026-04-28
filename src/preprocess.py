# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df[df["age"] > 0]
    past_due_cols = [
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate"
    ]
    for col in past_due_cols:
        df[col] = df[col].clip(upper=10)
    df["RevolvingUtilizationOfUnsecuredLines"] = \
        df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=1.0)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=1.0)
    return df

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(
        df["MonthlyIncome"].median()
    )
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(
        df["NumberOfDependents"].median()
    )
    return df

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Income
    df["MonthlyIncome_log"] = np.log1p(df["MonthlyIncome"])
    df["IncomePerDependent"] = df["MonthlyIncome"] / (df["NumberOfDependents"] + 1)
    df["IncomePerDependent_log"] = np.log1p(df["IncomePerDependent"])

    # Delinquency
    df["TotalPastDue"] = (
        df["NumberOfTime30-59DaysPastDueNotWorse"] +
        df["NumberOfTime60-89DaysPastDueNotWorse"] +
        df["NumberOfTimes90DaysLate"]
    )
    df["EverSeriouslyLate"] = (df["NumberOfTimes90DaysLate"] > 0).astype(int)
    df["DelinquencyRatio"] = df["TotalPastDue"] / (
        df["NumberOfOpenCreditLinesAndLoans"] + 1
    )

    # Debt & credit
    df["DebtToIncome"] = df["DebtRatio"] / (df["MonthlyIncome_log"] + 1e-5)
    df["CreditStress"] = (
        df["RevolvingUtilizationOfUnsecuredLines"] * df["DebtRatio"]
    )
    df["HighUtilization"] = (
        df["RevolvingUtilizationOfUnsecuredLines"] > 0.8
    ).astype(int)

    # Age
    df["AgeGroup"] = pd.cut(
        df["age"], bins=[0, 25, 35, 50, 65, 120], labels=[0, 1, 2, 3, 4]
    ).astype(int)
    df["YoungHighUtilization"] = (
        (df["age"] < 30) & (df["RevolvingUtilizationOfUnsecuredLines"] > 0.5)
    ).astype(int)

    # Credit exposure
    df["TotalCreditExposure"] = (
        df["NumberOfOpenCreditLinesAndLoans"] + df["NumberRealEstateLoansOrLines"]
    )
    df["CreditLinesPerAge"] = df["TotalCreditExposure"] / (df["age"] + 1)

    # Cleanup
    df.drop(columns=["MonthlyIncome", "IncomePerDependent"], inplace=True)
    return df

def split_and_scale(df: pd.DataFrame):
    X = df.drop(columns=["SeriousDlqin2yrs"])
    y = df["SeriousDlqin2yrs"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    # Save feature names for API
    joblib.dump(X.columns.tolist(), "models/feature_names.pkl")

    return X_train_sc, X_val_sc, X_test_sc, \
           y_train, y_val, y_test, X.columns.tolist()

def apply_smote(X_train, y_train):
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"After SMOTE — 0: {(y_res==0).sum():,}  1: {(y_res==1).sum():,}")
    return X_res, y_res

def run_pipeline(raw_path: str = "data/raw/cs-training.csv"):
    print("Loading...")
    df = load_data(raw_path)
    print("Cleaning...")
    df = clean_data(df)
    print("Imputing...")
    df = impute_missing(df)
    print("Engineering features...")
    df = engineer_features(df)

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/clean.csv", index=False)
    print(f"Saved data/processed/clean.csv  ({df.shape})")

    print("Splitting & scaling...")
    X_train, X_val, X_test, y_train, y_val, y_test, cols = split_and_scale(df)

    print("Applying SMOTE...")
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    print(f"\nPipeline complete!")
    print(f"   Train : {X_train_res.shape}")
    print(f"   Val   : {X_val.shape}")
    print(f"   Test  : {X_test.shape}")
    print(f"   Features ({len(cols)}): {cols}")

    return X_train_res, X_val, X_test, y_train_res, y_val, y_test, cols

if __name__ == "__main__":
    run_pipeline()