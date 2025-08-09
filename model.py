# model.py
import re
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# ---------- helpers ----------
def standardize_columns(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    # map common variants to canonical names
    mapping = {
        "no_of_backlogs": "backlogs",
        "no_of_backlog": "backlogs",
        "backlog": "backlogs",
        "programming_skills": "programming_skills",
        "programming_skill": "programming_skills",
        "programming": "programming_skills",
        "aptitude_score": "aptitude",
        "aptitude_test": "aptitude",
        "certifications_count": "certifications",
        "certificate_count": "certifications",
        "internship_experience": "internship",
        "internship_experiences": "internship",
        "communication_score": "communication",
        "placement_status": "placement_status",
        "package_lpa": "package_lpa"
    }
    df = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
    return df

def parse_skills_cell(cell):
    if pd.isna(cell):
        return []
    s = str(cell).lower()
    # split on commas, semicolons, slashes, pipes
    tokens = re.split(r"[,;/|]+", s)
    tokens = [t.strip() for t in tokens if t.strip()]
    normalized = []
    for t in tokens:
        t2 = t.replace("+", "plus").replace(" ", "_")
        # map c++ etc.
        if "c++" in t or "c plus plus" in t or t2 == "c++":
            normalized.append("cpp")
        elif t2 in ("ml", "machine_learning", "machinelearning", "machine-learning"):
            normalized.append("machine_learning")
        else:
            normalized.append(t2.replace("-", "_"))
    return normalized

def create_feature_frame(df, top_skills=None, imputer=None, fit_imputer=False):
    """Return (X_df, imputer_dict). top_skills used to create consistent skill flags."""
    df = df.copy()
    df = standardize_columns(df)

    # canonical names we will try to use
    # numeric fields
    # looking for: cgpa, backlogs, aptitude, certifications, internship, communication
    # Accept different column names if present (handled by standardize_columns above)
    # make sure these columns exist in df; if not create them with NaN
    numeric_cols = {
        "cgpa": None,
        "backlogs": 0,
        "aptitude": None,
        "certifications": 0,
        "internship": 0,
        "communication": None
    }
    for col, default in numeric_cols.items():
        if col not in df.columns:
            df[col] = default

    # normalize internship values (yes/no/1/0)
    df["internship"] = df["internship"].apply(lambda v: 1 if str(v).strip().lower() in ("1","yes","y","true","t") else 0 if pd.notna(v) else 0)

    # compute skill_count and flags
    if top_skills is None:
        # default top skills list (normalized)
        top_skills = ["python", "java", "cpp", "sql", "html", "javascript", "c", "machine_learning", "data_analysis"]

    df["skill_count"] = df.get("programming_skills", "").apply(lambda x: len(parse_skills_cell(x)))
    for sk in top_skills:
        flag_col = f"has_{sk}"
        df[flag_col] = df.get("programming_skills", "").apply(lambda x: (sk in parse_skills_cell(x)))

    # Now select features (numeric + skill flags)
    feature_cols = ["cgpa", "backlogs", "aptitude", "certifications", "internship", "communication", "skill_count"] + [f"has_{s}" for s in top_skills]

    # Fill numeric NaNs; if imputer provided use it else compute medians
    imputer_dict = {} if imputer is None else imputer
    for col in ["cgpa", "backlogs", "aptitude", "certifications", "internship", "communication", "skill_count"]:
        if fit_imputer:
            med = df[col].median() if df[col].notna().any() else 0
            imputer_dict[col] = med
        else:
            # if not fit and not provided in imputer, fallback to median of column
            if col not in imputer_dict:
                imputer_dict[col] = df[col].median() if df[col].notna().any() else 0
        df[col] = df[col].fillna(imputer_dict[col])

    # ensure skill flags are 0/1 ints
    for sk in top_skills:
        col = f"has_{sk}"
        df[col] = df[col].astype(int)

    X = df[feature_cols].astype(float)
    return X, imputer_dict, top_skills, feature_cols

# ---------- Main training ----------
def main():
    # load past students
    df = pd.read_csv("data/past_students.csv")
    df = standardize_columns(df)

    # ensure placement_status column exists
    if "placement_status" not in df.columns:
        # try possible variants
        raise ValueError("past_students.csv must contain a placement_status column (1/0 or 'Placed'/'Not Placed').")

    # map placement_status to 0/1
    def map_label(v):
        if pd.isna(v): return 0
        if isinstance(v, (int, float)): return int(v)
        s = str(v).strip().lower()
        if s in ("1","placed","yes","y","true"): return 1
        return 0
    df["placement_status"] = df["placement_status"].apply(map_label)

    # build features (fit imputer)
    X, imputer_dict, top_skills, feature_cols = create_feature_frame(df, top_skills=None, imputer=None, fit_imputer=True)
    y = df["placement_status"].values

    # train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(set(y))>1 else None)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    # model bundle to save everything needed at prediction time
    model_bundle = {
        "pipeline": pipeline,
        "feature_columns": feature_cols,
        "imputer": imputer_dict,
        "top_skills": top_skills
    }

    # save with joblib
    joblib.dump(model_bundle, "placement_model.joblib")
    print("Saved model bundle: placement_model.joblib")

if __name__ == "__main__":
    main()
