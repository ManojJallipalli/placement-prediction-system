# predict_current.py
import joblib
import pandas as pd
import os
import re
from suggestions import generate_suggestions

# ---------- load model bundle ----------
MODEL_PATH = "placement_model.joblib"
ALT_MODEL_PATH = "placement_model.pkl"  # in case you have old file

if os.path.exists(MODEL_PATH):
    bundle = joblib.load(MODEL_PATH)
elif os.path.exists(ALT_MODEL_PATH):
    try:
        bundle = joblib.load(ALT_MODEL_PATH)
    except Exception:
        import pickle
        with open(ALT_MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
else:
    raise FileNotFoundError("No model file found. Run model.py to create 'placement_model.joblib'.")

pipeline = bundle["pipeline"]
imputer = bundle["imputer"]
top_skills = bundle["top_skills"]
feature_columns = bundle["feature_columns"]

# ---------- helper functions (same as model.py) ----------
def standardize_columns(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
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
    }
    df = df.rename(columns={k: v for k, v in mapping.items() if k in df.columns})
    return df

def parse_skills_cell(cell):
    if pd.isna(cell):
        return []
    s = str(cell).lower()
    tokens = re.split(r"[,;/|]+", s)
    tokens = [t.strip() for t in tokens if t.strip()]
    normalized = []
    for t in tokens:
        t2 = t.replace("+", "plus").replace(" ", "_")
        if "c++" in t or "c plus plus" in t or t2 == "c++":
            normalized.append("cpp")
        elif t2 in ("ml", "machine_learning", "machinelearning", "machine-learning"):
            normalized.append("machine_learning")
        else:
            normalized.append(t2.replace("-", "_"))
    return normalized

def create_feature_frame(df, top_skills, imputer):
    df = df.copy()
    df = standardize_columns(df)

    # ensure numeric canonical columns exist
    for col in ["cgpa", "backlogs", "aptitude", "certifications", "internship", "communication"]:
        if col not in df.columns:
            df[col] = None

    df["internship"] = df["internship"].apply(lambda v: 1 if str(v).strip().lower() in ("1","yes","y","true","t") else 0 if pd.notna(v) else 0)

    df["skill_count"] = df.get("programming_skills", "").apply(lambda x: len(parse_skills_cell(x)))
    for sk in top_skills:
        flag_col = f"has_{sk}"
        df[flag_col] = df.get("programming_skills", "").apply(lambda x: (sk in parse_skills_cell(x)))

    # fill numeric with imputer values
    for col in ["cgpa", "backlogs", "aptitude", "certifications", "internship", "communication", "skill_count"]:
        fill_val = imputer.get(col, 0)
        df[col] = df[col].fillna(fill_val)

    # ensure flags are ints
    for sk in top_skills:
        df[f"has_{sk}"] = df[f"has_{sk}"].astype(int)

    X = df[feature_columns].astype(float)
    return df, X

# ---------- read input ----------
INPUT_CSV = "data/current_students.csv"
OUTPUT_CSV = "data/current_students_predictions.csv"

if not os.path.exists(INPUT_CSV):
    raise FileNotFoundError(f"Input file not found: {INPUT_CSV}")

orig = pd.read_csv(INPUT_CSV)

# ---------- preprocess and features ----------
orig_processed, X = create_feature_frame(orig, top_skills=top_skills, imputer=imputer)

# ---------- predict ----------
if hasattr(pipeline, "predict_proba"):
    probs = pipeline.predict_proba(X)[:, 1]
else:
    # fallback: use predict and map to 0/1 probabilities
    preds_tmp = pipeline.predict(X)
    probs = preds_tmp  # best-effort

preds = pipeline.predict(X)

# attach results
orig["Placement_Probability (%)"] = (probs * 100).round(2)
orig["Prediction"] = ["Likely Placed" if p == 1 else "Unlikely Placed" for p in preds]

# generate suggestions using the suggestions module (accepts row)
orig["Suggestions"] = orig.apply(generate_suggestions, axis=1)

# save
orig.to_csv(OUTPUT_CSV, index=False)
print(f"✅ Predictions + suggestions saved to: {OUTPUT_CSV}")
