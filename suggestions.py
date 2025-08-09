# suggestions.py
import pandas as pd

def _get(row, *keys, default=None):
    """Return first available key from row (case-insensitive)."""
    for k in keys:
        if k in row.index:
            return row[k]
    # try lowercase variants
    low = {col.lower(): col for col in row.index}
    for k in keys:
        lk = k.lower()
        if lk in low:
            return row[low[lk]]
    return default

def generate_suggestions(row):
    # normalize to simple dict with lowercase keys
    row_dict = {k.strip().lower(): v for k, v in row.items()}

    def val(k, default=0):
        return float(row_dict.get(k, default)) if row_dict.get(k, None) not in (None, "") else default

    suggestions = []

    cgpa = val("cgpa", 0)
    backlogs = val("backlogs", 0)
    aptitude = val("aptitude", 0)
    certifications = val("certifications", 0)
    internship = val("internship", 0)
    communication = val("communication", 0)
    skill_count = val("skill_count", 0)

    # check specific skill flags
    has_python = row_dict.get("has_python", False)
    has_java = row_dict.get("has_java", False)
    has_cpp = row_dict.get("has_cpp", False)
    has_machine_learning = row_dict.get("has_machine_learning", False)

    if cgpa < 7.0:
        suggestions.append("Work to increase CGPA (target ≥ 7.0).")
    else:
        suggestions.append("CGPA is good; maintain it.")

    if backlogs > 0:
        suggestions.append("Clear backlogs as soon as possible.")
    else:
        suggestions.append("No backlogs — good.")

    if skill_count < 2:
        suggestions.append("Learn core programming & data-structures; complete 1-2 projects.")
    else:
        suggestions.append(f"Has {int(skill_count)} skills — consider deepening expertise in 1 domain.")

    if not has_python and not has_java and not has_cpp:
        suggestions.append("Pick a primary language (Python/Java/C++) and build projects / solve problems.")
    else:
        if has_python:
            suggestions.append("Python knowledge is valuable — consider ML/Data projects.")
        if has_machine_learning:
            suggestions.append("Good ML exposure — build portfolio projects and Kaggle submissions.")

    if aptitude < 60:
        suggestions.append("Practice aptitude and reasoning tests (Quant, Verbal, Logical).")
    if certifications < 2:
        suggestions.append("Acquire 1-2 relevant certifications (Coursera/NPTEL/Cisco/GCP).")
    if internship <= 0:
        suggestions.append("Try to get internships (even short/freelance) to show practical experience.")
    if communication < 60:
        suggestions.append("Work on communication & interview skills (mock interviews).")

    # short final suggestion
    if cgpa >= 7 and backlogs == 0 and skill_count >= 2 and certifications >= 2 and internship >= 1:
        suggestions.append("Profile looks strong — start applying to target companies and prepare for interviews.")

    return " | ".join(suggestions)
