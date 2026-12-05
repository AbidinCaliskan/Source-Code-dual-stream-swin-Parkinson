import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PREDICTORS = [
    "Age", "Gender", "Ethnicity", "EducationLevel", "BMI", "Smoking", "AlcoholConsumption", "PhysicalActivity",
    "DietQuality", "SleepQuality", "FamilyHistoryParkinsons", "TraumaticBrainInjury", "Hypertension", "Diabetes",
    "Depression", "Stroke", "SystolicBP", "DiastolicBP", "CholesterolTotal", "CholesterolLDL", "CholesterolHDL",
    "CholesterolTriglycerides", "UPDRS", "MoCA", "FunctionalAssessment", "Tremor", "Rigidity", "Bradykinesia",
    "PosturalInstability", "SpeechProblems", "SleepDisorders", "Constipation",
]
BINARY = {"Gender", "Smoking", "FamilyHistoryParkinsons", "TraumaticBrainInjury", "Hypertension", "Diabetes",
          "Depression", "Stroke", "Tremor", "Rigidity", "Bradykinesia", "PosturalInstability", "SpeechProblems",
          "SleepDisorders", "Constipation"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo/demo_parkinsons.csv")
    ap.add_argument("--n", type=int, default=2105)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    df = pd.DataFrame({"PatientID": np.arange(3058, 3058 + a.n)})
    for c in PREDICTORS:
        if c in BINARY:
            df[c] = rng.integers(0, 2, a.n)
        elif c in ("Ethnicity", "EducationLevel"):
            df[c] = rng.integers(0, 4, a.n)
        else:
            df[c] = rng.normal(50, 15, a.n).round(3)
    score = (df["UPDRS"] - 50) / 15 + 0.8 * df["Tremor"] - (df["MoCA"] - 50) / 15 + rng.normal(0, 0.8, a.n)
    df["Diagnosis"] = (score > np.quantile(score, 0.38)).astype(int)
    df["DoctorInCharge"] = "DrXXXConfid"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {a.out} with {len(df)} random records (NOT the study dataset)")


if __name__ == "__main__":
    main()
