"""Synthetic stand-in with the IBM HR schema, used ONLY to smoke-test the code when the real CSV is absent.
Results produced from this data are meaningless and must never be reported."""
import numpy as np
import pandas as pd

DEPTS = ["Sales", "Research & Development", "Human Resources"]
ROLES = ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director",
         "Healthcare Representative", "Manager", "Sales Representative", "Research Director", "Human Resources"]


def make(n=900, seed=0) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    age = r.integers(18, 60, n)
    ot = r.choice(["Yes", "No"], n, p=[0.28, 0.72])
    inc = (r.gamma(3, 2200, n) + 1000).astype(int)
    js = r.integers(1, 5, n)
    yac = r.integers(0, 30, n)
    z = -0.6 + 1.2 * (ot == "Yes") - 0.4 * (js - 2.5) - 0.00007 * inc - 0.02 * age
    attr = np.where(r.random(n) < 1 / (1 + np.exp(-z)), "Yes", "No")
    return pd.DataFrame({
        "Age": age, "Attrition": attr,
        "BusinessTravel": r.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n),
        "DailyRate": r.integers(100, 1500, n), "Department": r.choice(DEPTS, n, p=[.3, .65, .05]),
        "DistanceFromHome": r.integers(1, 30, n), "Education": r.integers(1, 6, n),
        "EducationField": r.choice(["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"], n),
        "EmployeeCount": 1, "EmployeeNumber": np.arange(1, n + 1),
        "EnvironmentSatisfaction": r.integers(1, 5, n), "Gender": r.choice(["Male", "Female"], n),
        "HourlyRate": r.integers(30, 100, n), "JobInvolvement": r.integers(1, 5, n),
        "JobLevel": r.integers(1, 6, n), "JobRole": r.choice(ROLES, n), "JobSatisfaction": js,
        "MaritalStatus": r.choice(["Single", "Married", "Divorced"], n), "MonthlyIncome": inc,
        "MonthlyRate": r.integers(2000, 27000, n), "NumCompaniesWorked": r.integers(0, 10, n),
        "Over18": "Y", "OverTime": ot, "PercentSalaryHike": r.integers(11, 26, n),
        "PerformanceRating": r.choice([3, 4], n), "RelationshipSatisfaction": r.integers(1, 5, n),
        "StandardHours": 80, "StockOptionLevel": r.integers(0, 4, n),
        "TotalWorkingYears": np.clip(age - 18 - r.integers(0, 8, n), 0, None),
        "TrainingTimesLastYear": r.integers(0, 7, n), "WorkLifeBalance": r.integers(1, 5, n),
        "YearsAtCompany": yac, "YearsInCurrentRole": np.minimum(yac, r.integers(0, 15, n)),
        "YearsSinceLastPromotion": np.minimum(yac, r.integers(0, 15, n)),
        "YearsWithCurrManager": np.minimum(yac, r.integers(0, 15, n)),
    })


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_demo.csv"
    make().to_csv(out, index=False); print("wrote", out)
