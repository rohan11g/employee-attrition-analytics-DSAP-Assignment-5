"""Creates notebooks/employee_attrition_analysis.ipynb (thin, readable wrapper around the src/ modules)."""
import json
from pathlib import Path

md = lambda t: {"cell_type": "markdown", "metadata": {}, "source": t}
code = lambda t: {"cell_type": "code", "metadata": {}, "source": t, "outputs": [], "execution_count": None}
cells = [
 md("# Employee Attrition Analytics - end-to-end notebook\nRun from the `notebooks/` folder after placing the IBM HR CSV in `data/raw/`. "
    "All heavy logic lives in `src/` so the notebook, API and dashboard share identical code."),
 code("import sys, json; sys.path.insert(0, '..')\nimport pandas as pd\nfrom src import config, preprocessing, eda, train, bayesian, drift\npd.set_option('display.max_columns', 50)"),
 md("## 1. Load and inspect"),
 code("raw = preprocessing.load_raw()\nprint(raw.shape)\nraw.head()"),
 code("preprocessing.data_quality_report(raw)"),
 md("## 2. EDA (figures saved to `reports/figures/`)"),
 code("summary = eda.run_eda()\nsummary"),
 code("from IPython.display import Image, display\nfor f in ['class_balance','attr_department','attr_overtime','attr_agegroup','attr_income','correlation']:\n    display(Image(str(config.FIGURES_DIR / f'{f}.png'), width=520))"),
 md("## 3. Train and compare all models\nPreprocessing is inside the Pipeline (no leakage); threshold + model chosen on out-of-fold training predictions; test set used once."),
 code("result = train.run_training()\nmetrics = result['metrics']"),
 code("table = pd.DataFrame({n: {**m['test'], 'cv_f2': m['cv']['f2']} for n, m in metrics['models'].items()}).T.drop(columns='confusion_matrix')\ntable.sort_values('cv_f2', ascending=False).round(3)"),
 code("print('Selected model:', metrics['best_model'])\ndisplay(Image(str(config.FIGURES_DIR / 'model_comparison.png')))\ndisplay(Image(str(config.FIGURES_DIR / 'roc_curves.png')))\ndisplay(Image(str(config.FIGURES_DIR / 'confusion_matrices.png')))"),
 md("## 4. Bayesian classification demo (prior, likelihood, evidence, posterior)"),
 code("bayesian.run_demo()"),
 md("## 5. Explainability"),
 code("display(Image(str(config.FIGURES_DIR / 'feature_importance.png')))\npd.DataFrame(metrics['top_features'])"),
 md("## 6. Predict for one employee"),
 code("from src.predict import AttritionPredictor\np = AttritionPredictor()\np.predict(dict(Age=29, Department='Sales', JobRole='Sales Executive', MonthlyIncome=2500, JobSatisfaction=1, YearsAtCompany=1,\n                WorkLifeBalance=2, OverTime='Yes', JobInvolvement=2, EnvironmentSatisfaction=1, TotalWorkingYears=4, YearsSinceLastPromotion=1))"),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).with_name("employee_attrition_analysis.ipynb")
out.write_text(json.dumps(nb, indent=1)); print("written", out)
