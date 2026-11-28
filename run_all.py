"""One command to rebuild everything from the real dataset:
   python run_all.py [--data PATH] [--quick] [--name "Your Name"] [--roll "Roll"] [--institute "College"]
Steps: EDA -> train/compare/select -> Bayesian demo -> technical report -> PowerPoint."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import bayesian, config, eda, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--name", default="[Student Name]"); ap.add_argument("--roll", default="[Roll No.]")
    ap.add_argument("--institute", default="[Institute]")
    a = ap.parse_args()
    config.find_dataset(a.data)  # fail early with a clear message
    print("[1/5] EDA ..."); eda.run_eda(a.data)
    print("[2/5] Training and model comparison ..."); train.run_training(a.data, a.quick)
    print("[3/5] Bayesian demo ..."); bayesian.run_demo(a.data)
    print("[4/5] Technical report ...")
    subprocess.check_call([sys.executable, "reports/build_report.py", "--name", a.name, "--roll", a.roll, "--institute", a.institute], cwd=ROOT)
    print("[5/5] Presentation ...")
    subprocess.check_call([sys.executable, "presentation/build_presentation.py", "--name", a.name], cwd=ROOT)
    print("\nDone. Next: streamlit run dashboard/app.py   |   uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
