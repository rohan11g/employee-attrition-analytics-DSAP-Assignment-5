# Upload to GitHub (with real commit history)

The assignment asks for a Git repository **with complete project history** - so commit in several steps, not one giant commit.

## 1. One-time setup
1. Install Git (https://git-scm.com) and create an account at https://github.com.
2. `git config --global user.name "Your Name"` and `git config --global user.email "you@example.com"` (use the e-mail on your GitHub account).
3. On GitHub: **New repository** → name `employee-attrition-analytics` → Public/Private → **do NOT** tick README/.gitignore/licence → Create.

## 2. Initialise + staged commits (run inside the project folder)
Run `python run_all.py ...` first so the report/PPT exist. Then:
```bash
git init -b main
git add .gitignore README.md requirements*.txt .env.example data models
git commit -m "chore: project skeleton, requirements, gitignore"

git add src/config.py src/preprocessing.py src/eda.py src/__init__.py notebooks
git commit -m "feat: data loading, cleaning, preprocessing pipeline and EDA"

git add src/models.py src/train.py src/evaluate.py src/explain.py src/bayesian.py
git commit -m "feat: ML model suite (classical, ANN, NB, LDA/QDA), evaluation and model selection"

git add src/predict.py src/drift.py tests
git commit -m "feat: prediction system, drift monitoring and tests"

git add api
git commit -m "feat: FastAPI REST API (/predict, /health, /predict/batch)"

git add dashboard
git commit -m "feat: Streamlit HR analytics dashboard"

git add ibm_watson docs/IBM_WATSON_GUIDE.md
git commit -m "feat: IBM Watson ML deployment, scoring and retraining workflow"

git add reports presentation run_all.py docs
git commit -m "docs: technical report, executive presentation, API and GitHub docs"

git status          # should say: nothing to commit, working tree clean
```
(If a `git add` complains that a path does not exist, skip it. If the last status shows leftovers, `git add . && git commit -m "chore: remaining files"`.)

## 3. Connect and push
```bash
git remote add origin https://github.com/<your-username>/employee-attrition-analytics.git
git push -u origin main
```
Password prompt: GitHub no longer accepts account passwords - use a **Personal Access Token**
(GitHub → Settings → Developer settings → Personal access tokens → Fine-grained/classic with `repo` scope) as the password,
or install **GitHub CLI** (`gh auth login`) / **GitHub Desktop** (File → Add local repository → Publish).

## 4. After pushing
* Open the repo page: README renders automatically; check `reports/technical_report.md` shows figures.
* Make further changes in small commits (`git add -A && git commit -m "fix: ..." && git push`).
* Check `git log --oneline` - this is the history evaluators see.
* **Never commit** `.env` or API keys (already git-ignored). If you ever do, delete the key in IBM Cloud immediately.
* The dataset CSV is git-ignored (Kaggle licence) - mention the download step in the README (already there).
