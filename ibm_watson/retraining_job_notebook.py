"""Builds ibm_watson/retraining_job.ipynb - a tiny notebook you upload to Watson Studio and schedule as a Job."""
import json
from pathlib import Path

cells = [
 "# Watson Studio Job: attrition retraining\nUpload the project zip (or clone your GitHub repo) into the Watson Studio project, then schedule this notebook via Jobs.",
 "import os, subprocess, sys\nREPO = os.getenv('REPO_DIR', '/home/wsuser/work/employee-attrition-analytics')\nos.chdir(REPO)\nsubprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements-core.txt'])",
 "# IBM_CLOUD_API_KEY / WML_SPACE_ID etc. must be set as Job environment variables (never paste keys in the notebook)\nfrom ibm_watson import retraining\nresult = retraining.run(data_path=os.getenv('NEW_DATA_PATH'), deploy=True)\nprint(result)",
]
nb = {"cells": [{"cell_type": "code" if i else "markdown", "metadata": {}, "source": c, **({"outputs": [], "execution_count": None} if i else {})}
                for i, c in enumerate(cells)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
      "nbformat": 4, "nbformat_minor": 5}
Path(__file__).with_name("retraining_job.ipynb").write_text(json.dumps(nb, indent=1))
print("written")
