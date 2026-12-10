# Image Processing and Earth Observation Semester Project

Deep Learning Earth Observation Project to monitor development of Glacier calving as a side-effect and indicator of climate change and its rapid progression.

<!-- Badge URLs point at this repository; update the owner/repo path after generating a new repository from this template -->
[![CI](https://github.com/sohamm29/epfl-ipeo-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sohamm29/epfl-ipeo-project/actions/workflows/ci.yml)

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

</div>

---

## Project Structure

```text
epfl-ipeo-project/
├── .github/                            # CI Workflow, Dependabot Package Manager Alerts and PR Template
├── assets/                             # Image files, pictures etc.
├── docs/                               # Documentation files
├── sandbox/                            # Sandbox folder used for ideation and testing
├── utils/                              # Helper functionalities used within report.ipynb
├── report.ipynb                        # Main code consolidated within a report
├── .gitattributes                      # General git configuration (remap all CRLF to LF, for uniform line endings)
├── .gitignore                          # Files to ignore when commiting to remote (e.g. venv or cache)
├── .pre-commit-config.yaml             # Pre-commit hooks config
├── .python-version                     # specifies project python version
├── pyproject.toml                      # Project dependencies & config
├── README.md                           # This file
└──  uv.lock                            # UV package manager lock file
```

---

## Setup and Execution

```bash
git clone git@github.com:sohamm29/epfl-ipeo-project.git
cd epfl-ipeo-project
```

Install dependencies using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras --dev
```

Download Glacier Dataset [here](https://drive.google.com/file/d/1FFW5DyvlSHXESH1Fn7cBlG_e_bCKNa81/view), extract and save it under project root (`epfl-ipeo-project/data`). Once this is done, you can use the main notebook found at `report.ipynb`.

### CI Checks (for Code Quality)

Before pushing, run the CI checks to ensure everything passes:

  ```bash
  uv run pre-commit run -a
  ```

This script runs `pre-commit` hooks across all files (checks file shebangs, checks linting and so on).

---

## Contributors

- [Soham Malhotra](https://github.com/sohamm29)
- [Justin Lungu](https://github.com/JustinLungu)
- [Edouard Egger](https://github.com/eegger4422)
