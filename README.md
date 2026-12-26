# Image Processing and Earth Observation Semester Project

Deep Learning Earth Observation Project to monitor development of Glacier calving as a side-effect and indicator of climate change and its rapid progression.

[![CI](https://github.com/sohamm29/epfl-ipeo-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sohamm29/epfl-ipeo-project/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)

</div>

---

## Project Structure

```text
epfl-ipeo-project/
├── .github/                            # CI Workflow, Dependabot Package Manager Alerts and PR Template
├── assets/                             # Image files, pictures etc.
├── docs/                               # Documentation files
├── sandbox/                            # Sandbox folder used for testing 
├── src/                                # Main folder, with all code and final report (report.ipynb)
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

Download Glacier Dataset [here](https://drive.google.com/file/d/1FFW5DyvlSHXESH1Fn7cBlG_e_bCKNa81/view), save it under project root (`epfl-ipeo-project/data.zip`). Once this is done, you can use the main notebook found at `report.ipynb` inside `src` folder.

## Maintainers

- [Soham Malhotra](https://github.com/sohamm29)
- [Justin Lungu](https://github.com/JustinLungu)
- [Edouard Egger](https://github.com/eegger4422)
