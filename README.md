# Image Processing and Earth Observation Semester Project

Deep Learning Earth Observation Project to monitor development of Glacier calving as a side-effect and indicator of climate change and its rapid progression. 

<!-- Badge URLs point at this repository; update the owner/repo path after generating a new repository from this template -->
[![CI](https://github.com/sohamm29/epfl-ipeo-project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/sohamm29/epfl-ipeo-project/actions/workflows/ci.yml)

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://github.com/pre-commit/pre-commit)

</div>

---

## Project Structure

```text
epfl-ipeo-project/
├── .github/                            # CI/CD Workflows and Issue/PR Templates
├── assets/                             # Image files, pictures to put in notebooks or README
├── docs/                               # Documentation files
├── sandbox/                            # Sandbox testing in notebook form, to try out different techniques or explore datasets
├── scripts/                            # Utility automation scripts
├── src/                                # Main project code
├── .dockerignore                       # Files to ignore when building docker image
├── .editorconfig                       # VSCode specific configurations to emulate same dev configuration
├── .gitattributes                      # General git configuration (remap all CRLF to LF, for uniform line endings)
├── .gitconfig                          # Useful git alias for use in the project
├── .gitignore                          # Files to ignore when commiting to remote (e.g. venv or cache)
├── .pre-commit-config.yaml             # Pre-commit hooks config
├── .python-version                     # specifies project python version
├── pyproject.toml                      # Project dependencies & config
├── CONTRIBUTING.md                     # Explains how to contribute to this project, issue creation, branch policy, ci checks etc
├── Dockerfile                          # Creation of containerized docker image
├── README.md                           # This file
└──  uv.lock                            # UV package manager lock file
```

---

## Setup and Execution

```bash
git clone git@github.com:sohamm29/epfl-ipeo-project.git
cd epfl-ipeo-project
git checkout dev
```

Install dependencies using [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras --dev
```

Download Glacier Dataset [here](https://drive.google.com/file/d/1FFW5DyvlSHXESH1Fn7cBlG_e_bCKNa81/view), save it under project root (`epfl-ipeo-project/data.zip`). Create `.env` file from `.env.example` and fill it out.

```bash
cp .env.example .env
```

Once this is done, you can use the main notebook found at `src/main.ipynb`.

### CI Checks

Before pushing, run the local CI script to ensure everything passes:

- **Linux / macOS:**

  ```bash
  ./scripts/ci.sh
  ```

- **Windows (PowerShell):**

  ```powershell
  .\scripts\ci.ps1
  ```

This script runs:

- `uv sync --all-extras --dev` (dependency check)
- `pre-commit` hooks across all files (checks file shebangs, checks linting and so on) with `uv run pre-commit run -a`

Fix any reported issues until `./scripts/ci.sh` (or `.\scripts\ci.ps1` on Windows) completes without errors.

---

## Documentation

Comprehensive documentation is available in the `docs/` directory:

| Document | Description |
| --- | --- |
| [Project Options](docs/project_options_2026.pdf) | Project Options and Grading Guideline for 2026. |
| [Report](docs/report.odt) | Final report for the Project. |
| [Report (PDF)](docs/report.pdf) | Final report for the Project (PDF). |

---

## Contributors

- [Soham Malhotra](https://github.com/sohamm29)
- [Justin Lungu](https://github.com/JustinLungu)
- [Edouard Egger](https://github.com/eegger4422)
