# Overview

Ensure all contributions are done through Pull Requests, with appropriate labels and description of fixes. Ensure package versions are up to date.

---

## CI Checks (for Code Quality)

Before pushing, run the CI checks to ensure everything passes:

  ```bash
  uv run pre-commit run -a
  ```

This script runs `pre-commit` hooks across all files (checks file shebangs, checks linting and so on).
