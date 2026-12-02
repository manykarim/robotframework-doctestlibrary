# Spec Delta

## MODIFIED Requirements

### Requirement: Version-conditional dependencies preserved as markers
Python-version-dependent constraints SHALL be expressed as PEP 508 environment markers preserving the selection intent for Python 3.11–3.15:
- numpy `>=2.1` on 3.13+ and `>=2.5.2` on 3.15+
- deepdiff `>=6.0` on 3.12+ and `>=9.2.1` on 3.15+
- setuptools present on 3.12+

The library SHALL NOT depend on scikit-image or scipy; structural similarity is computed with OpenCV and NumPy.

Dependencies whose next major release breaks the library SHALL carry an upper bound: PyMuPDF `>=1.26,<2`, opencv-python-headless `>=4.8,<5`, pydantic-ai-slim `>=1.107.7,<3` (the `[ai]` extra). `requires-python` SHALL be `>=3.11`: Python 3.10 is past end of life and unsupported by the current scientific stack. Python 3.16 SHALL NOT be declared supported until every compiled dependency publishes wheels for it.

#### Scenario: Resolution matches the expectation table per interpreter
- **WHEN** the environment is synced for each of Python 3.11, 3.12, 3.13, 3.14, and 3.15
- **THEN** the resolved versions of numpy, deepdiff, PyMuPDF, opencv-python-headless, and pydantic-ai-slim satisfy the documented expectation table for that interpreter, and neither scikit-image nor scipy is installed by the base dependencies

#### Scenario: Binary-only install on Python 3.15
- **WHEN** the built wheel is installed with all extras into a fresh Python 3.15 environment on Windows or Linux using pip with source builds disabled
- **THEN** installation succeeds with stable releases only and no package built from source

#### Scenario: Unsupported interpreter is rejected
- **WHEN** a user attempts to install the package on Python 3.10
- **THEN** the installer refuses the package because of `requires-python`
