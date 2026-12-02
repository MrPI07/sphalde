"""
run.py
------
Command-line driver for a clone of the repository; equivalent to the
`sphalde` command installed with `pip install sphalde`. The code lives in
sphalde/pipeline.py. Without --config it reads config/cosmology.yaml.

    python run.py --models LCDM CPL --quick
    python run.py --help
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)          # run without installing the package

from sphalde.pipeline import *        # noqa: E402,F401,F403  (keeps `from run import ...` working)
from sphalde.pipeline import cli      # noqa: E402

REPO_CONFIG = os.path.join(ROOT, "config", "cosmology.yaml")

if __name__ == "__main__":
    if "--config" not in sys.argv and os.path.exists(REPO_CONFIG):
        sys.argv[1:1] = ["--config", REPO_CONFIG]
    cli()
