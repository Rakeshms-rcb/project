#!/usr/bin/env python
"""Audit your own dataset (no synthetic injection needed beyond calibration).

    python scripts/03_audit_folder.py /path/to/dataset --models clip dinov2 resnet

Dataset layout:  <root>/train/<class>/*.jpg   <root>/test/<class>/*.jpg   [<root>/val/...]
Writes outputs/audit_report.html, flagged.csv, verified.csv, leak_groups.csv, audited_manifest.csv."""
import subprocess, sys
from pathlib import Path
here = Path(__file__).resolve().parent
sys.exit(subprocess.call([sys.executable, str(here / "run_pipeline.py"), "--dataset", "folder",
                          "--folder", sys.argv[1], *sys.argv[2:]]))
