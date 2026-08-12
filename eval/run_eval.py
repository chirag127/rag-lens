#!/usr/bin/env python3
"""Standalone eval script: rag-lens eval equivalent."""

import subprocess
import sys

result = subprocess.run(
    [sys.executable, "-m", "rag_lens", "eval", "--corpus", "corpus", "--gold", "eval/gold.json", "--out", "eval/report.md"],
    check=False,
)
sys.exit(result.returncode)
