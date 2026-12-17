"""Run in PyCharm using the existing ML interpreter; paths are automatic."""
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent
sys.argv = [
    str(root / "task1a_corrected.py"),
    "--data-root", str(root / "data" / "dev" / "SV"),
    "--output-dir", str(root / "results" / "local_prediction"),
    "--xl-lexeme-repo", str(root / "xl-lexeme"),
    "--languages", "SV", "--threshold", "0.375",
]
runpy.run_path(str(root / "task1a_corrected.py"), run_name="__main__")
