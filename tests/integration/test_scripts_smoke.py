import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_run_all_completes_on_bundled_sample():
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "run_all.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "All steps finished" in result.stdout
    for name in ("01_data_quality", "02_explore", "03_linear_regression", "04_logistic_regression", "05_glm_gamma"):
        assert (REPO_ROOT / "reports" / f"{name}.html").is_file()
