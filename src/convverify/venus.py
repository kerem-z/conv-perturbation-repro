import os
import re
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENUS_DIR = Path(os.path.expanduser(os.environ.get("VENUS_DIR", "~/venus2")))
VENUS_PYTHON = VENUS_DIR / ".venv" / "bin" / "python"
ENTRY = ROOT / "experiments" / "venus_patched.py"


def run(onnx_path, vnnlib_path, log_stem, timeout, wall, extra_args=()):
    log_stem = str(log_stem)
    for ext in (".sum", ".log"):
        if os.path.exists(log_stem + ext):
            os.remove(log_stem + ext)
    cmd = [str(VENUS_PYTHON), "-I", str(ENTRY), "--net", str(onnx_path), "--spec", str(vnnlib_path),
           "--timeout", str(timeout), "--logfile", log_stem + ".log", "--sumfile", log_stem + ".sum", *extra_args]
    start = time.perf_counter()
    with open(log_stem + ".stdout", "w") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, VENUS_DIR=str(VENUS_DIR)))
        try:
            proc.wait(timeout=wall)
            killed = False
        except subprocess.TimeoutExpired:
            killed = True
    seconds = time.perf_counter() - start
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()
    if killed:
        return "killed", "", seconds
    summary = Path(log_stem + ".sum").read_text() if os.path.exists(log_stem + ".sum") else ""
    answer = summary.split()[0] if summary.strip() else "error"
    return answer, summary, seconds


def assignment(summary, n):
    pairs = re.findall(r"\(X_(\d+)\s+([-+\d.eE]+)\)", summary)
    if len(pairs) != n:
        return None
    values = [0.0] * n
    for i, v in pairs:
        values[int(i)] = float(v)
    return values
