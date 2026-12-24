"""Read Colab's saved cell output from Google Drive for desktop, without connecting to the runtime."""
import json
import os
from datetime import datetime
from pathlib import Path

from evaluation import RESULTS

SNAPSHOT = RESULTS / "colab_progress.json"


# Read the training records written so far
def read_log(path):
    cell = json.loads(path.read_text(encoding="utf8"))["cells"][4]
    rows = {"savant_base": [], "savant_sft": []}
    stage = "savant_base"
    error = None
    for output in cell.get("outputs", []):
        if output["output_type"] == "error":
            error = output.get("ename", "Runtime error")
        for line in "".join(output.get("text", [])).splitlines():
            if line.startswith("savant_sft "):
                stage = "savant_sft"
            if not line.startswith('{"step":'):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if all(k in row for k in ("step", "loss", "targets", "tokens_sec")):
                rows[stage].append(row)
    return {"updated": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
            "error": error, "runs": {name:values for name,values in rows.items() if values}}


# Collect available training logs for the progress graphs
def status():
    path = Path(os.environ.get("SAVANT_NOTEBOOK", r"G:\My Drive\Colab Notebooks\Savant_Colab.ipynb"))
    try:
        if path.is_file():
            result = read_log(path)
            if result["runs"]:
                SNAPSHOT.parent.mkdir(exist_ok=True)
                tmp = SNAPSHOT.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, indent=2))
                tmp.replace(SNAPSHOT)
                return result
    except (OSError, KeyError, ValueError, IndexError):
        pass
    if SNAPSHOT.is_file():
        return json.loads(SNAPSHOT.read_text())
    return {"runs": {}}


if __name__ == "__main__":
    summary = status()
    print("Autosaved", summary.get("updated"), "error", summary.get("error"))
    for name, rows in summary["runs"].items():
        print(name, rows[-1])
        print("Last validation", next((r for r in reversed(rows) if "validation" in r), None))
