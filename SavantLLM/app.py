"""Start the browser interface from the SavantLLM folder."""
from pathlib import Path
import subprocess
import sys


# VS Code can start this file with a different Python. Use our local environment if available
def use_project_python():
    folder = Path(__file__).resolve().parent / ".venv"
    python = folder / "Scripts" / "python.exe"
    if python.is_file() and Path(sys.prefix).resolve() != folder:
        sys.exit(subprocess.call([str(python), *sys.argv]))


# Windows starts a fresh Python process for the model. Only the main process needs the web server
if __name__ == "__main__":
    use_project_python()
    from frontend.app import main
    try:
        main()
    except KeyboardInterrupt:
        print("\nSavant closed.")
