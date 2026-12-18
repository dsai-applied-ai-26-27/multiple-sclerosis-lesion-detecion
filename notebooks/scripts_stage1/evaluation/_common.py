"""Makes `import mslesion` work when I run a script as `python notebooks/scripts_stage1/evaluation/XX_name.py`."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src_stage1"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
