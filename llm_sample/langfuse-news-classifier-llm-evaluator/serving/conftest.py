import sys
from pathlib import Path

# make top-level modules (monitoring, schema, ...) importable from tests
sys.path.insert(0, str(Path(__file__).parent))
