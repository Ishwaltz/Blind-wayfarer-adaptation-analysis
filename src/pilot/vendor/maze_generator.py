"""Load the unchanged pinned upstream maze generator."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from upstream import ensure_upstream
ensure_upstream()
from maze_generator import *
