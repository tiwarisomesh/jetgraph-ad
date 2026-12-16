import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = [
    'prepare_data.py',
    'eda.py',
    'train_ae.py',
    'analyze_ae.py',
    'train_gnn.py',
    'analyze_gnn.py',
    'compare.py',
]

if __name__ == '__main__':
    env = {**os.environ, 'MPLBACKEND': 'Agg'}
    for script in SCRIPTS:
        print(f'\n=== {script} ===')
        subprocess.run([sys.executable, str(ROOT / script)], check=True, env=env)