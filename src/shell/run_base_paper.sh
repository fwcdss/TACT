#!/bin/bash
# Run src/run/main_base_paper.py with the base paper config.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=${PYTHON:-/home/work/local/miniconda3/envs/py38_basic/bin/python}

echo "$ROOT/src/run/main_base_paper.py --yaml_config_path $ROOT/config/wdp_base_config_paper.yaml"
$PYTHON "$ROOT/src/run/main_base_paper.py" --yaml_config_path "$ROOT/config/wdp_base_config_paper.yaml"
