#!/bin/bash
# Run src/run/main_base_inr_paper.py with the INR base paper config.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=${PYTHON:-/home/work/local/miniconda3/envs/py38_basic/bin/python}

echo "$ROOT/src/run/main_base_inr_paper.py --yaml_config_path $ROOT/config/wdp_inr_base_config_paper.yaml"
$PYTHON "$ROOT/src/run/main_base_inr_paper.py" --yaml_config_path "$ROOT/config/wdp_inr_base_config_paper.yaml"
