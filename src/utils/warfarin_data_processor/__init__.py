import os
import sys

from pathlib import Path

ROOT = Path(os.path.abspath(__file__)).parents[0]
sys.path.append(str(ROOT))

from basic_info_drug_test_process import get_basic_info, get_drug_info, get_test_info, combine_data, postprocess
