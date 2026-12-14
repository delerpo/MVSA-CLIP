#!/usr/bin/env bash
set -euo pipefail
python test.py --testing_data mvtec --ckt_path outputs/train/visa_to_mvtec_seed111/best.pth "$@"
