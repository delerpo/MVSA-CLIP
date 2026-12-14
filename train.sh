#!/usr/bin/env bash
set -euo pipefail
python train.py --training_data visa --testing_data mvtec "$@"
