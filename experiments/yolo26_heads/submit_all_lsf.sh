#!/usr/bin/env bash
set -euo pipefail

mkdir -p experiments/yolo26_heads/logs

bsub < experiments/yolo26_heads/lsf_yolo26l_p2p3p4.sh
bsub < experiments/yolo26_heads/lsf_yolo26l_p2p3.sh
bsub < experiments/yolo26_heads/lsf_yolo26l_p3p4p5.sh