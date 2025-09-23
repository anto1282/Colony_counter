#!/bin/bash
### General options
### -- specify queue --
#BSUB -q gpul40s
### -- set the job Name as an array --
#BSUB -J Tiling_accuracy       # Adjust number of jobs to match IOUs
### -- ask for number of cores (default: 1) --
#BSUB -n 8
### -- Select the resources: 1 gpu in exclusive process mode --
#BSUB -gpu "num=1:mode=exclusive_process"
### -- set walltime limit: hh:mm --
#BSUB -W 00:20
# request 16GB of system-memory
#BSUB -R "rusage[mem=16GB]"
### -- Specify the output and error file. %J is the job-id, %I is array index --
#BSUB -o gpu_%J_%I.out
#BSUB -e gpu_%J_%I.err
# -- end of LSF options --

nvidia-smi
module load cuda/11.6
source .venv/bin/activate

# Define the array of IOU values
IOUS=(0.1 0.2 0.3 0.4 0.5)   # adjust as needed

# Get the IOU for this array index
IOU=${IOUS[$(($LSB_JOBINDEX - 1))]}

# Run the python script with the specific IOU
python tests/test_confidence.py models/curriculum_trained/yolo9c.pt /work3/s203557/AGAR_DATASET_NewLayout/ \
    --save_plot results/ablation/yolo9c_w_tilling/0.001_nms05.png --min_conf 0.001 --batch 24 --iou 0.5 --use_tiling True
