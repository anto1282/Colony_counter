#!/bin/bash
### General options
### –- specify queue --
#BSUB -q gpul40s
### -- set the job Name --
#BSUB -J Curriculum_Training
### -- ask for number of cores (default: 1) --
#BSUB -n 12
### -- Select the resources: 1 gpu in exclusive process mode --
#BSUB -gpu "num=1:mode=exclusive_process"
### -- set walltime limit: hh:mm --  maximum 24 hours for GPU-queues right now
#BSUB -W 16:00
# request 5GB of system-memory
#BSUB -R "rusage[mem=16GB]"
### -- set the email address --
# please uncomment the following line and put in your e-mail address,
# if you want to receive e-mail notifications on a non-default address
### -- Specify the output and error file. %J is the job-id --
### -- -o and -e mean append, -oo and -eo mean overwrite --
#BSUB -o gpu_%J.out
#BSUB -e gpu_%J.err
# -- end of LSF options --

nvidia-smi
# Load the cuda module
module load cuda/11.6

source .venv/bin/activate


# Variables
PROJECT="results/curriculum_yolo9e"
STAGE1="stage1"
STAGE2="stage2"
STAGE3="stage3"

# Stage 1: only obscure
#python -m src.colonycounter.train configs/data_stage1.yaml configs/train_stage1.yaml \
#    --proj_name $PROJECT --name $STAGE1

# Stage 2: stage1 + stage2 (with oversampling)
#python -m src.colonycounter.train configs/data_stage2.yaml configs/train_stage2.yaml \
   # --resume $PROJECT/$STAGE1/weights/best.pt --proj_name $PROJECT --name $STAGE2

# Stage 3: stage1 + stage2 + stage3 (with oversampling)
#python -m src.colonycounter.train configs/data_stage3.yaml configs/train_stage3.yaml \
#    --resume $PROJECT/$STAGE2/weights/best.pt --proj_name $PROJECT --name $STAGE3

# Resume Stage 3 (uncomment to use)
python -m src.colonycounter.train_resume configs/data_stage3.yaml configs/train_stage3.yaml \
     --resume $PROJECT/$STAGE3/weights/last.pt --proj_name $PROJECT --name $STAGE3