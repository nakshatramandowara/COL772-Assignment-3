# This script should run the training and save checkpoints in the output/ dirp

#!/bin/bash

OUTPUT_DIR=$1

python train.py --output_path $OUTPUT_DIR