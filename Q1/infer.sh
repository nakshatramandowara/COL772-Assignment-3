# This script should run the inference

#!/bin/bash

lang=$1
test_file_path=$2
OUTPUT_DIR=$3

python infer.py --lang $lang --test_file $test_file_path --output_dir $OUTPUT_DIR