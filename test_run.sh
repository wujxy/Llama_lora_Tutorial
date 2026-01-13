#!/bin/bash

# 1. init parameters
model_path="huggingface_model/Llama-3.2-3B"
input_data="data/test_data/test_input.json"

# 2. run the model with script
python src/test_llama.py --model_path $model_path --input_data $input_data
