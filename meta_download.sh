#!/bin/bash

# 1. Install the Llama CLI in your preferred environment: 
pip install llama-stack

# 2. Show the latest models available.
llama model list
llama model list --show-all

# 3. download a specific model (example: MODEL_ID = Llama-3.2-3B)
llama model download --source meta --model-id MODEL_ID --output-dir 
# need costume URL (application on Meta website)

# ====================================================
# 4. convert the model to huggingface format
# Clone hugginface transformer : 
git clone https://github.com/huggingface/transformers.git # need script in transformers

# Run conversion script: 
python transformers/src/transformers/models/llama/convert_llama_weights_to_hf.py --input_dir meta_model/MODEL_ID --model_size xB --output_dir huggingface_model/MODEL_ID