#!/bin/bash

# 1. get hdf.sh
wget https://hf-mirror.com/hfd/hfd.sh

# 2. download aria2 and git-lfs
sudo apt update
sudo apt install aria2 git-lfs

# 3. download from huggingface
HF_ENDPOINT=https://hf-mirror.com  ./hfd.sh meta-llama/Llama-3.2-3B --hf_username wujxy --hf_token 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  # hf_token by application on hf-mirror.com for specific model