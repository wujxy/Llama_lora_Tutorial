# Llama_lora_Tutorial
The purpose of this project focus on lora tunning on llama-8b model
based on : https://www.zeeklog.com/chao-xiang-xi-llama2-lora-wei-diao-shi-zhan/
Huggingface llama + Huggingface Lora

## Project Structure
data/ : data files for lora tunning, testing
huggingface_models/ : model with huggingface format
  - llama-3.2-3b/ : downloaded from huggingface
meta_models/ : original model files from meta

scripts/ : useful scripts
  - meta_download.sh : download original llama model from meta and convert to huggingface format
  - huggingface_download.sh : download huggingface format llama model
  - convert_llama.sh : convert original model to huggingface format

- test_llama.py : load and run llama model

## Llama deploy and run

1. 原始模型参数下载，见 meta_download.sh (Meta官方https://www.llama.com/)
   pip install llama-stack
   llama model list --show-all
   llama model download --source meta --model-id  MODEL_ID  # eg: Llama3.2-3B
   costume URL : XXX

2. 原始格式LLama ->转为huggingface格式
   Clone hugginface transformer : git clone https://github.com/huggingface/transformers.git  (path:$Transformer_path) # already done here
   Convert : python ${Transformer_path}/src/transformers/models/llama/convert_llama_weights_to_hf.py --input_dir ${original_model_path} --model_size xB --output_dir ${convert_model_path}

2. 直接从hugginface下载，见huggingface_download.sh

3. 导入并运行模型(test_llama.py, run_test.sh) 
   pip install transformers accelerate bitsandbytes peft
   python src/test_llama.py --model_path huggingface_model/Llama-3.2-3B --input_data data/test_data/test_input.json

## lora
Motivation: Train a model that can translate English to Chinese.
1. 准备数据集，见data目录下文件, data format:
   [
      {"input": "Hello, how are you?", "output": "你好，你怎么样？"},
      {"input": "What is your name?", "output": "你叫什么名字？"}
   ]
2. lora微调，见scripts/lora_tuning.sh
3. lora模型测试，见scripts/lora_test.sh
4. lora模型合并，见scripts/lora_merge.sh