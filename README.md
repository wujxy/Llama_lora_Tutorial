# Llama_lora_Tutorial
The purpose of this project focus on lora tunning on llama-8b model
based on : https://www.zeeklog.com/chao-xiang-xi-llama2-lora-wei-diao-shi-zhan/
Huggingface llama + Huggingface Lora

## Llama deploy and run

1. 原始模型参数下载 (Meta官方https://www.llama.com/)
   costume URL : XXX

2. 原始格式LLama ->转为huggingface格式
   Clone hugginface transformer : git clone https://github.com/huggingface/transformers.git  (path:$Transformer_path) # already done here
   Convert : python ${Transformer_path}/src/transformers/models/llama/convert_llama_weights_to_hf.py --input_dir ${original_model_path} --model_size xB --output_dir ${convert_model_path}

3. 导入并运行模型(test_llama.py)

## lora