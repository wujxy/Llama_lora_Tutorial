#!/usr/bin/env python3
"""
LoRA Model Testing Script
This script tests a LoRA-finetuned Llama model on given test data.
Usage: python src/lora_test.py --config config/lora_test_config.yaml
"""

import argparse
import json
import sys
from typing import Dict, List

import torch
import yaml
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


class LoRATestConfig:
    """Configuration class for LoRA testing."""

    def __init__(self, config_dict: Dict):
        self.base_model_path = config_dict.get("base_model_path")
        self.lora_adapter_path = config_dict.get("lora_adapter_path")
        self.test_data_path = config_dict.get("test_data_path")

        # Generation parameters
        gen_config = config_dict.get("generation", {})
        self.max_new_tokens = gen_config.get("max_new_tokens", 128)
        self.temperature = gen_config.get("temperature", 0.7)
        self.top_p = gen_config.get("top_p", 0.9)
        self.top_k = gen_config.get("top_k", 50)
        self.do_sample = gen_config.get("do_sample", True)
        self.repetition_penalty = gen_config.get("repetition_penalty", 1.0)

        # Model loading parameters
        model_config = config_dict.get("model", {})
        self.torch_dtype = model_config.get("torch_dtype", "bfloat16")
        self.device_map = model_config.get("device_map", "auto")
        self.load_in_8bit = model_config.get("load_in_8bit", False)
        self.load_in_4bit = model_config.get("load_in_4bit", False)

        # Data processing
        data_config = config_dict.get("data", {})
        self.max_length = data_config.get("max_length", 256)

        # Output settings
        output_config = config_dict.get("output", {})
        self.save_results = output_config.get("save_results", True)
        self.output_path = output_config.get("output_path", "output/lora_test_results.json")
        self.print_detailed = output_config.get("print_detailed", True)

    @classmethod
    def from_yaml(cls, config_path: str) -> "LoRATestConfig":
        """Load configuration from YAML file."""
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)


def load_test_data(data_path: str) -> List[Dict]:
    """Load test data from JSON file."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def generate_response(model, tokenizer, prompt: str, config: LoRATestConfig) -> str:
    """Generate response from the model for a given prompt."""
    # Format prompt for translation task
    formatted_prompt = f"Translate to Chinese: {prompt}"

    # Tokenize input
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=config.max_length,
    ).to(model.device)

    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            do_sample=config.do_sample,
            repetition_penalty=config.repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode response (only the generated part, not the input)
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract only the generated part (after the prompt)
    if formatted_prompt in generated_text:
        response = generated_text[len(formatted_prompt):].strip()
    else:
        response = generated_text.strip()

    return response


def main():
    parser = argparse.ArgumentParser(description="Test LoRA-finetuned Llama model")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file",
    )
    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = LoRATestConfig.from_yaml(args.config)
    print("Configuration loaded successfully.\n")

    # Load test data
    print(f"Loading test data from {config.test_data_path}...")
    test_data = load_test_data(config.test_data_path)
    print(f"Loaded {len(test_data)} test samples.\n")

    # Load tokenizer
    print(f"Loading tokenizer from {config.base_model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model_path,
        trust_remote_code=True,
    )

    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Tokenizer loaded successfully.\n")

    # Determine torch dtype
    torch_dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = torch_dtype_map.get(config.torch_dtype, torch.bfloat16)

    # Load base model
    print(f"Loading base model from {config.base_model_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_path,
        torch_dtype=torch_dtype,
        device_map=config.device_map,
        trust_remote_code=True,
    )
    print("Base model loaded successfully.\n")

    # Load LoRA adapters
    print(f"Loading LoRA adapters from {config.lora_adapter_path}...")
    model = PeftModel.from_pretrained(base_model, config.lora_adapter_path)
    model.eval()
    print("LoRA adapters loaded successfully.\n")

    # Run tests
    print("=" * 80)
    print("Running tests...")
    print("=" * 80 + "\n")

    results = []

    for idx, item in enumerate(test_data, 1):
        input_text = item["input"]
        expected_output = item["output"]

        if config.print_detailed:
            print(f"[{idx}/{len(test_data)}]")
            print(f"Input: {input_text}")
            print(f"Expected: {expected_output}")
            print(f"Generating...")

        # Generate response
        generated_output = generate_response(model, tokenizer, input_text, config)

        if config.print_detailed:
            print(f"Generated: {generated_output}")
            print("-" * 80)

        # Store result
        result = {
            "id": idx,
            "input": input_text,
            "expected_output": expected_output,
            "generated_output": generated_output,
        }
        results.append(result)

    # Save results if configured
    if config.save_results:
        print(f"\nSaving results to {config.output_path}...")
        with open(config.output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("Results saved successfully!")

    # Print summary
    print("\n" + "=" * 80)
    print("Testing Summary")
    print("=" * 80)
    print(f"Total samples tested: {len(test_data)}")
    print(f"Results saved to: {config.output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
