#!/usr/bin/env python3
"""
LoRA Fine-tuning Script for Llama Models
This script performs LoRA (Low-Rank Adaptation) fine-tuning on Llama models.
Usage: python src/lora_tuning.py --config config/lora_tuning_config.yaml
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


@dataclass
class LoRATuningConfig:
    """Configuration class for LoRA tuning."""

    # Model paths
    model_name_or_path: str
    data_path: str
    output_dir: str

    # LoRA parameters
    lora_r: int = 16
    lora_alpha: int = 32
    lora_target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"

    # Training parameters
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2.0e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    save_total_limit: int = 3
    max_steps: int = -1
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = False
    optim: str = "adamw_torch"
    lr_scheduler_type: str = "cosine"

    # Data processing
    max_length: int = 256
    preprocessing_num_workers: int = 4

    # Other
    seed: int = 42
    torch_dtype: str = "bfloat16"
    device_map: str = "auto"

    @classmethod
    def from_yaml(cls, config_path: str) -> "LoRATuningConfig":
        """Load configuration from YAML file."""
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)

        # Extract nested configs
        lora_config = config_dict.get("lora", {})
        training_config = config_dict.get("training", {})
        data_config = config_dict.get("data", {})

        # Flatten config
        flat_config = {
            "model_name_or_path": config_dict.get("model_name_or_path"),
            "data_path": config_dict.get("data_path"),
            "output_dir": config_dict.get("output_dir"),
            "lora_r": lora_config.get("r"),
            "lora_alpha": lora_config.get("lora_alpha"),
            "lora_target_modules": lora_config.get("target_modules"),
            "lora_dropout": lora_config.get("lora_dropout"),
            "lora_bias": lora_config.get("bias"),
            "lora_task_type": lora_config.get("task_type"),
            "num_train_epochs": training_config.get("num_train_epochs"),
            "per_device_train_batch_size": training_config.get("per_device_train_batch_size"),
            "per_device_eval_batch_size": training_config.get("per_device_eval_batch_size"),
            "gradient_accumulation_steps": training_config.get("gradient_accumulation_steps"),
            "learning_rate": training_config.get("learning_rate"),
            "weight_decay": training_config.get("weight_decay"),
            "warmup_steps": training_config.get("warmup_steps"),
            "logging_steps": training_config.get("logging_steps"),
            "save_steps": training_config.get("save_steps"),
            "save_total_limit": training_config.get("save_total_limit"),
            "max_steps": training_config.get("max_steps"),
            "bf16": training_config.get("bf16"),
            "fp16": training_config.get("fp16"),
            "gradient_checkpointing": training_config.get("gradient_checkpointing"),
            "optim": training_config.get("optim"),
            "lr_scheduler_type": training_config.get("lr_scheduler_type"),
            "max_length": data_config.get("max_length"),
            "preprocessing_num_workers": data_config.get("preprocessing_num_workers"),
            "seed": config_dict.get("seed"),
            "torch_dtype": config_dict.get("torch_dtype"),
            "device_map": config_dict.get("device_map"),
        }

        return cls(**{k: v for k, v in flat_config.items() if v is not None})


def load_training_data(data_path: str) -> Dataset:
    """Load training data from JSON file."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Convert to format suitable for causal LM training
    formatted_data = []
    for item in data:
        # Create prompt format for translation task
        prompt = f"Translate to Chinese: {item['input']}"
        # We'll format as: prompt + expected response
        text = f"{prompt}\n{item['output']}"
        formatted_data.append({"text": text})

    return Dataset.from_list(formatted_data)


def preprocess_function(examples, tokenizer, max_length):
    """Preprocess the dataset for training."""
    # Tokenize the texts
    tokenized_inputs = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )

    # For causal language modeling, labels are the same as input_ids
    tokenized_inputs["labels"] = tokenized_inputs["input_ids"].copy()

    return tokenized_inputs


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tuning for Llama models")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file",
    )
    args = parser.parse_args()

    # Load configuration
    print(f"Loading configuration from {args.config}...")
    config = LoRATuningConfig.from_yaml(args.config)
    print("Configuration loaded successfully.\n")

    # Set seed for reproducibility
    torch.manual_seed(config.seed)

    # Load tokenizer
    print(f"Loading tokenizer from {config.model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=True,
    )

    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print("Tokenizer loaded successfully.\n")

    # Load model
    print(f"Loading model from {config.model_name_or_path}...")
    torch_dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        torch_dtype=torch_dtype_map.get(config.torch_dtype, torch.bfloat16),
        device_map=config.device_map,
        trust_remote_code=True,
    )
    print("Model loaded successfully.\n")

    # Prepare model for k-bit training if needed
    model = prepare_model_for_kbit_training(model)

    # Configure LoRA
    print("Configuring LoRA...")
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_target_modules,
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
        task_type=config.lora_task_type,
    )

    # Apply LoRA to model
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    print("LoRA configuration applied.\n")

    # Load and prepare training data
    print(f"Loading training data from {config.data_path}...")
    dataset = load_training_data(config.data_path)
    print(f"Loaded {len(dataset)} training samples.")

    # Preprocess dataset
    print("Preprocessing dataset...")
    processed_dataset = dataset.map(
        lambda x: preprocess_function(x, tokenizer, config.max_length),
        batched=True,
        num_proc=config.preprocessing_num_workers,
        remove_columns=dataset.column_names,
        desc="Tokenizing dataset",
    )
    print("Dataset preprocessed.\n")

    # Training arguments
    print("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=config.save_total_limit,
        max_steps=config.max_steps,
        bf16=config.bf16,
        fp16=config.fp16,
        gradient_checkpointing=config.gradient_checkpointing,
        optim=config.optim,
        lr_scheduler_type=config.lr_scheduler_type,
        seed=config.seed,
        save_strategy="steps",
        report_to=["none"],  # Disable wandb/tensorboard
        ddp_find_unused_parameters=False,
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset,
        tokenizer=tokenizer,
    )

    # Start training
    print("Starting training...")
    print("=" * 60)

    try:
        trainer.train()

        print("=" * 60)
        print("Training completed successfully!")

        # Save the LoRA adapters
        print(f"\nSaving LoRA adapters to {config.output_dir}...")
        trainer.save_model(config.output_dir)
        tokenizer.save_pretrained(config.output_dir)
        print("LoRA adapters saved successfully!")

        # Print training summary
        if trainer.state.log_history:
            print("\nTraining Summary:")
            print("-" * 60)
            for log in trainer.state.log_history[-5:]:
                for key, value in log.items():
                    if isinstance(value, (int, float)):
                        print(f"  {key}: {value}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"\nError during training: {e}")
        raise


if __name__ == "__main__":
    main()
